//! `simkit net` back-end: sessions configured from a scenario's `[net]` table.

use crate::{Entry, Error, Result, Scenario};
use serde::Deserialize;
use simkit_core::{Seed, Simulation, Snapshot};
use simkit_net::{
    LinkConfig, LocalReport, NetStats, RollbackSession, SessionConfig, SessionKind, UdpTransport,
};
use simkit_replay::VersionedInput;

/// Command-line overrides of the scenario's `[net]` table.
#[derive(Clone, Debug, Default)]
pub struct NetOptions {
    pub kind: Option<SessionKind>,
    pub players: Option<u8>,
    pub link: Option<LinkConfig>,
    /// Desync demo: peer 1 gets `desync_at = N` in its sim config.
    pub desync_at: Option<u64>,
    /// `host` port, or `join` address.
    pub addr: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct NetSpec {
    session: Option<SessionKind>,
    players: Option<u8>,
    link: Option<LinkConfig>,
    input_delay: Option<u64>,
    max_prediction: Option<u64>,
}

pub(crate) type SyncFn<S> = fn(&Entry<S>, &Scenario, u64) -> Result<()>;
pub(crate) type LocalFn<S> = fn(&Entry<S>, &Scenario, &NetOptions) -> Result<LocalReport>;
pub(crate) type UdpFn<S> = fn(&Entry<S>, &Scenario, &NetOptions, bool) -> Result<NetStats>;

pub(crate) struct NetFns<S: Simulation> {
    pub synctest: SyncFn<S>,
    pub local: LocalFn<S>,
    pub udp: UdpFn<S>,
}

pub(crate) fn fns<S: Snapshot + 'static>() -> NetFns<S>
where
    S::Input: VersionedInput,
{
    NetFns {
        synctest: synctest::<S>,
        local: local::<S>,
        udp: udp::<S>,
    }
}

pub(crate) fn needs_snapshot(name: &str) -> Error {
    format!(
        "sim {name} was registered without snapshots; netcode needs `Registry::add_with_snapshots`"
    )
    .into()
}

struct Settings {
    players: u8,
    kind: SessionKind,
    link: LinkConfig,
    base: SessionConfig,
}

fn settings(sc: &Scenario, o: &NetOptions) -> Result<Settings> {
    let spec: NetSpec = match &sc.net {
        Some(t) => toml::Value::Table(t.clone())
            .try_into()
            .map_err(|e| format!("[net]: {e}"))?,
        None => NetSpec::default(),
    };
    let players = o.players.or(spec.players).unwrap_or(sc.players.max(2));
    let d = SessionConfig::default();
    Ok(Settings {
        players,
        kind: o.kind.or(spec.session).unwrap_or(SessionKind::Rollback),
        link: o.link.or(spec.link).unwrap_or_default(),
        base: SessionConfig {
            players,
            input_delay: spec.input_delay.unwrap_or(d.input_delay),
            max_prediction: spec.max_prediction.unwrap_or(d.max_prediction),
            ..d
        },
    })
}

fn input_fn<S: Simulation + 'static>(
    e: &Entry<S>,
    sc: &Scenario,
) -> Result<impl Fn(u64, u8) -> S::Input + use<S>>
where
    S::Input: VersionedInput,
{
    let bot = e.bot(sc)?;
    let seed = Seed(sc.seed);
    Ok(move |t, p| bot.map_or_else(S::Input::default, |b| b(t, p, seed)))
}

fn synctest<S: Snapshot + 'static>(e: &Entry<S>, sc: &Scenario, distance: u64) -> Result<()>
where
    S::Input: VersionedInput,
{
    let st = settings(sc, &NetOptions::default())?;
    let cfg = e.config(sc.config_table()?)?;
    let input = input_fn(e, sc)?;
    simkit_net::sync_test::<S>(&cfg, Seed(sc.seed), sc.ticks, distance, |t| {
        (0..st.players).map(|p| input(t, p)).collect()
    })
    .map_err(|err| err.to_string().into())
}

fn local<S: Snapshot + 'static>(e: &Entry<S>, sc: &Scenario, o: &NetOptions) -> Result<LocalReport>
where
    S::Input: VersionedInput,
{
    let st = settings(sc, o)?;
    let configs = (0..st.players)
        .map(|p| {
            let mut t = sc.config_table()?;
            if let (1, Some(at)) = (p, o.desync_at) {
                t.insert("desync_at".into(), toml::Value::Integer(at as i64));
            }
            e.config(t)
        })
        .collect::<Result<Vec<_>>>()?;
    let input = input_fn(e, sc)?;
    Ok(simkit_net::run_local::<S>(
        &configs,
        Seed(sc.seed),
        st.kind,
        st.base,
        st.link,
        sc.ticks,
        Some(&e.name),
        input,
    ))
}

/// Two peers over UDP in real time; bots provide inputs.
#[allow(clippy::disallowed_methods)] // real-time loop: measurement mode by definition
fn udp<S: Snapshot + 'static>(
    e: &Entry<S>,
    sc: &Scenario,
    o: &NetOptions,
    host: bool,
) -> Result<NetStats>
where
    S::Input: VersionedInput,
{
    let st = settings(sc, o)?;
    let addr = o.addr.clone().ok_or("missing --port / --addr")?;
    let (local, transport) = if host {
        let mut t = UdpTransport::bind(&format!("0.0.0.0:{addr}"), vec![None, None])?;
        // Slot 0 is us; mark it so the joiner's first datagram fills slot 1.
        t.set_peer(0, t.local_addr()?);
        (0u8, t)
    } else {
        let host_addr = addr.parse().map_err(|e| format!("--addr {addr}: {e}"))?;
        let mut t = UdpTransport::bind("0.0.0.0:0", vec![Some(host_addr), None])?;
        t.set_peer(1, t.local_addr()?);
        (1u8, t)
    };
    let cfg = e.config(sc.config_table()?)?;
    let input = input_fn(e, sc)?;
    let base = SessionConfig {
        players: 2,
        local,
        ..st.base
    };
    let delay = base.input_delay;
    let mut s = RollbackSession::<S, _>::new(&cfg, Seed(sc.seed), base, transport);
    let mut driver = simkit_core::FixedStepDriver::new(S::DT);
    let start = std::time::Instant::now();
    let mut last = start;
    let mut done_at = None;
    let limit = std::time::Duration::from_secs_f64(
        S::DT.seconds_at(simkit_core::Tick(sc.ticks)) * 3.0 + 60.0,
    );
    while start.elapsed() < limit {
        let now = std::time::Instant::now();
        let steps = driver.advance((now - last).as_nanos() as u64);
        last = now;
        for _ in 0..steps {
            let t = s.runner.tick.0;
            s.advance(input(t + delay, local));
        }
        if s.runner.tick.0 >= sc.ticks && s.confirmed_tick() >= sc.ticks {
            // Keep sending for a moment so the other peer gets our last inputs.
            let d = *done_at.get_or_insert(now);
            if now - d > std::time::Duration::from_secs(2) {
                break;
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    if done_at.is_none() {
        return Err(format!(
            "timed out at tick {} (confirmed {}): is the other peer running?",
            s.runner.tick.0,
            s.confirmed_tick()
        )
        .into());
    }
    Ok(s.stats().clone())
}
