//! Scenario runner, sim registry and comparison (spec §11).

use serde::{Deserialize, Serialize};
use simkit_core::{Runner, Seed, Simulation, Snapshot};
use simkit_metrics::{
    DEFAULT_HITCH_NS, HistSummary, HitchReport, Metrics, chrome_trace_json, hitches, metric_id,
};
use simkit_replay::{
    DivergenceReport, Player, RecordOptions, Recorder, Replay, SnapFn, VerifyReport,
    VersionedInput, snapshot_fn,
};
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};

pub mod net;
pub mod scenario;
pub mod stats;
mod view;

pub use scenario::{InputSpec, Mode, Scenario};
pub use view::ViewSession;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;

/// Deterministic input generator: `(tick, player, seed) -> Input`.
pub type BotFn<I> = fn(u64, u8, Seed) -> I;

#[derive(Clone, Debug, Default)]
pub struct RunOptions {
    pub record: Option<PathBuf>,
    pub git_commit: Option<String>,
    pub git_dirty: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunResult {
    pub scenario: String,
    pub sim: String,
    pub seed: u64,
    pub ticks: u64,
    pub mode: String,
    pub final_hash: String,
    /// Exact metrics (counter totals / last gauge values). Gated by equality.
    pub exact: BTreeMap<String, f64>,
    /// Timed metrics in ns. Gated statistically. Empty in determinism mode.
    pub timed: BTreeMap<String, HistSummary>,
    pub hitches: HitchReport,
    pub budget_violations: BTreeMap<String, u64>,
    pub wall_s: f64,
    /// Simulated seconds per wall second.
    pub realtime_factor: f64,
}

/// Type-erased operations on one registered sim.
pub trait SimEntry: Send + Sync {
    fn run(&self, sc: &Scenario, opts: &RunOptions) -> Result<RunResult>;
    fn verify(&self, replay: &[u8]) -> Result<VerifyReport>;
    fn bisect(&self, replay: &[u8]) -> Result<Option<DivergenceReport>>;
    /// Rewrite at the current input schema (inputs migrated, checkpoints kept).
    fn upgrade(&self, replay: &[u8]) -> Result<Vec<u8>>;
    /// Re-simulate and re-record outcomes, keeping inputs (`golden bless`).
    fn bless(&self, replay: &[u8]) -> Result<Vec<u8>>;
    /// Chrome trace JSON of a replay re-run in measurement mode.
    fn trace(&self, replay: &[u8], window: Range<u64>) -> Result<String>;
    /// Spec §15.2 sync test with rollback distance `distance`.
    fn net_synctest(&self, sc: &Scenario, distance: u64) -> Result<()>;
    /// All peers in-process over simulated links (deterministic).
    fn net_local(&self, sc: &Scenario, o: &net::NetOptions) -> Result<simkit_net::LocalReport>;
    /// One peer over real UDP, in real time.
    fn net_udp(
        &self,
        sc: &Scenario,
        o: &net::NetOptions,
        host: bool,
    ) -> Result<simkit_net::NetStats>;
    /// Viewer session over a recording (`label` names it in the UI).
    fn view_replay(&self, replay: &[u8], label: &str) -> Result<Box<dyn ViewSession>>;
    /// Viewer session running a scenario with its bot (or default inputs), unbounded.
    fn view_live(&self, sc: &Scenario) -> Result<Box<dyn ViewSession>>;
}

#[derive(Default)]
pub struct Registry {
    entries: BTreeMap<String, Box<dyn SimEntry>>,
}

impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add<S: Simulation + 'static>(
        &mut self,
        name: &str,
        bots: &[(&str, BotFn<S::Input>)],
    ) -> &mut Self
    where
        S::Input: VersionedInput,
    {
        self.insert::<S>(name, bots, None, None, None)
    }

    /// Like [`Registry::add`], plus snapshots in recordings (seeking, rollback).
    pub fn add_with_snapshots<S: Snapshot + 'static>(
        &mut self,
        name: &str,
        bots: &[(&str, BotFn<S::Input>)],
    ) -> &mut Self
    where
        S::Input: VersionedInput,
    {
        self.insert::<S>(
            name,
            bots,
            Some(snapshot_fn::<S>()),
            Some(|r, b| r.load(b)),
            Some(net::fns::<S>()),
        )
    }

    fn insert<S: Simulation + 'static>(
        &mut self,
        name: &str,
        bots: &[(&str, BotFn<S::Input>)],
        snap: Option<SnapFn<S>>,
        load: Option<view::LoadFn<S>>,
        net: Option<net::NetFns<S>>,
    ) -> &mut Self
    where
        S::Input: VersionedInput,
    {
        let bots = bots.iter().map(|(n, f)| (n.to_string(), *f)).collect();
        self.entries.insert(
            name.to_string(),
            Box::new(Entry::<S> {
                name: name.to_string(),
                bots,
                snap,
                load,
                net,
            }),
        );
        self
    }

    pub fn get(&self, name: &str) -> Result<&dyn SimEntry> {
        self.entries
            .get(name)
            .map(|b| b.as_ref())
            .ok_or_else(|| format!("unknown sim \"{name}\"; registered: {:?}", self.names()).into())
    }

    pub fn names(&self) -> Vec<&str> {
        self.entries.keys().map(String::as_str).collect()
    }

    /// Entry for a replay, chosen by the sim name in its header.
    pub fn for_replay(&self, bytes: &[u8]) -> Result<&dyn SimEntry> {
        let raw = simkit_replay::RawReplay::parse(bytes)?;
        self.get(&raw.header.sim_name)
    }
}

struct Entry<S: Simulation> {
    name: String,
    bots: Vec<(String, BotFn<S::Input>)>,
    snap: Option<SnapFn<S>>,
    load: Option<view::LoadFn<S>>,
    net: Option<net::NetFns<S>>,
}

static FRAME: simkit_metrics::MetricId = metric_id!("frame");

impl<S: Simulation + 'static> Entry<S>
where
    S::Input: VersionedInput,
{
    fn player(&self, bytes: &[u8]) -> Result<Player<S>> {
        Ok(Player::new(Replay::from_bytes(bytes)?)?)
    }

    fn config(&self, table: toml::Table) -> Result<S::Config> {
        Ok(toml::Value::Table(table)
            .try_into()
            .map_err(|e| format!("config for {}: {e}", self.name))?)
    }

    /// The scenario's bot, if its input kind is `bot`.
    fn bot(&self, sc: &Scenario) -> Result<Option<BotFn<S::Input>>> {
        match &sc.input {
            InputSpec::Bot { script: Some(_), .. } => {
                Err("Lua bot scripts are not supported (platform libm breaks cross-arch determinism); register a Rust bot and use `name`".into())
            }
            InputSpec::Bot { name, .. } => {
                let want = name.as_deref().unwrap_or("default");
                Ok(Some(self.bots.iter().find(|(n, _)| n == want).map(|(_, f)| *f).ok_or_else(|| {
                    format!("sim {} has no bot \"{want}\"; bots: {:?}", self.name, self.bots.iter().map(|b| &b.0).collect::<Vec<_>>())
                })?))
            }
            _ => Ok(None),
        }
    }
}

impl<S: Simulation + 'static> SimEntry for Entry<S>
where
    S::Input: VersionedInput,
{
    #[allow(clippy::disallowed_methods)] // the runner measures frames in measurement mode
    fn run(&self, sc: &Scenario, opts: &RunOptions) -> Result<RunResult> {
        let cfg = self.config(sc.config_table()?)?;
        let seed = Seed(sc.seed);
        let measure = sc.mode == Mode::Measure;
        let metrics = Metrics::new(measure);
        let mut r = Runner::<S>::with_metrics(&cfg, seed, metrics.clone());

        let replay = match &sc.input {
            InputSpec::Recorded { path } => {
                let rp = Replay::<S::Input>::open(sc.resolve(path))?;
                if rp.header().players != sc.players {
                    return Err(format!(
                        "recorded input has {} players, scenario {}",
                        rp.header().players,
                        sc.players
                    )
                    .into());
                }
                Some(rp)
            }
            InputSpec::Live | InputSpec::Net => {
                return Err("live/net input needs `simkit view --live` / `simkit net`".into());
            }
            _ => None,
        };
        let bot = self.bot(sc)?;
        let mut cursor = replay.as_ref().map(|r| r.cursor());

        let mut rec = match &opts.record {
            Some(p) => {
                let ro = RecordOptions {
                    sim_name: self.name.clone(),
                    players: sc.players,
                    checkpoint_every: sc.checkpoint_every,
                    snapshot_every: sc.snapshot_every,
                    git_commit: opts.git_commit.clone(),
                    git_dirty: opts.git_dirty,
                };
                Some(Recorder::<S>::create(p, &cfg, seed, &ro, self.snap)?)
            }
            None => None,
        };

        let mut frame_ns = Vec::with_capacity(if measure { sc.ticks as usize } else { 0 });
        let start = std::time::Instant::now();
        let mut inputs: Vec<S::Input> = vec![S::Input::default(); sc.players as usize];
        for t in 0..sc.ticks {
            if let Some(c) = cursor.as_mut() {
                inputs.clone_from_slice(c.at(t));
            } else if let Some(b) = bot {
                for (p, i) in inputs.iter_mut().enumerate() {
                    *i = b(t, p as u8, seed);
                }
            }
            let f0 = measure.then(std::time::Instant::now);
            r.step_confirmed(&inputs);
            if let Some(f0) = f0 {
                let ns = f0.elapsed().as_nanos() as u64;
                frame_ns.push(ns);
                metrics.record_latency(FRAME, ns);
            }
            if let Some(rec) = rec.as_mut() {
                rec.record(&inputs, &r)?;
            }
        }
        let wall_s = start.elapsed().as_secs_f64();
        if let Some(rec) = rec {
            rec.finish(&r)?;
        }

        let mut exact = metrics.exact_totals();
        if !sc.metrics.exact.track.is_empty() {
            if let Some(m) = sc
                .metrics
                .exact
                .track
                .iter()
                .find(|m| !exact.contains_key(*m))
            {
                return Err(format!(
                    "scenario tracks exact metric \"{m}\" which {} never emitted",
                    self.name
                )
                .into());
            }
            exact.retain(|k, _| sc.metrics.exact.track.contains(k));
        }
        let mut timed = metrics.summaries();
        if !sc.metrics.timed.track.is_empty() {
            timed.retain(|k, _| k == "frame" || sc.metrics.timed.track.contains(k));
        }
        let budget_violations = sc
            .budgets
            .iter()
            .map(|(k, ms)| (k.clone(), metrics.budget_violations(k, (ms * 1e6) as u64)))
            .collect();
        Ok(RunResult {
            scenario: sc.name.clone(),
            sim: self.name.clone(),
            seed: sc.seed,
            ticks: sc.ticks,
            mode: if measure { "measure" } else { "determinism" }.into(),
            final_hash: format!("{:#018x}", r.state_hash()),
            exact,
            timed,
            hitches: hitches(&frame_ns, DEFAULT_HITCH_NS, 2.0, 60),
            budget_violations,
            wall_s,
            realtime_factor: S::DT.seconds_at(r.tick) / wall_s.max(1e-9),
        })
    }

    fn verify(&self, bytes: &[u8]) -> Result<VerifyReport> {
        Ok(self.player(bytes)?.verify())
    }

    fn bisect(&self, bytes: &[u8]) -> Result<Option<DivergenceReport>> {
        Ok(simkit_replay::bisect(&self.player(bytes)?)?)
    }

    fn upgrade(&self, bytes: &[u8]) -> Result<Vec<u8>> {
        Ok(Replay::<S::Input>::from_bytes(bytes)?.write_upgraded(Vec::new())?)
    }

    fn bless(&self, bytes: &[u8]) -> Result<Vec<u8>> {
        let p = self.player(bytes)?;
        let every = p.replay.header().snapshot_every;
        Ok(p.rerecord(Vec::new(), self.snap, every)?)
    }

    fn trace(&self, bytes: &[u8], window: Range<u64>) -> Result<String> {
        let p = self.player(bytes)?;
        let m = Metrics::new(true);
        m.set_trace_capture(true);
        let mut r = Runner::<S>::with_metrics(&p.config, p.seed(), m.clone());
        p.run(&mut r, window.end.min(p.final_tick()), |_| {});
        Ok(chrome_trace_json(&m.trace_events(), Some(window)))
    }

    fn net_synctest(&self, sc: &Scenario, distance: u64) -> Result<()> {
        (self
            .net
            .as_ref()
            .ok_or_else(|| net::needs_snapshot(&self.name))?
            .synctest)(self, sc, distance)
    }

    fn net_local(&self, sc: &Scenario, o: &net::NetOptions) -> Result<simkit_net::LocalReport> {
        (self
            .net
            .as_ref()
            .ok_or_else(|| net::needs_snapshot(&self.name))?
            .local)(self, sc, o)
    }

    fn net_udp(
        &self,
        sc: &Scenario,
        o: &net::NetOptions,
        host: bool,
    ) -> Result<simkit_net::NetStats> {
        (self
            .net
            .as_ref()
            .ok_or_else(|| net::needs_snapshot(&self.name))?
            .udp)(self, sc, o, host)
    }

    fn view_replay(&self, replay: &[u8], label: &str) -> Result<Box<dyn ViewSession>> {
        self.view_replay_impl(replay, label)
    }

    fn view_live(&self, sc: &Scenario) -> Result<Box<dyn ViewSession>> {
        self.view_live_impl(sc)
    }
}

/// Exact-metric baseline (`bench/baselines/<scenario>.json`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Baseline {
    pub final_hash: String,
    pub exact: BTreeMap<String, f64>,
}

impl Baseline {
    pub fn of(r: &RunResult) -> Self {
        Self {
            final_hash: r.final_hash.clone(),
            exact: r.exact.clone(),
        }
    }

    pub fn path(dir: &Path, scenario: &str) -> PathBuf {
        dir.join(format!("{scenario}.json"))
    }

    /// Human-readable differences; empty = gate passes.
    pub fn diff(&self, r: &RunResult) -> Vec<String> {
        let now = Self::of(r);
        let mut out = vec![];
        if self.final_hash != now.final_hash {
            out.push(format!(
                "final_hash: {} -> {}",
                self.final_hash, now.final_hash
            ));
        }
        let keys: std::collections::BTreeSet<&String> =
            self.exact.keys().chain(now.exact.keys()).collect();
        for k in keys {
            let (a, b) = (self.exact.get(k), now.exact.get(k));
            if a != b {
                out.push(format!("{k}: {a:?} -> {b:?}"));
            }
        }
        out
    }
}

/// Markdown summary of every `*.json` result file in `dir`.
pub fn report(dir: &Path) -> Result<String> {
    let mut s = String::from(
        "| scenario | mode | ticks | final hash | ×realtime | frame p99 ms | hitches | exact metrics |\n|---|---|---|---|---|---|---|---|\n",
    );
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    files.sort();
    for f in files {
        let runs: Vec<RunResult> = serde_json::from_str(&std::fs::read_to_string(&f)?)
            .map_err(|e| format!("{}: {e}", f.display()))?;
        for r in runs.iter().take(1) {
            let p99 = r
                .timed
                .get("frame")
                .map_or("—".into(), |h| format!("{:.3}", h.p99 as f64 / 1e6));
            let exact: Vec<String> = r.exact.iter().map(|(k, v)| format!("{k}={v}")).collect();
            s.push_str(&format!(
                "| {} | {} | {} | `{}` | {:.1} | {} | {} | {} |\n",
                r.scenario,
                r.mode,
                r.ticks,
                r.final_hash,
                r.realtime_factor,
                p99,
                r.hitches.absolute + r.hitches.relative,
                exact.join(", ")
            ));
        }
    }
    Ok(s)
}
