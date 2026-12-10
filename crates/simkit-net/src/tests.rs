use super::*;
use proptest::prelude::*;
use serde::{Deserialize, Serialize};
use simkit_core::{PlayerInputs, Simulation, SnapshotError, StableHasher, StateHash, StepCtx};
use simkit_replay::{RawReplay, VersionedInput, compare_recordings};

#[derive(Clone, Default, Serialize, Deserialize)]
struct Cfg {
    /// Peer-local bug: perturb state at this tick (desync demo). Not serialised,
    /// so both peers' replays carry the same config hash, as in a real desync.
    #[serde(skip)]
    bug_at: Option<u64>,
    /// Forget to snapshot `hidden` (sync-test demo).
    leak: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
struct In(i8);
impl VersionedInput for In {}

#[derive(Clone, Serialize, Deserialize)]
struct Dots {
    cfg: Cfg,
    pos: Vec<i64>,
    hidden: u64,
}

impl Simulation for Dots {
    type Config = Cfg;
    type Input = In;
    type Event = ();
    fn new(cfg: &Cfg, _: Seed) -> Self {
        Self {
            cfg: cfg.clone(),
            pos: vec![0; 4],
            hidden: 0,
        }
    }
    fn step(&mut self, ctx: &mut StepCtx<()>, inp: &PlayerInputs<In>) {
        for (p, i) in inp.inputs.iter().enumerate() {
            self.pos[p] = self.pos[p] * 3 % 1_000_003 + i.0 as i64 + self.hidden as i64;
        }
        self.hidden = (self.hidden + 1) % 7;
        if self.cfg.bug_at == Some(ctx.tick.0) {
            self.pos[0] += 1;
        }
    }
    fn handle_event(&mut self, _: &mut StepCtx<()>, _: ()) {}
    fn state_hash(&self, h: &mut StableHasher) {
        self.pos.hash_state(h);
        self.hidden.hash_state(h);
    }
}
impl Snapshot for Dots {
    fn save(&self, out: &mut Vec<u8>) {
        let hidden = if self.cfg.leak { 0 } else { self.hidden };
        out.extend(postcard::to_allocvec(&(&self.pos, hidden)).unwrap());
    }
    fn load(&mut self, b: &[u8]) -> Result<(), SnapshotError> {
        let (pos, hidden): (Vec<i64>, u64) =
            postcard::from_bytes(b).map_err(|e| SnapshotError(e.to_string()))?;
        self.pos = pos;
        if !self.cfg.leak {
            self.hidden = hidden;
        }
        Ok(())
    }
}

fn bot(t: u64, p: u8) -> In {
    // Changes every 7 ticks so prediction (repeat last) is often wrong.
    In((((t / 7) * 31 + p as u64 * 17) % 5) as i8 - 2)
}

#[test]
fn sync_test_passes_and_catches_missing_snapshot_state() {
    let inputs = |t: u64| vec![bot(t, 0), bot(t, 1)];
    assert_eq!(
        sync_test::<Dots>(&Cfg::default(), Seed(1), 300, 8, inputs),
        Ok(())
    );
    let err = sync_test::<Dots>(
        &Cfg {
            leak: true,
            ..Cfg::default()
        },
        Seed(1),
        300,
        8,
        inputs,
    )
    .unwrap_err();
    assert!(err.tick <= 10, "{err}");
}

fn local(kind: SessionKind, link: &str, configs: &[Cfg]) -> LocalReport {
    run_local::<Dots>(
        configs,
        Seed(9),
        kind,
        SessionConfig::default(),
        LinkConfig::parse(link).unwrap(),
        900,
        None,
        bot,
    )
}

#[test]
fn lockstep_under_latency_stays_in_sync() {
    let r = local(
        SessionKind::Lockstep,
        "60ms,10ms,2%",
        &[Cfg::default(), Cfg::default()],
    );
    assert!(r.final_ticks.iter().all(|&t| t == 900), "{r:?}");
    for s in &r.stats {
        assert!(
            s.desync.is_none() && s.checksums_matched >= 25 && s.stalls > 0,
            "{s:?}"
        );
    }
}

#[test]
fn rollback_under_bad_link_is_correct_and_replayable() {
    let cfgs = [Cfg::default(), Cfg::default(), Cfg::default()];
    let r = local(SessionKind::Rollback, "80ms,15ms,2%", &cfgs);
    assert!(r.final_ticks.iter().all(|&t| t >= 900), "{r:?}");
    for s in &r.stats {
        assert!(s.desync.is_none(), "{s:?}");
        assert!(s.rollbacks > 0 && s.checksums_matched >= 50, "{s:?}");
        assert!(s.max_rollback <= 8);
    }
    // The whole multi-peer session under a lossy link is deterministic.
    assert_eq!(local(SessionKind::Rollback, "80ms,15ms,2%", &cfgs), r);
}

#[test]
fn desync_is_detected_and_both_replays_bisect() {
    let buggy = Cfg {
        bug_at: Some(200),
        ..Cfg::default()
    };
    let hub = MemHub::default();
    let sc = |p| SessionConfig {
        players: 2,
        local: p,
        ..SessionConfig::default()
    };
    let mut a = RollbackSession::<Dots, _>::new(&Cfg::default(), Seed(3), sc(0), hub.transport(0));
    let mut b = RollbackSession::<Dots, _>::new(&buggy, Seed(3), sc(1), hub.transport(1));
    for f in 0..400 {
        a.advance(bot(f + 2, 0));
        b.advance(bot(f + 2, 1));
    }
    let d = a.stats().desync.expect("peer 0 sees the desync");
    assert_eq!(d.tick, 210); // first checksum after the bug
    assert!(b.stats().desync.is_some());
    let ra = RawReplay::parse(&a.write_replay("dots", Vec::new()).unwrap()).unwrap();
    let rb = RawReplay::parse(&b.write_replay("dots", Vec::new()).unwrap()).unwrap();
    let rep = compare_recordings(&ra, &rb).expect("recordings differ");
    assert_eq!((rep.exact_tick, rep.window), (Some(201), (200, 201)));
}

#[test]
fn decoder_limits() {
    let big = Msg::Input {
        start_tick: 0,
        inputs: vec![In(1); MAX_INPUTS_PER_MSG + 1],
        ack: 0,
        tick: 0,
        advantage: 0,
    };
    assert!(decode::<In>(&encode(&big)).is_none());
    let ok = Msg::Checksum::<In> { tick: 5, hash: 9 };
    assert_eq!(decode::<In>(&encode(&ok)), Some(ok));
}

proptest! {
    #[test]
    fn decoder_never_panics(bytes in proptest::collection::vec(any::<u8>(), 0..2048)) {
        let _ = decode::<In>(&bytes);
    }
}
