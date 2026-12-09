use super::*;
use proptest::prelude::*;
use serde::{Deserialize, Serialize};
use simkit_core::{PlayerInputs, SnapshotError, StableHasher, StateHash, StepCtx};
use simkit_rng::{Stream, domain};
use std::sync::atomic::{AtomicU64, Ordering};

/// Perturbs state at this tick when non-zero: simulates a code change.
static BUG_AT: AtomicU64 = AtomicU64::new(0);
/// Every test reads BUG_AT (through `record`), so they run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Serialize, Deserialize, Default)]
struct Cfg {
    walkers: u32,
    /// Mix the rayon thread count into state at this tick (self-nondeterminism).
    thread_bug_at: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
struct In {
    push: i8,
}
impl VersionedInput for In {}

#[derive(Clone, Serialize, Deserialize)]
struct Walk {
    cfg: Cfg,
    pos: Vec<i64>,
    pings: u64,
}

const WALK: simkit_rng::Domain = domain("walk");

impl Simulation for Walk {
    type Config = Cfg;
    type Input = In;
    type Event = u32;
    fn new(cfg: &Cfg, _: Seed) -> Self {
        Self {
            cfg: cfg.clone(),
            pos: vec![0; cfg.walkers as usize],
            pings: 0,
        }
    }
    fn step(&mut self, ctx: &mut StepCtx<u32>, inp: &PlayerInputs<In>) {
        let t = ctx.tick.0;
        for (i, p) in self.pos.iter_mut().enumerate() {
            let mut s = Stream::new(ctx.seed, WALK, i as u64, t);
            *p += simkit_rng::dist::range_i64(&mut s, -1, 2) + inp.inputs[0].push as i64;
        }
        if t.is_multiple_of(50) {
            ctx.events.schedule(t + 7, t as u32);
        }
        if BUG_AT.load(Ordering::Relaxed) == t && t > 0 {
            self.pos[0] += 1;
        }
        if self.cfg.thread_bug_at == Some(t) {
            self.pos[1] += rayon::current_num_threads() as i64;
        }
    }
    fn handle_event(&mut self, _: &mut StepCtx<u32>, ev: u32) {
        self.pings += ev as u64;
    }
    fn state_hash(&self, h: &mut StableHasher) {
        self.pos.hash_state(h);
        self.pings.hash_state(h);
    }
    fn subsystem_hashes(&self) -> Vec<(&'static str, u64)> {
        vec![
            ("walkers", simkit_hash::hash_of(&self.pos)),
            ("pings", simkit_hash::hash_of(&self.pings)),
        ]
    }
}
impl Snapshot for Walk {
    fn save(&self, out: &mut Vec<u8>) {
        out.extend(postcard::to_allocvec(self).unwrap());
    }
    fn load(&mut self, b: &[u8]) -> Result<(), SnapshotError> {
        *self = postcard::from_bytes(b).map_err(|e| SnapshotError(e.to_string()))?;
        Ok(())
    }
}

fn input_at(t: u64) -> In {
    // Sparse: changes every 200 ticks.
    In {
        push: ((t / 200) % 3) as i8 - 1,
    }
}

fn record(cfg: &Cfg, ticks: u64, snapshot_every: u64) -> (Vec<u8>, Vec<u64>) {
    let opts = RecordOptions {
        sim_name: "walk".into(),
        players: 1,
        snapshot_every,
        ..Default::default()
    };
    let mut rec = Recorder::<Walk, Vec<u8>>::new(
        Vec::new(),
        cfg,
        Seed(7),
        &opts,
        Some(snapshot_fn::<Walk>()),
    )
    .unwrap();
    let mut r = Runner::<Walk>::new(cfg, Seed(7));
    let mut hashes = vec![];
    for t in 0..ticks {
        let i = [input_at(t)];
        r.step_confirmed(&i);
        rec.record(&i, &r).unwrap();
        hashes.push(r.state_hash());
    }
    (rec.finish(&r).unwrap(), hashes)
}

fn cfg() -> Cfg {
    Cfg {
        walkers: 16,
        thread_bug_at: None,
    }
}

#[test]
fn record_verify_roundtrip_and_size() {
    let _g = serial();
    let (bytes, _) = record(&cfg(), 36_000, 0);
    // 10 minutes at 60 Hz with sparse input must stay well under 50 KB (spec §20).
    assert!(bytes.len() < 50_000, "replay is {} bytes", bytes.len());
    let p = Player::<Walk>::new(Replay::from_bytes(&bytes).unwrap()).unwrap();
    assert_eq!(p.final_tick(), 36_000);
    let rep = p.verify();
    assert!(rep.ok(), "{rep:?}");
    assert_eq!(rep.checkpoints_checked, 600);
    assert_eq!(rep.final_hash_ok, Some(true));
    assert!(bisect(&p).unwrap().is_none());
}

#[test]
fn code_change_is_caught_and_bisected_to_window_and_subsystem() {
    let _g = serial();
    let (bytes, _) = record(&cfg(), 600, 0);
    let p = Player::<Walk>::new(Replay::from_bytes(&bytes).unwrap()).unwrap();
    BUG_AT.store(250, Ordering::Relaxed);
    let rep = p.verify();
    let div = bisect(&p).unwrap();
    BUG_AT.store(0, Ordering::Relaxed);
    assert_eq!(rep.first_mismatch.unwrap().tick, 300);
    let d = div.expect("divergence");
    assert_eq!(d.kind, DivergenceKind::RecordingMismatch);
    assert_eq!(d.window, (240, 300));
    assert_eq!(
        d.subsystems
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>(),
        vec!["walkers"]
    );
    assert!(
        d.to_string()
            .contains("first divergent subsystem: \"walkers\"")
    );
}

#[test]
fn self_nondeterminism_is_bisected_to_exact_tick() {
    let _g = serial();
    let c = Cfg {
        walkers: 4,
        thread_bug_at: Some(123),
    };
    let (bytes, _) = record(&c, 300, 0);
    let p = Player::<Walk>::new(Replay::from_bytes(&bytes).unwrap()).unwrap();
    let d = bisect(&p).unwrap().expect("divergence");
    assert_eq!(d.kind, DivergenceKind::SelfNondeterminism);
    assert_eq!(d.exact_tick, Some(124)); // state after stepping tick 123
    assert_eq!(d.subsystems[0].name, "walkers");
}

#[test]
fn seek_uses_snapshots_and_matches_straight_run() {
    let _g = serial();
    let (bytes, hashes) = record(&cfg(), 1_000, 100);
    let p = Player::<Walk>::new(Replay::from_bytes(&bytes).unwrap()).unwrap();
    assert_eq!(p.replay.raw.snapshots.len(), 10);
    for t in [1u64, 99, 100, 250, 999, 1_000] {
        assert_eq!(
            p.seek(t).unwrap().state_hash(),
            hashes[t as usize - 1],
            "tick {t}"
        );
    }
    // Verifying from a seeked runner still checks later checkpoints.
    let mut r = p.seek(500).unwrap();
    let rep = p.verify_with(&mut r);
    assert!(rep.ok());
    assert_eq!(rep.checkpoints_checked, 8);
}

#[test]
fn compare_two_recordings() {
    let _g = serial();
    let (a, _) = record(&cfg(), 600, 0);
    let ra = RawReplay::parse(&a).unwrap();
    assert!(compare_recordings(&ra, &ra).is_none());
    BUG_AT.store(400, Ordering::Relaxed);
    let (b, _) = record(&cfg(), 600, 0);
    BUG_AT.store(0, Ordering::Relaxed);
    let d = compare_recordings(&ra, &RawReplay::parse(&b).unwrap()).unwrap();
    assert_eq!(
        (d.kind, d.window),
        (DivergenceKind::RecordingsDisagree, (360, 420))
    );
}

// --- migration -----------------------------------------------------------------

mod legacy {
    use serde::{Deserialize, Serialize};
    #[derive(Clone, Serialize, Deserialize)]
    pub struct V1 {
        pub push: i8,
    }
    #[derive(Clone, Serialize, Deserialize)]
    pub struct V2 {
        pub push: i16,
        pub boost: bool,
    }
    impl From<V1> for V2 {
        fn from(v: V1) -> Self {
            V2 {
                push: v.push as i16,
                boost: false,
            }
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct V3 {
    push: i32,
    boost: bool,
    label: String,
}
impl From<legacy::V2> for V3 {
    fn from(v: legacy::V2) -> Self {
        V3 {
            push: v.push as i32,
            boost: v.boost,
            label: "migrated".into(),
        }
    }
}
crate::register_migrations! { V3, 1 => legacy::V1, 2 => legacy::V2 }

fn legacy_file() -> Vec<u8> {
    let mut h = Header::for_sim::<Walk>(&cfg(), Seed(1), &RecordOptions::default());
    h.schema_version = 1;
    let mut w = Writer::new(Vec::new(), &h).unwrap();
    w.frame(
        0,
        &[
            (0, 0u8, legacy::V1 { push: -1 }),
            (5, 0, legacy::V1 { push: 1 }),
        ],
    )
    .unwrap();
    w.frame(1024, &[(2000, 0u8, legacy::V1 { push: 0 })])
        .unwrap();
    w.finish(3000, 0).unwrap()
}

#[test]
fn migration_chain_v1_to_v3() {
    let _g = serial();
    assert_eq!(<V3 as VersionedInput>::SCHEMA_VERSION, 3);
    let r = Replay::<V3>::from_bytes(&legacy_file()).unwrap();
    let pushes: Vec<(u64, i32)> = r.inputs.iter().map(|(t, _, i)| (*t, i.push)).collect();
    assert_eq!(pushes, vec![(0, -1), (5, 1), (2000, 0)]);
    assert!(r.inputs.iter().all(|i| i.2.label == "migrated"));

    // Upgrade rewrites at v3 and reads back identically without migration.
    let up = r.write_upgraded(Vec::new()).unwrap();
    let r2 = Replay::<V3>::from_bytes(&up).unwrap();
    assert_eq!(r2.header().schema_version, 3);
    assert_eq!(r2.inputs, r.inputs);

    // A type without migrations refuses old files with a clear error.
    let err = Replay::<In>::from_bytes(&up).unwrap_err().to_string();
    assert!(err.contains("newer"), "{err}");
}

// --- robustness (stable-toolchain stand-in for the cargo-fuzz smoke run) --------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]
    #[test]
    fn parser_never_panics_on_garbage(bytes in proptest::collection::vec(any::<u8>(), 0..512)) {
        let _ = Replay::<In>::from_bytes(&bytes);
    }

    #[test]
    fn parser_never_panics_on_mutations(flips in proptest::collection::vec((any::<usize>(), any::<u8>()), 1..8), cut in any::<usize>()) {
        let _g = serial();
        let (mut bytes, _) = record(&cfg(), 200, 50);
        for (i, v) in flips {
            let n = bytes.len();
            bytes[i % n] ^= v;
        }
        let n = bytes.len();
        bytes.truncate(cut % (n + 1));
        if let Ok(r) = Replay::<In>::from_bytes(&bytes)
            && let Ok(p) = Player::<Walk>::new(r)
        {
            let _ = p.seek(p.final_tick().min(200));
        }
    }
}
