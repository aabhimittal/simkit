//! Divergence bisection (spec §9.4).
//!
//! A recording stores a hash every N ticks, so on its own it can only name a
//! window. To find an *exact* tick we need a live witness: two replicas run in
//! lockstep, A on a 4-thread pool and B on a 1-thread pool, compared every tick.
//!
//! * A ≠ B at tick t → the sim is nondeterministic in this binary (hash-order
//!   iteration, thread-count-dependent reduction, uninitialised state…). Exact.
//! * A = B but A ≠ recording → the sim is deterministic here but differs from the
//!   binary/platform that recorded. Reported as a window + divergent subsystems.

use crate::{Checkpoint, Player, RawReplay, ReplayError, VersionedInput};
use serde::Serialize;
use simkit_core::Simulation;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum DivergenceKind {
    /// Two replicas of the same binary disagree.
    SelfNondeterminism,
    /// This binary disagrees with the recording.
    RecordingMismatch,
    /// Two recordings disagree (e.g. two netcode peers).
    RecordingsDisagree,
    /// Two recordings have different inputs, so outcomes are not comparable.
    InputsDiffer,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SubsystemDiff {
    pub name: String,
    pub expected: Option<u64>,
    pub actual: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DivergenceReport {
    pub kind: DivergenceKind,
    /// First tick (steps taken) whose state differs, when known exactly.
    pub exact_tick: Option<u64>,
    /// `(last tick known equal, first tick known different]`.
    pub window: (u64, u64),
    pub expected_hash: u64,
    pub actual_hash: u64,
    /// Subsystems whose hashes differ at `window.1`.
    pub subsystems: Vec<SubsystemDiff>,
}

impl fmt::Display for DivergenceReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = match self.kind {
            DivergenceKind::SelfNondeterminism => {
                "nondeterminism within this binary (replica A vs B)"
            }
            DivergenceKind::RecordingMismatch => "this binary vs the recording",
            DivergenceKind::RecordingsDisagree => "recording A vs recording B",
            DivergenceKind::InputsDiffer => "recordings have different inputs",
        };
        match self.exact_tick {
            Some(t) => write!(f, "diverged at tick {t}")?,
            None => write!(
                f,
                "diverged in ticks ({}, {}]",
                self.window.0, self.window.1
            )?,
        }
        write!(f, " — {what}")?;
        let named: Vec<&SubsystemDiff> = self
            .subsystems
            .iter()
            .filter(|s| s.name != "events" || self.subsystems.len() == 1)
            .collect();
        if let Some(first) = named.first() {
            write!(f, "\n  first divergent subsystem: \"{}\"", first.name)?;
        }
        for s in &self.subsystems {
            write!(
                f,
                "\n  {:<24} expected {} got {}",
                s.name,
                hex(s.expected),
                hex(s.actual)
            )?;
        }
        write!(
            f,
            "\n  state hash: expected {:#018x}, got {:#018x}",
            self.expected_hash, self.actual_hash
        )
    }
}

fn hex(v: Option<u64>) -> String {
    v.map_or("—".into(), |v| format!("{v:#018x}"))
}

pub fn diff_subsystems(expected: &[(String, u64)], actual: &[(String, u64)]) -> Vec<SubsystemDiff> {
    let mut names: Vec<&String> = expected.iter().chain(actual).map(|(n, _)| n).collect();
    names.dedup();
    let mut seen = std::collections::BTreeSet::new();
    names
        .into_iter()
        .filter(|n| seen.insert(*n))
        .filter_map(|n| {
            let e = expected.iter().find(|(m, _)| m == n).map(|x| x.1);
            let a = actual.iter().find(|(m, _)| m == n).map(|x| x.1);
            (e != a).then(|| SubsystemDiff {
                name: n.clone(),
                expected: e,
                actual: a,
            })
        })
        .collect()
}

fn pool(n: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .expect("thread pool")
}

/// Find the first divergence of `player`'s replay. `Ok(None)` = fully consistent.
pub fn bisect<S: Simulation>(player: &Player<S>) -> Result<Option<DivergenceReport>, ReplayError>
where
    S::Input: VersionedInput,
{
    let (pa, pb) = (pool(4), pool(1));
    let mut a = pa.install(|| player.fresh_runner());
    let mut b = pb.install(|| player.fresh_runner());
    let cps = &player.replay.raw.checkpoints;
    let mut next_cp = 0;
    let mut last_good = 0;
    let mut cur = player.replay.cursor();
    let end = player.final_tick();

    let check_ab = |a: &simkit_core::Runner<S>, b: &simkit_core::Runner<S>, last_good: u64| {
        let (ha, hb) = (a.state_hash(), b.state_hash());
        (ha != hb).then(|| DivergenceReport {
            kind: DivergenceKind::SelfNondeterminism,
            exact_tick: Some(a.tick.0),
            window: (last_good, a.tick.0),
            expected_hash: ha,
            actual_hash: hb,
            subsystems: diff_subsystems(&a.subsystem_hashes(), &b.subsystem_hashes()),
        })
    };
    if let Some(r) = check_ab(&a, &b, 0) {
        return Ok(Some(r)); // diverged in construction
    }

    while a.tick.0 < end {
        let inputs = cur.at(a.tick.0).to_vec();
        pa.install(|| a.step_confirmed(&inputs));
        pb.install(|| b.step_confirmed(&inputs));
        if let Some(r) = check_ab(&a, &b, last_good) {
            return Ok(Some(r));
        }
        if let Some(cp) = cps.get(next_cp).filter(|c| c.tick == a.tick.0) {
            next_cp += 1;
            let h = a.state_hash();
            if h != cp.hash {
                return Ok(Some(DivergenceReport {
                    kind: DivergenceKind::RecordingMismatch,
                    exact_tick: None,
                    window: (last_good, a.tick.0),
                    expected_hash: cp.hash,
                    actual_hash: h,
                    subsystems: diff_subsystems(&cp.subsystems, &a.subsystem_hashes()),
                }));
            }
            last_good = a.tick.0;
        }
    }
    if let Some(f) = player.replay.raw.footer {
        let h = a.state_hash();
        if h != f.final_hash {
            return Ok(Some(DivergenceReport {
                kind: DivergenceKind::RecordingMismatch,
                exact_tick: None,
                window: (last_good, a.tick.0),
                expected_hash: f.final_hash,
                actual_hash: h,
                subsystems: vec![],
            }));
        }
    }
    Ok(None)
}

/// Compare two recordings checkpoint by checkpoint (no simulation needed).
/// Inputs are compared first as raw frames: if they differ, outcomes are not
/// comparable and the report says so.
pub fn compare_recordings(a: &RawReplay, b: &RawReplay) -> Option<DivergenceReport> {
    if a.header.config_hash != b.header.config_hash
        || a.header.seed != b.header.seed
        || a.frames != b.frames
    {
        return Some(DivergenceReport {
            kind: DivergenceKind::InputsDiffer,
            exact_tick: None,
            window: (0, 0),
            expected_hash: a.header.config_hash,
            actual_hash: b.header.config_hash,
            subsystems: vec![],
        });
    }
    let by_tick = |cps: &[Checkpoint], t: u64| cps.iter().find(|c| c.tick == t).cloned();
    let mut last_good = 0;
    for ca in &a.checkpoints {
        let Some(cb) = by_tick(&b.checkpoints, ca.tick) else {
            continue;
        };
        if ca.hash != cb.hash {
            return Some(DivergenceReport {
                kind: DivergenceKind::RecordingsDisagree,
                exact_tick: None,
                window: (last_good, ca.tick),
                expected_hash: ca.hash,
                actual_hash: cb.hash,
                subsystems: diff_subsystems(&ca.subsystems, &cb.subsystems),
            });
        }
        last_good = ca.tick;
    }
    None
}
