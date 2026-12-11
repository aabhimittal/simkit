//! Type-erased sim sessions for the viewer (`simkit-viz`): step, seek, and read
//! draw commands, hashes and per-tick metrics without knowing the sim type.
//! Lives here, not in the viewer, so it is tested without a GPU.

use crate::{BotFn, Entry, InputSpec, Result, Scenario};
use simkit_core::{DrawCmd, Rational, Runner, Seed, Simulation, SnapshotError};
use simkit_replay::{SnapFn, VersionedInput};
use std::collections::BTreeMap;

pub(crate) type LoadFn<S> = fn(&mut Runner<S>, &[u8]) -> std::result::Result<(), SnapshotError>;

/// One running sim as the viewer sees it.
pub trait ViewSession: Send {
    fn label(&self) -> &str;
    fn dt(&self) -> Rational;
    /// Next tick to be stepped (= ticks done).
    fn tick(&self) -> u64;
    /// Last tick of a replay; `None` for a live session.
    fn end(&self) -> Option<u64>;
    /// One tick forward; no-op at the end of a replay.
    fn step(&mut self);
    /// Jump to `tick` (clamped to the end). Backwards = nearest earlier
    /// snapshot taken while stepping, then re-simulate (spec §14.4).
    fn seek(&mut self, tick: u64) -> Result<()>;
    /// Draw commands emitted by the last step.
    fn draw(&self) -> &[DrawCmd];
    fn state_hash(&self) -> u64;
    fn subsystem_hashes(&self) -> Vec<(String, u64)>;
    /// Exact metric values recorded by the last step (gauge values, counter increments).
    fn metrics(&self) -> BTreeMap<String, f64>;
}

/// The viewer snapshots every this many ticks it steps through.
const SNAP_EVERY: u64 = 60;

enum Inputs<I> {
    Recorded {
        recs: Vec<(u64, u8, I)>,
        pos: usize,
        cur: Vec<I>,
    },
    Bot {
        f: BotFn<I>,
        seed: Seed,
        cur: Vec<I>,
    },
    Idle(Vec<I>),
}

impl<I: Clone + Default> Inputs<I> {
    /// Inputs in effect at `tick`; ticks must not decrease without `rewind`.
    fn at(&mut self, tick: u64) -> &[I] {
        match self {
            Inputs::Recorded { recs, pos, cur } => {
                while let Some((t, p, i)) = recs.get(*pos) {
                    if *t > tick {
                        break;
                    }
                    cur[*p as usize] = i.clone();
                    *pos += 1;
                }
                cur
            }
            Inputs::Bot { f, seed, cur } => {
                for (p, i) in cur.iter_mut().enumerate() {
                    *i = f(tick, p as u8, *seed);
                }
                cur
            }
            Inputs::Idle(cur) => cur,
        }
    }

    fn rewind(&mut self) {
        if let Inputs::Recorded { pos, cur, .. } = self {
            *pos = 0;
            cur.fill(I::default());
        }
    }
}

struct Session<S: Simulation> {
    label: String,
    cfg: S::Config,
    seed: Seed,
    end: Option<u64>,
    runner: Runner<S>,
    inputs: Inputs<S::Input>,
    snap: Option<(SnapFn<S>, LoadFn<S>)>,
    snaps: BTreeMap<u64, Vec<u8>>,
}

impl<S: Simulation> ViewSession for Session<S> {
    fn label(&self) -> &str {
        &self.label
    }
    fn dt(&self) -> Rational {
        S::DT
    }
    fn tick(&self) -> u64 {
        self.runner.tick.0
    }
    fn end(&self) -> Option<u64> {
        self.end
    }

    fn step(&mut self) {
        let t = self.runner.tick.0;
        if self.end.is_some_and(|e| t >= e) {
            return;
        }
        if let Some((save, _)) = self.snap
            && t.is_multiple_of(SNAP_EVERY)
            && !self.snaps.contains_key(&t)
        {
            let mut b = Vec::new();
            save(&self.runner, &mut b);
            self.snaps.insert(t, b);
        }
        self.runner.step_confirmed(self.inputs.at(t));
    }

    fn seek(&mut self, tick: u64) -> Result<()> {
        let tick = self.end.map_or(tick, |e| tick.min(e));
        if tick < self.runner.tick.0 {
            self.runner = Runner::new(&self.cfg, self.seed);
            self.inputs.rewind();
            // Strictly before `tick`: at least one step runs, so `draw` is filled.
            if let (Some((_, load)), Some((_, b))) =
                (self.snap, self.snaps.range(..tick).next_back())
            {
                load(&mut self.runner, b)?;
            }
        }
        while self.runner.tick.0 < tick {
            self.step();
        }
        Ok(())
    }

    fn draw(&self) -> &[DrawCmd] {
        self.runner.draw.commands()
    }
    fn state_hash(&self) -> u64 {
        self.runner.state_hash()
    }
    fn subsystem_hashes(&self) -> Vec<(String, u64)> {
        self.runner.subsystem_hashes()
    }
    fn metrics(&self) -> BTreeMap<String, f64> {
        self.runner
            .metrics
            .at_tick(self.runner.tick.0.saturating_sub(1))
    }
}

impl<S: Simulation + 'static> Entry<S>
where
    S::Input: VersionedInput,
{
    fn session(
        &self,
        label: String,
        cfg: S::Config,
        seed: Seed,
        end: Option<u64>,
        inputs: Inputs<S::Input>,
    ) -> Box<dyn ViewSession> {
        Box::new(Session::<S> {
            label,
            runner: Runner::new(&cfg, seed),
            cfg,
            seed,
            end,
            inputs,
            snap: self.snap.zip(self.load),
            snaps: BTreeMap::new(),
        })
    }

    pub(crate) fn view_replay_impl(
        &self,
        bytes: &[u8],
        label: &str,
    ) -> Result<Box<dyn ViewSession>> {
        let p = self.player(bytes)?;
        let (seed, end) = (p.seed(), p.final_tick());
        let players = p.replay.header().players as usize;
        let inputs = Inputs::Recorded {
            recs: p.replay.inputs,
            pos: 0,
            cur: vec![S::Input::default(); players],
        };
        Ok(self.session(
            format!("{} · {label}", self.name),
            p.config,
            seed,
            Some(end),
            inputs,
        ))
    }

    pub(crate) fn view_live_impl(&self, sc: &Scenario) -> Result<Box<dyn ViewSession>> {
        let cfg = self.config(sc.config_table()?)?;
        let seed = Seed(sc.seed);
        let cur = vec![S::Input::default(); sc.players as usize];
        let inputs = match (&sc.input, self.bot(sc)?) {
            (_, Some(f)) => Inputs::Bot { f, seed, cur },
            (InputSpec::Recorded { .. }, None) => {
                return Err(
                    "scenario replays a recording: open that .simrep with `simkit view` instead"
                        .into(),
                );
            }
            _ => Inputs::Idle(cur),
        };
        Ok(self.session(format!("{} · live", self.name), cfg, seed, None, inputs))
    }
}
