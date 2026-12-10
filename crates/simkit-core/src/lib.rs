//! Time, drivers, the event queue and the `Simulation` contract (spec §7).
//!
//! This crate never reads the wall clock. [`Runner`] defines what one tick *is*;
//! [`FixedStepDriver`] decides *how many* ticks to run given elapsed real time,
//! which the caller measures.

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::cmp::Ordering as CmpOrdering;
use std::collections::BinaryHeap;

pub mod draw;
pub mod par;

pub use draw::{Color, DebugDraw, DrawCmd, Palette};
pub use simkit_hash::{StableHasher, StateHash};
pub use simkit_metrics::Metrics;
pub use simkit_rng::Seed;

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Tick(pub u64);

/// Virtual nanoseconds, for discrete-event sims.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct VTime(pub u64);

/// Exact tick length. Simulated time is `tick × dt`, never an accumulated float.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rational {
    pub num: u64,
    pub den: u64,
}

impl Rational {
    pub const HZ_60: Self = Self { num: 1, den: 60 };
    pub const HZ_30: Self = Self { num: 1, den: 30 };
    /// Seconds as f64 for display and for sims that want a float `dt`.
    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }
    pub fn as_f32(self) -> f32 {
        self.as_f64() as f32
    }
    /// Seconds elapsed at `tick`, computed from integers (no drift).
    pub fn seconds_at(self, tick: Tick) -> f64 {
        (tick.0 as u128 * self.num as u128) as f64 / self.den as f64
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum InputStatus {
    #[default]
    Confirmed,
    Predicted,
    Disconnected,
}

pub struct PlayerInputs<'a, I> {
    /// Index = player slot.
    pub inputs: &'a [I],
    pub status: &'a [InputStatus],
}

#[derive(Debug, thiserror::Error)]
#[error("snapshot error: {0}")]
pub struct SnapshotError(pub String);

/// Events ordered by `(time, seq)`; `seq` is an insertion counter, so equal-time
/// events pop in insertion order rather than heap-internal order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EventQueue<E> {
    heap: BinaryHeap<Entry<E>>,
    next_seq: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Entry<E> {
    time: u64,
    seq: u64,
    ev: E,
}
impl<E> PartialEq for Entry<E> {
    fn eq(&self, o: &Self) -> bool {
        (self.time, self.seq) == (o.time, o.seq)
    }
}
impl<E> Eq for Entry<E> {}
impl<E> PartialOrd for Entry<E> {
    fn partial_cmp(&self, o: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(o))
    }
}
impl<E> Ord for Entry<E> {
    // Reversed: BinaryHeap is a max-heap, we want the earliest first.
    fn cmp(&self, o: &Self) -> CmpOrdering {
        (o.time, o.seq).cmp(&(self.time, self.seq))
    }
}

impl<E> Default for EventQueue<E> {
    fn default() -> Self {
        Self {
            heap: BinaryHeap::new(),
            next_seq: 0,
        }
    }
}

impl<E> EventQueue<E> {
    /// `time` is a tick for fixed-step sims and virtual ns for event-driven ones.
    pub fn schedule(&mut self, time: u64, ev: E) {
        self.heap.push(Entry {
            time,
            seq: self.next_seq,
            ev,
        });
        self.next_seq += 1;
    }
    pub fn peek_time(&self) -> Option<u64> {
        self.heap.peek().map(|e| e.time)
    }
    /// Pop the next event due at or before `now`.
    pub fn pop_due(&mut self, now: u64) -> Option<(u64, E)> {
        if self.peek_time()? <= now {
            self.heap.pop().map(|e| (e.time, e.ev))
        } else {
            None
        }
    }
    pub fn len(&self) -> usize {
        self.heap.len()
    }
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }
    /// Entries in pop order: the canonical form for hashing and snapshots.
    fn sorted(&self) -> Vec<&Entry<E>> {
        let mut v: Vec<&Entry<E>> = self.heap.iter().collect();
        v.sort_by(|a, b| b.cmp(a));
        v
    }
}

pub struct StepCtx<'a, E> {
    /// Tick being stepped. Under [`EventDriver`] this holds the virtual time in ns.
    pub tick: Tick,
    pub dt: Rational,
    pub seed: Seed,
    pub events: &'a mut EventQueue<E>,
    pub metrics: &'a Metrics,
    pub draw: &'a mut DebugDraw,
}

/// `Send` bounds let bisect, the viewer and netcode move a sim onto another thread.
pub trait Simulation: Sized + Send {
    type Config: Serialize + DeserializeOwned + Clone + Send + Sync;
    type Input: Serialize + DeserializeOwned + Clone + PartialEq + Default + Send + Sync;
    type Event: Serialize + DeserializeOwned + Clone + Send;

    /// Tick length. Part of the contract so replays and netcode agree on it.
    const DT: Rational = Rational::HZ_60;

    /// Checked before `new` on configs from untrusted bytes (replay headers);
    /// reject anything `new` would choke on (absurd sizes, zero divisors).
    fn validate_config(_cfg: &Self::Config) -> Result<(), String> {
        Ok(())
    }
    fn new(cfg: &Self::Config, seed: Seed) -> Self;
    fn step(&mut self, ctx: &mut StepCtx<Self::Event>, inputs: &PlayerInputs<Self::Input>);
    fn handle_event(&mut self, ctx: &mut StepCtx<Self::Event>, ev: Self::Event);
    fn state_hash(&self, h: &mut StableHasher);
    /// Named partial hashes; bisect uses them to name the first divergent subsystem.
    fn subsystem_hashes(&self) -> Vec<(&'static str, u64)> {
        vec![]
    }
}

/// Required for replay seeking, viewer scrubbing and rollback netcode.
pub trait Snapshot: Simulation {
    fn save(&self, out: &mut Vec<u8>);
    fn load(&mut self, bytes: &[u8]) -> Result<(), SnapshotError>;
}

/// Owns one simulation plus everything that is sim state but lives outside it
/// (tick counter, pending events). The unit that replay, bisect and netcode drive.
pub struct Runner<S: Simulation> {
    pub sim: S,
    pub queue: EventQueue<S::Event>,
    /// Next tick to be stepped (= number of steps taken).
    pub tick: Tick,
    pub seed: Seed,
    pub metrics: Metrics,
    pub draw: DebugDraw,
    confirmed: Vec<InputStatus>,
}

impl<S: Simulation> Runner<S> {
    pub fn new(cfg: &S::Config, seed: Seed) -> Self {
        Self::with_metrics(cfg, seed, Metrics::default())
    }

    pub fn with_metrics(cfg: &S::Config, seed: Seed, metrics: Metrics) -> Self {
        Self {
            sim: S::new(cfg, seed),
            queue: EventQueue::default(),
            tick: Tick(0),
            seed,
            metrics,
            draw: DebugDraw::default(),
            confirmed: Vec::new(),
        }
    }

    /// One tick: deliver events due at or before this tick (in `(time, seq)`
    /// order), then `step`.
    pub fn step(&mut self, inputs: &[S::Input], status: &[InputStatus]) {
        debug_assert_eq!(inputs.len(), status.len());
        self.metrics.set_tick(self.tick.0);
        self.draw.clear();
        let mut ctx = StepCtx {
            tick: self.tick,
            dt: S::DT,
            seed: self.seed,
            events: &mut self.queue,
            metrics: &self.metrics,
            draw: &mut self.draw,
        };
        while let Some((_, ev)) = ctx.events.pop_due(self.tick.0) {
            self.sim.handle_event(&mut ctx, ev);
        }
        self.sim.step(&mut ctx, &PlayerInputs { inputs, status });
        self.tick.0 += 1;
        self.metrics.end_frame();
    }

    /// Step with every input marked confirmed (local play, replay, bench).
    pub fn step_confirmed(&mut self, inputs: &[S::Input]) {
        let mut status = std::mem::take(&mut self.confirmed);
        status.resize(inputs.len(), InputStatus::Confirmed);
        self.step(inputs, &status);
        self.confirmed = status;
    }

    /// Hash of sim state + tick + pending events.
    pub fn state_hash(&self) -> u64 {
        let mut h = StableHasher::new();
        h.write_u64(self.tick.0);
        self.sim.state_hash(&mut h);
        h.write_u64(self.queue.next_seq);
        for e in self.queue.sorted() {
            h.write_u64(e.time);
            h.write_u64(e.seq);
            let bytes = postcard::to_allocvec(&e.ev).expect("event serialises");
            h.write_len(bytes.len());
            h.write_bytes(&bytes);
        }
        h.finish()
    }

    /// Subsystem hashes plus a synthetic `"events"` entry for the queue.
    pub fn subsystem_hashes(&self) -> Vec<(String, u64)> {
        let mut v: Vec<(String, u64)> = self
            .sim
            .subsystem_hashes()
            .into_iter()
            .map(|(n, h)| (n.to_string(), h))
            .collect();
        let mut h = StableHasher::new();
        for e in self.queue.sorted() {
            h.write_u64(e.time);
            h.write_bytes(&postcard::to_allocvec(&e.ev).expect("event serialises"));
        }
        v.push(("events".to_string(), h.finish()));
        v
    }
}

#[derive(Serialize, Deserialize)]
struct QueueImage<E> {
    tick: u64,
    next_seq: u64,
    entries: Vec<(u64, u64, E)>,
}

impl<S: Snapshot> Runner<S> {
    /// Full snapshot: `[u32 header_len][postcard(tick, queue)][sim bytes]`.
    pub fn save(&self, out: &mut Vec<u8>) {
        out.clear();
        let img = QueueImage {
            tick: self.tick.0,
            next_seq: self.queue.next_seq,
            entries: self
                .queue
                .sorted()
                .into_iter()
                .map(|e| (e.time, e.seq, e.ev.clone()))
                .collect(),
        };
        let head = postcard::to_allocvec(&img).expect("queue serialises");
        out.extend_from_slice(&(head.len() as u32).to_le_bytes());
        out.extend_from_slice(&head);
        self.sim.save(out);
    }

    pub fn load(&mut self, bytes: &[u8]) -> Result<(), SnapshotError> {
        let len = bytes
            .get(..4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize)
            .ok_or_else(|| SnapshotError("truncated".into()))?;
        let head = bytes
            .get(4..4 + len)
            .ok_or_else(|| SnapshotError("truncated header".into()))?;
        let img: QueueImage<S::Event> =
            postcard::from_bytes(head).map_err(|e| SnapshotError(e.to_string()))?;
        self.sim.load(&bytes[4 + len..])?;
        self.tick = Tick(img.tick);
        self.queue = EventQueue {
            heap: img
                .entries
                .into_iter()
                .map(|(time, seq, ev)| Entry { time, seq, ev })
                .collect(),
            next_seq: img.next_seq,
        };
        Ok(())
    }
}

/// "Fix Your Timestep" accumulator. Pure: the caller passes measured elapsed time.
#[derive(Clone, Debug)]
pub struct FixedStepDriver {
    dt: Rational,
    /// In units of ns × dt.den, so 1/60 s is exact.
    acc: u128,
    pub max_catchup_steps: u32,
    /// Steps dropped to avoid the spiral of death.
    pub dropped_steps: u64,
}

impl FixedStepDriver {
    pub fn new(dt: Rational) -> Self {
        Self {
            dt,
            acc: 0,
            max_catchup_steps: 5,
            dropped_steps: 0,
        }
    }

    fn step_units(&self) -> u128 {
        self.dt.num as u128 * 1_000_000_000
    }

    /// Feed elapsed real time; returns how many ticks to run now.
    pub fn advance(&mut self, elapsed_ns: u64) -> u32 {
        self.acc += elapsed_ns as u128 * self.dt.den as u128;
        let unit = self.step_units();
        let due = self.acc / unit;
        self.acc %= unit;
        let steps = due.min(self.max_catchup_steps as u128) as u32;
        self.dropped_steps += (due - steps as u128) as u64;
        steps
    }

    /// Fraction of the next tick already elapsed, for render interpolation.
    pub fn alpha(&self) -> f32 {
        (self.acc as f64 / self.step_units() as f64) as f32
    }
}

/// Discrete-event driver: jumps virtual time to the next event.
pub struct EventDriver;

impl EventDriver {
    /// Process every event with time `<= until_ns`. `ctx.tick` carries the event's
    /// virtual time; `step` is not called (DES sims schedule their own periodic
    /// events). Returns the number of events handled.
    pub fn run_until<S: Simulation>(r: &mut Runner<S>, until_ns: u64) -> u64 {
        let mut n = 0;
        while let Some((t, ev)) = r.queue.pop_due(until_ns) {
            r.tick = Tick(t);
            r.metrics.set_tick(t);
            let mut ctx = StepCtx {
                tick: Tick(t),
                dt: S::DT,
                seed: r.seed,
                events: &mut r.queue,
                metrics: &r.metrics,
                draw: &mut r.draw,
            };
            r.sim.handle_event(&mut ctx, ev);
            n += 1;
        }
        r.tick = Tick(r.tick.0.max(until_ns));
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal sim: a counter that schedules an event every 3 ticks.
    #[derive(Clone)]
    struct Ping {
        sum: u64,
        log: Vec<u64>,
    }
    impl Simulation for Ping {
        type Config = ();
        type Input = u8;
        type Event = u64;
        fn new(_: &(), _: Seed) -> Self {
            Self {
                sum: 0,
                log: vec![],
            }
        }
        fn step(&mut self, ctx: &mut StepCtx<u64>, inp: &PlayerInputs<u8>) {
            self.sum += inp.inputs.iter().map(|&i| i as u64).sum::<u64>();
            if ctx.tick.0.is_multiple_of(3) {
                ctx.events.schedule(ctx.tick.0 + 2, ctx.tick.0);
            }
        }
        fn handle_event(&mut self, _: &mut StepCtx<u64>, ev: u64) {
            self.log.push(ev);
        }
        fn state_hash(&self, h: &mut StableHasher) {
            self.sum.hash_state(h);
            self.log.hash_state(h);
        }
    }
    impl Snapshot for Ping {
        fn save(&self, out: &mut Vec<u8>) {
            out.extend(postcard::to_allocvec(&(self.sum, &self.log)).unwrap());
        }
        fn load(&mut self, b: &[u8]) -> Result<(), SnapshotError> {
            (self.sum, self.log) =
                postcard::from_bytes(b).map_err(|e| SnapshotError(e.to_string()))?;
            Ok(())
        }
    }

    #[test]
    fn equal_time_events_pop_in_insertion_order() {
        let mut q = EventQueue::default();
        for i in 0..100u32 {
            q.schedule(5, i);
        }
        q.schedule(1, 999);
        assert_eq!(q.pop_due(10), Some((1, 999)));
        let order: Vec<u32> = std::iter::from_fn(|| q.pop_due(10).map(|e| e.1)).collect();
        assert_eq!(order, (0..100).collect::<Vec<_>>());
    }

    #[test]
    fn events_delivered_before_step_and_snapshot_includes_queue() {
        let mut a = Runner::<Ping>::new(&(), Seed(0));
        for _ in 0..4 {
            a.step_confirmed(&[1]);
        }
        // Event scheduled at tick 3 for tick 5 is pending.
        assert_eq!(a.queue.len(), 1);
        let mut snap = Vec::new();
        a.save(&mut snap);
        let mut b = Runner::<Ping>::new(&(), Seed(0));
        b.load(&snap).unwrap();
        assert_eq!(a.state_hash(), b.state_hash());
        for _ in 0..10 {
            a.step_confirmed(&[2]);
            b.step_confirmed(&[2]);
        }
        assert_eq!(a.state_hash(), b.state_hash());
        assert_eq!(a.sim.log, vec![0, 3, 6, 9]);
    }

    #[test]
    fn pending_event_changes_hash() {
        let mut a = Runner::<Ping>::new(&(), Seed(0));
        let b = Runner::<Ping>::new(&(), Seed(0));
        a.queue.schedule(100, 7);
        assert_ne!(a.state_hash(), b.state_hash());
    }

    #[test]
    fn fixed_step_accumulator_is_exact_and_capped() {
        let mut d = FixedStepDriver::new(Rational::HZ_60);
        // 60 frames of exactly 1/60 s expressed in whole ns never drift a tick.
        let total: u32 = (0..600)
            .map(|i| d.advance(if i % 3 == 2 { 16_666_668 } else { 16_666_666 }))
            .sum();
        assert_eq!(total, 600);
        assert_eq!(d.advance(1_000_000_000), 5);
        assert_eq!(d.dropped_steps, 55);
        assert!((0.0..1.0).contains(&d.alpha()));
    }

    #[test]
    fn event_driver_jumps_time() {
        let mut r = Runner::<Ping>::new(&(), Seed(0));
        r.queue.schedule(1_000, 1);
        r.queue.schedule(500, 2);
        r.queue.schedule(5_000, 3);
        assert_eq!(EventDriver::run_until(&mut r, 2_000), 2);
        assert_eq!(r.sim.log, vec![2, 1]);
        assert_eq!(r.tick, Tick(2_000));
    }

    #[test]
    fn rational_time_has_no_drift() {
        assert_eq!(Rational::HZ_60.seconds_at(Tick(216_000)), 3600.0);
    }
}
