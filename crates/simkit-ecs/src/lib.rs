//! Determinism layer over `bevy_ecs` (spec §12).
//!
//! bevy_ecs is fast but makes no reproducibility promises: entity indices are
//! recycled, query order follows archetype layout, and unordered systems with
//! conflicting access may run in either order. This crate closes those gaps:
//!
//! * [`SimId`]: the only stable identity. Assigned when spawn commands are
//!   applied (system order), never inside parallel systems.
//! * [`DetSchedule`]: ambiguity detection is an error, so two systems that touch
//!   the same data without an explicit order fail at build time.
//! * [`DetWorld`]: hashes and snapshots *registered* components and resources,
//!   sorted by `SimId`. Everything else is derived state.
//! * [`EcsSim`]: the [`Simulation`] adapter, so an ECS app plugs into `Runner`,
//!   replay, bisect and netcode unchanged.

use bevy_ecs::prelude::*;
use bevy_ecs::schedule::{
    LogLevel, MultiThreadedExecutor, ScheduleBuildSettings, ScheduleLabel, SingleThreadedExecutor,
};
use bevy_ecs::system::ScheduleSystem;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use simkit_core::{
    DebugDraw, InputStatus, Metrics, PlayerInputs, Rational, Seed, Simulation, Snapshot,
    SnapshotError, StableHasher, StateHash, StepCtx, Tick,
};
use std::collections::BTreeMap;
use std::marker::PhantomData;

pub use bevy_ecs;

/// Stable entity identity. Hash, serialise and order by this, never by `Entity`.
#[derive(
    Component, Clone, Copy, Debug, Ord, PartialOrd, Eq, PartialEq, Hash, Serialize, Deserialize,
)]
pub struct SimId(pub u64);

impl StateHash for SimId {
    fn hash_state(&self, h: &mut StableHasher) {
        self.0.hash_state(h);
    }
}

/// Monotonic: ids are never reused, so a despawned id can't alias a new entity.
#[derive(Resource, Debug, Default)]
pub struct SimIdAllocator {
    next: u64,
}

impl SimIdAllocator {
    fn alloc(&mut self) -> SimId {
        self.next += 1;
        SimId(self.next)
    }
}

/// Spawning with a `SimId`. Deferred, so the id is drawn when commands are
/// applied in schedule order, not by whichever parallel system ran first.
pub trait SpawnSimExt {
    fn spawn_sim(&mut self, bundle: impl Bundle);
    /// Build the bundle once the id is known (e.g. to tag a physics body with it).
    fn spawn_sim_with<B: Bundle>(
        &mut self,
        f: impl FnOnce(SimId, &mut World) -> B + Send + 'static,
    );
}

impl SpawnSimExt for Commands<'_, '_> {
    fn spawn_sim(&mut self, bundle: impl Bundle) {
        self.spawn_sim_with(move |_, _| bundle);
    }
    fn spawn_sim_with<B: Bundle>(
        &mut self,
        f: impl FnOnce(SimId, &mut World) -> B + Send + 'static,
    ) {
        self.queue(move |w: &mut World| {
            let id = w.resource_mut::<SimIdAllocator>().alloc();
            let b = f(id, w);
            w.spawn((id, b));
        });
    }
}

#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
struct SimStep;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Executor {
    SingleThreaded,
    MultiThreaded,
}

impl Executor {
    /// `SIMKIT_ECS_EXECUTOR=single|multi` (default multi). CI runs both and
    /// compares hashes (spec §12.2); results must not depend on it.
    pub fn from_env() -> Self {
        match std::env::var("SIMKIT_ECS_EXECUTOR").as_deref() {
            Ok("single") => Self::SingleThreaded,
            _ => Self::MultiThreaded,
        }
    }
}

/// A schedule that refuses to build with ambiguous system order.
pub struct DetSchedule {
    schedule: Schedule,
}

impl DetSchedule {
    pub fn new(executor: Executor) -> Self {
        let mut schedule = Schedule::new(SimStep);
        schedule.set_build_settings(ScheduleBuildSettings {
            ambiguity_detection: LogLevel::Error,
            ..Default::default()
        });
        match executor {
            Executor::SingleThreaded => schedule.set_executor(SingleThreadedExecutor::new()),
            Executor::MultiThreaded => schedule.set_executor(MultiThreadedExecutor::new()),
        };
        Self { schedule }
    }

    pub fn add_systems<M>(&mut self, systems: impl IntoScheduleConfigs<ScheduleSystem, M>) {
        self.schedule.add_systems(systems);
    }

    /// Build now, surfacing ambiguities as an error instead of at the first run.
    pub fn build(&mut self, world: &mut World) -> Result<(), String> {
        self.schedule
            .initialize(world)
            .map(|_| ())
            .map_err(|e| format!("schedule: {e}"))
    }

    pub fn run(&mut self, world: &mut World) {
        self.schedule.run(world);
    }
}

type HashFn = fn(&World, &mut StableHasher);
type SaveFn = fn(&World) -> Result<Vec<u8>, SnapshotError>;
type LoadFn = fn(&mut World, &[u8], &BTreeMap<u64, Entity>) -> Result<(), SnapshotError>;

struct Reg {
    name: &'static str,
    hash: HashFn,
    save: SaveFn,
    load: LoadFn,
}

fn short_name<T>() -> &'static str {
    let n = std::any::type_name::<T>();
    n.rsplit("::").next().unwrap_or(n)
}

fn err(e: impl std::fmt::Display) -> SnapshotError {
    SnapshotError(e.to_string())
}

fn sorted<C: Component>(w: &World) -> Vec<(SimId, &C)> {
    let mut v: Vec<(SimId, &C)> = match w.try_query::<(&SimId, &C)>() {
        Some(mut q) => q.iter(w).map(|(i, c)| (*i, c)).collect(),
        None => vec![],
    };
    v.sort_unstable_by_key(|e| e.0);
    v
}

fn sim_entities(w: &World) -> Vec<(SimId, Entity)> {
    let mut v: Vec<(SimId, Entity)> = match w.try_query::<(&SimId, Entity)>() {
        Some(mut q) => q.iter(w).map(|(i, e)| (*i, e)).collect(),
        None => vec![],
    };
    v.sort_unstable_by_key(|e| e.0);
    v
}

#[derive(Serialize, Deserialize)]
struct Snap {
    next_id: u64,
    ids: Vec<u64>,
    comps: Vec<Vec<u8>>,
    res: Vec<Vec<u8>>,
}

/// A `World` plus the registry of what counts as simulation state.
pub struct DetWorld {
    pub world: World,
    comps: Vec<Reg>,
    res: Vec<Reg>,
}

impl Default for DetWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl DetWorld {
    pub fn new() -> Self {
        let mut world = World::new();
        world.init_resource::<SimIdAllocator>();
        Self {
            world,
            comps: vec![],
            res: vec![],
        }
    }

    /// Register a component as sim state: hashed and snapshotted, by `SimId` order.
    /// shortcut: unregistered components written by sim systems are not detected
    /// (spec §12.3 debug check); add when a consumer hits it.
    pub fn register<C: Component + StateHash + Serialize + DeserializeOwned>(&mut self) {
        self.world.register_component::<C>();
        self.comps.push(Reg {
            name: short_name::<C>(),
            hash: |w, h| {
                let v = sorted::<C>(w);
                v.len().hash_state(h);
                for (id, c) in v {
                    id.hash_state(h);
                    c.hash_state(h);
                }
            },
            save: |w| {
                let v: Vec<(u64, &C)> = sorted::<C>(w).into_iter().map(|(i, c)| (i.0, c)).collect();
                postcard::to_allocvec(&v).map_err(err)
            },
            load: |w, b, map| {
                let v: Vec<(u64, C)> = postcard::from_bytes(b).map_err(err)?;
                for (id, c) in v {
                    let e = map
                        .get(&id)
                        .ok_or_else(|| err(format!("component for unknown SimId {id}")))?;
                    w.entity_mut(*e).insert(c);
                }
                Ok(())
            },
        });
    }

    /// Register a resource as sim state.
    pub fn register_resource<R: Resource + StateHash + Serialize + DeserializeOwned>(&mut self) {
        self.res.push(Reg {
            name: short_name::<R>(),
            hash: |w, h| match w.get_resource::<R>() {
                Some(r) => {
                    1u8.hash_state(h);
                    r.hash_state(h);
                }
                None => 0u8.hash_state(h),
            },
            save: |w| postcard::to_allocvec(&w.get_resource::<R>()).map_err(err),
            load: |w, b, _| {
                match postcard::from_bytes::<Option<R>>(b).map_err(err)? {
                    Some(r) => w.insert_resource(r),
                    None => drop(w.remove_resource::<R>()),
                }
                Ok(())
            },
        });
    }

    /// Spawn directly (setup code). Systems use [`SpawnSimExt::spawn_sim`].
    pub fn spawn(&mut self, bundle: impl Bundle) -> SimId {
        let id = self.world.resource_mut::<SimIdAllocator>().alloc();
        self.world.spawn((id, bundle));
        id
    }

    /// `Entity` for a `SimId`, for inspectors and tests (O(n)).
    pub fn entity(&self, id: SimId) -> Option<Entity> {
        sim_entities(&self.world)
            .into_iter()
            .find_map(|(i, e)| (i == id).then_some(e))
    }

    /// Per component / resource type, for bisect (spec §12.3).
    pub fn subsystem_hashes(&self) -> Vec<(&'static str, u64)> {
        let mut out = vec![("entities", {
            let mut h = StableHasher::new();
            let ids: Vec<u64> = sim_entities(&self.world).iter().map(|e| e.0.0).collect();
            ids.hash_state(&mut h);
            h.finish()
        })];
        for r in self.comps.iter().chain(&self.res) {
            let mut h = StableHasher::new();
            (r.hash)(&self.world, &mut h);
            out.push((r.name, h.finish()));
        }
        out
    }

    pub fn snapshot(&self, out: &mut Vec<u8>) {
        let snap = Snap {
            next_id: self.world.resource::<SimIdAllocator>().next,
            ids: sim_entities(&self.world).iter().map(|e| e.0.0).collect(),
            comps: self
                .comps
                .iter()
                .map(|r| (r.save)(&self.world))
                .collect::<Result<_, _>>()
                .expect("serialise component"),
            res: self
                .res
                .iter()
                .map(|r| (r.save)(&self.world))
                .collect::<Result<_, _>>()
                .expect("serialise resource"),
        };
        out.extend(postcard::to_allocvec(&snap).expect("serialise snapshot"));
    }

    /// Despawn every sim entity, respawn from the snapshot, rebuild the id map.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), SnapshotError> {
        let snap: Snap = postcard::from_bytes(bytes).map_err(err)?;
        if snap.comps.len() != self.comps.len() || snap.res.len() != self.res.len() {
            return Err(err("snapshot registry does not match this world"));
        }
        for (_, e) in sim_entities(&self.world) {
            self.world.despawn(e);
        }
        let map: BTreeMap<u64, Entity> = snap
            .ids
            .iter()
            .map(|&id| (id, self.world.spawn(SimId(id)).id()))
            .collect();
        for (r, b) in self.comps.iter().zip(&snap.comps) {
            (r.load)(&mut self.world, b, &map)?;
        }
        for (r, b) in self.res.iter().zip(&snap.res) {
            (r.load)(&mut self.world, b, &map)?;
        }
        self.world.resource_mut::<SimIdAllocator>().next = snap.next_id;
        Ok(())
    }
}

/// Allocator cursor, the sorted entity set, then each registered type in order.
impl StateHash for DetWorld {
    fn hash_state(&self, h: &mut StableHasher) {
        self.world.resource::<SimIdAllocator>().next.hash_state(h);
        let ids: Vec<u64> = sim_entities(&self.world).iter().map(|e| e.0.0).collect();
        ids.hash_state(h);
        for r in self.comps.iter().chain(&self.res) {
            (r.hash)(&self.world, h);
        }
    }
}

// ---------- Simulation adapter (spec §12.4) ----------

/// The tick being stepped. Owned copy of the `StepCtx` fields systems need.
#[derive(Resource, Clone, Copy, Debug)]
pub struct Step {
    pub tick: Tick,
    pub dt: Rational,
    pub seed: Seed,
}

/// This tick's inputs, by player slot.
#[derive(Resource, Debug)]
pub struct Inputs<I: Send + Sync + 'static> {
    pub inputs: Vec<I>,
    pub status: Vec<InputStatus>,
}

/// Events delivered this tick (from the runner's queue). Emptied after the step.
#[derive(Resource, Debug)]
pub struct Inbox<E: Send + Sync + 'static>(pub Vec<E>);

/// Events to schedule: `(absolute tick, event)`. Moved to the runner's queue after the step.
#[derive(Resource, Debug)]
pub struct Outbox<E: Send + Sync + 'static>(pub Vec<(u64, E)>);

/// The runner's metrics (cheap clone; shares the recorder).
#[derive(Resource, Clone)]
pub struct SimMetrics(pub Metrics);

/// The runner's debug-draw buffer, swapped in for the step.
#[derive(Resource, Default)]
pub struct Draw(pub DebugDraw);

/// An ECS simulation: registers its state and systems once.
pub trait EcsApp: 'static {
    type Config: Serialize + DeserializeOwned + Clone + Send + Sync;
    type Input: Serialize + DeserializeOwned + Clone + PartialEq + Default + Send + Sync;
    type Event: Serialize + DeserializeOwned + Clone + Send + Sync;
    const DT: Rational = Rational::HZ_60;

    fn build(cfg: &Self::Config, seed: Seed, world: &mut DetWorld, schedule: &mut DetSchedule);
}

pub struct EcsSim<A: EcsApp> {
    pub world: DetWorld,
    schedule: DetSchedule,
    _app: PhantomData<fn() -> A>,
}

impl<A: EcsApp> Simulation for EcsSim<A> {
    type Config = A::Config;
    type Input = A::Input;
    type Event = A::Event;
    const DT: Rational = A::DT;

    fn new(cfg: &Self::Config, seed: Seed) -> Self {
        Self::with_executor(cfg, seed, Executor::from_env())
    }

    fn step(&mut self, ctx: &mut StepCtx<Self::Event>, inputs: &PlayerInputs<Self::Input>) {
        self.step_inner(ctx, inputs);
    }

    fn handle_event(&mut self, _ctx: &mut StepCtx<Self::Event>, ev: Self::Event) {
        self.world
            .world
            .resource_mut::<Inbox<A::Event>>()
            .0
            .push(ev);
    }

    fn state_hash(&self, h: &mut StableHasher) {
        self.world.hash_state(h);
        h.write_bytes(&self.pending_events());
    }

    fn subsystem_hashes(&self) -> Vec<(&'static str, u64)> {
        self.world.subsystem_hashes()
    }
}

#[derive(Serialize, Deserialize)]
struct SimSnap {
    world: Vec<u8>,
    outbox: Vec<u8>,
}

impl<A: EcsApp> EcsSim<A> {
    /// Events scheduled during `build` wait in the outbox until the first step,
    /// outside the runner's queue: they are state, so they are hashed and saved.
    fn pending_events(&self) -> Vec<u8> {
        let out = &self.world.world.resource::<Outbox<A::Event>>().0;
        postcard::to_allocvec(out).expect("serialise outbox")
    }

    /// Like `Simulation::new`, with an explicit executor (tests, CI comparisons).
    pub fn with_executor(cfg: &A::Config, seed: Seed, executor: Executor) -> Self {
        let mut world = DetWorld::new();
        let mut schedule = DetSchedule::new(executor);
        world.world.insert_resource(Step {
            tick: Tick(0),
            dt: A::DT,
            seed,
        });
        world.world.insert_resource(Inputs::<A::Input> {
            inputs: vec![],
            status: vec![],
        });
        world.world.insert_resource(Inbox::<A::Event>(vec![]));
        world.world.insert_resource(Outbox::<A::Event>(vec![]));
        world.world.insert_resource(SimMetrics(Metrics::default()));
        world.world.init_resource::<Draw>();
        A::build(cfg, seed, &mut world, &mut schedule);
        // Spec §12.2: ambiguous order is a build-time failure, not a runtime surprise.
        if let Err(e) = schedule.build(&mut world.world) {
            panic!("{e}");
        }
        Self {
            world,
            schedule,
            _app: PhantomData,
        }
    }

    fn step_inner(&mut self, ctx: &mut StepCtx<A::Event>, inputs: &PlayerInputs<A::Input>) {
        let w = &mut self.world.world;
        *w.resource_mut::<Step>() = Step {
            tick: ctx.tick,
            dt: ctx.dt,
            seed: ctx.seed,
        };
        {
            let mut i = w.resource_mut::<Inputs<A::Input>>();
            i.inputs.clear();
            i.inputs.extend_from_slice(inputs.inputs);
            i.status.clear();
            i.status.extend_from_slice(inputs.status);
        }
        w.resource_mut::<SimMetrics>().0 = ctx.metrics.clone();
        std::mem::swap(&mut w.resource_mut::<Draw>().0, ctx.draw);
        self.schedule.run(w);
        std::mem::swap(&mut w.resource_mut::<Draw>().0, ctx.draw);
        w.resource_mut::<Inbox<A::Event>>().0.clear();
        for (t, ev) in w.resource_mut::<Outbox<A::Event>>().0.drain(..) {
            ctx.events.schedule(t, ev);
        }
    }
}

impl<A: EcsApp> Snapshot for EcsSim<A> {
    fn save(&self, out: &mut Vec<u8>) {
        let mut world = vec![];
        self.world.snapshot(&mut world);
        let snap = SimSnap {
            world,
            outbox: self.pending_events(),
        };
        out.extend(postcard::to_allocvec(&snap).expect("serialise snapshot"));
    }
    fn load(&mut self, bytes: &[u8]) -> Result<(), SnapshotError> {
        let snap: SimSnap = postcard::from_bytes(bytes).map_err(err)?;
        self.world.restore(&snap.world)?;
        self.world.world.resource_mut::<Outbox<A::Event>>().0 =
            postcard::from_bytes(&snap.outbox).map_err(err)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
