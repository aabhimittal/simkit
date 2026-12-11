//! Reference sim for the ECS and physics layers (spec §16, milestones M8–M9).
//!
//! Cars on parallel lanes follow the car in front with the Intelligent Driver
//! Model (IDM, Treiber et al. 2000). A light at `light_at` turns red and green
//! through scheduled events. With `physics = true` every car is also a Rapier
//! body and debris is dropped on the road: cars hit it, push it, and the sorted
//! contact events count crashes. Everything is hashed and snapshotted through
//! `DetWorld`, so the netcode sync test covers the ECS *and* the contact cache.

use bevy_ecs::prelude::*;
use serde::{Deserialize, Serialize};
use simkit_core::{Color, Seed};
use simkit_ecs::{
    DetSchedule, DetWorld, Draw, EcsApp, EcsSim, Inbox, Inputs, Outbox, SimId, SimMetrics,
    SpawnSimExt, Step,
};
use simkit_math::{Vec2, det};
use simkit_metrics::{MetricId, metric_id};
use simkit_physics::Physics;
use simkit_physics::ecs::{
    BodyPose, PhysicsCommandsExt, RigidBodyComponent, install, step_physics, sync_poses,
};
use simkit_physics::rapier2d::prelude::{ColliderBuilder, RigidBodyBuilder, Vector};
use simkit_rng::{Stream, domain};

static AVG_SPEED: MetricId = metric_id!("avg_speed");
static EXITED: MetricId = metric_id!("exited");

const CAR_LEN: f32 = 4.5;
const LANE_W: f32 = 4.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub lanes: u8,
    /// Road length in metres; cars leave at the end.
    pub length: f32,
    /// A car tries to enter (random lane) every this many ticks.
    pub spawn_every: u64,
    /// Stop line position.
    pub light_at: f32,
    /// Green phase and red phase lengths, in ticks.
    pub green_ticks: u64,
    pub red_ticks: u64,
    /// Cars and debris become Rapier bodies.
    pub physics: bool,
    /// With physics: a piece of debris lands every this many ticks (0 = never).
    pub debris_every: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            lanes: 3,
            length: 600.0,
            spawn_every: 25,
            light_at: 400.0,
            green_ticks: 900,
            red_ticks: 420,
            physics: false,
            debris_every: 240,
        }
    }
}

/// Player 0 can force an extra car into lane 0 ("rush hour").
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Input {
    pub burst: bool,
}
impl simkit_replay::VersionedInput for Input {}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Event {
    Light { red: bool },
}

/// Position along the lane `s` (m) and speed `v` (m/s).
#[derive(
    Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize, simkit_hash::StateHash,
)]
pub struct Car {
    pub lane: u8,
    pub s: f32,
    pub v: f32,
}

/// IDM parameters, drawn once per car.
#[derive(
    Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize, simkit_hash::StateHash,
)]
pub struct Driver {
    pub v0: f32,
    pub headway: f32,
    pub accel: f32,
    pub decel: f32,
    pub min_gap: f32,
}

#[derive(
    Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize, simkit_hash::StateHash,
)]
pub struct Debris {
    pub ttl: u32,
}

#[derive(
    Resource, Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, simkit_hash::StateHash,
)]
pub struct Signal {
    pub red: bool,
}

#[derive(
    Resource, Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, simkit_hash::StateHash,
)]
pub struct Tally {
    pub spawned: u64,
    pub exited: u64,
    pub crashes: u64,
}

#[derive(Resource, Clone)]
struct Cfg(Config);

pub struct Traffic;
pub type TrafficSim = EcsSim<Traffic>;

impl EcsApp for Traffic {
    type Config = Config;
    type Input = Input;
    type Event = Event;

    fn build(cfg: &Config, _seed: Seed, world: &mut DetWorld, schedule: &mut DetSchedule) {
        world.register::<Car>();
        world.register::<Driver>();
        world.register_resource::<Signal>();
        world.register_resource::<Tally>();
        world.world.init_resource::<Signal>();
        world.world.init_resource::<Tally>();
        world.world.insert_resource(Cfg(cfg.clone()));
        world
            .world
            .resource_mut::<Outbox<Event>>()
            .0
            .push((cfg.green_ticks, Event::Light { red: true }));
        if cfg.physics {
            world.register::<Debris>();
            install(world, Physics::new(Self::DT, 1, Vector::ZERO));
            schedule.add_systems(
                (
                    light,
                    spawn_cars,
                    drop_debris,
                    follow,
                    drive_bodies,
                    step_physics,
                    sync_poses,
                    (read_poses, count_crashes),
                    exit,
                    (gauges, draw),
                )
                    .chain(),
            );
        } else {
            // Read-only `gauges` and `draw` share a stage, so the multi-threaded
            // executor really runs them in parallel; results must not care.
            schedule.add_systems((light, spawn_cars, follow, exit, (gauges, draw)).chain());
        }
    }
}

fn light(
    cfg: Res<Cfg>,
    step: Res<Step>,
    inbox: Res<Inbox<Event>>,
    mut sig: ResMut<Signal>,
    mut out: ResMut<Outbox<Event>>,
) {
    for ev in &inbox.0 {
        let Event::Light { red } = *ev;
        sig.red = red;
        let (next, dur) = if red {
            (false, cfg.0.red_ticks)
        } else {
            (true, cfg.0.green_ticks)
        };
        out.0.push((step.tick.0 + dur, Event::Light { red: next }));
    }
}

fn driver(s: &mut Stream) -> Driver {
    Driver {
        v0: 11.0 + 5.0 * s.f32_01(),
        headway: 1.0 + 0.8 * s.f32_01(),
        accel: 1.0 + 0.6 * s.f32_01(),
        decel: 2.0,
        min_gap: 2.0,
    }
}

fn car_body(lane: u8, v: f32) -> (RigidBodyBuilder, ColliderBuilder) {
    (
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(0.0, lane as f32 * LANE_W))
            .linvel(Vector::new(v, 0.0))
            .lock_rotations()
            .linear_damping(0.0),
        ColliderBuilder::cuboid(CAR_LEN / 2.0, 0.9).density(1.0),
    )
}

fn spawn_cars(
    mut c: Commands,
    cfg: Res<Cfg>,
    step: Res<Step>,
    inputs: Res<Inputs<Input>>,
    cars: Query<&Car>,
    mut tally: ResMut<Tally>,
) {
    let t = step.tick.0;
    let mut want: Vec<u8> = vec![];
    if t.is_multiple_of(cfg.0.spawn_every.max(1)) {
        let mut s = Stream::new(step.seed, domain("traffic.lane"), 0, t);
        want.push((s.next_u32() % cfg.0.lanes.max(1) as u32) as u8);
    }
    if inputs.inputs.first().is_some_and(|i| i.burst) {
        want.push(0);
    }
    for lane in want {
        // Enter only with room behind the last car in the lane.
        let free = cars
            .iter()
            .filter(|k| k.lane == lane)
            .all(|k| k.s > CAR_LEN + 6.0);
        if !free {
            continue;
        }
        let mut s = Stream::new(step.seed, simkit_rng::SPAWN, tally.spawned, 0);
        let d = driver(&mut s);
        let car = Car {
            lane,
            s: 0.0,
            v: d.v0 * 0.6,
        };
        tally.spawned += 1;
        if cfg.0.physics {
            let (b, col) = car_body(lane, car.v);
            c.spawn_body((car, d), b, col);
        } else {
            c.spawn_sim((car, d));
        }
    }
}

fn drop_debris(
    mut c: Commands,
    cfg: Res<Cfg>,
    step: Res<Step>,
    mut q: Query<(Entity, &RigidBodyComponent, &mut Debris)>,
) {
    for (e, rb, mut d) in &mut q {
        d.ttl = d.ttl.saturating_sub(1);
        if d.ttl == 0 {
            c.despawn_body(e, rb.handle);
        }
    }
    let t = step.tick.0;
    if cfg.0.debris_every == 0 || !t.is_multiple_of(cfg.0.debris_every) || t == 0 {
        return;
    }
    let mut s = Stream::new(step.seed, domain("traffic.debris"), 0, t);
    let x = 60.0 + (cfg.0.length - 120.0) * s.f32_01();
    let y = (s.next_u32() % cfg.0.lanes.max(1) as u32) as f32 * LANE_W;
    c.spawn_body(
        Debris { ttl: 600 },
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(x, y))
            .linear_damping(1.5)
            .angular_damping(1.0),
        ColliderBuilder::ball(0.8).density(0.3),
    );
}

/// IDM acceleration towards a leader `gap` metres ahead moving `dv` slower.
fn idm(d: &Driver, v: f32, gap: f32, dv: f32) -> f32 {
    let s_star = d.min_gap
        + det::max(
            0.0,
            v * d.headway + v * dv / (2.0 * det::sqrt(d.accel * d.decel)),
        );
    let r = v / d.v0;
    let g = det::max(gap, 0.1);
    d.accel * (1.0 - r * r * r * r - (s_star / g) * (s_star / g))
}

fn follow(
    cfg: Res<Cfg>,
    step: Res<Step>,
    sig: Res<Signal>,
    mut q: Query<(&SimId, &mut Car, &Driver)>,
) {
    let dt = step.dt.num as f32 / step.dt.den as f32;
    // Order by (lane, position desc, SimId): never by query/archetype order.
    let mut v: Vec<(SimId, Mut<Car>, &Driver)> = q.iter_mut().map(|(i, c, d)| (*i, c, d)).collect();
    v.sort_by(|a, b| {
        a.1.lane
            .cmp(&b.1.lane)
            .then(b.1.s.total_cmp(&a.1.s))
            .then(a.0.cmp(&b.0))
    });
    let mut leader: Option<(u8, f32, f32)> = None;
    for (_, car, d) in v.iter_mut() {
        let (mut gap, mut lv) = (f32::INFINITY, car.v);
        if let Some((_, ls, lvv)) = leader.filter(|l| l.0 == car.lane) {
            (gap, lv) = (ls - car.s - CAR_LEN, lvv);
        }
        if sig.red && car.s < cfg.0.light_at - 1.0 && cfg.0.light_at - car.s < gap {
            (gap, lv) = (cfg.0.light_at - car.s, 0.0);
        }
        let a = idm(d, car.v, gap, car.v - lv);
        let nv = det::max(0.0, car.v + a * dt);
        car.s += nv * dt;
        car.v = nv;
        leader = Some((car.lane, car.s, car.v));
    }
}

/// With physics, IDM sets the target velocity; the solver resolves contacts.
fn drive_bodies(mut p: ResMut<Physics>, q: Query<(&Car, &RigidBodyComponent)>) {
    for (car, rb) in &q {
        let b = p.body_mut(rb.handle);
        let lane_y = car.lane as f32 * LANE_W;
        let y = b.translation().y;
        b.set_linvel(Vector::new(car.v, (lane_y - y) * 2.0), true);
    }
}

/// Physics is authoritative for where a car actually is (it may have been
/// slowed by debris); IDM state follows it.
fn read_poses(mut q: Query<(&mut Car, &BodyPose)>) {
    for (mut car, pose) in &mut q {
        car.s = pose.pos[0];
        car.v = det::max(0.0, pose.vel[0]);
    }
}

fn count_crashes(p: Res<Physics>, cars: Query<&SimId, With<Car>>, mut tally: ResMut<Tally>) {
    let is_car = |id: u64| cars.iter().any(|c| c.0 == id);
    tally.crashes += p
        .contacts()
        .iter()
        .filter(|c| c.started && (is_car(c.a) || is_car(c.b)))
        .count() as u64;
}

fn exit(
    mut c: Commands,
    cfg: Res<Cfg>,
    q: Query<(Entity, &Car, Option<&RigidBodyComponent>)>,
    mut tally: ResMut<Tally>,
) {
    // Despawn order doesn't matter (ids are never reused); the count does.
    for (e, car, rb) in &q {
        if car.s > cfg.0.length {
            tally.exited += 1;
            match rb {
                Some(rb) => c.despawn_body(e, rb.handle),
                None => c.entity(e).despawn(),
            }
        }
    }
}

fn gauges(m: Res<SimMetrics>, q: Query<&Car>, tally: Res<Tally>) {
    let mut v: Vec<f32> = q.iter().map(|c| c.v).collect();
    v.sort_by(f32::total_cmp); // sum in a fixed order
    let n = v.len().max(1) as f64;
    m.0.gauge(AVG_SPEED, v.iter().map(|&x| x as f64).sum::<f64>() / n);
    m.0.gauge(EXITED, tally.exited as f64);
}

/// Draws in `SimId` order: query order follows entity layout, which a snapshot
/// restore changes, and the viewer's diff compares commands by position.
fn draw(
    mut d: ResMut<Draw>,
    cfg: Res<Cfg>,
    sig: Res<Signal>,
    cars: Query<(&SimId, &Car)>,
    debris: Query<(&SimId, &BodyPose), With<Debris>>,
) {
    let lanes = cfg.0.lanes as f32 * LANE_W;
    let stop = if sig.red { Color::RED } else { Color::GREEN };
    d.0.line(
        Vec2::new(cfg.0.light_at, -2.0),
        Vec2::new(cfg.0.light_at, lanes - 2.0),
        stop,
    );
    let mut cars: Vec<_> = cars.iter().collect();
    cars.sort_unstable_by_key(|(id, _)| **id);
    for (_, c) in cars {
        let y = c.lane as f32 * LANE_W;
        d.0.aabb(
            Vec2::new(c.s - CAR_LEN / 2.0, y - 0.9),
            Vec2::new(c.s + CAR_LEN / 2.0, y + 0.9),
            Color::BLUE,
        );
    }
    let mut debris: Vec<_> = debris.iter().collect();
    debris.sort_unstable_by_key(|(id, _)| **id);
    for (_, p) in debris {
        d.0.circle(Vec2::new(p.pos[0], p.pos[1]), 1.0, Color::YELLOW);
    }
}

/// Bot: rush-hour bursts every few seconds.
pub fn rush_bot(tick: u64, _player: u8, seed: Seed) -> Input {
    let mut s = Stream::new(seed, domain("traffic.bot"), 0, tick / 30);
    Input {
        burst: s.next_u32().is_multiple_of(4) && tick % 30 < 3,
    }
}

#[cfg(test)]
mod tests;
