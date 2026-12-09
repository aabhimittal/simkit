//! Reference sim: flocking. Exercises RNG streams, ordered parallelism,
//! deterministic math, events, exact metrics, snapshots and input migration.

use serde::{Deserialize, Serialize};
use simkit_core::par::{DEFAULT_CHUNK, par_map_ordered, par_sum_f32};
use simkit_core::{
    Color, PlayerInputs, Seed, Simulation, Snapshot, SnapshotError, StableHasher, StateHash,
    StepCtx,
};
use simkit_hash::hash_of;
use simkit_math::Vec2;
use simkit_metrics::{MetricId, SpanId, metric_id, span_id};
use simkit_rng::{Domain, Stream, dist, domain};

const WANDER: Domain = domain("boids.wander");
const GUST: Domain = domain("boids.gust");
static GRID: SpanId = span_id!("boids.grid");
static STEER: SpanId = span_id!("boids.steer");
static AVG_SPEED: MetricId = metric_id!("avg_speed");
static NEIGHBOR_CHECKS: MetricId = metric_id!("neighbor_checks");

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub agents: u32,
    pub world: f32,
    pub radius: f32,
    pub max_speed: f32,
    pub separation: f32,
    pub alignment: f32,
    pub cohesion: f32,
    pub wander: f32,
    /// A gust is scheduled every this many ticks (0 = never).
    pub gust_every: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            agents: 5_000,
            world: 1_000.0,
            radius: 20.0,
            max_speed: 4.0,
            separation: 0.08,
            alignment: 0.05,
            cohesion: 0.005,
            wander: 0.3,
            gust_every: 600,
        }
    }
}

pub mod legacy {
    //! Frozen forever: replays recorded before the attractor had a position.
    use serde::{Deserialize, Serialize};
    #[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
    pub struct InputV1 {
        pub attract: bool,
    }
}

/// Player 0 can pull the flock toward a point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Input {
    pub attract: bool,
    pub x: i16,
    pub y: i16,
}

impl From<legacy::InputV1> for Input {
    fn from(v: legacy::InputV1) -> Self {
        Input {
            attract: v.attract,
            x: 0,
            y: 0,
        } // V1 always attracted to the origin
    }
}
simkit_replay::register_migrations! { Input, 1 => legacy::InputV1 }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Event {
    /// Push every boid along `angle` until tick `until`.
    Gust {
        angle: f32,
        strength: f32,
        until: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, simkit_hash::StateHash)]
pub struct Boid {
    pub id: u32,
    pub pos: Vec2,
    pub vel: Vec2,
}

#[derive(Clone, Debug, Serialize, Deserialize, simkit_hash::StateHash)]
struct Gust {
    force: Vec2,
    until: u64,
}

pub struct Boids {
    cfg: Config,
    pub boids: Vec<Boid>,
    gust: Option<Gust>,
    // Derived per tick, never hashed or snapshotted.
    cells: usize,
    cell_start: Vec<u32>,
    cell_items: Vec<u32>,
}

impl Boids {
    fn cell_of(&self, p: Vec2) -> (usize, usize) {
        let c = |v: f32| ((v / self.cfg.radius) as usize).min(self.cells - 1);
        (c(p.x), c(p.y))
    }

    /// Counting sort into a uniform grid; bucket order = id order, so deterministic.
    fn build_grid(&mut self) {
        let n = self.cells * self.cells;
        self.cell_start.clear();
        self.cell_start.resize(n + 1, 0);
        let idx: Vec<usize> = self
            .boids
            .iter()
            .map(|b| {
                let (x, y) = self.cell_of(b.pos);
                y * self.cells + x
            })
            .collect();
        for &i in &idx {
            self.cell_start[i + 1] += 1;
        }
        for i in 0..n {
            self.cell_start[i + 1] += self.cell_start[i];
        }
        let mut fill = self.cell_start.clone();
        self.cell_items.resize(self.boids.len(), 0);
        for (b, &i) in idx.iter().enumerate() {
            self.cell_items[fill[i] as usize] = b as u32;
            fill[i] += 1;
        }
    }

    /// Shortest delta on the torus.
    fn wrap_delta(&self, mut d: Vec2) -> Vec2 {
        let (w, h) = (self.cfg.world, self.cfg.world * 0.5);
        if d.x > h {
            d.x -= w
        } else if d.x < -h {
            d.x += w
        }
        if d.y > h {
            d.y -= w
        } else if d.y < -h {
            d.y += w
        }
        d
    }

    fn steer(&self, b: &Boid, seed: Seed, tick: u64, target: Option<Vec2>) -> (Vec2, u32) {
        let c = &self.cfg;
        let (cx, cy) = self.cell_of(b.pos);
        let (mut sep, mut ali, mut coh, mut n, mut checks) =
            (Vec2::ZERO, Vec2::ZERO, Vec2::ZERO, 0u32, 0u32);
        for dy in [self.cells - 1, 0, 1] {
            for dx in [self.cells - 1, 0, 1] {
                let cell = ((cy + dy) % self.cells) * self.cells + (cx + dx) % self.cells;
                let (s, e) = (
                    self.cell_start[cell] as usize,
                    self.cell_start[cell + 1] as usize,
                );
                for &j in &self.cell_items[s..e] {
                    let o = &self.boids[j as usize];
                    checks += 1;
                    if o.id == b.id {
                        continue;
                    }
                    let d = self.wrap_delta(o.pos - b.pos);
                    let d2 = d.length_sq();
                    if d2 < c.radius * c.radius && d2 > 0.0 {
                        sep -= d / d2;
                        ali += o.vel;
                        coh += d;
                        n += 1;
                    }
                }
            }
        }
        let mut v = b.vel;
        if n > 0 {
            let inv = 1.0 / n as f32;
            v += sep * c.separation * c.radius
                + (ali * inv - b.vel) * c.alignment
                + coh * inv * c.cohesion;
        }
        let mut s = Stream::new(seed, WANDER, b.id as u64, tick);
        v += Vec2::from_angle(dist::uniform_f32(&mut s, 0.0, core::f32::consts::TAU)) * c.wander;
        if let Some(t) = target {
            v += self.wrap_delta(t - b.pos).normalize_or_zero() * 0.2;
        }
        if let Some(g) = &self.gust {
            v += g.force;
        }
        (v.clamp_length(c.max_speed), checks)
    }
}

impl Simulation for Boids {
    type Config = Config;
    type Input = Input;
    type Event = Event;

    fn validate_config(cfg: &Config) -> Result<(), String> {
        let ok = cfg.agents <= 1_000_000
            && cfg.world.is_finite()
            && cfg.radius > 0.0
            && cfg.world / cfg.radius <= 4096.0; // grid is cells², keep it ≤ 16M
        ok.then_some(())
            .ok_or_else(|| format!("boids config out of range: {cfg:?}"))
    }

    fn new(cfg: &Config, seed: Seed) -> Self {
        simkit_math::assert_no_ftz();
        let boids = (0..cfg.agents)
            .map(|id| {
                let mut s = Stream::new(seed, simkit_rng::SPAWN, id as u64, 0);
                let pos = Vec2::new(s.f32_01() * cfg.world, s.f32_01() * cfg.world);
                let vel =
                    Vec2::from_angle(s.f32_01() * core::f32::consts::TAU) * (cfg.max_speed * 0.5);
                Boid { id, pos, vel }
            })
            .collect();
        let cells = ((cfg.world / cfg.radius) as usize).max(3);
        Self {
            cfg: cfg.clone(),
            boids,
            gust: None,
            cells,
            cell_start: vec![],
            cell_items: vec![],
        }
    }

    fn step(&mut self, ctx: &mut StepCtx<Event>, inputs: &PlayerInputs<Input>) {
        let t = ctx.tick.0;
        if self.cfg.gust_every > 0 && t.is_multiple_of(self.cfg.gust_every) {
            let mut s = Stream::new(ctx.seed, GUST, 0, t);
            let at = t + dist::below_u64(&mut s, self.cfg.gust_every.max(2) / 2);
            let ev = Event::Gust {
                angle: dist::uniform_f32(&mut s, 0.0, core::f32::consts::TAU),
                strength: dist::uniform_f32(&mut s, 0.2, 1.0),
                until: at + 60,
            };
            ctx.events.schedule(at, ev);
        }
        if self.gust.as_ref().is_some_and(|g| t >= g.until) {
            self.gust = None;
        }
        {
            let _g = ctx.metrics.span(GRID);
            self.build_grid();
        }
        let target = inputs
            .inputs
            .first()
            .filter(|i| i.attract)
            .map(|i| Vec2::new(i.x as f32, i.y as f32));
        let steered = {
            let _g = ctx.metrics.span(STEER);
            let seed = ctx.seed;
            par_map_ordered(&self.boids, DEFAULT_CHUNK, |b| {
                self.steer(b, seed, t, target)
            })
        };
        let w = self.cfg.world;
        let mut checks = 0u64;
        for (b, (v, c)) in self.boids.iter_mut().zip(steered) {
            b.vel = v;
            b.pos = Vec2::new((b.pos.x + v.x).rem_euclid(w), (b.pos.y + v.y).rem_euclid(w));
            checks += c as u64;
            ctx.draw.circle(b.pos, 1.5, Color::GREEN);
        }
        let speeds: Vec<f32> = self.boids.iter().map(|b| b.vel.length()).collect();
        ctx.metrics.gauge(
            AVG_SPEED,
            (par_sum_f32(&speeds, DEFAULT_CHUNK) / speeds.len().max(1) as f32) as f64,
        );
        ctx.metrics.counter(NEIGHBOR_CHECKS, checks as f64);
    }

    fn handle_event(&mut self, _: &mut StepCtx<Event>, ev: Event) {
        let Event::Gust {
            angle,
            strength,
            until,
        } = ev;
        self.gust = Some(Gust {
            force: Vec2::from_angle(angle) * strength,
            until,
        });
    }

    fn state_hash(&self, h: &mut StableHasher) {
        self.boids.hash_state(h);
        self.gust.hash_state(h);
    }

    fn subsystem_hashes(&self) -> Vec<(&'static str, u64)> {
        let pos: Vec<Vec2> = self.boids.iter().map(|b| b.pos).collect();
        let vel: Vec<Vec2> = self.boids.iter().map(|b| b.vel).collect();
        vec![
            ("boids.pos", hash_of(&pos)),
            ("boids.vel", hash_of(&vel)),
            ("gust", hash_of(&self.gust)),
        ]
    }
}

impl Snapshot for Boids {
    fn save(&self, out: &mut Vec<u8>) {
        out.extend(postcard::to_allocvec(&(&self.boids, &self.gust)).expect("serialise"));
    }
    fn load(&mut self, bytes: &[u8]) -> Result<(), SnapshotError> {
        (self.boids, self.gust) =
            postcard::from_bytes(bytes).map_err(|e| SnapshotError(e.to_string()))?;
        Ok(())
    }
}

/// Scripted bot: every 300 ticks toggle attraction toward a random point.
pub fn wander_bot(tick: u64, _player: u8, seed: Seed) -> Input {
    let phase = tick / 300;
    let mut s = Stream::new(seed, domain("boids.bot"), 0, phase);
    Input {
        attract: phase % 2 == 1,
        x: dist::range_i64(&mut s, 0, 1000) as i16,
        y: dist::range_i64(&mut s, 0, 1000) as i16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simkit_core::{Runner, par::with_threads};

    #[test]
    fn hostile_configs_are_rejected() {
        assert!(Boids::validate_config(&Config::default()).is_ok());
        for bad in [
            Config {
                radius: 0.0,
                ..Config::default()
            },
            Config {
                radius: f32::NAN,
                ..Config::default()
            },
            Config {
                world: f32::INFINITY,
                ..Config::default()
            },
            Config {
                agents: u32::MAX,
                ..Config::default()
            },
        ] {
            assert!(Boids::validate_config(&bad).is_err(), "{bad:?}");
        }
    }

    fn small() -> Config {
        Config {
            agents: 600,
            world: 300.0,
            gust_every: 100,
            ..Config::default()
        }
    }

    fn run(threads: usize, ticks: u64) -> u64 {
        with_threads(threads, || {
            let mut r = Runner::<Boids>::new(&small(), Seed(42));
            for t in 0..ticks {
                r.step_confirmed(&[wander_bot(t, 0, Seed(42))]);
            }
            r.state_hash()
        })
    }

    #[test]
    fn thread_count_invariant() {
        let h = run(1, 400);
        assert_eq!(run(4, 400), h);
        assert_eq!(run(16, 400), h);
    }

    #[test]
    fn snapshot_restore_resimulates_identically() {
        // Sync-test style: snapshot, run N, restore, run N again with same inputs.
        let mut r = Runner::<Boids>::new(&small(), Seed(3));
        let mut snap = Vec::new();
        for t in 0..250 {
            if t == 150 {
                r.save(&mut snap);
            }
            r.step_confirmed(&[wander_bot(t, 0, Seed(3))]);
        }
        let expected = r.state_hash();
        r.load(&snap).unwrap();
        for t in 150..250 {
            r.step_confirmed(&[wander_bot(t, 0, Seed(3))]);
        }
        assert_eq!(r.state_hash(), expected);
    }

    #[test]
    fn exact_metrics_are_emitted() {
        let mut r = Runner::<Boids>::new(&small(), Seed(1));
        r.step_confirmed(&[Input::default()]);
        let t = r.metrics.exact_totals();
        assert!(t["avg_speed"] > 0.0 && t["neighbor_checks"] > 600.0);
    }

    #[test]
    fn v1_inputs_migrate() {
        use simkit_replay::VersionedInput;
        assert_eq!(<Input as VersionedInput>::SCHEMA_VERSION, 2);
        assert_eq!(
            Input::from(legacy::InputV1 { attract: true }),
            Input {
                attract: true,
                x: 0,
                y: 0
            }
        );
    }
}
