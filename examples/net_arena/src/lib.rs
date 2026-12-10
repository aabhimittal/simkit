//! Reference netcode sim: up to four ships shooting each other. All state is
//! fixed-point (`Fx`), so it is independent of float semantics (spec §16.4).
//! Small state + cheap step = rollback-friendly (spec §15.9).

use serde::{Deserialize, Serialize};
use simkit_core::{
    InputStatus, PlayerInputs, Seed, Simulation, Snapshot, SnapshotError, StableHasher, StateHash,
    StepCtx,
};
use simkit_hash::hash_of;
use simkit_math::Fx;
use simkit_rng::{SPAWN, Stream, dist, domain};

pub const MAX_PLAYERS: usize = 4;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Half-width of the square arena.
    pub arena: i32,
    /// Desync demo: corrupt ship 0's score at this tick on *this* peer only.
    pub desync_at: Option<u64>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            arena: 200,
            desync_at: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Input {
    /// -1, 0 or 1 on each axis.
    pub dx: i8,
    pub dy: i8,
    pub fire: bool,
}
impl simkit_replay::VersionedInput for Input {}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, simkit_hash::StateHash)]
pub struct Ship {
    pub active: bool,
    pub pos: [Fx; 2],
    pub vel: [Fx; 2],
    pub aim: [i8; 2],
    pub hp: i32,
    pub score: u32,
    pub cooldown: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, simkit_hash::StateHash)]
pub struct Bullet {
    pub owner: u8,
    pub pos: [Fx; 2],
    pub vel: [Fx; 2],
    pub ttl: u16,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Arena {
    cfg: Config,
    pub ships: Vec<Ship>,
    pub bullets: Vec<Bullet>,
}

fn fx(v: f64) -> Fx {
    Fx::from_num(v)
}

impl Arena {
    /// Demo hook: schedule (or cancel) the desync bug on this peer mid-session.
    /// Config is not snapshotted, so rollbacks keep it.
    pub fn set_desync_at(&mut self, tick: Option<u64>) {
        self.cfg.desync_at = tick;
    }

    fn spawn_point(&self, seed: Seed, p: usize, tick: u64) -> [Fx; 2] {
        let mut s = Stream::new(seed, SPAWN, p as u64, tick);
        let a = self.cfg.arena as i64;
        [
            Fx::from_num(dist::range_i64(&mut s, -a, a + 1)),
            Fx::from_num(dist::range_i64(&mut s, -a, a + 1)),
        ]
    }
}

impl Simulation for Arena {
    type Config = Config;
    type Input = Input;
    type Event = ();

    fn new(cfg: &Config, seed: Seed) -> Self {
        let mut a = Self {
            cfg: cfg.clone(),
            ships: vec![],
            bullets: vec![],
        };
        a.ships = (0..MAX_PLAYERS)
            .map(|p| Ship {
                active: false,
                pos: a.spawn_point(seed, p, 0),
                vel: [Fx::ZERO; 2],
                aim: [1, 0],
                hp: 3,
                score: 0,
                cooldown: 0,
            })
            .collect();
        a
    }

    fn step(&mut self, ctx: &mut StepCtx<()>, inp: &PlayerInputs<Input>) {
        let (acc, drag, speed, lim) = (fx(0.6), fx(0.9), fx(6.0), Fx::from_num(self.cfg.arena));
        for (p, ship) in self.ships.iter_mut().enumerate() {
            ship.active = p < inp.inputs.len();
            if !ship.active {
                continue;
            }
            let i = if inp.status[p] == InputStatus::Disconnected {
                Input::default()
            } else {
                inp.inputs[p]
            };
            let (dx, dy) = (i.dx.clamp(-1, 1), i.dy.clamp(-1, 1));
            if dx != 0 || dy != 0 {
                ship.aim = [dx, dy];
            }
            for (k, d) in [dx, dy].into_iter().enumerate() {
                ship.vel[k] = (ship.vel[k] + acc * Fx::from_num(d)) * drag;
                ship.pos[k] = (ship.pos[k] + ship.vel[k]).clamp(-lim, lim);
            }
            ship.cooldown = ship.cooldown.saturating_sub(1);
            if i.fire && ship.cooldown == 0 {
                ship.cooldown = 10;
                let vel = [
                    speed * Fx::from_num(ship.aim[0]),
                    speed * Fx::from_num(ship.aim[1]),
                ];
                self.bullets.push(Bullet {
                    owner: p as u8,
                    pos: ship.pos,
                    vel,
                    ttl: 90,
                });
            }
        }
        let (hit_r2, near) = (fx(64.0), fx(16.0));
        let mut hits = vec![];
        self.bullets.retain_mut(|b| {
            b.pos = [b.pos[0] + b.vel[0], b.pos[1] + b.vel[1]];
            b.ttl -= 1;
            let victim = self.ships.iter().enumerate().position(|(q, s)| {
                let (x, y) = (s.pos[0] - b.pos[0], s.pos[1] - b.pos[1]);
                // Box test first keeps x*x far from I32F32 overflow for any arena size.
                s.active
                    && q != b.owner as usize
                    && x.abs() < near
                    && y.abs() < near
                    && x * x + y * y < hit_r2
            });
            if let Some(v) = victim {
                hits.push((b.owner as usize, v));
            }
            victim.is_none() && b.ttl > 0 && b.pos[0].abs() <= lim && b.pos[1].abs() <= lim
        });
        for (owner, v) in hits {
            self.ships[owner].score += 1;
            self.ships[v].hp -= 1;
            if self.ships[v].hp <= 0 {
                let p = self.spawn_point(ctx.seed, v, ctx.tick.0);
                let s = &mut self.ships[v];
                (s.pos, s.vel, s.hp) = (p, [Fx::ZERO; 2], 3);
            }
        }
        if self.cfg.desync_at == Some(ctx.tick.0) {
            self.ships[0].score += 1; // persistent: a position nudge can heal at a wall
        }
    }

    fn handle_event(&mut self, _: &mut StepCtx<()>, _: ()) {}

    fn state_hash(&self, h: &mut StableHasher) {
        self.ships.hash_state(h);
        self.bullets.hash_state(h);
    }

    fn subsystem_hashes(&self) -> Vec<(&'static str, u64)> {
        vec![
            ("ships", hash_of(&self.ships)),
            ("bullets", hash_of(&self.bullets)),
        ]
    }
}

impl Snapshot for Arena {
    fn save(&self, out: &mut Vec<u8>) {
        out.extend(postcard::to_allocvec(&(&self.ships, &self.bullets)).expect("serialise"));
    }
    fn load(&mut self, b: &[u8]) -> Result<(), SnapshotError> {
        (self.ships, self.bullets) =
            postcard::from_bytes(b).map_err(|e| SnapshotError(e.to_string()))?;
        Ok(())
    }
}

/// Bot: new random heading every 15 ticks, fires 30% of ticks.
pub fn chaser_bot(tick: u64, player: u8, seed: Seed) -> Input {
    let mut s = Stream::new(seed, domain("arena.bot"), player as u64, tick / 15);
    let (dx, dy) = (
        dist::range_i64(&mut s, -1, 2) as i8,
        dist::range_i64(&mut s, -1, 2) as i8,
    );
    let mut f = Stream::new(seed, domain("arena.fire"), player as u64, tick);
    Input {
        dx,
        dy,
        fire: f.f32_01() < 0.3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_test_window_8() {
        let inputs = |t| (0..4).map(|p| chaser_bot(t, p, Seed(1))).collect();
        simkit_net::sync_test::<Arena>(&Config::default(), Seed(1), 1_200, 8, inputs).unwrap();
    }

    #[test]
    fn ships_fight() {
        let mut r = simkit_core::Runner::<Arena>::new(
            &Config {
                arena: 60,
                desync_at: None,
            },
            Seed(2),
        );
        for t in 0..3_000 {
            let i: Vec<Input> = (0..2).map(|p| chaser_bot(t, p, Seed(2))).collect();
            r.step_confirmed(&i);
        }
        assert!(r.sim.ships.iter().take(2).map(|s| s.score).sum::<u32>() > 0);
        assert!(!r.sim.ships[3].active);
    }
}
