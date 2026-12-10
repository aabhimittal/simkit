//! Browser demo bindings. Plain C-ABI exports (no wasm-bindgen): JS reads the
//! returned pointers straight out of linear memory.
//!
//! * twin: two boids runs from one seed, hashed every tick. Flipping one bit in
//!   run B is caught by the hash on that tick, long before anyone can see it.
//! * net: two rollback peers of `net_arena` over a simulated lossy link, stepped
//!   one 60 Hz frame per call in virtual time.

use boids::{Boids, Config as BoidsConfig, wander_bot};
use net_arena::{Arena, Config as ArenaConfig, Input, chaser_bot};
use simkit_core::{InputStatus, Runner, Seed};
use simkit_net::{
    LinkConfig, LinkSim, MemHub, MemTransport, RollbackSession, SessionConfig, Transport,
};
use std::cell::RefCell;

pub struct Twin {
    pub a: Runner<Boids>,
    pub b: Runner<Boids>,
    seed: Seed,
    pub flipped_at: Option<u64>,
    /// First tick whose post-step hashes differ, and the first differing subsystem.
    pub diverged: Option<(u64, String)>,
    /// First tick where some boid is ≥ 1 world unit apart between the runs.
    pub visible_at: Option<u64>,
    pub max_drift: f32,
}

impl Twin {
    pub fn new(seed: u64, agents: u32) -> Self {
        let cfg = BoidsConfig {
            agents,
            gust_every: 0,
            ..BoidsConfig::default()
        };
        Self {
            a: Runner::new(&cfg, Seed(seed)),
            b: Runner::new(&cfg, Seed(seed)),
            seed: Seed(seed),
            flipped_at: None,
            diverged: None,
            visible_at: None,
            max_drift: 0.0,
        }
    }

    pub fn step(&mut self) {
        let i = [wander_bot(self.a.tick.0, 0, self.seed)];
        self.a.step(&i, &[InputStatus::Confirmed]);
        self.b.step(&i, &[InputStatus::Confirmed]);
        self.check();
    }

    /// Compare the runs after `tick` steps. Ticks below are step counts.
    fn check(&mut self) {
        let t = self.a.tick.0;
        if self.diverged.is_none() && self.a.state_hash() != self.b.state_hash() {
            let sub = self
                .a
                .subsystem_hashes()
                .into_iter()
                .zip(self.b.subsystem_hashes())
                .find(|(x, y)| x.1 != y.1)
                .map_or_else(|| "?".into(), |(x, _)| x.0);
            self.diverged = Some((t, sub));
        }
        let d2 = self
            .a
            .sim
            .boids
            .iter()
            .zip(&self.b.sim.boids)
            .map(|(p, q)| {
                let (dx, dy) = (p.pos.x - q.pos.x, p.pos.y - q.pos.y);
                dx * dx + dy * dy
            })
            .fold(0.0f32, |m, d| if d > m { d } else { m });
        self.max_drift = d2.sqrt();
        if self.visible_at.is_none() && self.max_drift >= 1.0 {
            self.visible_at = Some(t);
        }
    }

    /// Flip the lowest mantissa bit of one boid's x position in run B only.
    /// (A velocity bit can be rounded away by the next add; a position bit sticks.)
    pub fn flip(&mut self) {
        if self.flipped_at.is_none() {
            let x = &mut self.b.sim.boids[0].pos.x;
            *x = f32::from_bits(x.to_bits() ^ 1);
            self.flipped_at = Some(self.b.tick.0);
            self.check();
        }
    }

    fn status(&self) -> String {
        serde_json::json!({
            "tick": self.a.tick.0,
            "hashA": format!("{:016x}", self.a.state_hash()),
            "hashB": format!("{:016x}", self.b.state_hash()),
            "flippedAt": self.flipped_at,
            "divergedAt": self.diverged.as_ref().map(|d| d.0),
            "subsystem": self.diverged.as_ref().map(|d| d.1.clone()),
            "visibleAt": self.visible_at,
            "drift": self.max_drift,
        })
        .to_string()
    }
}

type Peer = RollbackSession<Arena, LinkSim<MemTransport>>;

pub struct Net {
    pub peers: Vec<Peer>,
    seed: Seed,
    pub frame: u64,
    delay: u64,
    /// Ticks re-simulated by each peer in the last frame.
    pub last_resim: [u64; 2],
}

impl Net {
    pub fn new(seed: u64, link: LinkConfig, delay: u64) -> Self {
        let hub = MemHub::default();
        let peers = (0..2u8)
            .map(|p| {
                let cfg = SessionConfig {
                    players: 2,
                    local: p,
                    input_delay: delay,
                    ..SessionConfig::default()
                };
                let t = LinkSim::new(hub.transport(p), link, Seed(seed), p);
                RollbackSession::new(&ArenaConfig::default(), Seed(seed), cfg, t)
            })
            .collect();
        Self {
            peers,
            seed: Seed(seed),
            frame: 0,
            delay,
            last_resim: [0; 2],
        }
    }

    /// One 60 Hz frame for both peers. Peer 0 is the human, peer 1 a bot.
    pub fn frame(&mut self, human: Input) {
        let now_us = self.frame * 1_000_000 / 60;
        for (p, s) in self.peers.iter_mut().enumerate() {
            s.transport_mut().set_now(now_us);
            let before = s.stats().resimulated_ticks;
            let i = if p == 0 {
                human
            } else {
                chaser_bot(s.runner.tick.0 + self.delay, 1, self.seed)
            };
            s.advance(i);
            self.last_resim[p] = s.stats().resimulated_ticks - before;
        }
        self.frame += 1;
    }

    /// Peer 1 corrupts a score a few ticks from now; the next checksum exchange catches it.
    pub fn desync(&mut self) {
        let s = &mut self.peers[1];
        let at = s.runner.tick.0 + 5;
        s.runner.sim.set_desync_at(Some(at));
    }

    fn status(&self) -> String {
        let peers: Vec<_> = self
            .peers
            .iter()
            .zip(self.last_resim)
            .map(|(s, r)| {
                serde_json::json!({
                    "tick": s.runner.tick.0,
                    "confirmed": s.confirmed_tick(),
                    "resim": r,
                    "stats": s.stats(),
                })
            })
            .collect();
        serde_json::json!({ "frame": self.frame, "peers": peers }).to_string()
    }

    /// `[ships × (active, x, y, hp, score)] ++ [bullet count, bullets × (x, y, owner)]`.
    fn scene(&self, p: usize, out: &mut Vec<f32>) {
        let sim = &self.peers[p].runner.sim;
        out.clear();
        for s in &sim.ships {
            out.extend([
                s.active as u8 as f32,
                s.pos[0].to_num(),
                s.pos[1].to_num(),
                s.hp as f32,
                s.score as f32,
            ]);
        }
        out.push(sim.bullets.len() as f32);
        for b in &sim.bullets {
            out.extend([b.pos[0].to_num(), b.pos[1].to_num(), b.owner as f32]);
        }
    }
}

thread_local! {
    static TWIN: RefCell<Twin> = RefCell::new(Twin::new(42, 600));
    static NET: RefCell<Net> = RefCell::new(Net::new(7, LinkConfig::default(), 2));
    static TEXT: RefCell<String> = const { RefCell::new(String::new()) };
    static FLOATS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

// Pointers returned below stay valid until the next call that writes the same buffer.
fn text(s: String) -> *const u8 {
    TEXT.with_borrow_mut(|t| {
        *t = s;
        t.as_ptr()
    })
}
fn floats(f: impl FnOnce(&mut Vec<f32>)) -> *const f32 {
    FLOATS.with_borrow_mut(|v| {
        f(v);
        v.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn text_len() -> usize {
    TEXT.with_borrow(|t| t.len())
}
#[unsafe(no_mangle)]
pub extern "C" fn floats_len() -> usize {
    FLOATS.with_borrow(|v| v.len())
}

#[unsafe(no_mangle)]
pub extern "C" fn twin_reset(seed: u32, agents: u32) {
    TWIN.set(Twin::new(seed as u64, agents.clamp(10, 3000)));
}
#[unsafe(no_mangle)]
pub extern "C" fn twin_step(n: u32) {
    TWIN.with_borrow_mut(|t| (0..n).for_each(|_| t.step()));
}
#[unsafe(no_mangle)]
pub extern "C" fn twin_flip() {
    TWIN.with_borrow_mut(Twin::flip);
}
#[unsafe(no_mangle)]
pub extern "C" fn twin_status() -> *const u8 {
    text(TWIN.with_borrow(Twin::status))
}
/// `[ax, ay, bx, by]` per boid, in world units.
#[unsafe(no_mangle)]
pub extern "C" fn twin_positions() -> *const f32 {
    TWIN.with_borrow(|t| {
        floats(|v| {
            v.clear();
            for (p, q) in t.a.sim.boids.iter().zip(&t.b.sim.boids) {
                v.extend([p.pos.x, p.pos.y, q.pos.x, q.pos.y]);
            }
        })
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn twin_world() -> f32 {
    BoidsConfig::default().world
}

#[unsafe(no_mangle)]
pub extern "C" fn net_reset(seed: u32, latency_ms: f64, jitter_ms: f64, loss: f64, delay: u32) {
    let link = LinkConfig {
        latency_ms: latency_ms.clamp(0.0, 500.0),
        jitter_ms: jitter_ms.clamp(0.0, 200.0),
        loss: loss.clamp(0.0, 0.5),
        ..LinkConfig::default()
    };
    NET.set(Net::new(seed as u64, link, delay.min(8) as u64));
}
#[unsafe(no_mangle)]
pub extern "C" fn net_frame(dx: i32, dy: i32, fire: i32) {
    let i = Input {
        dx: dx.clamp(-1, 1) as i8,
        dy: dy.clamp(-1, 1) as i8,
        fire: fire != 0,
    };
    NET.with_borrow_mut(|n| n.frame(i));
}
#[unsafe(no_mangle)]
pub extern "C" fn net_desync() {
    NET.with_borrow_mut(Net::desync);
}
#[unsafe(no_mangle)]
pub extern "C" fn net_status() -> *const u8 {
    text(NET.with_borrow(Net::status))
}
#[unsafe(no_mangle)]
pub extern "C" fn net_scene(peer: u32) -> *const f32 {
    NET.with_borrow(|n| floats(|v| n.scene(peer.min(1) as usize, v)))
}
#[unsafe(no_mangle)]
pub extern "C" fn net_arena_size() -> f32 {
    ArenaConfig::default().arena as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The page shows this hash at tick 600 (seed 42, 600 agents): the browser's
    /// wasm build must land on the same bits as native.
    #[test]
    fn native_matches_the_browser() {
        let mut t = Twin::new(42, 600);
        (0..600).for_each(|_| t.step());
        assert_eq!(format!("{:016x}", t.a.state_hash()), WASM_HASH_AT_600);
    }
    const WASM_HASH_AT_600: &str = "a5e03ec9b239e39f";

    #[test]
    fn hash_catches_a_flipped_bit_on_the_same_tick() {
        let mut t = Twin::new(42, 300);
        (0..100).for_each(|_| t.step());
        assert_eq!(t.diverged, None);
        t.flip();
        assert_eq!(t.diverged, Some((100, "boids.pos".into())));
        assert!(t.max_drift < 1e-3, "invisible when caught");
        while t.visible_at.is_none() && t.a.tick.0 < 3000 {
            t.step();
        }
        let seen = t.visible_at.expect("chaos makes it visible eventually");
        eprintln!("caught at 100, visible at {seen}");
        assert!(seen > 100);
    }

    #[test]
    fn rollback_peers_agree_then_catch_an_injected_desync() {
        let link = LinkConfig::parse("80ms,15ms,2%").unwrap();
        let mut n = Net::new(7, link, 2);
        for f in 0..600 {
            n.frame(Input {
                dx: (f / 40 % 3) as i8 - 1,
                dy: 1,
                fire: f % 7 == 0,
            });
        }
        for s in &n.peers {
            assert_eq!(s.stats().desync, None);
            assert!(s.stats().checksums_matched > 5);
        }
        assert!(n.peers.iter().any(|s| s.stats().rollbacks > 0));
        n.desync();
        (0..300).for_each(|_| n.frame(Input::default()));
        assert!(n.peers.iter().any(|s| s.stats().desync.is_some()));
    }
}
