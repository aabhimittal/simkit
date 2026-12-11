//! Deliberately broken: once the "market" opens, prices are updated by
//! iterating a `std::collections::HashMap`, whose order depends on a per-instance
//! random seed. Two runs of the same binary diverge at the tick the market opens.
//!
//! `simkit bisect` names the exact tick and the subsystem ("market"); the shared
//! clippy.toml would have rejected the HashMap — this crate opts out on purpose.

#![allow(clippy::disallowed_types)]

use serde::{Deserialize, Serialize};
use simkit_core::{Color, PlayerInputs, Seed, Simulation, StableHasher, StateHash, StepCtx};
use simkit_hash::hash_of;
use simkit_math::Vec2;
use simkit_rng::{SPAWN, Stream};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub traders: u32,
    pub market_opens_at: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            traders: 200,
            market_opens_at: 1_200,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Event {
    OpenMarket,
}

pub struct Market {
    walkers: Vec<Vec2>,
    opens_at: u64,
    open: bool,
    price: f64,
    balances: HashMap<u32, f64>, // BUG: iteration order is random per instance
}

impl Simulation for Market {
    type Config = Config;
    type Input = ();
    type Event = Event;

    fn new(cfg: &Config, seed: Seed) -> Self {
        let walkers = (0..cfg.traders)
            .map(|i| {
                let mut s = Stream::new(seed, SPAWN, i as u64, 0);
                Vec2::new(s.f32_01(), s.f32_01())
            })
            .collect();
        Self {
            walkers,
            opens_at: cfg.market_opens_at,
            open: false,
            price: 1.0,
            balances: (0..cfg.traders).map(|i| (i, 100.0 + i as f64)).collect(),
        }
    }

    fn step(&mut self, ctx: &mut StepCtx<Event>, _: &PlayerInputs<()>) {
        if ctx.tick.0 == 0 {
            // Opening time comes from config; the market itself is an event.
            ctx.events.schedule(self.opens_at, Event::OpenMarket);
        }
        for (i, w) in self.walkers.iter_mut().enumerate() {
            let mut s = Stream::new(ctx.seed, SPAWN, i as u64, ctx.tick.0 + 1);
            *w += Vec2::new(s.f32_01() - 0.5, s.f32_01() - 0.5) * 0.01;
        }
        if self.open {
            // Order-dependent float recurrence: different order, different bits.
            for bal in self.balances.values_mut() {
                self.price = self.price * 0.999 + *bal * 1e-5;
                *bal += self.price * 0.01;
            }
        }
        // Colour = hash of the trader's balance bits, so a 1-ulp divergence is visible
        // in `simkit view --diff`.
        for (i, w) in self.walkers.iter().enumerate() {
            let h = hash_of(&self.balances[&(i as u32)]).to_le_bytes();
            ctx.draw.circle(*w, 0.006, Color([h[0], h[1], h[2], 255]));
        }
    }

    fn handle_event(&mut self, _: &mut StepCtx<Event>, ev: Event) {
        match ev {
            Event::OpenMarket => self.open = true,
        }
    }

    fn state_hash(&self, h: &mut StableHasher) {
        self.walkers.hash_state(h);
        self.open.hash_state(h);
        self.price.hash_state(h);
        self.sorted_balances().hash_state(h); // hashing is correct; the logic is not
    }

    fn subsystem_hashes(&self) -> Vec<(&'static str, u64)> {
        vec![
            ("walkers", hash_of(&self.walkers)),
            ("market", hash_of(&(self.price, self.sorted_balances()))),
        ]
    }
}

impl Market {
    fn sorted_balances(&self) -> BTreeMap<u32, f64> {
        self.balances.iter().map(|(k, v)| (*k, *v)).collect()
    }
}

impl simkit_core::Snapshot for Market {
    fn save(&self, out: &mut Vec<u8>) {
        out.extend(
            postcard::to_allocvec(&(&self.walkers, self.open, self.price, self.sorted_balances()))
                .expect("serialise"),
        );
    }
    fn load(&mut self, b: &[u8]) -> Result<(), simkit_core::SnapshotError> {
        let (w, o, p, bal): (Vec<Vec2>, bool, f64, BTreeMap<u32, f64>) =
            postcard::from_bytes(b).map_err(|e| simkit_core::SnapshotError(e.to_string()))?;
        (self.walkers, self.open, self.price, self.balances) = (w, o, p, bal.into_iter().collect());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simkit_replay::{DivergenceKind, Player, RecordOptions, Recorder, Replay, bisect};

    #[test]
    fn bisect_finds_the_market_bug() {
        let cfg = Config::default();
        let opts = RecordOptions {
            sim_name: "nondeterministic".into(),
            players: 1,
            ..Default::default()
        };
        let mut rec =
            Recorder::<Market, Vec<u8>>::new(Vec::new(), &cfg, Seed(1), &opts, None).unwrap();
        let mut r = simkit_core::Runner::<Market>::new(&cfg, Seed(1));
        for _ in 0..1_500 {
            r.step_confirmed(&[()]);
            rec.record(&[()], &r).unwrap();
        }
        let bytes = rec.finish(&r).unwrap();
        let p = Player::<Market>::new(Replay::from_bytes(&bytes).unwrap()).unwrap();
        let d = bisect(&p).unwrap().expect("must diverge");
        assert_eq!(d.kind, DivergenceKind::SelfNondeterminism);
        assert_eq!(d.exact_tick, Some(1_201));
        assert_eq!(
            d.subsystems
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>(),
            vec!["market"]
        );
    }
}
