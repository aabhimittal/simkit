//! Counter-based randomness (spec §5).
//!
//! `output = Philox(key, counter)` is a pure function. A draw is addressed by
//! *(seed, domain, entity, tick, draw index)*, so results do not depend on call
//! order, thread scheduling, or how many other entities exist.

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

pub mod dist;

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Seed(pub u64);

/// A purpose label. Draws in one domain never shift draws in another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Domain(pub u32);

/// Compile-time domain id: FNV-1a 32 of the name.
pub const fn domain(name: &str) -> Domain {
    let b = name.as_bytes();
    let mut h: u32 = 0x811c_9dc5;
    let mut i = 0;
    while i < b.len() {
        h ^= b[i] as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 1;
    }
    Domain(h)
}

pub const SPAWN: Domain = domain("spawn");
pub const IO_LATENCY: Domain = domain("io_latency");
pub const NET_LINK: Domain = domain("net_link");

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

#[inline(always)]
fn mulhilo(a: u32, b: u32) -> (u32, u32) {
    let p = (a as u64) * (b as u64);
    ((p >> 32) as u32, p as u32)
}

/// Philox4x32 with 10 rounds (Salmon et al., SC'11). Matches Random123.
#[inline]
pub fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for round in 0..10 {
        if round > 0 {
            key[0] = key[0].wrapping_add(W0);
            key[1] = key[1].wrapping_add(W1);
        }
        let (hi0, lo0) = mulhilo(M0, ctr[0]);
        let (hi1, lo1) = mulhilo(M1, ctr[2]);
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
    }
    ctr
}

/// SplitMix64 finaliser: a cheap, well-distributed 64-bit mixer.
#[inline]
pub const fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

static BLOCK_OVERFLOWS: AtomicU64 = AtomicU64::new(0);

/// Number of streams (process-wide) that exhausted 2³² blocks. Release builds
/// wrap instead of panicking; this counter makes that visible to metrics.
pub fn block_overflows() -> u64 {
    BLOCK_OVERFLOWS.load(Ordering::Relaxed)
}

/// One addressed sequence of draws.
#[derive(Clone, Debug)]
pub struct Stream {
    base: u64,
    key: [u32; 2],
    ctr: [u32; 4],
    buf: [u32; 4],
    idx: u8,
    block: u32,
}

impl Stream {
    /// `key = mix(seed, domain)`, `counter = (entity_lo, entity_hi, tick_lo, tick_hi)`.
    ///
    /// When a block of four words is used up, the block index is folded into the
    /// *key*, not the counter. Folding it into the counter's low word (the entity)
    /// would make entity `e`'s second block equal entity `e+1`'s first block.
    pub fn new(seed: Seed, domain: Domain, entity: u64, tick: u64) -> Self {
        let base = mix64(seed.0 ^ mix64(domain.0 as u64));
        Self {
            base,
            key: [base as u32, (base >> 32) as u32],
            ctr: [
                entity as u32,
                (entity >> 32) as u32,
                tick as u32,
                (tick >> 32) as u32,
            ],
            buf: [0; 4],
            idx: 4,
            block: 0,
        }
    }

    #[inline]
    fn refill(&mut self) {
        if self.block > 0 {
            let k = mix64(self.base ^ (self.block as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            self.key = [k as u32, (k >> 32) as u32];
        }
        self.buf = philox4x32_10(self.ctr, self.key);
        self.idx = 0;
        match self.block.checked_add(1) {
            Some(b) => self.block = b,
            None => {
                debug_assert!(false, "simkit-rng: stream exhausted 2^32 blocks");
                BLOCK_OVERFLOWS.fetch_add(1, Ordering::Relaxed);
                self.block = 0;
            }
        }
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.idx >= 4 {
            self.refill();
        }
        let v = self.buf[self.idx as usize];
        self.idx += 1;
        v
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let lo = self.next_u32() as u64;
        let hi = self.next_u32() as u64;
        (hi << 32) | lo
    }

    /// Top 24 bits → `[0, 1)`.
    #[inline]
    pub fn f32_01(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / (1u32 << 24) as f32)
    }

    /// Top 53 bits → `[0, 1)`.
    #[inline]
    pub fn f64_01(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    // Known-answer vectors from Random123's kat_vectors (philox4x32 10 rounds).
    #[test]
    fn philox_known_answers() {
        assert_eq!(
            philox4x32_10([0; 4], [0; 2]),
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
        );
        assert_eq!(
            philox4x32_10([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
        );
        assert_eq!(
            philox4x32_10(
                [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
                [0xa4093822, 0x299f31d0]
            ),
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
        );
    }

    #[test]
    fn domain_is_fnv1a() {
        assert_eq!(domain("").0, 0x811c9dc5);
        assert_eq!(domain("a").0, 0xe40c292c);
        assert_ne!(SPAWN, IO_LATENCY);
    }

    fn take(s: &mut Stream, n: usize) -> Vec<u32> {
        (0..n).map(|_| s.next_u32()).collect()
    }

    #[test]
    fn neighbouring_entities_never_share_blocks() {
        // Regression for the counter-folding collision described on Stream::new.
        let mut a = Stream::new(Seed(1), SPAWN, 7, 0);
        let mut b = Stream::new(Seed(1), SPAWN, 8, 0);
        let a8 = take(&mut a, 8);
        let b4 = take(&mut b, 4);
        assert_ne!(&a8[4..], &b4[..]);
    }

    #[test]
    fn floats_in_unit_interval() {
        let mut s = Stream::new(Seed(9), SPAWN, 0, 0);
        for _ in 0..10_000 {
            let f = s.f32_01();
            assert!((0.0..1.0).contains(&f));
            let d = s.f64_01();
            assert!((0.0..1.0).contains(&d));
        }
    }

    proptest! {
        // Draws for (A, t, d) do not change when other entities or domains draw.
        #[test]
        fn order_independent(seed: u64, a: u64, b: u64, t: u64, extra in 0usize..64) {
            let mut alone = Stream::new(Seed(seed), SPAWN, a, t);
            let expected = take(&mut alone, 16);

            let mut other = Stream::new(Seed(seed), SPAWN, b, t);
            let _ = take(&mut other, extra);
            let mut other_domain = Stream::new(Seed(seed), IO_LATENCY, a, t);
            let _ = take(&mut other_domain, extra);

            let mut again = Stream::new(Seed(seed), SPAWN, a, t);
            prop_assert_eq!(take(&mut again, 16), expected);
        }

        #[test]
        fn domains_separate(seed: u64, e: u64, t: u64) {
            let x = take(&mut Stream::new(Seed(seed), SPAWN, e, t), 4);
            let y = take(&mut Stream::new(Seed(seed), NET_LINK, e, t), 4);
            prop_assert_ne!(x, y);
        }
    }
}
