//! Stable state hashing (spec §8).
//!
//! Rules: floats hash their bits after NaN canonicalisation and `-0.0 → +0.0`;
//! integers hash little-endian at fixed width (`usize` as `u64`); variable-length
//! collections hash their length first; only ordered collections are supported.
//! `HashMap`/`HashSet` deliberately have no impl.

// Lets the derive's `::simkit_hash::` paths resolve inside this crate's tests.
extern crate self as simkit_hash;

use simkit_math::{Fx, Vec2, Vec3, det};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use xxhash_rust::xxh3::Xxh3;

#[cfg(feature = "derive")]
pub use simkit_derive::StateHash;

/// Fixed seed: changing it changes every golden hash.
const SEED: u64 = 0x5133_4B17_0000_0001;

#[derive(Clone)]
pub struct StableHasher(Xxh3);

impl Default for StableHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl StableHasher {
    pub fn new() -> Self {
        Self(Xxh3::with_seed(SEED))
    }
    #[inline]
    pub fn write_bytes(&mut self, b: &[u8]) {
        self.0.update(b);
    }
    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.0.update(&[v]);
    }
    #[inline]
    pub fn write_u16(&mut self, v: u16) {
        self.0.update(&v.to_le_bytes());
    }
    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.0.update(&v.to_le_bytes());
    }
    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.0.update(&v.to_le_bytes());
    }
    #[inline]
    pub fn write_u128(&mut self, v: u128) {
        self.0.update(&v.to_le_bytes());
    }
    #[inline]
    pub fn write_len(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
    #[inline]
    pub fn write_f32(&mut self, v: f32) {
        let v = if v == 0.0 { 0.0 } else { det::canonical_nan(v) };
        self.write_u32(v.to_bits());
    }
    #[inline]
    pub fn write_f64(&mut self, v: f64) {
        let v = if v == 0.0 {
            0.0
        } else {
            det::f64::canonical_nan(v)
        };
        self.write_u64(v.to_bits());
    }
    /// Length-prefixed string.
    #[inline]
    pub fn write_str(&mut self, s: &str) {
        self.write_len(s.len());
        self.write_bytes(s.as_bytes());
    }
    pub fn finish(&self) -> u64 {
        self.0.digest()
    }
}

pub trait StateHash {
    fn hash_state(&self, h: &mut StableHasher);
}

/// Hash one value with a fresh hasher.
pub fn hash_of<T: StateHash + ?Sized>(v: &T) -> u64 {
    let mut h = StableHasher::new();
    v.hash_state(&mut h);
    h.finish()
}

macro_rules! int_impl {
    ($($t:ty => $w:ident as $as:ty),*) => {$(
        impl StateHash for $t {
            #[inline]
            fn hash_state(&self, h: &mut StableHasher) { h.$w(*self as $as) }
        }
    )*};
}
int_impl!(
    u8 => write_u8 as u8, u16 => write_u16 as u16, u32 => write_u32 as u32, u64 => write_u64 as u64,
    u128 => write_u128 as u128, usize => write_u64 as u64,
    i8 => write_u8 as u8, i16 => write_u16 as u16, i32 => write_u32 as u32, i64 => write_u64 as u64,
    i128 => write_u128 as u128, isize => write_u64 as u64,
    bool => write_u8 as u8, char => write_u32 as u32
);

impl StateHash for f32 {
    #[inline]
    fn hash_state(&self, h: &mut StableHasher) {
        h.write_f32(*self)
    }
}
impl StateHash for f64 {
    #[inline]
    fn hash_state(&self, h: &mut StableHasher) {
        h.write_f64(*self)
    }
}
impl StateHash for () {
    fn hash_state(&self, _: &mut StableHasher) {}
}
impl StateHash for str {
    fn hash_state(&self, h: &mut StableHasher) {
        h.write_str(self)
    }
}
impl StateHash for String {
    fn hash_state(&self, h: &mut StableHasher) {
        h.write_str(self)
    }
}
impl<T: StateHash + ?Sized> StateHash for &T {
    fn hash_state(&self, h: &mut StableHasher) {
        (**self).hash_state(h)
    }
}
impl<T: StateHash + ?Sized> StateHash for Box<T> {
    fn hash_state(&self, h: &mut StableHasher) {
        (**self).hash_state(h)
    }
}
impl<T: StateHash> StateHash for Option<T> {
    fn hash_state(&self, h: &mut StableHasher) {
        match self {
            None => h.write_u8(0),
            Some(v) => {
                h.write_u8(1);
                v.hash_state(h)
            }
        }
    }
}
impl<T: StateHash, const N: usize> StateHash for [T; N] {
    fn hash_state(&self, h: &mut StableHasher) {
        self.iter().for_each(|v| v.hash_state(h))
    }
}
impl<T: StateHash> StateHash for [T] {
    fn hash_state(&self, h: &mut StableHasher) {
        h.write_len(self.len());
        self.iter().for_each(|v| v.hash_state(h))
    }
}
impl<T: StateHash> StateHash for Vec<T> {
    fn hash_state(&self, h: &mut StableHasher) {
        self.as_slice().hash_state(h)
    }
}
impl<T: StateHash> StateHash for VecDeque<T> {
    fn hash_state(&self, h: &mut StableHasher) {
        h.write_len(self.len());
        self.iter().for_each(|v| v.hash_state(h))
    }
}
impl<K: StateHash, V: StateHash> StateHash for BTreeMap<K, V> {
    fn hash_state(&self, h: &mut StableHasher) {
        h.write_len(self.len());
        for (k, v) in self {
            k.hash_state(h);
            v.hash_state(h);
        }
    }
}
impl<T: StateHash> StateHash for BTreeSet<T> {
    fn hash_state(&self, h: &mut StableHasher) {
        h.write_len(self.len());
        self.iter().for_each(|v| v.hash_state(h))
    }
}

macro_rules! tuple_impl {
    ($($n:tt $t:ident),+) => {
        impl<$($t: StateHash),+> StateHash for ($($t,)+) {
            fn hash_state(&self, h: &mut StableHasher) { $(self.$n.hash_state(h);)+ }
        }
    };
}
tuple_impl!(0 A);
tuple_impl!(0 A, 1 B);
tuple_impl!(0 A, 1 B, 2 C);
tuple_impl!(0 A, 1 B, 2 C, 3 D);
tuple_impl!(0 A, 1 B, 2 C, 3 D, 4 E);
tuple_impl!(0 A, 1 B, 2 C, 3 D, 4 E, 5 F);

impl StateHash for Vec2 {
    fn hash_state(&self, h: &mut StableHasher) {
        h.write_f32(self.x);
        h.write_f32(self.y);
    }
}
impl StateHash for Vec3 {
    fn hash_state(&self, h: &mut StableHasher) {
        h.write_f32(self.x);
        h.write_f32(self.y);
        h.write_f32(self.z);
    }
}
impl StateHash for Fx {
    fn hash_state(&self, h: &mut StableHasher) {
        h.write_u64(self.to_bits() as u64)
    }
}
impl StateHash for simkit_rng::Seed {
    fn hash_state(&self, h: &mut StableHasher) {
        h.write_u64(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(StateHash)]
    struct Car {
        id: u64,
        pos: Vec2,
        #[state_hash(skip)]
        _cache: f32,
        lane: u16,
    }

    #[derive(StateHash)]
    struct Pair<T>(T, T);

    #[derive(StateHash)]
    enum Shape {
        Dot,
        Circle { r: f32 },
        Seg(Vec2, Vec2),
    }

    #[test]
    fn golden_value_is_stable() {
        // Pinned: if this changes, every golden replay in every consumer breaks.
        assert_eq!(hash_of(&0u64), 0x2b8c_3ce6_0cf3_9701);
    }

    #[test]
    fn float_normalisation() {
        assert_eq!(hash_of(&-0.0f32), hash_of(&0.0f32));
        assert_eq!(hash_of(&f32::from_bits(0x7fc0_0001)), hash_of(&f32::NAN));
        assert_eq!(hash_of(&-0.0f64), hash_of(&0.0f64));
        assert_ne!(hash_of(&1.0f32), hash_of(&1.0f64));
    }

    #[test]
    fn usize_hashes_as_u64() {
        assert_eq!(hash_of(&7usize), hash_of(&7u64));
    }

    #[test]
    fn length_prefix_prevents_concatenation_collisions() {
        let a = (vec![1u8, 2], vec![3u8]);
        let b = (vec![1u8], vec![2u8, 3]);
        assert_ne!(hash_of(&a), hash_of(&b));
    }

    #[test]
    fn derive_respects_order_skip_and_variants() {
        let c = |cache| Car {
            id: 1,
            pos: Vec2::new(1.0, 2.0),
            _cache: cache,
            lane: 3,
        };
        assert_eq!(hash_of(&c(0.0)), hash_of(&c(99.0)));
        let manual = hash_of(&(1u64, Vec2::new(1.0, 2.0), 3u16));
        assert_eq!(hash_of(&c(0.0)), manual);

        assert_ne!(hash_of(&Pair(1u8, 2u8)), hash_of(&Pair(2u8, 1u8)));
        let shapes = [
            Shape::Dot,
            Shape::Circle { r: 0.0 },
            Shape::Seg(Vec2::ZERO, Vec2::ZERO),
        ];
        let hs: BTreeSet<u64> = shapes.iter().map(hash_of).collect();
        assert_eq!(hs.len(), 3);
    }
}
