//! Owned distributions (spec §5.3).
//!
//! Third-party distribution crates may change algorithms between releases, which
//! silently invalidates every recorded replay. These are frozen: changing any of
//! them is a golden-replay-breaking change.

use crate::Stream;
use simkit_math::det::f64 as m;

/// Uniform integer in `[0, n)`; Lemire's unbiased multiply-shift. Panics if `n == 0`.
#[inline]
pub fn below_u32(s: &mut Stream, n: u32) -> u32 {
    assert!(n > 0, "below_u32: empty range");
    let mut p = (s.next_u32() as u64) * (n as u64);
    let mut lo = p as u32;
    if lo < n {
        let threshold = n.wrapping_neg() % n;
        while lo < threshold {
            p = (s.next_u32() as u64) * (n as u64);
            lo = p as u32;
        }
    }
    (p >> 32) as u32
}

/// Uniform integer in `[0, n)` (64-bit Lemire). Panics if `n == 0`.
#[inline]
pub fn below_u64(s: &mut Stream, n: u64) -> u64 {
    assert!(n > 0, "below_u64: empty range");
    let mut p = (s.next_u64() as u128) * (n as u128);
    let mut lo = p as u64;
    if lo < n {
        let threshold = n.wrapping_neg() % n;
        while lo < threshold {
            p = (s.next_u64() as u128) * (n as u128);
            lo = p as u64;
        }
    }
    (p >> 64) as u64
}

/// Uniform integer in `[lo, hi)`. Panics if the range is empty.
#[inline]
pub fn range_i64(s: &mut Stream, lo: i64, hi: i64) -> i64 {
    assert!(lo < hi, "range_i64: empty range");
    lo.wrapping_add(below_u64(s, hi.wrapping_sub(lo) as u64) as i64)
}

/// Uniform float in `[lo, hi]` (the upper bound can be hit through rounding).
#[inline]
pub fn uniform_f32(s: &mut Stream, lo: f32, hi: f32) -> f32 {
    lo + (hi - lo) * s.f32_01()
}

#[inline]
pub fn uniform_f64(s: &mut Stream, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * s.f64_01()
}

/// Normal via Box–Muller (one output per call; streams are cheap, caching the
/// second value would make results depend on call history).
pub fn normal(s: &mut Stream, mean: f64, std_dev: f64) -> f64 {
    let u1 = 1.0 - s.f64_01(); // (0, 1]: ln is finite
    let u2 = s.f64_01();
    let r = m::sqrt(-2.0 * m::ln(u1));
    let (_, c) = m::sin_cos(core::f64::consts::TAU * u2);
    mean + std_dev * r * c
}

pub fn exponential(s: &mut Stream, rate: f64) -> f64 {
    -m::ln(1.0 - s.f64_01()) / rate
}

pub fn lognormal(s: &mut Stream, mu: f64, sigma: f64) -> f64 {
    m::exp(normal(s, mu, sigma))
}

/// Poisson: CDF inversion for λ < 30, Hörmann's PTRS above.
pub fn poisson(s: &mut Stream, lambda: f64) -> u64 {
    assert!(lambda >= 0.0 && lambda.is_finite(), "poisson: bad lambda");
    if lambda < 30.0 {
        let u = s.f64_01();
        let mut k = 0u64;
        let mut p = m::exp(-lambda);
        let mut cdf = p;
        while u > cdf && p > 0.0 {
            k += 1;
            p *= lambda / k as f64;
            cdf += p;
        }
        return k;
    }
    // PTRS: Hörmann (1993), "The transformed rejection method for generating
    // Poisson random variables".
    let slam = m::sqrt(lambda);
    let loglam = m::ln(lambda);
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = s.f64_01() - 0.5;
        let v = s.f64_01();
        let us = 0.5 - u.abs();
        let k = ((2.0 * a / us + b) * u + lambda + 0.43).floor();
        if us >= 0.07 && v <= vr {
            return k as u64;
        }
        if k < 0.0 || (us < 0.013 && v > us) {
            continue;
        }
        if m::ln(v) + m::ln(inv_alpha) - m::ln(a / (us * us) + b)
            <= -lambda + k * loglam - m::lgamma(k + 1.0)
        {
            return k as u64;
        }
    }
}

/// Weighted choice in O(1) per draw (Vose's alias method).
#[derive(Clone, Debug)]
pub struct AliasTable {
    prob: Vec<f64>,
    alias: Vec<u32>,
}

impl AliasTable {
    /// Panics if `weights` is empty, has a negative/non-finite entry, or sums to 0.
    pub fn new(weights: &[f64]) -> Self {
        let n = weights.len();
        assert!(n > 0 && n <= u32::MAX as usize, "AliasTable: bad length");
        assert!(
            weights.iter().all(|w| w.is_finite() && *w >= 0.0),
            "AliasTable: bad weight"
        );
        let total: f64 = weights.iter().sum();
        assert!(total > 0.0, "AliasTable: zero total weight");
        let mut scaled: Vec<f64> = weights.iter().map(|w| w * n as f64 / total).collect();
        let mut prob = vec![1.0; n];
        let mut alias: Vec<u32> = (0..n as u32).collect();
        let (mut small, mut large): (Vec<u32>, Vec<u32>) =
            (0..n as u32).partition(|&i| scaled[i as usize] < 1.0);
        while let (Some(l), Some(g)) = (small.pop(), large.pop()) {
            prob[l as usize] = scaled[l as usize];
            alias[l as usize] = g;
            scaled[g as usize] = (scaled[g as usize] + scaled[l as usize]) - 1.0;
            if scaled[g as usize] < 1.0 {
                small.push(g)
            } else {
                large.push(g)
            }
        }
        // Leftovers are 1.0 up to rounding; prob already 1.0 for them.
        Self { prob, alias }
    }

    pub fn sample(&self, s: &mut Stream) -> usize {
        let i = below_u32(s, self.prob.len() as u32) as usize;
        if s.f64_01() < self.prob[i] {
            i
        } else {
            self.alias[i] as usize
        }
    }
}

/// Fisher–Yates shuffle.
pub fn shuffle<T>(s: &mut Stream, items: &mut [T]) {
    for i in (1..items.len()).rev() {
        let j = below_u64(s, i as u64 + 1) as usize;
        items.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SPAWN, Seed};

    fn stream(e: u64) -> Stream {
        Stream::new(Seed(1234), SPAWN, e, 0)
    }

    fn mean_var(xs: &[f64]) -> (f64, f64) {
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        (
            mean,
            xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n,
        )
    }

    // Fixed seeds make these statistical checks deterministic, not flaky.
    #[test]
    fn integer_ranges() {
        let mut s = stream(0);
        let mut counts = [0u32; 7];
        for _ in 0..70_000 {
            counts[below_u32(&mut s, 7) as usize] += 1;
        }
        assert!(
            counts.iter().all(|&c| (9_400..10_600).contains(&c)),
            "{counts:?}"
        );
        for _ in 0..1000 {
            let v = range_i64(&mut s, -5, 5);
            assert!((-5..5).contains(&v));
        }
        assert_eq!(below_u64(&mut s, 1), 0);
    }

    #[test]
    fn continuous_moments() {
        let mut s = stream(1);
        let xs: Vec<f64> = (0..50_000).map(|_| normal(&mut s, 3.0, 2.0)).collect();
        let (mu, var) = mean_var(&xs);
        assert!(
            (mu - 3.0).abs() < 0.05 && (var - 4.0).abs() < 0.1,
            "{mu} {var}"
        );

        let xs: Vec<f64> = (0..50_000).map(|_| exponential(&mut s, 0.5)).collect();
        let (mu, _) = mean_var(&xs);
        assert!((mu - 2.0).abs() < 0.05, "{mu}");

        assert!((0..1000).all(|_| lognormal(&mut s, 0.0, 1.0) > 0.0));
    }

    #[test]
    fn poisson_both_regimes() {
        for &lambda in &[0.5, 4.0, 29.0, 30.0, 200.0] {
            let mut s = stream(lambda as u64 + 10);
            let xs: Vec<f64> = (0..40_000)
                .map(|_| poisson(&mut s, lambda) as f64)
                .collect();
            let (mu, var) = mean_var(&xs);
            let tol = 0.05 * m::max(lambda, 1.0);
            assert!((mu - lambda).abs() < tol, "λ={lambda} mean={mu}");
            assert!((var - lambda).abs() < 3.0 * tol, "λ={lambda} var={var}");
        }
        assert_eq!(poisson(&mut stream(0), 0.0), 0);
    }

    #[test]
    fn alias_matches_weights() {
        let t = AliasTable::new(&[1.0, 0.0, 3.0, 6.0]);
        let mut s = stream(2);
        let mut counts = [0u32; 4];
        for _ in 0..100_000 {
            counts[t.sample(&mut s)] += 1;
        }
        assert_eq!(counts[1], 0);
        assert!((9_000..11_000).contains(&counts[0]), "{counts:?}");
        assert!((28_500..31_500).contains(&counts[2]), "{counts:?}");
        assert!((58_500..61_500).contains(&counts[3]), "{counts:?}");
    }

    #[test]
    fn shuffle_is_permutation_and_reproducible() {
        let mut a: Vec<u32> = (0..100).collect();
        let mut b = a.clone();
        shuffle(&mut stream(3), &mut a);
        shuffle(&mut stream(3), &mut b);
        assert_eq!(a, b);
        assert_ne!(a, (0..100).collect::<Vec<_>>());
        a.sort_unstable();
        assert_eq!(a, (0..100).collect::<Vec<_>>());
    }
}
