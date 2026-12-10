//! Deterministic parallelism (spec §7.5).
//!
//! Chunk size is a constant, never derived from thread count: float addition is
//! not associative, so chunking by core count would make an 8-core and a 16-core
//! machine compute different sums.

use rayon::prelude::*;

pub const DEFAULT_CHUNK: usize = 1024;

/// Parallel map; output order equals input order.
pub fn par_map_ordered<T: Sync, R: Send>(
    items: &[T],
    chunk: usize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    items
        .par_chunks(chunk.max(1))
        .flat_map_iter(|c| c.iter().map(&f))
        .collect()
}

/// Sum with a fixed shape: sequential within each chunk, then a pairwise tree
/// over chunk sums. Same bits for any thread count.
pub fn par_sum_f32(xs: &[f32], chunk: usize) -> f32 {
    let mut level: Vec<f32> = xs
        .par_chunks(chunk.max(1))
        .map(|c| c.iter().sum::<f32>())
        .collect();
    while level.len() > 1 {
        level = level.chunks(2).map(|p| p.iter().sum::<f32>()).collect();
    }
    level.first().copied().unwrap_or(0.0)
}

pub fn par_for_each_mut<T: Send>(items: &mut [T], chunk: usize, f: impl Fn(&mut T) + Sync) {
    items
        .par_chunks_mut(chunk.max(1))
        .for_each(|c| c.iter_mut().for_each(&f));
}

/// Run `f` on a dedicated pool of `n` threads (thread-count invariance tests, bisect).
pub fn with_threads<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .expect("thread pool")
        .install(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_are_thread_count_invariant() {
        let xs: Vec<f32> = (0..100_003)
            .map(|i| ((i * 7919) % 1000) as f32 * 0.001 + 1e-7)
            .collect();
        let bits: Vec<u32> = [1, 2, 3, 8, 16]
            .iter()
            .map(|&n| with_threads(n, || par_sum_f32(&xs, 1024).to_bits()))
            .collect();
        assert!(bits.windows(2).all(|w| w[0] == w[1]), "{bits:?}");
        assert_eq!(par_sum_f32(&[], 4), 0.0);
    }

    #[test]
    fn map_preserves_order() {
        let xs: Vec<u32> = (0..10_000).collect();
        let ys = with_threads(4, || par_map_ordered(&xs, 64, |x| x * 2));
        assert_eq!(ys, xs.iter().map(|x| x * 2).collect::<Vec<_>>());
        let mut zs = xs.clone();
        par_for_each_mut(&mut zs, 100, |x| *x += 1);
        assert_eq!(zs[9_999], 10_000);
    }
}
