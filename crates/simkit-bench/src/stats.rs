//! Three-layer comparison (spec §11.2): exact metrics, (instruction counts run in
//! CI via iai-callgrind), and wall-clock A/B with a bootstrap confidence interval.

use crate::RunResult;
use serde::Serialize;
use simkit_rng::{Seed, Stream, dist, domain};
use std::collections::BTreeSet;
use std::fmt::Write as _;

/// Fail only when the CI's lower bound exceeds this relative slowdown.
pub const FAIL_THRESHOLD: f64 = 0.05;
pub const RESAMPLES: usize = 10_000;
/// Bootstrap CIs from tiny samples are far too narrow (n=3 has only 10 distinct
/// resamples), so below this many runs per side a regression can only warn.
pub const MIN_RUNS_FOR_FAIL: usize = 5;

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// 95% bootstrap CI of `mean(head) / mean(base) - 1`. Resampling uses simkit-rng,
/// so the same inputs always produce the same verdict.
pub fn bootstrap_ratio_ci(base: &[f64], head: &[f64], resamples: usize, seed: u64) -> (f64, f64) {
    assert!(!base.is_empty() && !head.is_empty());
    let resample = |xs: &[f64], s: &mut Stream| {
        (0..xs.len())
            .map(|_| xs[dist::below_u64(s, xs.len() as u64) as usize])
            .sum::<f64>()
            / xs.len() as f64
    };
    let mut ratios: Vec<f64> = (0..resamples)
        .map(|i| {
            let mut s = Stream::new(Seed(seed), domain("bootstrap"), i as u64, 0);
            resample(head, &mut s) / resample(base, &mut s) - 1.0
        })
        .collect();
    ratios.sort_by(f64::total_cmp);
    let at = |q: f64| ratios[((resamples - 1) as f64 * q).round() as usize];
    (at(0.025), at(0.975))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Verdict {
    Same,
    Changed,
    Ok,
    Improved,
    Warn,
    Fail,
    NotEnoughRuns,
}

impl Verdict {
    fn label(self) -> &'static str {
        match self {
            Verdict::Same => "✅ same",
            Verdict::Changed => "⚠️ changed (bless needed)",
            Verdict::Ok => "✅ ok",
            Verdict::Improved => "🚀 improved",
            Verdict::Warn => "⚠️ inconclusive (CI spans the threshold)",
            Verdict::Fail => "❌ regression",
            Verdict::NotEnoughRuns => "– need ≥2 runs each",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Row {
    pub layer: &'static str,
    pub metric: String,
    pub base: String,
    pub head: String,
    pub delta: String,
    pub verdict: Verdict,
}

#[derive(Clone, Debug, Serialize)]
pub struct Comparison {
    pub scenario: String,
    pub rows: Vec<Row>,
    pub failed: bool,
}

/// Compare runs of one scenario. Timed metrics use per-run p99 (ms).
pub fn compare(base: &[RunResult], head: &[RunResult]) -> Comparison {
    let (b0, h0) = (&base[0], &head[0]);
    let mut rows = vec![];
    let same = |a: &str, b: &str| {
        if a == b {
            Verdict::Same
        } else {
            Verdict::Changed
        }
    };
    rows.push(Row {
        layer: "exact",
        metric: "final_hash".into(),
        base: b0.final_hash.clone(),
        head: h0.final_hash.clone(),
        delta: String::new(),
        verdict: same(&b0.final_hash, &h0.final_hash),
    });
    let keys: BTreeSet<&String> = b0.exact.keys().chain(h0.exact.keys()).collect();
    for k in keys {
        let (b, h) = (b0.exact.get(k), h0.exact.get(k));
        let fmt = |v: Option<&f64>| v.map_or("—".into(), |v| v.to_string());
        let delta = match (b, h) {
            (Some(b), Some(h)) if b != h => format!("{:+}", h - b),
            _ => String::new(),
        };
        rows.push(Row {
            layer: "exact",
            metric: k.clone(),
            base: fmt(b),
            head: fmt(h),
            delta,
            verdict: same(&fmt(b), &fmt(h)),
        });
    }
    let timed: BTreeSet<&String> = b0
        .timed
        .keys()
        .filter(|k| h0.timed.contains_key(*k))
        .collect();
    let mut failed = false;
    for k in timed {
        let p99 = |rs: &[RunResult]| {
            rs.iter()
                .filter_map(|r| r.timed.get(k))
                .map(|s| s.p99 as f64 / 1e6)
                .collect::<Vec<_>>()
        };
        let (bs, hs) = (p99(base), p99(head));
        let (bm, hm) = (mean(&bs), mean(&hs));
        let (verdict, delta) = if bs.len() < 2 || hs.len() < 2 {
            (
                Verdict::NotEnoughRuns,
                format!("{:+.1}%", (hm / bm - 1.0) * 100.0),
            )
        } else {
            let (lo, hi) = bootstrap_ratio_ci(&bs, &hs, RESAMPLES, 0x5eed);
            let enough = bs.len().min(hs.len()) >= MIN_RUNS_FOR_FAIL;
            let v = if lo > FAIL_THRESHOLD && enough {
                Verdict::Fail
            } else if hi > FAIL_THRESHOLD {
                Verdict::Warn
            } else if hi < -FAIL_THRESHOLD {
                Verdict::Improved
            } else {
                Verdict::Ok
            };
            (
                v,
                format!(
                    "{:+.1}% [{:+.1}, {:+.1}]",
                    (hm / bm - 1.0) * 100.0,
                    lo * 100.0,
                    hi * 100.0
                ),
            )
        };
        failed |= verdict == Verdict::Fail;
        rows.push(Row {
            layer: "p99 ms",
            metric: k.clone(),
            base: format!("{bm:.3}"),
            head: format!("{hm:.3}"),
            delta,
            verdict,
        });
    }
    Comparison {
        scenario: b0.scenario.clone(),
        rows,
        failed,
    }
}

impl Comparison {
    pub fn to_markdown(&self) -> String {
        let mut s = format!(
            "### simkit bench: `{}`\n\n| layer | metric | base | head | Δ (95% CI) | verdict |\n|---|---|---|---|---|---|\n",
            self.scenario
        );
        for r in &self.rows {
            let _ = writeln!(
                s,
                "| {} | `{}` | {} | {} | {} | {} |",
                r.layer,
                r.metric,
                r.base,
                r.head,
                r.delta,
                r.verdict.label()
            );
        }
        let _ = writeln!(
            s,
            "\nWall-clock verdicts fail only if the CI lower bound exceeds +{:.0}% (bootstrap, {} resamples, ≥{} runs per side).",
            FAIL_THRESHOLD * 100.0,
            RESAMPLES,
            MIN_RUNS_FOR_FAIL
        );
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ci_brackets_true_ratio_and_is_reproducible() {
        let base: Vec<f64> = (0..20).map(|i| 10.0 + (i % 5) as f64 * 0.1).collect();
        let head: Vec<f64> = base.iter().map(|x| x * 1.2).collect();
        let (lo, hi) = bootstrap_ratio_ci(&base, &head, 2_000, 1);
        assert!(lo > 0.15 && hi < 0.25, "{lo} {hi}");
        assert_eq!(bootstrap_ratio_ci(&base, &head, 2_000, 1), (lo, hi));
        let (lo, hi) = bootstrap_ratio_ci(&base, &base, 2_000, 1);
        assert!(lo < 0.0 && hi > 0.0);
    }
}
