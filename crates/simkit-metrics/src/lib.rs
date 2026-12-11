//! Spans, histograms, exact series and trace export (spec §10).
//!
//! Two kinds of data, never mixed:
//! * **Timed** (spans, latencies): wall clock, measurement mode only. Off by
//!   default so timing can never feed back into sim state.
//! * **Exact** (gauges, counters per tick): deterministic, always on, gated by
//!   equality in CI.

use hdrhistogram::Histogram;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

/// Statically registered metric name. The id is computed at compile time, so the
/// hot path never hashes strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MetricId {
    pub name: &'static str,
    pub id: u32,
}
pub type SpanId = MetricId;

impl MetricId {
    pub const fn new(name: &'static str) -> Self {
        let b = name.as_bytes();
        let mut h: u32 = 0x811c_9dc5;
        let mut i = 0;
        while i < b.len() {
            h ^= b[i] as u32;
            h = h.wrapping_mul(0x0100_0193);
            i += 1;
        }
        Self { name, id: h }
    }
}

/// `static PHYSICS: SpanId = span_id!("physics");`
#[macro_export]
macro_rules! span_id {
    ($name:literal) => {
        $crate::MetricId::new($name)
    };
}
/// `static POP_IN_DEBT: MetricId = metric_id!("pop_in_debt");`
#[macro_export]
macro_rules! metric_id {
    ($name:literal) => {
        $crate::MetricId::new($name)
    };
}

/// Histogram range: 1 ns – 10 s at 3 significant digits.
const HIST_MAX_NS: u64 = 10_000_000_000;

fn new_hist() -> Histogram<u64> {
    Histogram::new_with_bounds(1, HIST_MAX_NS, 3).expect("valid histogram bounds")
}

#[derive(Clone, Copy, Debug)]
struct RawSpan {
    id: MetricId,
    tick: u64,
    start_ns: u64,
    dur_ns: u64,
}

struct Local {
    thread: u32,
    spans: Vec<RawSpan>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TraceEvent {
    pub name: String,
    pub tick: u64,
    pub thread: u32,
    pub start_ns: u64,
    /// `None` for instant events.
    pub dur_ns: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeriesKind {
    Gauge,
    Counter,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Column {
    pub kind: SeriesKind,
    pub ticks: Vec<u64>,
    pub values: Vec<f64>,
    /// Running sum for counters, last value for gauges.
    pub total: f64,
}

/// Summary every report prints. A mean alone hides hitches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HistSummary {
    pub count: u64,
    pub p50: u64,
    pub p90: u64,
    pub p99: u64,
    pub p999: u64,
    pub max: u64,
    pub mean: f64,
}

impl HistSummary {
    fn of(h: &Histogram<u64>) -> Self {
        Self {
            count: h.len(),
            p50: h.value_at_quantile(0.50),
            p90: h.value_at_quantile(0.90),
            p99: h.value_at_quantile(0.99),
            p999: h.value_at_quantile(0.999),
            max: h.max(),
            mean: h.mean(),
        }
    }
}

struct Merged {
    hist: BTreeMap<&'static str, Histogram<u64>>,
    trace: Vec<TraceEvent>,
}

struct Inner {
    uid: u64,
    timing: AtomicBool,
    capture_trace: AtomicBool,
    tick: AtomicU64,
    next_thread: AtomicU32,
    /// Set on the first timed read: determinism mode never touches the clock
    /// (and wasm32-unknown-unknown has none: `Instant::now` panics there).
    epoch: OnceLock<Instant>,
    locals: Mutex<Vec<Arc<Mutex<Local>>>>,
    merged: Mutex<Merged>,
    series: Mutex<BTreeMap<&'static str, Column>>,
}

static NEXT_UID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    // (Metrics uid, this thread's recorder for it)
    static LOCALS: RefCell<Vec<(u64, Arc<Mutex<Local>>)>> = const { RefCell::new(Vec::new()) };
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // A panic while recording metrics must not poison the whole run.
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Cheap to clone; all clones share one recorder.
#[derive(Clone)]
pub struct Metrics {
    inner: Arc<Inner>,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new(false)
    }
}

impl Metrics {
    /// `timing = false` is determinism mode: spans are no-ops.
    pub fn new(timing: bool) -> Self {
        Self {
            inner: Arc::new(Inner {
                uid: NEXT_UID.fetch_add(1, Ordering::Relaxed),
                timing: AtomicBool::new(timing),
                capture_trace: AtomicBool::new(false),
                tick: AtomicU64::new(0),
                next_thread: AtomicU32::new(0),
                epoch: OnceLock::new(),
                locals: Mutex::new(Vec::new()),
                merged: Mutex::new(Merged {
                    hist: BTreeMap::new(),
                    trace: Vec::new(),
                }),
                series: Mutex::new(BTreeMap::new()),
            }),
        }
    }

    pub fn timing_enabled(&self) -> bool {
        self.inner.timing.load(Ordering::Relaxed)
    }
    pub fn set_timing(&self, on: bool) {
        self.inner.timing.store(on, Ordering::Relaxed)
    }
    /// Keep individual span events for trace export (memory grows with run length).
    pub fn set_trace_capture(&self, on: bool) {
        self.inner.capture_trace.store(on, Ordering::Relaxed)
    }
    pub fn set_tick(&self, tick: u64) {
        self.inner.tick.store(tick, Ordering::Relaxed)
    }
    pub fn tick(&self) -> u64 {
        self.inner.tick.load(Ordering::Relaxed)
    }

    #[allow(clippy::disallowed_methods)] // the one sanctioned wall-clock read
    fn now_ns(&self) -> u64 {
        self.inner
            .epoch
            .get_or_init(Instant::now)
            .elapsed()
            .as_nanos() as u64
    }

    /// RAII span; records its wall duration on drop when timing is enabled.
    #[inline]
    pub fn span(&self, id: SpanId) -> SpanGuard<'_> {
        let start = if self.timing_enabled() {
            Some(self.now_ns())
        } else {
            None
        };
        SpanGuard { m: self, id, start }
    }

    fn with_local(&self, f: impl FnOnce(&mut Local)) {
        LOCALS.with(|cell| {
            // Fast path: no Arc clone, just the thread's own uncontended lock.
            if let Some((_, l)) = cell.borrow().iter().find(|(uid, _)| *uid == self.inner.uid) {
                return f(&mut lock(l));
            }
            let mut v = cell.borrow_mut();
            // Drop recorders whose Metrics is gone (only we hold them).
            v.retain(|(_, l)| Arc::strong_count(l) > 1);
            let l = Arc::new(Mutex::new(Local {
                thread: self.inner.next_thread.fetch_add(1, Ordering::Relaxed),
                spans: Vec::with_capacity(256),
            }));
            lock(&self.inner.locals).push(l.clone());
            f(&mut lock(&l));
            v.push((self.inner.uid, l));
        });
    }

    /// Merge all per-thread recorders. Call at frame boundaries.
    pub fn end_frame(&self) {
        if !self.timing_enabled() {
            return;
        }
        let capture = self.inner.capture_trace.load(Ordering::Relaxed);
        let locals = lock(&self.inner.locals).clone();
        let mut merged = lock(&self.inner.merged);
        for l in locals {
            let mut l = lock(&l);
            let thread = l.thread;
            for s in l.spans.drain(..) {
                merged
                    .hist
                    .entry(s.id.name)
                    .or_insert_with(new_hist)
                    .saturating_record(s.dur_ns.max(1));
                if capture {
                    merged.trace.push(TraceEvent {
                        name: s.id.name.to_string(),
                        tick: s.tick,
                        thread,
                        start_ns: s.start_ns,
                        dur_ns: Some(s.dur_ns),
                    });
                }
            }
        }
    }

    /// Record a request-style latency (I/O, download, RTT) in nanoseconds.
    pub fn record_latency(&self, id: MetricId, ns: u64) {
        lock(&self.inner.merged)
            .hist
            .entry(id.name)
            .or_insert_with(new_hist)
            .saturating_record(ns.max(1));
    }

    /// Coordinated-omission correction: if a request took longer than the expected
    /// issue interval, also record the requests that *would* have been issued and
    /// stalled behind it, measured from their intended issue times.
    pub fn record_corrected(&self, id: MetricId, ns: u64, expected_interval_ns: u64) {
        let mut m = lock(&self.inner.merged);
        let h = m.hist.entry(id.name).or_insert_with(new_hist);
        let _ = h.record_correct(ns.clamp(1, HIST_MAX_NS), expected_interval_ns);
    }

    /// Instant event for the trace (e.g. net send/recv/rollback). Timing mode only.
    pub fn instant(&self, id: MetricId) {
        if !self.timing_enabled() || !self.inner.capture_trace.load(Ordering::Relaxed) {
            return;
        }
        let ev = TraceEvent {
            name: id.name.to_string(),
            tick: self.tick(),
            thread: 0,
            start_ns: self.now_ns(),
            dur_ns: None,
        };
        lock(&self.inner.merged).trace.push(ev);
    }

    /// Exact gauge: last write within a tick wins.
    pub fn gauge(&self, id: MetricId, v: f64) {
        let tick = self.tick();
        let mut s = lock(&self.inner.series);
        let c = s
            .entry(id.name)
            .or_insert_with(|| Column::new(SeriesKind::Gauge));
        if c.ticks.last() == Some(&tick) {
            *c.values.last_mut().expect("parallel vecs") = v;
        } else {
            c.ticks.push(tick);
            c.values.push(v);
        }
        c.total = v;
    }

    /// Exact counter: increments within a tick accumulate.
    pub fn counter(&self, id: MetricId, n: f64) {
        let tick = self.tick();
        let mut s = lock(&self.inner.series);
        let c = s
            .entry(id.name)
            .or_insert_with(|| Column::new(SeriesKind::Counter));
        if c.ticks.last() == Some(&tick) {
            *c.values.last_mut().expect("parallel vecs") += n;
        } else {
            c.ticks.push(tick);
            c.values.push(n);
        }
        c.total += n;
    }

    pub fn series(&self) -> BTreeMap<String, Column> {
        lock(&self.inner.series)
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    /// Exact values recorded at `tick` (gauge value, counter increment). Only the
    /// latest tick is cheap to ask for; the viewer calls this right after each step.
    pub fn at_tick(&self, tick: u64) -> BTreeMap<String, f64> {
        lock(&self.inner.series)
            .iter()
            .filter(|(_, c)| c.ticks.last() == Some(&tick))
            .map(|(k, c)| (k.to_string(), *c.values.last().expect("parallel vecs")))
            .collect()
    }

    /// Final value per exact metric (counter totals, last gauge values).
    pub fn exact_totals(&self) -> BTreeMap<String, f64> {
        lock(&self.inner.series)
            .iter()
            .map(|(k, v)| (k.to_string(), v.total))
            .collect()
    }

    /// Long-format CSV: `tick,metric,value`. Rust's float Display round-trips exactly.
    pub fn series_csv(&self) -> String {
        let mut out = String::from("tick,metric,value\n");
        for (name, c) in lock(&self.inner.series).iter() {
            for (t, v) in c.ticks.iter().zip(&c.values) {
                let _ = writeln!(out, "{t},{name},{v}");
            }
        }
        out
    }

    pub fn summaries(&self) -> BTreeMap<String, HistSummary> {
        lock(&self.inner.merged)
            .hist
            .iter()
            .map(|(k, h)| (k.to_string(), HistSummary::of(h)))
            .collect()
    }

    /// Samples of `id` above `budget_ns`.
    pub fn budget_violations(&self, id: &str, budget_ns: u64) -> u64 {
        let m = lock(&self.inner.merged);
        m.hist.get(id).map_or(0, |h| {
            if h.max() > budget_ns {
                h.count_between(budget_ns + 1, h.max())
            } else {
                0
            }
        })
    }

    pub fn trace_events(&self) -> Vec<TraceEvent> {
        lock(&self.inner.merged).trace.clone()
    }
}

impl Column {
    fn new(kind: SeriesKind) -> Self {
        Self {
            kind,
            ticks: Vec::new(),
            values: Vec::new(),
            total: 0.0,
        }
    }
}

pub struct SpanGuard<'a> {
    m: &'a Metrics,
    id: SpanId,
    start: Option<u64>,
}

impl Drop for SpanGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let end = self.m.now_ns();
            let raw = RawSpan {
                id: self.id,
                tick: self.m.tick(),
                start_ns: start,
                dur_ns: end - start,
            };
            self.m.with_local(|l| l.spans.push(raw));
        }
    }
}

/// Chrome trace-event JSON (load in ui.perfetto.dev). `window` filters by tick.
pub fn chrome_trace_json(events: &[TraceEvent], window: Option<std::ops::Range<u64>>) -> String {
    let evs: Vec<serde_json::Value> = events
        .iter()
        .filter(|e| window.as_ref().is_none_or(|w| w.contains(&e.tick)))
        .map(|e| {
            let ts = e.start_ns as f64 / 1000.0;
            match e.dur_ns {
                Some(d) => serde_json::json!({
                    "name": e.name, "ph": "X", "ts": ts, "dur": d as f64 / 1000.0,
                    "pid": 1, "tid": e.thread, "args": { "tick": e.tick }
                }),
                None => serde_json::json!({
                    "name": e.name, "ph": "i", "s": "g", "ts": ts, "pid": 1, "tid": e.thread,
                    "args": { "tick": e.tick }
                }),
            }
        })
        .collect();
    serde_json::json!({ "traceEvents": evs, "displayTimeUnit": "ms" }).to_string()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HitchReport {
    /// Frames above the absolute threshold.
    pub absolute: u64,
    /// Frames above `factor ×` the rolling median of the previous `window` frames.
    pub relative: u64,
}

/// Spec §10.4: absolute threshold (33.3 ms by default) and 2× rolling median.
pub fn hitches(frame_ns: &[u64], absolute_ns: u64, factor: f64, window: usize) -> HitchReport {
    let mut r = HitchReport::default();
    let mut buf = Vec::with_capacity(window);
    for (i, &f) in frame_ns.iter().enumerate() {
        if f > absolute_ns {
            r.absolute += 1;
        }
        if i >= window {
            buf.clear();
            buf.extend_from_slice(&frame_ns[i - window..i]);
            buf.sort_unstable();
            if f as f64 > factor * buf[window / 2] as f64 {
                r.relative += 1;
            }
        }
    }
    r
}

pub const DEFAULT_HITCH_NS: u64 = 33_300_000;

#[cfg(test)]
mod tests {
    use super::*;

    static WORK: SpanId = span_id!("work");
    static DEBT: MetricId = metric_id!("debt");
    static BYTES: MetricId = metric_id!("bytes");

    #[test]
    fn spans_are_noops_in_determinism_mode() {
        let m = Metrics::new(false);
        drop(m.span(WORK));
        m.end_frame();
        assert!(m.summaries().is_empty());
    }

    #[test]
    fn spans_merge_across_threads() {
        let m = Metrics::new(true);
        m.set_trace_capture(true);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..100 {
                        let _g = m.span(WORK);
                    }
                });
            }
        });
        m.end_frame();
        assert_eq!(m.summaries()["work"].count, 400);
        let threads: std::collections::BTreeSet<u32> =
            m.trace_events().iter().map(|e| e.thread).collect();
        assert_eq!(threads.len(), 4);
        // A second end_frame must not double count.
        m.end_frame();
        assert_eq!(m.summaries()["work"].count, 400);
        let json = chrome_trace_json(&m.trace_events(), Some(0..1));
        assert!(json.contains("\"ph\":\"X\""));
    }

    #[test]
    fn exact_series_semantics() {
        let m = Metrics::default();
        m.set_tick(0);
        m.counter(DEBT, 2.0);
        m.counter(DEBT, 3.0);
        m.gauge(BYTES, 10.0);
        m.gauge(BYTES, 11.0);
        m.set_tick(1);
        m.counter(DEBT, 1.0);
        let s = m.series();
        assert_eq!(s["debt"].values, vec![5.0, 1.0]);
        assert_eq!(s["bytes"].values, vec![11.0]);
        let t = m.exact_totals();
        assert_eq!((t["debt"], t["bytes"]), (6.0, 11.0));
        assert!(m.series_csv().contains("1,debt,1\n"));
    }

    #[test]
    fn coordinated_omission_adds_missed_samples() {
        let m = Metrics::default();
        m.record_corrected(DEBT, 100, 10);
        assert_eq!(m.summaries()["debt"].count, 10);
        m.record_latency(BYTES, 5);
        assert_eq!(m.summaries()["bytes"].count, 1);
    }

    #[test]
    fn hitch_detection() {
        let mut f = vec![10u64; 100];
        f[50] = 25; // > 2 × median 10
        f[70] = 40; // absolute
        let r = hitches(&f, 33, 2.0, 30);
        assert_eq!(
            r,
            HitchReport {
                absolute: 1,
                relative: 2
            }
        );
    }
}
