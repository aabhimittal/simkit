//! Spec §20 micro-targets. `cargo bench -p simkit-bench`.

use criterion::{Criterion, criterion_group, criterion_main};
use simkit_core::{PlayerInputs, Runner, Seed, Simulation, StableHasher, StepCtx};
use simkit_metrics::{Metrics, span_id};
use simkit_replay::{RecordOptions, Recorder};
use simkit_rng::{SPAWN, Stream};
use std::hint::black_box;

struct Empty;
impl Simulation for Empty {
    type Config = ();
    type Input = u8;
    type Event = ();
    fn new(_: &(), _: Seed) -> Self {
        Empty
    }
    fn step(&mut self, _: &mut StepCtx<()>, _: &PlayerInputs<u8>) {}
    fn handle_event(&mut self, _: &mut StepCtx<()>, _: ()) {}
    fn state_hash(&self, _: &mut StableHasher) {}
}

fn targets(c: &mut Criterion) {
    // Target: < 3 ns amortised.
    c.bench_function("rng next_u32 (x1000)", |b| {
        let mut s = Stream::new(Seed(1), SPAWN, 7, 0);
        b.iter(|| {
            let mut acc = 0u32;
            for _ in 0..1000 {
                acc ^= s.next_u32();
            }
            black_box(acc)
        })
    });

    // Target: < 40 ns per span.
    let m = Metrics::new(true);
    static SPAN: simkit_metrics::SpanId = span_id!("bench");
    c.bench_function("span record", |b| {
        b.iter(|| drop(black_box(m.span(SPAN))));
        m.end_frame();
    });

    // Target: < 1 µs per tick recording overhead with unchanged input.
    let opts = RecordOptions {
        players: 1,
        ..Default::default()
    };
    let mut rec =
        Recorder::<Empty, std::io::Sink>::new(std::io::sink(), &(), Seed(0), &opts, None).unwrap();
    let mut r = Runner::<Empty>::new(&(), Seed(0));
    r.step_confirmed(&[0]);
    c.bench_function("record tick (unchanged input)", |b| {
        b.iter(|| rec.record(black_box(&[0u8]), &r).unwrap())
    });
}

criterion_group!(benches, targets);
criterion_main!(benches);
