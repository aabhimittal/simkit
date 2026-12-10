//! Tier T2: replays recorded with input schema v1 still load, migrate and verify.

use boids::{Boids, Config, Input, legacy::InputV1};
use simkit_core::{Runner, Seed};
use simkit_replay::{
    Player, RawReplay, RecordOptions, Recorder, Replay, Writer, schema_descriptor,
};

const FILE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/golden_legacy/boids_v1.simrep"
);

fn cfg() -> Config {
    Config {
        agents: 300,
        world: 300.0,
        ..Config::default()
    }
}

/// Regenerate with `cargo test -p boids --test legacy -- --ignored`. Records a run
/// whose inputs are expressible in v1, then rewrites the frames as `InputV1`.
#[test]
#[ignore]
fn generate_legacy_golden() {
    let opts = RecordOptions {
        sim_name: "boids".into(),
        players: 1,
        ..Default::default()
    };
    let mut rec =
        Recorder::<Boids, Vec<u8>>::new(Vec::new(), &cfg(), Seed(11), &opts, None).unwrap();
    let mut r = Runner::<Boids>::new(&cfg(), Seed(11));
    for t in 0..900u64 {
        let i = [Input::from(InputV1 {
            attract: (t / 200) % 2 == 1,
        })];
        r.step_confirmed(&i);
        rec.record(&i, &r).unwrap();
    }
    let raw = RawReplay::parse(&rec.finish(&r).unwrap()).unwrap();
    let mut h = raw.header.clone();
    h.schema_version = 1;
    h.schema_descriptor = schema_descriptor::<InputV1>();
    let mut w = Writer::new(Vec::new(), &h).unwrap();
    for (first, _) in &raw.frames {
        let recs: Vec<(u64, u8, InputV1)> = raw
            .decode_frames_as::<Input>()
            .unwrap()
            .into_iter()
            .filter(|(t, _, _)| t - t % 1024 == *first)
            .map(|(t, p, i)| (t, p, InputV1 { attract: i.attract }))
            .collect();
        w.frame(*first, &recs).unwrap();
    }
    for cp in &raw.checkpoints {
        w.checkpoint(cp).unwrap();
    }
    let f = raw.footer.unwrap();
    std::fs::write(FILE, w.finish(f.final_tick, f.final_hash).unwrap()).unwrap();
}

#[test]
fn v1_replay_migrates_verifies_and_upgrades() {
    let bytes = std::fs::read(FILE).expect("tests/golden_legacy/boids_v1.simrep");
    let replay = Replay::<Input>::from_bytes(&bytes).unwrap();
    assert_eq!(replay.header().schema_version, 1);
    // Outcome-verified: sim logic is unchanged since recording.
    let p = Player::<Boids>::new(replay.clone()).unwrap();
    assert!(p.verify().ok());
    let up = Replay::<Input>::from_bytes(&replay.write_upgraded(Vec::new()).unwrap()).unwrap();
    assert_eq!(up.header().schema_version, 2);
    assert_eq!(up.inputs, replay.inputs);
}
