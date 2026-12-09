//! Golden replays and exact-metric baselines, as `cargo test` sees them.

use simkit_bench::{Baseline, RunOptions, Scenario};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn simreps(dir: &str) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(root().join(dir))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "simrep"))
        .collect();
    v.sort();
    v
}

#[test]
fn golden_replays_verify() {
    let reg = simkit_cli::default_registry();
    let files: Vec<PathBuf> = simreps("tests/golden")
        .into_iter()
        .chain(simreps("tests/golden_legacy"))
        .collect();
    assert!(files.len() >= 3, "{files:?}");
    for f in files {
        let b = std::fs::read(&f).unwrap();
        let rep = reg.for_replay(&b).unwrap().verify(&b).unwrap();
        assert!(rep.ok(), "{}: {rep:?}", f.display());
    }
}

#[test]
fn exact_metric_baseline_holds() {
    let reg = simkit_cli::default_registry();
    let sc = Scenario::load(root().join("scenarios/boids_flock.toml")).unwrap();
    let r = reg
        .get(&sc.sim)
        .unwrap()
        .run(&sc, &RunOptions::default())
        .unwrap();
    let base: Baseline = serde_json::from_slice(
        &std::fs::read(Baseline::path(&root().join("bench/baselines"), &sc.name)).unwrap(),
    )
    .unwrap();
    assert_eq!(base.diff(&r), Vec::<String>::new());
}
