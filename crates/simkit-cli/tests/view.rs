//! Viewer sessions (spec §14.4/§14.5) on the real sims, without a window.

use simkit_replay::RawReplay;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn scrubbing_back_reproduces_the_forward_pass_exactly() {
    let reg = simkit_cli::default_registry();
    for name in ["boids_flock", "ecs_traffic", "net_arena"] {
        let path = root().join(format!("tests/golden/{name}.simrep"));
        let mut s = simkit_cli::view_sessions(&reg, Some(path.clone()), None, None)
            .unwrap()
            .pop()
            .unwrap();
        let end = s.end().unwrap();
        let probes = [end - 1, end / 2, 61, 60, 59, 1];
        let mut hashes = vec![s.state_hash()];
        let mut draws = Vec::new();
        while s.tick() < end {
            s.step();
            hashes.push(s.state_hash());
            if probes.contains(&s.tick()) {
                draws.push((s.tick(), s.draw().to_vec()));
            }
        }
        let footer = RawReplay::parse(&std::fs::read(&path).unwrap())
            .unwrap()
            .footer
            .unwrap();
        assert_eq!(
            hashes[end as usize], footer.final_hash,
            "{name}: session = recording"
        );
        if name != "net_arena" {
            assert!(!s.draw().is_empty(), "{name} draws");
        }
        for (t, d) in draws.into_iter().rev() {
            s.seek(t).unwrap();
            assert_eq!(s.tick(), t);
            assert_eq!(s.state_hash(), hashes[t as usize], "{name} hash at {t}");
            assert_eq!(s.draw(), &d[..], "{name} draw at {t}");
        }
        s.seek(0).unwrap();
        assert_eq!(s.state_hash(), hashes[0]);
    }
}

#[test]
fn live_sessions_are_deterministic_and_seekable() {
    let reg = simkit_cli::default_registry();
    let sc = root().join("scenarios/ecs_traffic.toml");
    let mut v = simkit_cli::view_sessions(&reg, None, Some(sc), None).unwrap();
    let mut w = simkit_cli::view_sessions(
        &reg,
        None,
        Some(root().join("scenarios/ecs_traffic.toml")),
        None,
    )
    .unwrap();
    let (a, b) = (&mut v[0], &mut w[0]);
    assert_eq!(a.end(), None);
    let mut at_150 = 0;
    for _ in 0..300 {
        a.step();
        b.step();
        assert_eq!(a.state_hash(), b.state_hash());
        if a.tick() == 150 {
            at_150 = a.state_hash();
        }
    }
    assert!(a.metrics().contains_key("avg_speed"));
    a.seek(150).unwrap();
    assert_eq!(a.state_hash(), at_150);
}

/// M10 exit criterion: the diff view on the nondeterministic demo. Two live runs
/// agree until the market opens, then their state and drawn traders differ.
#[test]
fn diff_shows_the_nondeterministic_market() {
    let reg = simkit_cli::default_registry();
    let sc = || Some(root().join("scenarios/nondeterministic.toml"));
    let (mut a, mut b) = (
        simkit_cli::view_sessions(&reg, None, sc(), None)
            .unwrap()
            .pop()
            .unwrap(),
        simkit_cli::view_sessions(&reg, None, sc(), None)
            .unwrap()
            .pop()
            .unwrap(),
    );
    let mut first = None;
    while a.tick() < 1_300 && first.is_none() {
        a.step();
        b.step();
        if a.state_hash() != b.state_hash() {
            first = Some(a.tick());
        }
    }
    // Market opens at 1200; the HashMap order can coincide, so allow a few ticks.
    let t = first.expect("runs diverge");
    assert!((1_201..1_300).contains(&t), "diverged at {t}");
    assert_ne!(
        a.draw(),
        b.draw(),
        "differing traders are drawn differently"
    );
    let differs: Vec<_> = a
        .subsystem_hashes()
        .into_iter()
        .zip(b.subsystem_hashes())
        .filter(|(x, y)| x.1 != y.1)
        .map(|(x, _)| x.0)
        .collect();
    assert_eq!(differs, ["market"]);
}
