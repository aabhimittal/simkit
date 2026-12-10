use super::*;
use simkit_core::{InputStatus, Runner, Simulation};
use simkit_ecs::Executor;

fn cfg(physics: bool) -> Config {
    Config {
        physics,
        length: 160.0,
        light_at: 100.0,
        green_ticks: 300,
        red_ticks: 200,
        debris_every: 90,
        ..Config::default()
    }
}

fn run(c: &Config, ex: Executor, ticks: u64) -> Runner<TrafficSim> {
    let mut r = Runner::<TrafficSim>::new(c, Seed(5));
    r.sim = TrafficSim::with_executor(c, Seed(5), ex);
    for t in 0..ticks {
        r.step(&[rush_bot(t, 0, Seed(5))], &[InputStatus::Confirmed]);
    }
    r
}

/// M8 acceptance: hash, snapshot and sync test green without physics.
#[test]
fn m8_sync_test_without_physics() {
    simkit_net::sync_test::<TrafficSim>(&cfg(false), Seed(5), 900, 8, |t| {
        vec![rush_bot(t, 0, Seed(5))]
    })
    .unwrap();
}

/// M9 acceptance: the same with every car and piece of debris a Rapier body.
#[test]
fn m9_sync_test_with_physics() {
    simkit_net::sync_test::<TrafficSim>(&cfg(true), Seed(5), 500, 8, |t| {
        vec![rush_bot(t, 0, Seed(5))]
    })
    .unwrap();
}

#[test]
fn executors_agree_with_and_without_physics() {
    for physics in [false, true] {
        let c = cfg(physics);
        let ticks = if physics { 300 } else { 900 };
        let a = run(&c, Executor::SingleThreaded, ticks).state_hash();
        let b = run(&c, Executor::MultiThreaded, ticks).state_hash();
        assert_eq!(a, b, "physics={physics}");
    }
}

#[test]
fn traffic_flows_stops_at_red_and_crashes_into_debris() {
    // 40 s: cars flow, then queue behind the light back to the entrance.
    let r = run(&cfg(false), Executor::SingleThreaded, 2400);
    let t = *r.sim.world.world.resource::<Tally>();
    assert!(t.spawned > 40 && t.exited > 10, "{t:?}");
    // During a red phase (ticks 300..500) nobody crosses the stop line.
    let mut r = run(&cfg(false), Executor::SingleThreaded, 300);
    let before: Vec<(SimId, f32)> = cars(&mut r);
    for t in 300..480 {
        r.step(&[Input::default()], &[InputStatus::Confirmed]);
        assert!(r.sim.world.world.resource::<Signal>().red, "tick {t}");
    }
    for (id, s) in cars(&mut r) {
        let was = before.iter().find(|b| b.0 == id).map(|b| b.1);
        if was.is_some_and(|w| w < 99.0) {
            assert!(s < 100.0, "car {id:?} ran the red light: {s}");
        }
    }

    let p = run(&cfg(true), Executor::SingleThreaded, 1200);
    let t = *p.sim.world.world.resource::<Tally>();
    assert!(t.crashes > 0 && t.exited > 0, "{t:?}");
}

fn cars(r: &mut Runner<TrafficSim>) -> Vec<(SimId, f32)> {
    let w = &mut r.sim.world.world;
    let mut q = w.query::<(&SimId, &Car)>();
    q.iter(w).map(|(i, c)| (*i, c.s)).collect()
}

#[test]
fn snapshot_mid_run_resumes_exactly_with_physics() {
    let c = cfg(true);
    let mut a = run(&c, Executor::SingleThreaded, 200);
    let mut snap = vec![];
    a.save(&mut snap);
    let mut b = Runner::<TrafficSim>::new(&c, Seed(5));
    b.load(&snap).unwrap();
    assert_eq!(a.state_hash(), b.state_hash());
    for t in 200..400 {
        let i = [rush_bot(t, 0, Seed(5))];
        a.step(&i, &[InputStatus::Confirmed]);
        b.step(&i, &[InputStatus::Confirmed]);
    }
    assert_eq!(a.state_hash(), b.state_hash());
    let names: Vec<_> = a.sim.subsystem_hashes().into_iter().map(|s| s.0).collect();
    assert_eq!(
        names,
        [
            "entities",
            "Car",
            "Driver",
            "Debris",
            "RigidBodyComponent",
            "BodyPose",
            "Signal",
            "Tally",
            "Physics"
        ]
    );
}
