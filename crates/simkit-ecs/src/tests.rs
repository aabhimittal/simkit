use super::*;
use serde::{Deserialize, Serialize};
use simkit_core::Runner;

#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize, simkit_hash::StateHash)]
struct Pos(i64);
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize, simkit_hash::StateHash)]
struct Vel(i64);
#[derive(
    Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize, simkit_hash::StateHash,
)]
struct Spawned(u64);
/// Derived cache: deliberately not registered, so it must not affect hashes.
#[derive(Component)]
struct Scratch(#[allow(dead_code)] u64);

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct In {
    push: i64,
}

struct App;
impl EcsApp for App {
    type Config = u32;
    type Input = In;
    type Event = i64;

    fn build(cfg: &u32, _seed: Seed, world: &mut DetWorld, schedule: &mut DetSchedule) {
        world.register::<Pos>();
        world.register::<Vel>();
        world.register_resource::<Spawned>();
        world.world.init_resource::<Spawned>();
        for i in 0..*cfg as i64 {
            world.spawn((Pos(i * 10), Vel(1 + i % 3)));
        }
        schedule.add_systems((spawn, kick, integrate, (despawn_far, tally)).chain());
    }
}

fn spawn(mut c: Commands, step: Res<Step>, mut n: ResMut<Spawned>, mut out: ResMut<Outbox<i64>>) {
    if step.tick.0.is_multiple_of(7) {
        n.0 += 1;
        c.spawn_sim((Pos(0), Vel(2), Scratch(step.tick.0)));
        out.0.push((step.tick.0 + 3, -1));
    }
}
fn kick(inbox: Res<Inbox<i64>>, inputs: Res<Inputs<In>>, mut q: Query<&mut Vel>) {
    let dv: i64 = inbox.0.iter().sum::<i64>() + inputs.inputs.iter().map(|i| i.push).sum::<i64>();
    for mut v in &mut q {
        v.0 += dv;
    }
}
fn integrate(mut q: Query<(&mut Pos, &Vel)>) {
    for (mut p, v) in &mut q {
        p.0 += v.0;
    }
}
fn despawn_far(mut c: Commands, q: Query<(Entity, &Pos)>) {
    for (e, p) in &q {
        if p.0.abs() > 500 {
            c.entity(e).despawn();
        }
    }
}
fn tally(q: Query<&Pos>, mut n: ResMut<Spawned>) {
    n.0 = n.0.wrapping_add(q.iter().count() as u64);
}

fn run(executor: &str, ticks: u64) -> u64 {
    // Rebuild the schedule with an explicit executor (no env var games in tests).
    let mut r = Runner::<EcsSim<App>>::new(&20, Seed(1));
    r.sim.schedule = DetSchedule::new(if executor == "single" {
        Executor::SingleThreaded
    } else {
        Executor::MultiThreaded
    });
    r.sim
        .schedule
        .add_systems((spawn, kick, integrate, (despawn_far, tally)).chain());
    r.sim.schedule.build(&mut r.sim.world.world).unwrap();
    for t in 0..ticks {
        r.step(
            &[In {
                push: (t % 5) as i64 - 2,
            }],
            &[InputStatus::Confirmed],
        );
    }
    r.state_hash()
}

#[test]
fn ambiguous_systems_fail_at_build_time() {
    fn a(mut n: ResMut<Spawned>) {
        n.0 += 1;
    }
    fn b(mut n: ResMut<Spawned>) {
        n.0 *= 2;
    }
    let mut w = DetWorld::new();
    w.world.init_resource::<Spawned>();
    let mut s = DetSchedule::new(Executor::SingleThreaded);
    s.add_systems((a, b));
    let e = s.build(&mut w.world).unwrap_err();
    assert!(e.contains("indeterminate run order"), "{e}");
    let mut ok = DetSchedule::new(Executor::SingleThreaded);
    ok.add_systems((a, b).chain());
    ok.build(&mut w.world).unwrap();
}

#[test]
fn executors_agree() {
    assert_eq!(run("single", 300), run("multi", 300));
}

#[test]
fn sim_ids_are_stable_and_never_reused() {
    let mut r = Runner::<EcsSim<App>>::new(&3, Seed(1));
    for _ in 0..400 {
        r.step(&[In::default()], &[InputStatus::Confirmed]);
    }
    let mut ids: Vec<u64> = sim_entities(&r.sim.world.world)
        .iter()
        .map(|e| e.0.0)
        .collect();
    let n = ids.len();
    ids.dedup();
    assert_eq!(ids.len(), n);
    assert!(r.sim.world.world.resource::<SimIdAllocator>().next >= 3 + 400 / 7);
}

#[test]
fn snapshot_restores_exactly_and_ignores_entity_layout() {
    let mut r = Runner::<EcsSim<App>>::new(&20, Seed(1));
    for t in 0..120 {
        r.step(&[In { push: t % 2 }], &[InputStatus::Confirmed]);
    }
    let (h0, mut snap) = (r.state_hash(), vec![]);
    r.save(&mut snap);
    for _ in 0..50 {
        r.step(&[In { push: 3 }], &[InputStatus::Confirmed]);
    }
    assert_ne!(r.state_hash(), h0);
    r.load(&snap).unwrap();
    assert_eq!(r.state_hash(), h0);

    // A fresh world with churned entity indices restores to the same hash.
    let mut other = Runner::<EcsSim<App>>::new(&0, Seed(1));
    for i in 0..37 {
        let e = other.sim.world.world.spawn(Scratch(i)).id();
        if i % 2 == 0 {
            other.sim.world.world.despawn(e);
        }
    }
    other.load(&snap).unwrap();
    assert_eq!(other.state_hash(), h0);
    // ... and both continue identically.
    for _ in 0..60 {
        r.step(&[In { push: 1 }], &[InputStatus::Confirmed]);
        other.step(&[In { push: 1 }], &[InputStatus::Confirmed]);
    }
    assert_eq!(r.state_hash(), other.state_hash());
}

#[test]
fn unregistered_components_do_not_affect_hash() {
    let mut a = Runner::<EcsSim<App>>::new(&5, Seed(1));
    let h = a.state_hash();
    let e = a.sim.world.entity(SimId(1)).unwrap();
    a.sim.world.world.entity_mut(e).insert(Scratch(99));
    assert_eq!(a.state_hash(), h);
    a.sim.world.world.entity_mut(e).insert(Pos(-7));
    assert_ne!(a.state_hash(), h);
    let names: Vec<_> = a.sim.subsystem_hashes().into_iter().map(|s| s.0).collect();
    assert_eq!(names, ["entities", "Pos", "Vel", "Spawned"]);
}

#[test]
fn passes_sync_test() {
    simkit_net::sync_test::<EcsSim<App>>(&20, Seed(9), 400, 8, |t| {
        vec![In {
            push: (t % 3) as i64 - 1,
        }]
    })
    .unwrap();
}
