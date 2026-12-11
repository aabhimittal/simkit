use super::*;
use simkit_core::{
    InputStatus, PlayerInputs, Runner, Seed, Simulation, Snapshot, SnapshotError, StepCtx,
};

/// A pile: walls, a floor, 40 mixed bodies falling into each other, one fast
/// CCD projectile. Contact-rich, so warm-starting matters.
struct Pile {
    p: Physics,
    hits: u64,
}

const N: u64 = 40;

impl Simulation for Pile {
    type Config = ();
    type Input = i8;
    type Event = ();

    fn new(_: &(), _: Seed) -> Self {
        let mut p = Physics::new(Self::DT, 2, Vector::new(0.0, -9.81));
        p.insert(
            0,
            RigidBodyBuilder::fixed(),
            ColliderBuilder::cuboid(20.0, 0.5),
        );
        p.insert(
            1000,
            RigidBodyBuilder::fixed().translation(Vector::new(-20.0, 10.0)),
            ColliderBuilder::cuboid(0.5, 10.0),
        );
        p.insert(
            1001,
            RigidBodyBuilder::fixed().translation(Vector::new(20.0, 10.0)),
            ColliderBuilder::cuboid(0.5, 10.0),
        );
        for i in 1..=N {
            let (x, y) = ((i % 8) as f32 * 2.2 - 8.0, 2.0 + (i / 8) as f32 * 2.1);
            let body = RigidBodyBuilder::dynamic().translation(Vector::new(x, y));
            let shape = if i % 3 == 0 {
                ColliderBuilder::ball(0.6)
            } else {
                ColliderBuilder::cuboid(0.5, 0.5)
            };
            p.insert(i, body, shape.restitution(0.2).friction(0.7));
        }
        p.insert(
            2000,
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(-18.0, 3.0))
                .linvel(Vector::new(60.0, 0.0))
                .ccd_enabled(true),
            ColliderBuilder::ball(0.3),
        );
        Self { p, hits: 0 }
    }

    fn step(&mut self, _: &mut StepCtx<()>, inp: &PlayerInputs<i8>) {
        // Input nudges body 1 sideways, so a sync test sees real input changes.
        let push = inp.inputs[0] as f32;
        if push != 0.0 {
            let h = self
                .p
                .world
                .bodies
                .iter()
                .find(|(_, b)| b.user_data == 1)
                .map(|(h, _)| h)
                .unwrap();
            self.p
                .body_mut(h)
                .apply_impulse(Vector::new(push * 3.0, 0.0), true);
        }
        self.p.step();
        self.hits += self.p.contacts().iter().filter(|c| c.started).count() as u64;
    }

    fn handle_event(&mut self, _: &mut StepCtx<()>, _: ()) {}

    fn state_hash(&self, h: &mut StableHasher) {
        self.p.hash_state(h);
        self.hits.hash_state(h);
    }
}

impl Snapshot for Pile {
    fn save(&self, out: &mut Vec<u8>) {
        self.p.save(out);
        out.extend(self.hits.to_le_bytes());
    }
    fn load(&mut self, b: &[u8]) -> Result<(), SnapshotError> {
        let (p, h) = b.split_at(b.len() - 8);
        self.p.load(p)?;
        self.hits = u64::from_le_bytes(h.try_into().unwrap());
        Ok(())
    }
}

fn input(t: u64) -> i8 {
    [0, 0, 1, -1, 0, 1][(t / 20 % 6) as usize]
}

fn step(r: &mut Runner<Pile>) {
    let t = r.tick.0;
    r.step(&[input(t)], &[InputStatus::Confirmed]);
}

#[test]
fn sync_test_passes_on_a_contact_rich_pile() {
    simkit_net::sync_test::<Pile>(&(), Seed(1), 300, 8, |t| vec![input(t)]).unwrap();
}

#[test]
fn full_snapshot_resumes_exactly_but_positions_only_does_not() {
    let mut a = Runner::<Pile>::new(&(), Seed(1));
    (0..90).for_each(|_| step(&mut a));
    let mut snap = vec![];
    a.save(&mut snap);

    // Naive: a fresh world with only poses and velocities copied (no contact cache).
    let mut naive = Runner::<Pile>::new(&(), Seed(1));
    let src: Vec<_> = a
        .sim
        .p
        .world
        .bodies
        .iter()
        .map(|(_, b)| b.clone())
        .collect();
    for (_, b) in naive.sim.p.world.bodies.iter_mut() {
        let s = src.iter().find(|s| s.user_data == b.user_data).unwrap();
        b.set_position(*s.position(), true);
        b.set_linvel(s.linvel(), true);
        b.set_angvel(s.angvel(), true);
    }
    naive.sim.hits = a.sim.hits;
    naive.tick = a.tick;
    assert_eq!(
        naive.state_hash(),
        a.state_hash(),
        "same hashed state at the copy"
    );

    let mut full = Runner::<Pile>::new(&(), Seed(1));
    full.load(&snap).unwrap();
    for _ in 0..60 {
        step(&mut a);
        step(&mut full);
        step(&mut naive);
    }
    assert_eq!(full.state_hash(), a.state_hash());
    assert_ne!(
        naive.state_hash(),
        a.state_hash(),
        "warm-start cache matters"
    );
}

#[test]
fn contacts_are_ids_sorted_and_snapshot_bytes_are_stable() {
    let mut r = Runner::<Pile>::new(&(), Seed(1));
    let mut seen = 0;
    for _ in 0..120 {
        step(&mut r);
        let c = r.sim.p.contacts();
        assert!(c.windows(2).all(|w| w[0] <= w[1]));
        assert!(c.iter().all(|c| c.a < c.b && c.b != u64::MAX));
        seen += c.len();
    }
    assert!(seen > 20, "the pile must actually collide ({seen})");
    assert!(r.sim.hits > 0);
    let (mut s1, mut s2) = (vec![], vec![]);
    r.save(&mut s1);
    let mut r2 = Runner::<Pile>::new(&(), Seed(1));
    r2.load(&s1).unwrap();
    r2.save(&mut s2);
    assert_eq!(s1, s2);
}
