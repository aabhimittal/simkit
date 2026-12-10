//! ECS bridge (spec §13.5): `Physics` as a registered `DetWorld` resource, so it
//! is hashed and snapshotted with everything else, plus pose sync.

use crate::Physics;
use bevy_ecs::prelude::*;
use rapier2d::prelude::{ColliderBuilder, RigidBodyBuilder, RigidBodyHandle};
use serde::{Deserialize, Serialize};
use simkit_core::{StableHasher, StateHash};
use simkit_ecs::{DetWorld, SpawnSimExt};

/// Links an entity to its body. Registered so it survives restore (Rapier
/// handles are stable across its own snapshot), but never hashed: handles are
/// allocation order, and the body itself is hashed by id inside `Physics`.
#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct RigidBodyComponent {
    pub handle: RigidBodyHandle,
}

impl StateHash for RigidBodyComponent {
    fn hash_state(&self, _: &mut StableHasher) {}
}

/// The body's pose and velocity, copied from physics after each step.
#[derive(
    Component,
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Serialize,
    Deserialize,
    simkit_hash::StateHash,
)]
pub struct BodyPose {
    pub pos: [f32; 2],
    pub angle: f32,
    pub vel: [f32; 2],
}

/// Register the physics state with a world and insert it.
pub fn install(world: &mut DetWorld, physics: Physics) {
    world.register_resource::<Physics>();
    world.register::<RigidBodyComponent>();
    world.register::<BodyPose>();
    world.world.insert_resource(physics);
}

/// One physics step per tick, from wherever the app places this system.
pub fn step_physics(mut p: ResMut<Physics>) {
    p.step();
}

pub fn sync_poses(p: Res<Physics>, mut q: Query<(&RigidBodyComponent, &mut BodyPose)>) {
    for (rb, mut pose) in &mut q {
        let b = p.body(rb.handle);
        let (t, v) = (b.translation(), b.linvel());
        *pose = BodyPose {
            pos: [t.x, t.y],
            angle: b.rotation().angle(),
            vel: [v.x, v.y],
        };
    }
}

pub trait PhysicsCommandsExt {
    /// Spawn an entity with a body tagged by its `SimId`.
    fn spawn_body(
        &mut self,
        bundle: impl Bundle,
        body: RigidBodyBuilder,
        collider: ColliderBuilder,
    );
    /// Despawn an entity and remove its body in the same command.
    fn despawn_body(&mut self, entity: Entity, handle: RigidBodyHandle);
}

impl PhysicsCommandsExt for Commands<'_, '_> {
    fn spawn_body(
        &mut self,
        bundle: impl Bundle,
        body: RigidBodyBuilder,
        collider: ColliderBuilder,
    ) {
        self.spawn_sim_with(move |id, w| {
            let handle = w.resource_mut::<Physics>().insert(id.0, body, collider);
            (bundle, RigidBodyComponent { handle }, BodyPose::default())
        });
    }
    fn despawn_body(&mut self, entity: Entity, handle: RigidBodyHandle) {
        self.queue(move |w: &mut World| {
            w.resource_mut::<Physics>().remove(handle);
            w.despawn(entity);
        });
    }
}
