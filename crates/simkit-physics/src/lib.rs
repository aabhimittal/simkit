//! Determinism layer over Rapier 2D (spec §13).
//!
//! Rapier with `enhanced-determinism` gives bit-identical results across
//! platforms *if* you drive it right. This crate does the driving:
//!
//! * **Stepping**: `dt` is the sim tick (or tick / substeps, an integer count),
//!   one pipeline step per substep, called from one fixed place.
//! * **Identity**: every body and collider carries its owner's id in
//!   `user_data`. Hashing and events use that id, never Rapier handles.
//! * **Events**: collision events are collected, mapped to ids and sorted, so
//!   broad-phase order never leaks into game logic.
//! * **Complete snapshots**: the whole Rapier world, contact cache included.
//!   Saving only positions and velocities diverges after a restore because the
//!   solver warm-starts from cached impulses; the sync test proves this one doesn't.

use rapier2d::prelude::*;
use serde::{Deserialize, Serialize};
use simkit_core::{Rational, SnapshotError, StableHasher, StateHash};
use std::sync::Mutex;

pub use rapier2d;

/// A collision between two ids, `a < b`, as the sim sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Contact {
    pub a: u64,
    pub b: u64,
    pub started: bool,
}

#[derive(Default)]
struct Collector(Mutex<Vec<CollisionEvent>>);

impl EventHandler for Collector {
    fn handle_collision_event(
        &self,
        _: &RigidBodySet,
        _: &ColliderSet,
        event: CollisionEvent,
        _: Option<&ContactPair>,
    ) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(event);
    }
    fn handle_contact_force_event(
        &self,
        _: Real,
        _: &RigidBodySet,
        _: &ColliderSet,
        _: &ContactPair,
        _: Real,
    ) {
    }
    fn handle_soft_body_tear_event(&self, _: &SoftBodySet, _: &SoftBodyTearEvent) {}
}

#[derive(Serialize, Deserialize)]
#[cfg_attr(feature = "ecs", derive(bevy_ecs::resource::Resource))]
pub struct Physics {
    /// Rapier's own bundle: every set, the islands, broad and narrow phase
    /// (contact cache) and the integration parameters. Its serde form is the
    /// snapshot. CCD scratch and the pipeline are workspace and skipped by Rapier.
    pub world: PhysicsWorld,
    substeps: u32,
    /// This tick's sorted contacts. Output of `step`, consumed in the same tick.
    #[serde(skip)]
    contacts: Vec<Contact>,
}

impl Physics {
    /// `dt` is the sim tick; each `step` runs `substeps` (≥ 1) pipeline steps.
    pub fn new(dt: Rational, substeps: u32, gravity: Vector) -> Self {
        let substeps = substeps.max(1);
        let mut world = PhysicsWorld::new();
        world.gravity = gravity;
        // Exactly the tick (one correctly rounded division), not a measured frame time.
        world.integration_parameters.dt = dt.num as f32 / (dt.den * substeps as u64) as f32;
        Self {
            world,
            substeps,
            contacts: vec![],
        }
    }

    /// Insert a body with one collider, both tagged with `id`.
    pub fn insert(
        &mut self,
        id: u64,
        body: RigidBodyBuilder,
        collider: ColliderBuilder,
    ) -> RigidBodyHandle {
        let (h, _) = self.world.insert(
            body.user_data(id as u128),
            collider
                .user_data(id as u128)
                .active_events(ActiveEvents::COLLISION_EVENTS),
        );
        h
    }

    /// Remove a body and its colliders.
    pub fn remove(&mut self, h: RigidBodyHandle) {
        self.world.remove_body_with_colliders(h, true);
    }

    pub fn step(&mut self) {
        let events = Collector::default();
        for _ in 0..self.substeps {
            self.world.step_with_events(&(), &events);
        }
        let cs = &self.world.colliders;
        let id = |h: ColliderHandle| cs.get(h).map_or(u64::MAX, |c| c.user_data as u64);
        self.contacts = events
            .0
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .into_iter()
            .map(|e| {
                let (x, y) = (id(e.collider1()), id(e.collider2()));
                Contact {
                    a: x.min(y),
                    b: x.max(y),
                    started: e.started(),
                }
            })
            .collect();
        // Raw order follows the broad phase; sort before the sim sees it.
        self.contacts.sort_unstable();
    }

    /// Contacts from the last `step`, sorted by `(a, b, started)`.
    pub fn contacts(&self) -> &[Contact] {
        &self.contacts
    }

    pub fn body(&self, h: RigidBodyHandle) -> &RigidBody {
        &self.world.bodies[h]
    }
    pub fn body_mut(&mut self, h: RigidBodyHandle) -> &mut RigidBody {
        &mut self.world.bodies[h]
    }

    pub fn save(&self, out: &mut Vec<u8>) {
        out.extend(postcard::to_allocvec(self).expect("serialise physics"));
    }
    pub fn load(&mut self, bytes: &[u8]) -> Result<(), SnapshotError> {
        *self = postcard::from_bytes(bytes).map_err(|e| SnapshotError(e.to_string()))?;
        Ok(())
    }
}

/// Bodies sorted by id: position, rotation, velocities, sleep state. The contact
/// cache is derived (rebuilt from these) so it is snapshotted but not hashed.
impl StateHash for Physics {
    fn hash_state(&self, h: &mut StableHasher) {
        let mut bodies: Vec<(u64, &RigidBody)> = self
            .world
            .bodies
            .iter()
            .map(|(_, b)| (b.user_data as u64, b))
            .collect();
        bodies.sort_unstable_by_key(|b| b.0);
        bodies.len().hash_state(h);
        for (id, b) in bodies {
            let (p, r, v) = (b.translation(), b.rotation(), b.linvel());
            id.hash_state(h);
            [p.x, p.y, r.re, r.im, v.x, v.y, b.angvel()].hash_state(h);
            b.is_sleeping().hash_state(h);
        }
    }
}

#[cfg(feature = "ecs")]
pub mod ecs;

#[cfg(test)]
mod tests;
