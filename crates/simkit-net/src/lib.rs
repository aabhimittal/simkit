//! Netcode sessions (spec §15): sync test, lockstep and rollback over any
//! [`Transport`], plus a deterministic link simulator.

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use simkit_core::{Runner, Seed, Snapshot};

pub mod session;
pub mod transport;

pub use session::{Advance, Desync, LocalReport, NetStats, SessionConfig, SessionKind, run_local};
pub use session::{LockstepSession, RollbackSession};
pub use transport::{LinkConfig, LinkSim, MemHub, MemTransport, PeerId, Transport, UdpTransport};

/// Wire messages (postcard). Acks and quality reports ride on every `Input`
/// message instead of being separate packets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Msg<I> {
    /// Sender's inputs for ticks `start_tick..start_tick + inputs.len()` (redundant
    /// resend of everything not yet acked), plus how many of *our* inputs it has
    /// (`ack`), its current tick and its frame-advantage estimate.
    Input {
        start_tick: u64,
        inputs: Vec<I>,
        ack: u64,
        tick: u64,
        advantage: i32,
    },
    /// State hash after `tick` steps with fully confirmed inputs.
    Checksum { tick: u64, hash: u64 },
}

pub const MAX_MSG_BYTES: usize = 1200;
pub const MAX_INPUTS_PER_MSG: usize = 64;

pub fn encode<I: Serialize>(m: &Msg<I>) -> Vec<u8> {
    postcard::to_allocvec(m).expect("message serialises")
}

/// Malformed, oversized or over-long messages decode to `None` (dropped and counted).
pub fn decode<I: DeserializeOwned>(b: &[u8]) -> Option<Msg<I>> {
    if b.len() > MAX_MSG_BYTES {
        return None;
    }
    let m: Msg<I> = postcard::from_bytes(b).ok()?;
    match &m {
        Msg::Input {
            inputs, start_tick, ..
        } if inputs.len() > MAX_INPUTS_PER_MSG
            || start_tick.checked_add(inputs.len() as u64).is_none() =>
        {
            None
        }
        _ => Some(m),
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[error(
    "sync test failed at tick {tick}: first run {expected:#018x}, re-simulation {actual:#018x}; differing subsystems: {subsystems:?}"
)]
pub struct SyncTestError {
    pub tick: u64,
    pub expected: u64,
    pub actual: u64,
    pub subsystems: Vec<String>,
}

/// Spec §15.2: every tick, roll back `distance` ticks and re-simulate with the same
/// inputs; the hash must match the first run. Catches non-snapshotted state and
/// hidden nondeterminism without any networking.
pub fn sync_test<S: Snapshot>(
    cfg: &S::Config,
    seed: Seed,
    ticks: u64,
    distance: u64,
    mut input: impl FnMut(u64) -> Vec<S::Input>,
) -> Result<(), SyncTestError> {
    let distance = distance.max(1);
    let mut r = Runner::<S>::new(cfg, seed);
    let ring = (distance + 1) as usize;
    let mut snaps: Vec<Vec<u8>> = vec![Vec::new(); ring];
    let mut inputs: Vec<Vec<S::Input>> = vec![Vec::new(); ring];
    let mut hashes: Vec<u64> = vec![0; ring];
    let mut subs: Vec<Vec<(String, u64)>> = vec![Vec::new(); ring];
    for t in 0..ticks {
        let slot = (t % ring as u64) as usize;
        r.save(&mut snaps[slot]);
        inputs[slot] = input(t);
        r.step_confirmed(&inputs[slot]);
        hashes[slot] = r.state_hash();
        subs[slot] = r.subsystem_hashes();
        if t + 1 >= distance {
            let from = t + 1 - distance;
            let mut re = Runner::<S>::new(cfg, seed);
            re.load(&snaps[(from % ring as u64) as usize])
                .expect("own snapshot loads");
            for u in from..=t {
                let s = (u % ring as u64) as usize;
                re.step_confirmed(&inputs[s]);
                let h = re.state_hash();
                if h != hashes[s] {
                    let actual = re.subsystem_hashes();
                    let subsystems = subs[s]
                        .iter()
                        .filter(|e| !actual.contains(e))
                        .map(|e| e.0.clone())
                        .collect();
                    return Err(SyncTestError {
                        tick: u + 1,
                        expected: hashes[s],
                        actual: h,
                        subsystems,
                    });
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
