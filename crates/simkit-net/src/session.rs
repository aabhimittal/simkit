//! Lockstep and rollback sessions (spec §15.1, §15.3–15.5).

use crate::{MAX_INPUTS_PER_MSG, Msg, PeerId, Transport, decode, encode};
use serde::Serialize;
use simkit_core::{InputStatus, Runner, Seed, Simulation, Snapshot};
use simkit_replay::{RecordOptions, Recorder, ReplayError, VersionedInput};
use std::collections::{BTreeMap, VecDeque};
use std::io::Write;

#[derive(Clone, Debug)]
pub struct SessionConfig {
    pub players: u8,
    pub local: PeerId,
    /// Local input for frame f applies to tick f + input_delay.
    pub input_delay: u64,
    /// Rollback window; the session stalls rather than predict further.
    pub max_prediction: u64,
    pub checksum_every: u64,
    /// When ahead of a peer, skip one tick in every `skip_every` frames.
    pub skip_every: u64,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            players: 2,
            local: 0,
            input_delay: 2,
            max_prediction: 8,
            checksum_every: 30,
            skip_every: 10,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Desync {
    pub tick: u64,
    pub peer: PeerId,
    pub local: u64,
    pub remote: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct NetStats {
    pub rollbacks: u64,
    pub resimulated_ticks: u64,
    pub max_rollback: u64,
    pub stalls: u64,
    pub skips: u64,
    pub dropped_msgs: u64,
    pub checksums_matched: u64,
    pub desync: Option<Desync>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advance {
    Advanced,
    /// Waiting for remote inputs.
    Stalled,
    /// Ahead of a peer; yielding a frame for time sync.
    Skipped,
}

/// Input bookkeeping shared by both session kinds.
struct Core<I, T> {
    cfg: SessionConfig,
    transport: T,
    /// Confirmed inputs per player, contiguous from tick 0.
    confirmed: Vec<Vec<I>>,
    /// How many of our inputs each peer has acknowledged.
    acked: Vec<u64>,
    remote_tick: Vec<u64>,
    remote_adv: Vec<i32>,
    local_cs: BTreeMap<u64, u64>,
    remote_cs: BTreeMap<(PeerId, u64), u64>,
    stats: NetStats,
    inbox: Vec<(PeerId, Vec<u8>)>,
}

impl<I: Clone + Default + Serialize + serde::de::DeserializeOwned + PartialEq, T: Transport>
    Core<I, T>
{
    fn new(cfg: SessionConfig, transport: T) -> Self {
        let n = cfg.players as usize;
        let mut confirmed = vec![Vec::new(); n];
        // Ticks before the first input can arrive use the default input, on every peer.
        for c in &mut confirmed {
            c.resize(cfg.input_delay as usize, I::default());
        }
        Self {
            cfg,
            transport,
            confirmed,
            acked: vec![0; n],
            remote_tick: vec![0; n],
            remote_adv: vec![0; n],
            local_cs: BTreeMap::new(),
            remote_cs: BTreeMap::new(),
            stats: NetStats::default(),
            inbox: Vec::new(),
        }
    }

    fn remotes(&self) -> impl Iterator<Item = PeerId> + use<I, T> {
        let (n, me) = (self.cfg.players, self.cfg.local);
        (0..n).filter(move |&p| p != me)
    }

    /// Ticks `< horizon` have confirmed inputs from every player.
    fn horizon(&self) -> u64 {
        self.confirmed
            .iter()
            .map(|c| c.len() as u64)
            .min()
            .unwrap_or(0)
    }

    fn push_local(&mut self, tick: u64, input: I) {
        let c = &mut self.confirmed[self.cfg.local as usize];
        if c.len() as u64 == tick + self.cfg.input_delay {
            c.push(input);
        }
    }

    fn poll(&mut self) {
        self.transport.recv(&mut self.inbox);
        for (from, bytes) in std::mem::take(&mut self.inbox) {
            if from >= self.cfg.players || from == self.cfg.local {
                self.stats.dropped_msgs += 1;
                continue;
            }
            match decode::<I>(&bytes) {
                None => self.stats.dropped_msgs += 1,
                Some(Msg::Input {
                    start_tick,
                    inputs,
                    ack,
                    tick,
                    advantage,
                }) => {
                    let c = &mut self.confirmed[from as usize];
                    let have = c.len() as u64;
                    if start_tick <= have {
                        c.extend(inputs.into_iter().skip((have - start_tick) as usize));
                    }
                    let mine = self.confirmed[self.cfg.local as usize].len() as u64;
                    self.acked[from as usize] = self.acked[from as usize].max(ack.min(mine));
                    self.remote_tick[from as usize] = self.remote_tick[from as usize].max(tick);
                    self.remote_adv[from as usize] = advantage;
                }
                Some(Msg::Checksum { tick, hash }) => {
                    self.remote_cs.insert((from, tick), hash);
                    self.compare_checksum(from, tick);
                }
            }
        }
    }

    fn compare_checksum(&mut self, peer: PeerId, tick: u64) {
        if let (Some(&l), Some(&r)) = (self.local_cs.get(&tick), self.remote_cs.get(&(peer, tick)))
        {
            self.remote_cs.remove(&(peer, tick));
            if l == r {
                self.stats.checksums_matched += 1;
            } else if self.stats.desync.is_none() {
                self.stats.desync = Some(Desync {
                    tick,
                    peer,
                    local: l,
                    remote: r,
                });
            }
        }
    }

    /// `hash` is the final (verified) state hash after `tick` steps.
    fn final_checksum(&mut self, tick: u64, hash: u64) {
        self.local_cs.insert(tick, hash);
        for p in self.remotes() {
            self.transport
                .send(p, &encode::<I>(&Msg::Checksum { tick, hash }));
            self.compare_checksum(p, tick);
        }
    }

    fn advantage(&self, p: PeerId, now: u64) -> i32 {
        (now as i64 - self.remote_tick[p as usize] as i64) as i32
    }

    /// GGPO time sync: (local_adv - remote_adv) / 2 cancels the latency term.
    fn ahead(&self, now: u64) -> bool {
        self.remotes()
            .any(|p| (self.advantage(p, now) - self.remote_adv[p as usize]) / 2 >= 1)
    }

    fn send_inputs(&mut self, now: u64) {
        let me = self.cfg.local as usize;
        for p in self.remotes() {
            let mine = &self.confirmed[me];
            let start =
                self.acked[p as usize].max(mine.len().saturating_sub(MAX_INPUTS_PER_MSG) as u64);
            let msg = Msg::Input {
                start_tick: start,
                inputs: mine[start as usize..].to_vec(),
                ack: self.confirmed[p as usize].len() as u64,
                tick: now,
                advantage: self.advantage(p, now),
            };
            self.transport.send(p, &encode(&msg));
        }
    }

    fn inputs_for(&self, t: u64) -> (Vec<I>, Vec<InputStatus>) {
        self.confirmed
            .iter()
            .map(|c| match c.get(t as usize) {
                Some(i) => (i.clone(), InputStatus::Confirmed),
                None => (
                    c.last().cloned().unwrap_or_default(),
                    InputStatus::Predicted,
                ),
            })
            .unzip()
    }
}

/// Re-simulate confirmed inputs from tick 0 into a `.simrep` (desync capture).
fn write_replay<S: Simulation, W: Write>(
    cfg: &S::Config,
    seed: Seed,
    confirmed: &[Vec<S::Input>],
    ticks: u64,
    sim_name: &str,
    w: W,
) -> Result<W, ReplayError>
where
    S::Input: VersionedInput,
{
    // Checkpoint every tick: a forensic file, and divergences can heal between
    // sparse checkpoints. Lets `bisect --against` name the exact tick.
    let opts = RecordOptions {
        sim_name: sim_name.into(),
        players: confirmed.len() as u8,
        checkpoint_every: 1,
        ..Default::default()
    };
    let mut rec = Recorder::<S, W>::new(w, cfg, seed, &opts, None)?;
    let mut r = Runner::<S>::new(cfg, seed);
    for t in 0..ticks as usize {
        let inputs: Vec<S::Input> = confirmed.iter().map(|c| c[t].clone()).collect();
        r.step_confirmed(&inputs);
        rec.record(&inputs, &r)?;
    }
    rec.finish(&r)
}

/// Advance only when every player's input for the tick is confirmed. Suits
/// large-state sims where rollback is unaffordable (spec §15.9).
pub struct LockstepSession<S: Simulation, T: Transport> {
    pub runner: Runner<S>,
    core: Core<S::Input, T>,
    sim_cfg: S::Config,
}

impl<S: Simulation, T: Transport> LockstepSession<S, T>
where
    S::Input: VersionedInput,
{
    pub fn new(sim_cfg: &S::Config, seed: Seed, cfg: SessionConfig, transport: T) -> Self {
        Self {
            runner: Runner::new(sim_cfg, seed),
            core: Core::new(cfg, transport),
            sim_cfg: sim_cfg.clone(),
        }
    }

    pub fn advance(&mut self, local: S::Input) -> Advance {
        self.core.poll();
        let t = self.runner.tick.0;
        self.core.push_local(t, local);
        let res = if t < self.core.horizon() {
            let (inputs, status) = self.core.inputs_for(t);
            self.runner.step(&inputs, &status);
            if (t + 1).is_multiple_of(self.core.cfg.checksum_every) {
                self.core.final_checksum(t + 1, self.runner.state_hash());
            }
            Advance::Advanced
        } else {
            self.core.stats.stalls += 1;
            Advance::Stalled
        };
        self.core.send_inputs(self.runner.tick.0);
        res
    }

    pub fn stats(&self) -> &NetStats {
        &self.core.stats
    }
    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.core.transport
    }
    pub fn write_replay<W: Write>(&self, sim_name: &str, w: W) -> Result<W, ReplayError> {
        write_replay::<S, W>(
            &self.sim_cfg,
            self.runner.seed,
            &self.core.confirmed,
            self.runner.tick.0,
            sim_name,
            w,
        )
    }
}

/// GGPO-style prediction + rollback (spec §15.3).
pub struct RollbackSession<S: Snapshot, T: Transport> {
    pub runner: Runner<S>,
    core: Core<S::Input, T>,
    sim_cfg: S::Config,
    /// Snapshot of the state *before* stepping tick t, at index t % len.
    ring: Vec<(u64, Vec<u8>)>,
    /// Inputs used for ticks `used_base..runner.tick`.
    used: VecDeque<Vec<S::Input>>,
    used_base: u64,
    /// Every tick < verified was stepped with inputs now known to be correct.
    verified: u64,
    pending_cs: BTreeMap<u64, u64>,
    frame: u64,
}

impl<S: Snapshot, T: Transport> RollbackSession<S, T>
where
    S::Input: VersionedInput,
{
    pub fn new(sim_cfg: &S::Config, seed: Seed, cfg: SessionConfig, transport: T) -> Self {
        let ring = vec![(u64::MAX, Vec::new()); cfg.max_prediction as usize + 1];
        Self {
            runner: Runner::new(sim_cfg, seed),
            core: Core::new(cfg, transport),
            sim_cfg: sim_cfg.clone(),
            ring,
            used: VecDeque::new(),
            used_base: 0,
            verified: 0,
            pending_cs: BTreeMap::new(),
            frame: 0,
        }
    }

    pub fn stats(&self) -> &NetStats {
        &self.core.stats
    }
    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.core.transport
    }
    /// Ticks whose inputs are confirmed for every player.
    pub fn confirmed_tick(&self) -> u64 {
        self.verified
    }

    pub fn advance(&mut self, local: S::Input) -> Advance {
        self.frame += 1;
        self.core.poll();
        self.reconcile();
        let now = self.runner.tick.0;
        let cfg = &self.core.cfg;
        let res = if now >= self.core.horizon() + cfg.max_prediction {
            self.core.stats.stalls += 1;
            Advance::Stalled
        } else if self.frame.is_multiple_of(cfg.skip_every) && self.core.ahead(now) {
            self.core.stats.skips += 1;
            Advance::Skipped
        } else {
            self.core.push_local(now, local);
            self.step_one();
            Advance::Advanced
        };
        self.core.send_inputs(self.runner.tick.0);
        res
    }

    fn step_one(&mut self) {
        let t = self.runner.tick.0;
        let slot = (t % self.ring.len() as u64) as usize;
        let mut buf = std::mem::take(&mut self.ring[slot].1);
        self.runner.save(&mut buf);
        self.ring[slot] = (t, buf);
        let (inputs, status) = self.core.inputs_for(t);
        self.runner.step(&inputs, &status);
        self.used.push_back(inputs);
        if (t + 1).is_multiple_of(self.core.cfg.checksum_every) {
            self.pending_cs.insert(t + 1, self.runner.state_hash());
        }
    }

    /// Roll back to the first tick whose used input differs from a newly
    /// confirmed one, then advance `verified` and emit final checksums.
    fn reconcile(&mut self) {
        let now = self.runner.tick.0;
        let bad = (self.verified..now).find(|&t| {
            let used = &self.used[(t - self.used_base) as usize];
            self.core
                .confirmed
                .iter()
                .zip(used)
                .any(|(c, u)| c.get(t as usize).is_some_and(|ci| ci != u))
        });
        if let Some(t0) = bad {
            let (st, bytes) = &self.ring[(t0 % self.ring.len() as u64) as usize];
            assert_eq!(*st, t0, "rollback target outside the snapshot ring");
            self.runner.load(bytes).expect("own snapshot loads");
            self.used.truncate((t0 - self.used_base) as usize);
            self.pending_cs.retain(|&k, _| k <= t0);
            while self.runner.tick.0 < now {
                self.step_one();
            }
            let depth = now - t0;
            let s = &mut self.core.stats;
            s.rollbacks += 1;
            s.resimulated_ticks += depth;
            s.max_rollback = s.max_rollback.max(depth);
        }
        let v = self.core.horizon().min(now);
        if v > self.verified {
            self.used.drain(..(v - self.used_base) as usize);
            self.used_base = v;
            self.verified = v;
        }
        let ready: Vec<(u64, u64)> = self
            .pending_cs
            .range(..=self.verified)
            .map(|(k, v)| (*k, *v))
            .collect();
        for (tick, hash) in ready {
            self.pending_cs.remove(&tick);
            self.core.final_checksum(tick, hash);
        }
    }

    /// Replay of all confirmed inputs, for `simkit bisect` after a desync.
    pub fn write_replay<W: Write>(&self, sim_name: &str, w: W) -> Result<W, ReplayError> {
        write_replay::<S, W>(
            &self.sim_cfg,
            self.runner.seed,
            &self.core.confirmed,
            self.verified,
            sim_name,
            w,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SessionKind {
    Lockstep,
    Rollback,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LocalReport {
    pub frames: u64,
    pub final_ticks: Vec<u64>,
    pub stats: Vec<NetStats>,
    /// Max ticks one frame re-simulated on any peer (rollback headroom, §15.9).
    pub max_rollback: u64,
    /// Per-peer `.simrep` of confirmed inputs (when a sim name was given).
    #[serde(skip)]
    pub replays: Vec<Vec<u8>>,
}

/// Run `players` peers in one process over [`LinkSim`]-wrapped memory links with
/// virtual time (one 60 Hz frame per iteration). Fully deterministic: the same
/// arguments give the same report, so netcode bugs are replayable.
///
/// `configs[p]` is peer p's sim config (normally identical; differ to demo a desync).
/// `input(tick, player)` gives each player's input for the tick it applies to.
#[allow(clippy::too_many_arguments)]
pub fn run_local<S: Snapshot>(
    configs: &[S::Config],
    seed: Seed,
    kind: SessionKind,
    base: SessionConfig,
    link: crate::LinkConfig,
    ticks: u64,
    record_as: Option<&str>,
    mut input: impl FnMut(u64, u8) -> S::Input,
) -> LocalReport
where
    S::Input: VersionedInput,
{
    let hub = crate::MemHub::default();
    let n = configs.len() as u8;
    let mk = |p: u8| {
        (
            SessionConfig {
                players: n,
                local: p,
                ..base.clone()
            },
            crate::LinkSim::new(hub.transport(p), link, seed, p),
        )
    };
    enum Peer<S: Snapshot, T: Transport> {
        L(LockstepSession<S, T>),
        R(RollbackSession<S, T>),
    }
    let mut peers: Vec<Peer<S, _>> = (0..n)
        .map(|p| {
            let (c, t) = mk(p);
            match kind {
                SessionKind::Lockstep => {
                    Peer::L(LockstepSession::new(&configs[p as usize], seed, c, t))
                }
                SessionKind::Rollback => {
                    Peer::R(RollbackSession::new(&configs[p as usize], seed, c, t))
                }
            }
        })
        .collect();
    let mut frames = 0;
    // Stop when everyone reached `ticks`, or after a generous frame budget.
    while frames < ticks * 4 + 600 {
        let now_us = frames * 1_000_000 / 60;
        let mut done = true;
        for (p, peer) in peers.iter_mut().enumerate() {
            match peer {
                Peer::L(s) => {
                    s.transport_mut().set_now(now_us);
                    if s.runner.tick.0 < ticks {
                        let i = input(s.runner.tick.0 + base.input_delay, p as u8);
                        s.advance(i);
                        done = false;
                    }
                }
                Peer::R(s) => {
                    s.transport_mut().set_now(now_us);
                    if s.runner.tick.0 < ticks || s.confirmed_tick() < ticks {
                        let i = input(s.runner.tick.0 + base.input_delay, p as u8);
                        s.advance(i);
                        done = false;
                    }
                }
            }
        }
        frames += 1;
        if done {
            break;
        }
    }
    let stats: Vec<NetStats> = peers
        .iter()
        .map(|p| match p {
            Peer::L(s) => s.stats().clone(),
            Peer::R(s) => s.stats().clone(),
        })
        .collect();
    LocalReport {
        frames,
        final_ticks: peers
            .iter()
            .map(|p| match p {
                Peer::L(s) => s.runner.tick.0,
                Peer::R(s) => s.runner.tick.0,
            })
            .collect(),
        max_rollback: stats.iter().map(|s| s.max_rollback).max().unwrap_or(0),
        stats,
        replays: match record_as {
            Some(name) => peers
                .iter()
                .map(|p| match p {
                    Peer::L(s) => s.write_replay(name, Vec::new()),
                    Peer::R(s) => s.write_replay(name, Vec::new()),
                })
                .collect::<Result<_, _>>()
                .expect("in-memory replay write"),
            None => vec![],
        },
    }
}
