//! Recording, verification, seeking, bisection and migration (spec §9).
//!
//! Records inputs, not state: like chess notation, the moves reproduce the game.

use serde::{Serialize, de::DeserializeOwned};
use simkit_core::{Runner, Seed, Simulation, Snapshot, Tick};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub mod bisect;
pub mod format;

pub use bisect::{DivergenceKind, DivergenceReport, SubsystemDiff, bisect, compare_recordings};
pub use format::{Checkpoint, Footer, Header, InputRec, RawReplay, Writer};

#[derive(Debug, thiserror::Error)]
pub enum ReplayError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("format: {0}")]
    Format(String),
    #[error("schema: {0}")]
    Schema(String),
    #[error("mismatch: {0}")]
    Mismatch(String),
    #[error(transparent)]
    Snapshot(#[from] simkit_core::SnapshotError),
}

/// Input types carry a schema version. Old versions stay decodable through a
/// chain of `From` impls registered with [`register_migrations!`].
///
/// Types with no history need only `impl VersionedInput for MyInput {}`.
pub trait VersionedInput: Serialize + DeserializeOwned {
    const SCHEMA_VERSION: u32 = 1;

    /// Decode frames written with an older schema `version`. `None` = unknown version.
    #[allow(clippy::type_complexity)]
    fn decode_legacy(
        version: u32,
        raw: &RawReplay,
    ) -> Option<Result<Vec<(u64, u8, Self)>, ReplayError>> {
        let _ = (version, raw);
        None
    }
}

macro_rules! versioned_primitive {
    ($($t:ty),*) => { $(impl VersionedInput for $t {})* };
}
versioned_primitive!((), bool, u8, u16, u32, u64, i8, i16, i32, i64);

/// ```ignore
/// register_migrations! { Input, 1 => legacy::InputV1, 2 => legacy::InputV2 }
/// ```
/// Requires `From<InputV1> for InputV2` and `From<InputV2> for Input`. The current
/// schema version becomes the highest listed version + 1.
#[macro_export]
macro_rules! register_migrations {
    ($cur:ty, $($v:literal => $t:ty),+ $(,)?) => {
        impl $crate::VersionedInput for $cur {
            const SCHEMA_VERSION: u32 = { let mut m = 0u32; $( if $v > m { m = $v; } )+ m + 1 };
            fn decode_legacy(
                version: u32,
                raw: &$crate::RawReplay,
            ) -> ::core::option::Option<::core::result::Result<::std::vec::Vec<(u64, u8, Self)>, $crate::ReplayError>> {
                $crate::register_migrations!(@arms $cur; version raw; $($v => $t),+);
                ::core::option::Option::None
            }
        }
    };
    (@arms $cur:ty; $version:ident $raw:ident; $v:literal => $t:ty $(, $vr:literal => $tr:ty)*) => {
        if $version == $v {
            return ::core::option::Option::Some($raw.decode_frames_as::<$t>().map(|recs| {
                recs.into_iter()
                    .map(|(tick, p, x)| (tick, p, $crate::register_migrations!(@chain $cur; x; $t $(, $tr)*)))
                    .collect()
            }));
        }
        $crate::register_migrations!(@arms $cur; $version $raw; $($vr => $tr),*);
    };
    (@arms $cur:ty; $version:ident $raw:ident; ) => {};
    (@chain $cur:ty; $x:expr; $last:ty) => { <$cur as ::core::convert::From<$last>>::from($x) };
    (@chain $cur:ty; $x:expr; $head:ty, $next:ty $(, $rest:ty)*) => {
        $crate::register_migrations!(@chain $cur; <$next as ::core::convert::From<$head>>::from($x); $next $(, $rest)*)
    };
}

/// Best-effort serde-reflection trace of `I`, as JSON. Nested enums whose
/// variants the tracer cannot reach are recorded partially.
pub fn schema_descriptor<I: DeserializeOwned>() -> String {
    let mut t = serde_reflection::Tracer::new(serde_reflection::TracerConfig::default());
    let _ = t.trace_simple_type::<I>();
    serde_json::to_string(&t.registry_unchecked()).unwrap_or_default()
}

fn xxh3(b: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(b)
}

#[derive(Clone, Debug)]
pub struct RecordOptions {
    pub sim_name: String,
    pub players: u8,
    pub checkpoint_every: u64,
    /// 0 disables snapshots. Needs a snapshot fn (see [`snapshot_fn`]).
    pub snapshot_every: u64,
    pub git_commit: Option<String>,
    pub git_dirty: bool,
}

impl Default for RecordOptions {
    fn default() -> Self {
        Self {
            sim_name: String::new(),
            players: 1,
            checkpoint_every: 60,
            snapshot_every: 0,
            git_commit: None,
            git_dirty: false,
        }
    }
}

pub type SnapFn<S> = fn(&Runner<S>, &mut Vec<u8>);

/// Snapshot function for a [`Snapshot`] sim, for [`Recorder::new`].
pub fn snapshot_fn<S: Snapshot>() -> SnapFn<S> {
    |r, out| r.save(out)
}

impl Header {
    pub fn for_sim<S: Simulation>(cfg: &S::Config, seed: Seed, o: &RecordOptions) -> Self
    where
        S::Input: VersionedInput,
    {
        let config = postcard::to_allocvec(cfg).expect("config serialises");
        let schema_descriptor = schema_descriptor::<S::Input>();
        Header {
            seed: seed.0,
            sim_name: o.sim_name.clone(),
            config_hash: xxh3(&config),
            config,
            schema_version: S::Input::SCHEMA_VERSION,
            schema_hash: xxh3(schema_descriptor.as_bytes()),
            schema_descriptor,
            git_commit: o.git_commit.clone(),
            git_dirty: o.git_dirty,
            build_profile: if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            }
            .into(),
            target: format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
            simkit_version: env!("CARGO_PKG_VERSION").into(),
            tick_num: S::DT.num,
            tick_den: S::DT.den,
            players: o.players,
            checkpoint_every: o.checkpoint_every.max(1),
            snapshot_every: o.snapshot_every,
        }
    }
}

/// Streams a run to a `.simrep`. Call [`Recorder::record`] after every
/// `Runner::step` with the inputs that step used.
pub struct Recorder<S: Simulation, W: Write = BufWriter<File>> {
    w: Writer<W>,
    checkpoint_every: u64,
    snapshot_every: u64,
    snap: Option<SnapFn<S>>,
    last: Vec<Option<S::Input>>,
    pending: Vec<(u64, u8, S::Input)>,
    frame_first: u64,
    buf: Vec<u8>,
}

impl<S: Simulation> Recorder<S>
where
    S::Input: VersionedInput,
{
    pub fn create(
        path: impl AsRef<Path>,
        cfg: &S::Config,
        seed: Seed,
        opts: &RecordOptions,
        snap: Option<SnapFn<S>>,
    ) -> Result<Self, ReplayError> {
        Self::new(BufWriter::new(File::create(path)?), cfg, seed, opts, snap)
    }
}

impl<S: Simulation, W: Write> Recorder<S, W>
where
    S::Input: VersionedInput,
{
    pub fn new(
        w: W,
        cfg: &S::Config,
        seed: Seed,
        opts: &RecordOptions,
        snap: Option<SnapFn<S>>,
    ) -> Result<Self, ReplayError> {
        let header = Header::for_sim::<S>(cfg, seed, opts);
        Ok(Self {
            w: Writer::new(w, &header)?,
            checkpoint_every: header.checkpoint_every,
            snapshot_every: if snap.is_some() {
                opts.snapshot_every
            } else {
                0
            },
            snap,
            last: vec![None; opts.players as usize],
            pending: Vec::new(),
            frame_first: 0,
            buf: Vec::new(),
        })
    }

    pub fn record(&mut self, inputs: &[S::Input], r: &Runner<S>) -> Result<(), ReplayError> {
        let stepped = r.tick.0;
        assert!(
            stepped > 0,
            "Recorder::record must be called after Runner::step"
        );
        assert_eq!(
            inputs.len(),
            self.last.len(),
            "player count differs from RecordOptions::players"
        );
        let tick = stepped - 1;
        let frame = tick - tick % format::FRAME_TICKS;
        if frame != self.frame_first {
            self.flush_frame()?;
            self.frame_first = frame;
        }
        for (p, inp) in inputs.iter().enumerate() {
            if self.last[p].as_ref() != Some(inp) {
                self.pending.push((tick, p as u8, inp.clone()));
                self.last[p] = Some(inp.clone());
            }
        }
        if stepped.is_multiple_of(self.checkpoint_every) {
            self.w.checkpoint(&Checkpoint {
                tick: stepped,
                hash: r.state_hash(),
                subsystems: r.subsystem_hashes(),
            })?;
        }
        if let Some(snap) = self
            .snap
            .filter(|_| self.snapshot_every > 0 && stepped.is_multiple_of(self.snapshot_every))
        {
            snap(r, &mut self.buf);
            self.w.snapshot(stepped, &format::compress(&self.buf))?;
        }
        Ok(())
    }

    fn flush_frame(&mut self) -> Result<(), ReplayError> {
        if !self.pending.is_empty() {
            self.w.frame(self.frame_first, &self.pending)?;
            self.pending.clear();
        }
        Ok(())
    }

    pub fn finish(mut self, r: &Runner<S>) -> Result<W, ReplayError> {
        self.flush_frame()?;
        self.w.finish(r.tick.0, r.state_hash())
    }
}

/// A parsed replay with inputs decoded (and migrated) to the current schema.
#[derive(Clone, Debug)]
pub struct Replay<I> {
    pub raw: RawReplay,
    /// Input changes, absolute ticks, sorted.
    pub inputs: Vec<(u64, u8, I)>,
}

impl<I: VersionedInput> Replay<I> {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ReplayError> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, ReplayError> {
        Self::from_raw(RawReplay::parse(b)?)
    }

    pub fn from_raw(raw: RawReplay) -> Result<Self, ReplayError> {
        let v = raw.header.schema_version;
        let inputs = if v == I::SCHEMA_VERSION {
            raw.decode_frames_as::<I>()?
        } else if v > I::SCHEMA_VERSION {
            return Err(ReplayError::Schema(format!(
                "replay schema v{v} is newer than this binary's v{}",
                I::SCHEMA_VERSION
            )));
        } else {
            I::decode_legacy(v, &raw).ok_or_else(|| {
                ReplayError::Schema(format!("no migration registered from schema v{v}"))
            })??
        };
        if let Some(bad) = inputs.iter().find(|r| r.1 >= raw.header.players) {
            return Err(ReplayError::Format(format!(
                "input for player {} but header has {} players",
                bad.1, raw.header.players
            )));
        }
        if inputs.windows(2).any(|w| w[0].0 > w[1].0) {
            return Err(ReplayError::Format("input ticks not monotonic".into()));
        }
        Ok(Self { raw, inputs })
    }

    pub fn header(&self) -> &Header {
        &self.raw.header
    }

    /// Ticks in the run: footer if present, else the last checkpoint.
    pub fn final_tick(&self) -> u64 {
        self.raw
            .footer
            .map(|f| f.final_tick)
            .or_else(|| self.raw.checkpoints.last().map(|c| c.tick))
            .unwrap_or(0)
    }

    pub fn cursor(&self) -> InputCursor<'_, I>
    where
        I: Default + Clone,
    {
        InputCursor {
            recs: &self.inputs,
            pos: 0,
            cur: vec![I::default(); self.raw.header.players as usize],
        }
    }

    /// Rewrite at the current schema. Inputs are migrated; checkpoints are copied
    /// (they stay valid only if sim logic is unchanged: "input-migrated" in §9.7);
    /// snapshots are dropped because their layout belongs to the old code.
    pub fn write_upgraded<W: Write>(&self, w: W) -> Result<W, ReplayError> {
        let footer = self
            .raw
            .footer
            .ok_or_else(|| ReplayError::Format("cannot upgrade a replay without footer".into()))?;
        let mut header = self.raw.header.clone();
        header.schema_version = I::SCHEMA_VERSION;
        header.schema_descriptor = schema_descriptor::<I>();
        header.schema_hash = xxh3(header.schema_descriptor.as_bytes());
        header.snapshot_every = 0;
        let mut wr = Writer::new(w, &header)?;
        for chunk in self
            .inputs
            .chunk_by(|a, b| a.0 / format::FRAME_TICKS == b.0 / format::FRAME_TICKS)
        {
            let first = chunk[0].0 - chunk[0].0 % format::FRAME_TICKS;
            wr.frame(first, chunk)?;
        }
        for cp in &self.raw.checkpoints {
            wr.checkpoint(cp)?;
        }
        wr.finish(footer.final_tick, footer.final_hash)
    }
}

/// Yields the input vector in effect at each tick. Ticks must be requested in
/// non-decreasing order.
pub struct InputCursor<'a, I> {
    recs: &'a [(u64, u8, I)],
    pos: usize,
    cur: Vec<I>,
}

impl<I: Clone> InputCursor<'_, I> {
    pub fn at(&mut self, tick: u64) -> &[I] {
        while let Some((t, p, i)) = self.recs.get(self.pos) {
            if *t > tick {
                break;
            }
            self.cur[*p as usize] = i.clone();
            self.pos += 1;
        }
        &self.cur
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct VerifyReport {
    pub ticks: u64,
    pub checkpoints_checked: usize,
    pub first_mismatch: Option<Checkpoint>,
    /// What this binary computed at `first_mismatch.tick`.
    pub actual: Option<Checkpoint>,
    pub final_hash_ok: Option<bool>,
}

impl VerifyReport {
    pub fn ok(&self) -> bool {
        self.first_mismatch.is_none() && self.final_hash_ok != Some(false)
    }
}

/// Re-simulates a replay.
pub struct Player<S: Simulation> {
    pub replay: Replay<S::Input>,
    pub config: S::Config,
}

impl<S: Simulation> Player<S>
where
    S::Input: VersionedInput,
{
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ReplayError> {
        Self::new(Replay::open(path)?)
    }

    pub fn new(replay: Replay<S::Input>) -> Result<Self, ReplayError> {
        let h = &replay.raw.header;
        if xxh3(&h.config) != h.config_hash {
            return Err(ReplayError::Format("config hash mismatch".into()));
        }
        if (h.tick_num, h.tick_den) != (S::DT.num, S::DT.den) {
            return Err(ReplayError::Mismatch(format!(
                "replay tick rate {}/{} != sim {}/{}",
                h.tick_num,
                h.tick_den,
                S::DT.num,
                S::DT.den
            )));
        }
        let config = postcard::from_bytes(&h.config)
            .map_err(|e| ReplayError::Format(format!("config: {e}")))?;
        S::validate_config(&config).map_err(|e| ReplayError::Format(format!("config: {e}")))?;
        Ok(Self { replay, config })
    }

    pub fn seed(&self) -> Seed {
        Seed(self.replay.raw.header.seed)
    }

    pub fn final_tick(&self) -> u64 {
        self.replay.final_tick()
    }

    pub fn fresh_runner(&self) -> Runner<S> {
        Runner::new(&self.config, self.seed())
    }

    /// Step `r` from its current tick up to `until` (exclusive count of steps),
    /// calling `on_tick` after each step.
    pub fn run(&self, r: &mut Runner<S>, until: u64, mut on_tick: impl FnMut(&Runner<S>)) {
        let mut cur = self.replay.cursor();
        while r.tick.0 < until {
            let inputs = cur.at(r.tick.0).to_vec();
            r.step_confirmed(&inputs);
            on_tick(r);
        }
    }

    /// Re-run and compare every checkpoint and the final hash.
    pub fn verify(&self) -> VerifyReport {
        let mut r = self.fresh_runner();
        self.verify_with(&mut r)
    }

    pub fn verify_with(&self, r: &mut Runner<S>) -> VerifyReport {
        let cps = &self.replay.raw.checkpoints;
        let mut next = 0;
        let mut report = VerifyReport {
            ticks: 0,
            checkpoints_checked: 0,
            first_mismatch: None,
            actual: None,
            final_hash_ok: None,
        };
        let end = self.final_tick();
        let mut cur = self.replay.cursor();
        while r.tick.0 < end {
            let inputs = cur.at(r.tick.0).to_vec();
            r.step_confirmed(&inputs);
            while next < cps.len() && cps[next].tick < r.tick.0 {
                next += 1; // checkpoint before our start (seeked runner)
            }
            if let Some(cp) = cps.get(next).filter(|c| c.tick == r.tick.0) {
                next += 1;
                report.checkpoints_checked += 1;
                let hash = r.state_hash();
                if hash != cp.hash {
                    report.ticks = r.tick.0;
                    report.first_mismatch = Some(cp.clone());
                    report.actual = Some(Checkpoint {
                        tick: r.tick.0,
                        hash,
                        subsystems: r.subsystem_hashes(),
                    });
                    return report;
                }
            }
        }
        report.ticks = r.tick.0;
        report.final_hash_ok = self
            .replay
            .raw
            .footer
            .map(|f| f.final_hash == r.state_hash());
        report
    }

    /// Re-simulate and write a fresh recording with current outcomes (`golden bless`).
    pub fn rerecord<W: Write>(
        &self,
        w: W,
        snap: Option<SnapFn<S>>,
        snapshot_every: u64,
    ) -> Result<W, ReplayError> {
        let h = &self.replay.raw.header;
        let opts = RecordOptions {
            sim_name: h.sim_name.clone(),
            players: h.players,
            checkpoint_every: h.checkpoint_every,
            snapshot_every,
            git_commit: h.git_commit.clone(),
            git_dirty: h.git_dirty,
        };
        let mut rec = Recorder::<S, W>::new(w, &self.config, self.seed(), &opts, snap)?;
        let mut r = self.fresh_runner();
        let mut cur = self.replay.cursor();
        while r.tick.0 < self.final_tick() {
            let inputs = cur.at(r.tick.0).to_vec();
            r.step_confirmed(&inputs);
            rec.record(&inputs, &r)?;
        }
        rec.finish(&r)
    }
}

impl<S: Snapshot> Player<S>
where
    S::Input: VersionedInput,
{
    /// Runner positioned at `tick`: nearest snapshot ≤ tick, then re-simulate.
    pub fn seek(&self, tick: u64) -> Result<Runner<S>, ReplayError> {
        let mut r = self.fresh_runner();
        if let Some((_, z)) = self
            .replay
            .raw
            .snapshots
            .iter()
            .rev()
            .find(|(t, _)| *t <= tick)
        {
            r.load(&format::decompress(z)?)?;
        }
        self.run(&mut r, tick, |_| {});
        debug_assert_eq!(r.tick, Tick(tick));
        Ok(r)
    }
}

#[cfg(test)]
mod tests;
