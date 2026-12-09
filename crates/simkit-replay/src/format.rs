//! `.simrep` v1 on-disk format.
//!
//! ```text
//! b"SIMREP\0"  u16 format_version  u32 header_len  postcard(Header)
//! then chunks: u8 tag, u32 len, payload
//!   1 Frame       u64 first_tick, zstd(postcard(Vec<InputRec<I>>))   ≤ 1024 ticks each
//!   2 Checkpoint  postcard(Checkpoint)
//!   3 Snapshot    u64 tick, zstd(snapshot bytes)
//!   4 Footer      postcard(Footer)                                    last chunk
//! ```
//! All integers little-endian. Parsing never panics on malformed input.

use crate::ReplayError;
use serde::{Deserialize, Serialize};
use std::io::Write;

pub const MAGIC: &[u8; 7] = b"SIMREP\0";
pub const FORMAT_VERSION: u16 = 1;
pub const FRAME_TICKS: u64 = 1024;

const TAG_FRAME: u8 = 1;
const TAG_CHECKPOINT: u8 = 2;
const TAG_SNAPSHOT: u8 = 3;
const TAG_FOOTER: u8 = 4;

/// Hard limits so a hostile file cannot make us allocate unbounded memory.
const MAX_HEADER: usize = 16 << 20;
const MAX_CHUNK: usize = 256 << 20;
const MAX_DECOMPRESSED: usize = 512 << 20;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Header {
    pub seed: u64,
    pub sim_name: String,
    /// postcard-encoded `Simulation::Config`.
    pub config: Vec<u8>,
    pub config_hash: u64,
    pub schema_version: u32,
    pub schema_hash: u64,
    /// serde-reflection trace of the input type (JSON). Diagnostic only.
    pub schema_descriptor: String,
    pub git_commit: Option<String>,
    pub git_dirty: bool,
    pub build_profile: String,
    pub target: String,
    pub simkit_version: String,
    pub tick_num: u64,
    pub tick_den: u64,
    pub players: u8,
    pub checkpoint_every: u64,
    pub snapshot_every: u64,
}

/// One input change. `tick_delta` is relative to the previous record in the
/// frame (the first record is relative to the frame's first tick).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputRec<I> {
    pub tick_delta: u64,
    pub player: u8,
    pub input: I,
}

/// `(tick, state_hash)` plus named subsystem hashes so bisect can name a culprit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// Number of ticks stepped when the hash was taken.
    pub tick: u64,
    pub hash: u64,
    pub subsystems: Vec<(String, u64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Footer {
    pub final_tick: u64,
    pub final_hash: u64,
    pub body_crc: u32,
}

/// Type-agnostic parse of a whole file. Input frames stay encoded so they can be
/// decoded with whichever schema version the header names.
#[derive(Clone, Debug, PartialEq)]
pub struct RawReplay {
    pub format_version: u16,
    pub header: Header,
    /// (first_tick, compressed payload)
    pub frames: Vec<(u64, Vec<u8>)>,
    pub checkpoints: Vec<Checkpoint>,
    /// (tick, compressed snapshot)
    pub snapshots: Vec<(u64, Vec<u8>)>,
    pub footer: Option<Footer>,
}

fn bad(msg: impl Into<String>) -> ReplayError {
    ReplayError::Format(msg.into())
}

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], ReplayError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or_else(|| bad("truncated"))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, ReplayError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, ReplayError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().expect("2")))
    }
    fn u32(&mut self) -> Result<u32, ReplayError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4")))
    }
    fn u64(&mut self) -> Result<u64, ReplayError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8")))
    }
    fn done(&self) -> bool {
        self.pos == self.b.len()
    }
}

pub fn decompress(bytes: &[u8]) -> Result<Vec<u8>, ReplayError> {
    // Stream with a cap: zstd::bulk would trust the frame's declared size.
    use std::io::Read;
    let mut out = Vec::new();
    let dec = zstd::stream::read::Decoder::new(bytes).map_err(|e| bad(format!("zstd: {e}")))?;
    dec.take(MAX_DECOMPRESSED as u64 + 1)
        .read_to_end(&mut out)
        .map_err(|e| bad(format!("zstd: {e}")))?;
    if out.len() > MAX_DECOMPRESSED {
        return Err(bad("decompressed chunk too large"));
    }
    Ok(out)
}

pub fn compress(bytes: &[u8]) -> Vec<u8> {
    zstd::bulk::compress(bytes, 3).expect("in-memory zstd compression cannot fail")
}

impl RawReplay {
    pub fn parse(b: &[u8]) -> Result<Self, ReplayError> {
        let mut c = Cursor { b, pos: 0 };
        if c.take(MAGIC.len())? != MAGIC {
            return Err(bad("not a .simrep file (bad magic)"));
        }
        let format_version = c.u16()?;
        if format_version != FORMAT_VERSION {
            return Err(bad(format!("unsupported format version {format_version}")));
        }
        let hlen = c.u32()? as usize;
        if hlen > MAX_HEADER {
            return Err(bad("header too large"));
        }
        let header: Header =
            postcard::from_bytes(c.take(hlen)?).map_err(|e| bad(format!("header: {e}")))?;
        let mut r = RawReplay {
            format_version,
            header,
            frames: vec![],
            checkpoints: vec![],
            snapshots: vec![],
            footer: None,
        };
        let mut crc = crc32fast::Hasher::new();
        while !c.done() {
            if r.footer.is_some() {
                return Err(bad("data after footer"));
            }
            let tag = c.u8()?;
            let len = c.u32()? as usize;
            if len > MAX_CHUNK {
                return Err(bad("chunk too large"));
            }
            let mut p = Cursor {
                b: c.take(len)?,
                pos: 0,
            };
            match tag {
                TAG_FRAME => {
                    let first = p.u64()?;
                    let body = p.take(len - 8)?;
                    crc.update(body);
                    r.frames.push((first, body.to_vec()));
                }
                TAG_CHECKPOINT => r.checkpoints.push(
                    postcard::from_bytes(p.take(len)?)
                        .map_err(|e| bad(format!("checkpoint: {e}")))?,
                ),
                TAG_SNAPSHOT => {
                    let tick = p.u64()?;
                    r.snapshots.push((tick, p.take(len - 8)?.to_vec()));
                }
                TAG_FOOTER => {
                    let f: Footer = postcard::from_bytes(p.take(len)?)
                        .map_err(|e| bad(format!("footer: {e}")))?;
                    if f.body_crc != crc.clone().finalize() {
                        return Err(bad("body CRC mismatch (file corrupted)"));
                    }
                    r.footer = Some(f);
                }
                t => return Err(bad(format!("unknown chunk tag {t}"))),
            }
        }
        r.frames.sort_by_key(|f| f.0);
        r.checkpoints.sort_by_key(|c| c.tick);
        r.snapshots.sort_by_key(|s| s.0);
        Ok(r)
    }

    /// Decode every frame with input type `I` into absolute `(tick, player, input)`.
    pub fn decode_frames_as<I: serde::de::DeserializeOwned>(
        &self,
    ) -> Result<Vec<(u64, u8, I)>, ReplayError> {
        let mut out = Vec::new();
        let mut budget = MAX_DECOMPRESSED;
        for (first, bytes) in &self.frames {
            // The per-chunk cap alone lets many small frames each inflate to the cap.
            let raw = decompress(bytes)?;
            budget = budget
                .checked_sub(raw.len())
                .ok_or_else(|| bad("input frames too large in total"))?;
            let recs: Vec<InputRec<I>> =
                postcard::from_bytes(&raw).map_err(|e| bad(format!("input frame: {e}")))?;
            let mut t = *first;
            for r in recs {
                t = t
                    .checked_add(r.tick_delta)
                    .ok_or_else(|| bad("tick overflow"))?;
                out.push((t, r.player, r.input));
            }
        }
        Ok(out)
    }
}

/// Low-level streaming writer. [`crate::Recorder`] drives it during a run;
/// migration and bless drive it directly.
pub struct Writer<W: Write> {
    w: W,
    crc: crc32fast::Hasher,
}

impl<W: Write> Writer<W> {
    pub fn new(mut w: W, header: &Header) -> Result<Self, ReplayError> {
        let h = postcard::to_allocvec(header).map_err(|e| bad(e.to_string()))?;
        w.write_all(MAGIC)?;
        w.write_all(&FORMAT_VERSION.to_le_bytes())?;
        w.write_all(&(h.len() as u32).to_le_bytes())?;
        w.write_all(&h)?;
        Ok(Self {
            w,
            crc: crc32fast::Hasher::new(),
        })
    }

    fn chunk(&mut self, tag: u8, parts: &[&[u8]]) -> Result<(), ReplayError> {
        let len: usize = parts.iter().map(|p| p.len()).sum();
        self.w.write_all(&[tag])?;
        self.w.write_all(&(len as u32).to_le_bytes())?;
        for p in parts {
            self.w.write_all(p)?;
        }
        Ok(())
    }

    /// `recs` must be sorted by tick, all within `[first_tick, ∞)`.
    pub fn frame<I: Serialize>(
        &mut self,
        first_tick: u64,
        recs: &[(u64, u8, I)],
    ) -> Result<(), ReplayError> {
        let mut prev = first_tick;
        let enc: Vec<InputRec<&I>> = recs
            .iter()
            .map(|(t, p, i)| {
                let r = InputRec {
                    tick_delta: t - prev,
                    player: *p,
                    input: i,
                };
                prev = *t;
                r
            })
            .collect();
        let body = compress(&postcard::to_allocvec(&enc).map_err(|e| bad(e.to_string()))?);
        self.crc.update(&body);
        self.chunk(TAG_FRAME, &[&first_tick.to_le_bytes(), &body])
    }

    pub fn checkpoint(&mut self, cp: &Checkpoint) -> Result<(), ReplayError> {
        let b = postcard::to_allocvec(cp).map_err(|e| bad(e.to_string()))?;
        self.chunk(TAG_CHECKPOINT, &[&b])
    }

    /// `compressed` is zstd data, as produced by [`compress`].
    pub fn snapshot(&mut self, tick: u64, compressed: &[u8]) -> Result<(), ReplayError> {
        self.chunk(TAG_SNAPSHOT, &[&tick.to_le_bytes(), compressed])
    }

    pub fn finish(mut self, final_tick: u64, final_hash: u64) -> Result<W, ReplayError> {
        let f = Footer {
            final_tick,
            final_hash,
            body_crc: self.crc.clone().finalize(),
        };
        let b = postcard::to_allocvec(&f).map_err(|e| bad(e.to_string()))?;
        self.chunk(TAG_FOOTER, &[&b])?;
        self.w.flush()?;
        Ok(self.w)
    }
}
