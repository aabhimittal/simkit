//! `simkit net …` (spec §17).

use clap::Subcommand;
use simkit_bench::net::NetOptions;
use simkit_bench::{Registry, Result, Scenario};
use simkit_net::{LinkConfig, SessionKind};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Subcommand)]
pub enum NetCmd {
    /// Roll back N ticks every tick and re-simulate; hashes must match (§15.2).
    Synctest {
        scenario: PathBuf,
        #[arg(long, default_value_t = 8)]
        rollback: u64,
    },
    /// All peers in one process over simulated links (deterministic, replayable).
    Local {
        scenario: PathBuf,
        #[arg(long)]
        players: Option<u8>,
        /// "latency,jitter,loss", e.g. "80ms,15ms,2%".
        #[arg(long)]
        link: Option<String>,
        /// lockstep | rollback
        #[arg(long)]
        session: Option<String>,
        /// Desync demo: perturb peer 1's state at this tick.
        #[arg(long)]
        desync: Option<u64>,
        /// Where per-peer replays are written when a desync is detected.
        #[arg(long, default_value = ".")]
        out: PathBuf,
    },
    /// Host a two-player rollback session over UDP (bots drive both peers).
    Host {
        scenario: PathBuf,
        #[arg(long, default_value = "7000")]
        port: String,
    },
    /// Join a hosted session.
    Join {
        scenario: PathBuf,
        #[arg(long)]
        addr: String,
    },
}

fn kind(s: Option<String>) -> Result<Option<SessionKind>> {
    Ok(match s.as_deref() {
        None => None,
        Some("lockstep") => Some(SessionKind::Lockstep),
        Some("rollback") => Some(SessionKind::Rollback),
        Some(o) => return Err(format!("--session must be lockstep or rollback, not {o}").into()),
    })
}

pub fn run(reg: &Registry, cmd: NetCmd) -> Result<ExitCode> {
    match cmd {
        NetCmd::Synctest { scenario, rollback } => {
            let sc = Scenario::load(&scenario)?;
            reg.get(&sc.sim)?.net_synctest(&sc, rollback)?;
            println!(
                "sync test OK: {} ticks, rollback {rollback} every tick",
                sc.ticks
            );
        }
        NetCmd::Local {
            scenario,
            players,
            link,
            session,
            desync,
            out,
        } => {
            let sc = Scenario::load(&scenario)?;
            let o = NetOptions {
                kind: kind(session)?,
                players,
                link: link.map(|l| LinkConfig::parse(&l)).transpose()?,
                desync_at: desync,
                addr: None,
            };
            let rep = reg.get(&sc.sim)?.net_local(&sc, &o)?;
            println!(
                "{} frames, final ticks {:?}, worst rollback {} ticks",
                rep.frames, rep.final_ticks, rep.max_rollback
            );
            for (p, s) in rep.stats.iter().enumerate() {
                println!(
                    "  peer {p}: rollbacks {} (resim {} ticks), stalls {}, skips {}, checksums matched {}, dropped msgs {}",
                    s.rollbacks,
                    s.resimulated_ticks,
                    s.stalls,
                    s.skips,
                    s.checksums_matched,
                    s.dropped_msgs
                );
            }
            if let Some(d) = rep.stats.iter().find_map(|s| s.desync) {
                println!(
                    "DESYNC at tick {} (peer {}: local {:#018x}, remote {:#018x})",
                    d.tick, d.peer, d.local, d.remote
                );
                std::fs::create_dir_all(&out)?;
                let paths: Vec<PathBuf> = (0..rep.replays.len())
                    .map(|p| out.join(format!("peer{p}.simrep")))
                    .collect();
                for (p, bytes) in paths.iter().zip(&rep.replays) {
                    std::fs::write(p, bytes)?;
                }
                println!(
                    "wrote confirmed-input replays; locate it with:\n  simkit bisect {} --against {}",
                    paths[0].display(),
                    paths[1].display()
                );
                return Ok(ExitCode::from(1));
            }
        }
        NetCmd::Host { scenario, port } => udp(reg, scenario, port, true)?,
        NetCmd::Join { scenario, addr } => udp(reg, scenario, addr, false)?,
    }
    Ok(ExitCode::SUCCESS)
}

fn udp(reg: &Registry, scenario: PathBuf, addr: String, host: bool) -> Result<()> {
    let sc = Scenario::load(&scenario)?;
    let o = NetOptions {
        addr: Some(addr),
        ..Default::default()
    };
    let s = reg.get(&sc.sim)?.net_udp(&sc, &o, host)?;
    println!(
        "done: rollbacks {}, stalls {}, checksums matched {}, desync {:?}",
        s.rollbacks, s.stalls, s.checksums_matched, s.desync
    );
    Ok(())
}
