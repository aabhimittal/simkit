//! `simkit` CLI (spec §17). Consumers build their own binary:
//!
//! ```ignore
//! fn main() -> std::process::ExitCode {
//!     let mut reg = simkit_bench::Registry::new();
//!     reg.add_with_snapshots::<my_sim::Sim>("mysim", &[("bot", my_sim::bot)]);
//!     simkit_cli::main_with(reg)
//! }
//! ```

use clap::{Args, Parser, Subcommand};
use simkit_bench::{Baseline, Registry, RunOptions, RunResult, Scenario, ViewSession, stats};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

pub mod net;

type Result<T> = simkit_bench::Result<T>;

#[derive(Parser)]
#[command(
    name = "simkit",
    version,
    about = "Deterministic simulation, replay, measurement and netcode toolkit"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run a scenario and print/write its metrics.
    Run {
        scenario: PathBuf,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Run a scenario and record it to a .simrep.
    Record {
        scenario: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Inspect, verify or upgrade a replay.
    Replay(ReplayArgs),
    /// Find the first divergent tick and subsystem.
    Bisect {
        replay: PathBuf,
        /// Compare against a second recording (e.g. the other netcode peer).
        #[arg(long)]
        against: Option<PathBuf>,
        /// Also write the report as JSON.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    #[command(subcommand)]
    Bench(BenchCmd),
    #[command(subcommand)]
    Golden(GoldenCmd),
    #[command(subcommand)]
    Trace(TraceCmd),
    /// Summarise result JSON files as Markdown.
    Report { dir: PathBuf },
    /// Debug renderer / replay viewer: scrub a replay, run a scenario live, or diff two runs.
    View {
        replay: Option<PathBuf>,
        /// Run a scenario with the viewer attached.
        #[arg(long, conflicts_with_all = ["replay", "diff"])]
        live: Option<PathBuf>,
        /// Two replays side by side; what differs is highlighted.
        #[arg(long, num_args = 2, value_names = ["A", "B"], conflicts_with = "replay")]
        diff: Option<Vec<PathBuf>>,
    },
    #[command(subcommand)]
    Net(net::NetCmd),
}

#[derive(Args)]
#[command(args_conflicts_with_subcommands = true)]
struct ReplayArgs {
    #[command(subcommand)]
    cmd: Option<ReplayCmd>,
    file: Option<PathBuf>,
    /// Re-simulate and check every checkpoint.
    #[arg(long)]
    verify: bool,
    /// Build the recorded git commit in a worktree and verify there.
    #[arg(long)]
    at_commit: bool,
}

#[derive(Subcommand)]
enum ReplayCmd {
    /// Rewrite a replay at the current input schema.
    Upgrade {
        file: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum BenchCmd {
    /// Run a scenario N times; results are a JSON array.
    Run {
        scenario: PathBuf,
        #[arg(long, default_value_t = 1)]
        runs: u32,
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Append to an existing results file (for interleaved ABAB runs).
        #[arg(long)]
        append: bool,
        /// Fail if exact metrics differ from the committed baseline.
        #[arg(long)]
        check: bool,
        #[arg(long, default_value = "bench/baselines")]
        baselines: PathBuf,
    },
    /// Compare two result files; prints a Markdown table, exits 1 on regression.
    Compare {
        base: PathBuf,
        head: PathBuf,
        #[arg(long)]
        markdown: Option<PathBuf>,
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Write the exact-metric baseline for a scenario.
    Bless {
        scenario: PathBuf,
        #[arg(long, default_value = "bench/baselines")]
        baselines: PathBuf,
    },
}

#[derive(Subcommand)]
enum GoldenCmd {
    /// Verify every .simrep in a directory.
    Check {
        #[arg(default_value = "tests/golden")]
        dir: PathBuf,
    },
    /// Re-record outcomes of every .simrep in a directory, keeping inputs.
    Bless {
        #[arg(default_value = "tests/golden")]
        dir: PathBuf,
    },
}

#[derive(Subcommand)]
enum TraceCmd {
    /// Re-run a replay in measurement mode and write a Perfetto/Chrome trace.
    Export {
        replay: PathBuf,
        /// Tick window `a..b`.
        #[arg(long, default_value = "0..600")]
        window: String,
        #[arg(short, long)]
        out: PathBuf,
    },
}

/// The registry behind the `simkit` binary: the reference examples.
pub fn default_registry() -> Registry {
    let mut r = Registry::new();
    r.add_with_snapshots::<boids::Boids>("boids", &[("wander", boids::wander_bot)]);
    r.add_with_snapshots::<nondeterministic::Market>("nondeterministic", &[]);
    r.add_with_snapshots::<net_arena::Arena>("net_arena", &[("chaser", net_arena::chaser_bot)]);
    r.add_with_snapshots::<ecs_traffic::TrafficSim>(
        "ecs_traffic",
        &[("rush", ecs_traffic::rush_bot)],
    );
    r
}

pub fn main_with(reg: Registry) -> ExitCode {
    match dispatch(&reg, Cli::parse()) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

/// Sessions for `simkit view`; public so tests can drive them without a window.
pub fn view_sessions(
    reg: &Registry,
    replay: Option<PathBuf>,
    live: Option<PathBuf>,
    diff: Option<Vec<PathBuf>>,
) -> Result<Vec<Box<dyn ViewSession>>> {
    if let Some(sc) = live {
        let sc = Scenario::load(&sc)?;
        return Ok(vec![reg.get(&sc.sim)?.view_live(&sc)?]);
    }
    let files = diff
        .or(replay.map(|r| vec![r]))
        .ok_or("give a replay, --live <scenario.toml> or --diff <a.simrep> <b.simrep>")?;
    files
        .iter()
        .map(|f| {
            let b = read(f)?;
            reg.for_replay(&b)?
                .view_replay(&b, &f.display().to_string())
        })
        .collect()
}

#[cfg(feature = "viz")]
fn view(sessions: Vec<Box<dyn ViewSession>>) -> Result<()> {
    Ok(simkit_viz::run(sessions)?)
}

#[cfg(not(feature = "viz"))]
fn view(_: Vec<Box<dyn ViewSession>>) -> Result<()> {
    Err("this simkit was built without the `viz` feature".into())
}

fn read(p: &Path) -> Result<Vec<u8>> {
    std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()).into())
}

fn write(p: &Path, b: impl AsRef<[u8]>) -> Result<()> {
    if let Some(d) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(p, b).map_err(|e| format!("{}: {e}", p.display()).into())
}

fn git(args: &[&str]) -> Option<String> {
    let o = Command::new("git").args(args).output().ok()?;
    o.status
        .success()
        .then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

/// shortcut: commit of the current directory's repo at record time, not of the
/// binary's source; consumers with out-of-tree binaries should record from their repo root.
fn git_info() -> (Option<String>, bool) {
    let commit = git(&["rev-parse", "HEAD"]);
    let dirty =
        git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
    (commit, dirty)
}

fn run_opts(record: Option<PathBuf>) -> RunOptions {
    let (git_commit, git_dirty) = git_info();
    RunOptions {
        record,
        git_commit,
        git_dirty,
    }
}

fn print_result(r: &RunResult) {
    println!(
        "{} ({}): {} ticks, final hash {}, {:.1}× realtime",
        r.scenario, r.mode, r.ticks, r.final_hash, r.realtime_factor
    );
    for (k, v) in &r.exact {
        println!("  exact  {k:<24} {v}");
    }
    for (k, h) in &r.timed {
        println!(
            "  timed  {k:<24} p50 {:.3}  p90 {:.3}  p99 {:.3}  p99.9 {:.3}  max {:.3} ms  (n={})",
            h.p50 as f64 / 1e6,
            h.p90 as f64 / 1e6,
            h.p99 as f64 / 1e6,
            h.p999 as f64 / 1e6,
            h.max as f64 / 1e6,
            h.count
        );
    }
    for (k, n) in r.budget_violations.iter().filter(|(_, n)| **n > 0) {
        println!("  budget {k:<24} {n} violations");
    }
    if r.hitches != Default::default() {
        println!(
            "  hitches: {} absolute, {} relative",
            r.hitches.absolute, r.hitches.relative
        );
    }
}

fn dispatch(reg: &Registry, cli: Cli) -> Result<ExitCode> {
    match cli.cmd {
        Cmd::Run { scenario, out } => {
            let sc = Scenario::load(&scenario)?;
            let r = reg.get(&sc.sim)?.run(&sc, &RunOptions::default())?;
            print_result(&r);
            if let Some(o) = out {
                write(&o, serde_json::to_string_pretty(&[&r])?)?;
            }
        }
        Cmd::Record { scenario, out } => {
            let sc = Scenario::load(&scenario)?;
            let r = reg.get(&sc.sim)?.run(&sc, &run_opts(Some(out.clone())))?;
            print_result(&r);
            println!(
                "recorded {} ({} bytes)",
                out.display(),
                std::fs::metadata(&out)?.len()
            );
        }
        Cmd::Replay(a) => return replay(reg, a),
        Cmd::Bisect {
            replay,
            against,
            json,
        } => {
            let a = read(&replay)?;
            let report = match against {
                Some(b) => simkit_replay::compare_recordings(
                    &simkit_replay::RawReplay::parse(&a)?,
                    &simkit_replay::RawReplay::parse(&read(&b)?)?,
                ),
                None => reg.for_replay(&a)?.bisect(&a)?,
            };
            if let Some(j) = json {
                write(&j, serde_json::to_string_pretty(&report)?)?;
            }
            match report {
                None => println!("no divergence: replay is consistent"),
                Some(r) => {
                    println!("{r}");
                    return Ok(ExitCode::from(1));
                }
            }
        }
        Cmd::Bench(b) => return bench(reg, b),
        Cmd::Golden(g) => return golden(reg, g),
        Cmd::Trace(TraceCmd::Export {
            replay,
            window,
            out,
        }) => {
            let (a, b) = window
                .split_once("..")
                .ok_or("window must look like a..b")?;
            let w = a.trim().parse::<u64>()?..b.trim().parse::<u64>()?;
            let bytes = read(&replay)?;
            let json = reg.for_replay(&bytes)?.trace(&bytes, w)?;
            write(&out, json)?;
            println!("wrote {} (open in https://ui.perfetto.dev)", out.display());
        }
        Cmd::Report { dir } => print!("{}", simkit_bench::report(&dir)?),
        Cmd::View { replay, live, diff } => view(view_sessions(reg, replay, live, diff)?)?,
        Cmd::Net(n) => return net::run(reg, n),
    }
    Ok(ExitCode::SUCCESS)
}

fn replay(reg: &Registry, a: ReplayArgs) -> Result<ExitCode> {
    if let Some(ReplayCmd::Upgrade { file, out }) = a.cmd {
        let b = read(&file)?;
        write(&out, reg.for_replay(&b)?.upgrade(&b)?)?;
        println!("upgraded {} -> {}", file.display(), out.display());
        return Ok(ExitCode::SUCCESS);
    }
    let file = a.file.ok_or("missing replay file")?;
    if a.at_commit {
        return time_machine(&file);
    }
    let bytes = read(&file)?;
    let raw = simkit_replay::RawReplay::parse(&bytes)?;
    let h = &raw.header;
    println!(
        "{}: sim \"{}\", seed {}, {} players, {} ticks @ {}/{} s, schema v{}, {} checkpoints, {} snapshots",
        file.display(),
        h.sim_name,
        h.seed,
        h.players,
        raw.footer.map_or(0, |f| f.final_tick),
        h.tick_num,
        h.tick_den,
        h.schema_version,
        raw.checkpoints.len(),
        raw.snapshots.len()
    );
    println!(
        "  recorded by simkit {} on {} ({}) at commit {}{}",
        h.simkit_version,
        h.target,
        h.build_profile,
        h.git_commit.as_deref().unwrap_or("?"),
        if h.git_dirty { " (dirty)" } else { "" }
    );
    if a.verify {
        let rep = reg.get(&h.sim_name)?.verify(&bytes)?;
        if rep.ok() {
            println!(
                "verify OK: {} ticks, {} checkpoints",
                rep.ticks, rep.checkpoints_checked
            );
        } else {
            let (e, g) = (rep.first_mismatch.as_ref(), rep.actual.as_ref());
            match (e, g) {
                (Some(e), Some(g)) => println!(
                    "verify FAILED at tick {}: expected {:#018x}, got {:#018x}",
                    e.tick, e.hash, g.hash
                ),
                _ => println!("verify FAILED: final hash differs"),
            }
            println!(
                "run `simkit bisect {}` to locate the divergence",
                file.display()
            );
            return Ok(ExitCode::from(1));
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn is_full_sha(s: &str) -> bool {
    matches!(s.len(), 40 | 64) && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// §9.8: reproduce the original outcome by building the recorded commit.
fn time_machine(file: &Path) -> Result<ExitCode> {
    let raw = simkit_replay::RawReplay::parse(&read(file)?)?;
    let commit = raw
        .header
        .git_commit
        .clone()
        .ok_or("replay has no recorded git commit")?;
    // The header is untrusted input: a non-SHA could escape `base` or be read as a git flag.
    if !is_full_sha(&commit) {
        return Err(format!("recorded git commit {commit:?} is not a full hex SHA").into());
    }
    // Only build commits that already exist locally.
    git(&[
        "rev-parse",
        "--verify",
        "--quiet",
        &format!("{commit}^{{commit}}"),
    ])
    .ok_or_else(|| format!("commit {commit} is not in this repository (try git fetch)"))?;
    if raw.header.git_dirty {
        return Err(
            "replay was recorded from a dirty worktree; the exact source cannot be reconstructed"
                .into(),
        );
    }
    let root =
        PathBuf::from(git(&["rev-parse", "--show-toplevel"]).ok_or("not inside a git repository")?);
    let base = root.join("target").join("simkit-time-machine");
    let tree = base.join(&commit);
    if !tree.exists() {
        let ok = Command::new("git")
            .arg("worktree")
            .arg("add")
            .arg("--detach")
            .arg(&tree)
            .arg(&commit)
            .status()?
            .success();
        if !ok {
            return Err(format!("git worktree add failed for {commit}").into());
        }
    }
    let bin = std::env::current_exe()?
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "simkit".into());
    let abs = std::fs::canonicalize(file)?;
    println!("building {bin} at {commit} in {}", tree.display());
    let status = Command::new("cargo")
        .args([
            "run",
            "--release",
            "--quiet",
            "--bin",
            &bin,
            "--manifest-path",
        ])
        .arg(tree.join("Cargo.toml"))
        .args(["--", "replay", "--verify"])
        .arg(&abs)
        .env("CARGO_TARGET_DIR", base.join("target"))
        .status()?;
    Ok(if status.success() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn load_results(p: &Path) -> Result<Vec<RunResult>> {
    Ok(serde_json::from_slice(&read(p)?).map_err(|e| format!("{}: {e}", p.display()))?)
}

fn bench(reg: &Registry, b: BenchCmd) -> Result<ExitCode> {
    match b {
        BenchCmd::Run {
            scenario,
            runs,
            out,
            append,
            check,
            baselines,
        } => {
            let sc = Scenario::load(&scenario)?;
            let entry = reg.get(&sc.sim)?;
            let mut results = match (&out, append) {
                (Some(o), true) if o.exists() => load_results(o)?,
                _ => vec![],
            };
            let mut fail = false;
            for _ in 0..runs {
                let r = entry.run(&sc, &RunOptions::default())?;
                print_result(&r);
                if check {
                    let path = Baseline::path(&baselines, &sc.name);
                    let base: Baseline = serde_json::from_slice(&read(&path)?)?;
                    let diff = base.diff(&r);
                    if !diff.is_empty() {
                        fail = true;
                        eprintln!(
                            "exact metrics differ from {} (run `simkit bench bless` if intended):",
                            path.display()
                        );
                        diff.iter().for_each(|d| eprintln!("  {d}"));
                    }
                }
                results.push(r);
            }
            if let Some(o) = out {
                write(&o, serde_json::to_string_pretty(&results)?)?;
            }
            if fail {
                return Ok(ExitCode::from(1));
            }
        }
        BenchCmd::Compare {
            base,
            head,
            markdown,
            json,
        } => {
            let c = stats::compare(&load_results(&base)?, &load_results(&head)?);
            let md = c.to_markdown();
            print!("{md}");
            if let Some(m) = markdown {
                write(&m, &md)?;
            }
            if let Some(j) = json {
                write(&j, serde_json::to_string_pretty(&c)?)?;
            }
            if c.failed {
                return Ok(ExitCode::from(1));
            }
        }
        BenchCmd::Bless {
            scenario,
            baselines,
        } => {
            let sc = Scenario::load(&scenario)?;
            let r = reg.get(&sc.sim)?.run(&sc, &RunOptions::default())?;
            let path = Baseline::path(&baselines, &sc.name);
            let new = Baseline::of(&r);
            if let Ok(old) = read(&path).and_then(|b| Ok(serde_json::from_slice::<Baseline>(&b)?)) {
                old.diff(&r).iter().for_each(|d| println!("  {d}"));
            }
            write(&path, serde_json::to_string_pretty(&new)? + "\n")?;
            println!("blessed {}", path.display());
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn simreps(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "simrep"))
        .collect();
    v.sort();
    Ok(v)
}

fn golden(reg: &Registry, g: GoldenCmd) -> Result<ExitCode> {
    let mut failed = 0;
    match g {
        GoldenCmd::Check { dir } => {
            for f in simreps(&dir)? {
                let b = read(&f)?;
                let rep = reg.for_replay(&b)?.verify(&b)?;
                println!(
                    "{} {} ({} checkpoints)",
                    if rep.ok() { "ok  " } else { "FAIL" },
                    f.display(),
                    rep.checkpoints_checked
                );
                failed += usize::from(!rep.ok());
            }
        }
        GoldenCmd::Bless { dir } => {
            for f in simreps(&dir)? {
                let b = read(&f)?;
                write(&f, reg.for_replay(&b)?.bless(&b)?)?;
                println!("blessed {}", f.display());
            }
        }
    }
    Ok(if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn time_machine_rejects_non_sha_commits() {
        use super::is_full_sha as ok;
        assert!(ok(&"a1".repeat(20)));
        assert!(ok(&"0f".repeat(32)));
        for bad in [
            "../../etc",
            "--upload-pack=x",
            "HEAD",
            "main",
            &"A1".repeat(20),
            &"a1".repeat(19),
            "",
        ] {
            assert!(!ok(bad), "{bad:?}");
        }
    }
}
