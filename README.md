# simkit

Deterministic simulation, replay, measurement and netcode toolkit in Rust.

simkit is the **laboratory, not the experiment**. It gives a simulation a calibrated clock (fixed timestep),
seeded dice (counter-based RNG), a lab notebook (replay log), scales (HDR metrics), peer review (CI gate)
and a way for two labs to run the same experiment in sync (netcode). It is the foundation for the
downstream portfolio repos (chunkwise, crowdtier, splatlod, launchstorm).

**Live demo** (the engine compiled to wasm, in your browser): flip one bit in a twin boids run and
watch the state hash catch it on that tick, then play two-peer rollback netcode over a laggy link.
[GitHub Pages](https://aabhimittal.github.io/simkit/) ·
[Hugging Face Space](https://huggingface.co/spaces/abhimittal/simkit) ·
build locally with `./demo/build.sh` and serve `demo/site/`.

## 30-second demo

```console
$ simkit record scenarios/nondeterministic.toml -o nd.simrep
$ simkit replay nd.simrep --verify
verify FAILED at tick 1260: expected 0x53a05f3af51bfb55, got 0xe67a994042bfb919
$ simkit bisect nd.simrep
diverged at tick 1201 — nondeterminism within this binary (replica A vs B)
  first divergent subsystem: "market"
```

The bug is a `HashMap` iterated in a float recurrence. The shared `clippy.toml` would have rejected it;
the example opts out on purpose.

Netcode desyncs are just as easy to locate:

```console
$ simkit net local scenarios/net_arena.toml --desync 500 --out desync/
DESYNC at tick 510 (peer 1: local 0x6fc7…, remote 0x9cad…)
$ simkit bisect desync/peer0.simrep --against desync/peer1.simrep
diverged at tick 501 — recording A vs recording B (the recordings' configs differ)
  first divergent subsystem: "ships"
```

## Quick start

```console
cargo build --release -p simkit-cli          # binary: target/release/simkit
simkit run    scenarios/boids_flock.toml      # exact metrics + final hash
simkit record scenarios/boids_flock.toml -o run.simrep
simkit replay run.simrep --verify
simkit trace  export run.simrep --window 100..200 -o trace.json   # open in ui.perfetto.dev
simkit view   run.simrep                     # scrub: Play/space, </> or ←/→, tick slider, F = fit
simkit view   --live scenarios/ecs_traffic.toml
simkit view   --diff a.simrep b.simrep       # runs both, stops at the first divergence
simkit bench  run scenarios/boids_flock.toml --check              # exact-metric gate
simkit net    synctest scenarios/net_arena.toml --rollback 8
simkit net    local scenarios/net_arena.toml --players 4 --link "150ms,20ms,5%"
simkit net    host scenarios/net_arena.toml --port 7000   # and on another machine:
simkit net    join scenarios/net_arena.toml --addr host:7000
```

### Using it from your own repo

```rust
impl Simulation for MySim { /* new, step, handle_event, state_hash */ }
impl Snapshot  for MySim { /* save, load */ }           // for seeking and netcode
impl simkit_replay::VersionedInput for MyInput {}        // or register_migrations!

fn main() -> std::process::ExitCode {
    let mut reg = simkit_bench::Registry::new();
    reg.add_with_snapshots::<MySim>("mysim", &[("bot", my_bot)]);
    simkit_cli::main_with(reg)                           // the whole CLI, for your sim
}
```

Copy `clippy.toml` to your workspace root to get the determinism lints.

## Crates

| crate | what it does |
|---|---|
| `simkit-math` | libm-backed `det::{sin, cos, exp, ln, powf, atan2, …}`, NaN/±0-stable `min`/`max`, `Vec2`/`Vec3`, `Fx` (I32F32), FTZ/DAZ check |
| `simkit-rng` | Philox4x32-10 (Random123 KATs), `Stream::new(seed, domain, entity, tick)`, owned distributions (Lemire, Box–Muller, Poisson inversion/PTRS, alias, Fisher–Yates) |
| `simkit-hash` / `simkit-derive` | `StableHasher` (xxh3, fixed seed), `StateHash` + `#[derive(StateHash)]` |
| `simkit-core` | `Simulation`/`Snapshot` contract, `Runner` (sim + event queue + tick), `FixedStepDriver`, `EventDriver`, thread-count-invariant `par_*`, `DebugDraw` |
| `simkit-replay` | `.simrep` v1, `Recorder`/`Player`, verify, snapshot seeking, bisect, `register_migrations!`, upgrade, re-record |
| `simkit-metrics` | spans (per-thread recorders), HDR histograms, coordinated-omission correction, exact per-tick series, Chrome trace export, hitch detection |
| `simkit-bench` | scenario TOML, sim registry, exact-metric baselines, bootstrap A/B comparison, netcode back-end |
| `simkit-net` | `sync_test`, `LockstepSession`, `RollbackSession`, `MemTransport`, `LinkSim`, `UdpTransport`, GGPO-style time sync, desync detection |
| `simkit-ecs` | bevy_ecs adapter: `SimId` (stable, never reused), `DetSchedule` (ambiguity = build error), `DetWorld` (registered components hashed/snapshotted by `SimId`), `EcsSim<A: EcsApp>` implements `Simulation` |
| `simkit-physics` | Rapier 2D with `enhanced-determinism`: `Physics` resource, sub-stepping, ID-sorted contacts, full-world snapshots; `ecs` feature adds `RigidBodyComponent`, `BodyPose` and step/sync systems |
| `simkit-viz` | `simkit view`: replay scrubbing (seek = viewer's own snapshots + re-sim), live mode with speed 0.1–16×, exact-metric plots, hover inspector, `--diff` that runs two sessions in lockstep, pauses at the first divergent tick and paints differing primitives magenta |
| `simkit-cli` | the `simkit` binary, and `main_with(Registry)` for consumers |

Examples: `boids` (golden, thread-invariance, migration target), `nondeterministic` (bisect demo),
`net_arena` (2–4 player rollback with fixed-point state), `ecs_traffic` (IDM car-following on bevy_ecs, a traffic
light, and optional Rapier debris the cars crash into).

## Determinism tiers, and how each is checked

| tier | guarantee | checked by |
|---|---|---|
| T0 | same binary, any thread count → same hashes | `RAYON_NUM_THREADS=1/4/16 simkit bench run --check` in CI; bisect runs 4- and 1-thread replicas in lockstep |
| T1 | same source, any of the 4 targets → same hashes | `matrix.yml` verifies x86_64-recorded goldens on Linux x86_64/arm64, macOS arm64, Windows |
| T2 | old replays readable | `tests/golden_legacy/boids_v1.simrep` (input schema v1) loads, migrates, verifies and upgrades |

## Status against the v1.0 spec

| milestone | status |
|---|---|
| M0–M5 (Phase A: rng, math, core, hash, replay, metrics, bench, CLI, bisect, fuzz targets, demos) | **done** |
| M6 cross-arch matrix, FTZ check, numeric pins | **done** (CI workflow; first matrix run happens on this PR) |
| M7 schema migration, `replay upgrade`, `replay --at-commit` | **done** |
| M11a sync test, lockstep, MemTransport, LinkSim | **done** |
| M11b rollback, time sync, desync detection, UDP | **done** (bot-driven; interactive play needs the viewer) |
| M8 simkit-ecs (bevy_ecs 0.20) | **done**: sync test, executor × thread-count invariance in CI |
| M9 simkit-physics (Rapier 0.36) | **done**: rollback sync test on a contact-rich pile and in `ecs_traffic` |
| M10 simkit-viz (eframe/wgpu + egui) | **done**: exit criterion (diff view on `nondeterministic`) is a test; see deviations |

## Deliberate deviations from the spec

- **RNG block index goes into the key, not the counter** (§5.2). Folding it into the counter's low word
  collides: entity *e*'s second block equals entity *e+1*'s first. A regression test pins this.
- **`.simrep` is a tagged chunk stream** rather than fixed sections (§9.2): checkpoints, frames and snapshots
  are produced interleaved in time, so they stream to disk, and a crashed recording keeps a parseable prefix.
  The first input per player is always written, so migration never depends on an old `Default`.
- **`Runner` owns the event queue** and includes it in hashes and snapshots. Pending events are sim state;
  snapshotting only `S` would silently drop them on rollback.
- **No Lua bots** (§11.1). Lua's `math.sin` calls the platform C libm, which breaks T1. Bots are
  `fn(tick, player, seed) -> Input`. `script = …` in a scenario gives a clear error.
- **Acks and quality reports ride on every `Input` message** (§15.8) instead of being separate packets.
- **Desync-capture replays checkpoint every tick.** Divergences can *heal* (a nudged ship clamped at a wall
  re-converged in 17 ticks), and a 60-tick checkpoint grid misses them.
- **A/B "fail" needs ≥ 5 runs per side.** With n = 3 the bootstrap has only 10 distinct resamples and
  produced a false "regression" on an A/A run during development.
- **ECS executor is picked by `SIMKIT_ECS_EXECUTOR=single|multi`** (default multi) rather than a scenario field, so
  CI can run the same scenario under both and compare hashes.
- **`EcsSim` snapshots its pending `Outbox` events** along with the world. Events emitted from `build` (e.g. the
  first traffic-light change) otherwise vanish on rollback.
- **Rapier's `CCDSolver` is not snapshotted**: 0.36 documents it as per-step workspace, and the sync test with a
  CCD projectile passes. The contact cache, islands and broad phase *are* saved; positions-only restore diverges
  (a test pins that).
- **No runtime check for writes to unregistered components.** They are simply not hashed or snapshotted; a test pins
  that they cannot change the hash.
- **The viewer draws with egui's painter** (tessellated, on eframe's wgpu backend) instead of a custom instanced
  wgpu renderer, and steps the sim on the UI thread with a 64-ticks-per-frame cap instead of a triple buffer.
  Fine for debug scenes of a few thousand primitives; the custom renderer is worth it only beyond that.
- **The inspector shows draw primitives, not ECS components.** Hovering picks the nearest primitive (and B's
  version in a diff). Diffs compare draw commands by position, so sims must draw in a stable order (by `SimId`;
  `ecs_traffic` does). `nondeterministic` colours each trader by the hash of its balance so a 1-ulp change shows.
- **`simkit view` is a default `viz` feature of `simkit-cli`.** It enables `simkit-core/viz` for every sim in the
  binary, so `ctx.draw` records in `bench` runs too; build with `--no-default-features` for a headless binary.
  On Linux the window needs `libxkbcommon-x11` and a Vulkan or GL driver at run time.
- `Simulation` requires `Send` (and `Config: Sync`, `Input: Send + Sync`, `Event: Send`), so bisect, netcode and a
  future viewer can move a sim across threads.

## Performance targets (§20), measured on a 4-vCPU cloud container

| item | target | measured |
|---|---|---|
| RNG draw | < 3 ns | 2.85 ns ✅ |
| per-tick recording overhead | < 1 µs | 4.3 ns ✅ |
| replay size, 10 min @ 60 Hz, sparse input | < 50 KB | < 50 KB ✅ (unit test) |
| span record | < 40 ns | 86 ns ❌: two `Instant::now()` cost 52 ns alone on this VM; a TSC clock would need `unsafe` |
| `replay --verify`, boids 5k | ≥ 20× real time | ~14× ❌ on 4 vCPUs |
| rollback, net_arena, 8-tick window | worst tick < 16.6 ms | not timed yet; depth stayed ≤ 7 ticks with 0 stalls at 80 ms ± 15 ms |
| `ci.yml` wall time | < 10 min | not yet measured on GitHub runners |

Run `cargo bench -p simkit-bench` for the micro-benchmarks.

## Not in this version (and why)

- Viewer extras from §14: HDR-histogram and flame panels, net panel, `viz3d`, web build, opening a bisect report
  directly. Interactive (keyboard-driven) live input is not wired either; live mode runs the scenario's bot.
- iai-callgrind instruction-count gate (layer 2 of §11.2): needs valgrind on runners; layers 1 and 3 ship.
- loom tests for metric merging: the merge is plain `Mutex` code, and there is no `unsafe` anywhere, so Miri
  has nothing to check either.
- `Disconnect` handling in sessions, NAT traversal, encryption/authentication: **do not expose `simkit net host`
  to untrusted networks**.
- `replay --at-commit` records the commit of the *current directory's* repo at record time.

## License

MIT OR Apache-2.0.
