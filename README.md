# `bpath-rattle`

[![License: AGPL-3.0 or Commercial](https://img.shields.io/badge/License-AGPL--3.0%20or%20Commercial-blue.svg)](LICENSE-COMMERCIAL.md)

Experimental **Rattle** port (`.rs` Rust dialect, `crate_edition = "2021"`) of the core shortest-path engine from [`danalec/bpath-rs`](https://github.com/danalec/bpath-rs) (`bpath` v0.2.1), which is itself the Rust port of the upstream C99 engine and Lean 4 formal verification project [`danalec/bpath`](https://github.com/danalec/bpath/).

> [!WARNING]
> **Untested and unbenchmarked.** This project has **not been tested** and has **not been benchmarked** yet. It has no unit test suite, no integration tests, and no CI, and no Bazel build, Rattle `-O3` compilation, runtime correctness check, or benchmark run has been executed or recorded for this port. Treat all code as an unverified draft. Any performance figures published in [`danalec/bpath`](https://github.com/danalec/bpath/) or [`danalec/bpath-rs`](https://github.com/danalec/bpath-rs) apply solely to those upstream implementations — not to `bpath-rattle`.

## Upstream Lineage

| Project | Language / Toolchain | Role |
| --- | --- | --- |
| [`danalec/bpath`](https://github.com/danalec/bpath/) | C99 (zero external dependencies) + Lean 4 | Upstream reference implementation, algorithmic design, formal Lean 4 proofs (queues, sparse-generation, stopping exactness), and C/C++ benchmarks |
| [`danalec/bpath-rs`](https://github.com/danalec/bpath-rs) | Rust (`#![no_std]`, `bpath` & `bpath-simd` crates) | Rust port of `danalec/bpath` with portable SWAR/`SSE2`/`NEON`, runtime `AVX2`/`AVX-512` dispatch (`bpath-simd`), v0.2 routing extensions, optional `petgraph` adapters, and tests/benchmarks |
| **`bpath-rattle`** *(this repository)* | Rattle `.rs` dialect (`crate_edition = "2021"`, Bazel) | Experimental port of the core `bpath` v0.2.1 engine targeting Rattle's self-hosted `-O3` whole-program compiler using portable `core::simd` |

## Current Status

- **Not compiled / validated yet:** `bazel build --nobuild //:bpath_bench` and full Rattle `-O3` compilation (`bazel build //:bpath_bench`) have not been run in this project.
- **Not tested yet:** there are no `#[test]` unit tests, property tests, integration tests, or CI workflows in this repository. The only correctness check present is the runtime comparison (`check_exact`, asserting `|d_bp - d_bh| < 1e-9` and matching infinities against `std::collections::BinaryHeap`) embedded inside `bench/src/main.rs`, which has not been executed yet.
- **Not benchmarked yet:** no latency, throughput, or speedup numbers exist for `bpath-rattle`. The benchmark driver (`bench/src/main.rs`) and runner script (`run-bench.sh`) are prepared for future bare-metal runs once Rattle is bootstrapped.
- **Not formally proved:** all Bazel targets currently set `proved = False` and retain `unsafe` `get_unchecked` indexing in hot paths.

## Implemented Scope

The `bpath` library (`bpath/src/lib.rs`) ports the core non-SSSP and SSSP shortest-path engine from `bpath` v0.2.1:

- **Graph representation (`bpath/src/graph.rs`):** `CsrGraph` (`from_directed_vec`, `from_raw_csr`), `Edge`, `NO_NODE`, compact 8-byte packed `(w_u32 << 32) | v_u32` arc array (`nbr_vw`) for exact integer graphs, and precomputed `Dial2` ring geometry / quantization scale.
- **Monotone priority-queue executors (`bpath/src/queue.rs`):**
  - `Executor::Heap4` — 4-ary SoA comparison heap (used for small `n` or tiny `max_settled` cutoffs).
  - `Executor::Dial2` — free-list circular Dial ring with a 3-level SWAR occupancy bitmap (`occ0`, `occ1`, `occ2`) and `O(occupied buckets)` cleanup after early stopping.
  - `Executor::Radix16` — base-16 IEEE-754 monotone radix heap (256 buckets, 4-word occupancy mask).
  - `Executor::Radix2` — base-2 IEEE-754 monotone radix heap (64 buckets, single-word occupancy mask).
  - `Executor::Auto` — heuristic selector based on `n`, `max_settled`, sparsity/stopping flags, weight integrality, and dynamic weight span (`max_w / min_pos_w`).
- **Kernel strategies (`bpath/src/solver.rs`):** `Kernel::Scalar`, `Kernel::Swar`, `Kernel::SwarPipe`, `Kernel::Simd128`, and `Kernel::Auto` (which currently resolves directly to `Kernel::Simd128` via portable `core::simd`).
- **Reusable workspace (`bpath/src/workspace.rs`):** `Workspace` with generation-stamped `SparseBuffers` enabling sublinear `O(|V_B| + |E_B|)` sparse queries without `O(n)` resets.
- **Public API (`bpath/src/lib.rs`):** `solve`, `query_sparse`, `sssp`, `driving_distance`, `shortest_path`, `voronoi`, `f64_total_cmp`, `BpathError`, `BoundMode`, `TargetStop`, `Options`, `SettledEntry`, and `SolveResult`.
- **Integer fast paths (`bpath/src/solver.rs`):** dedicated pure-`u32` dense `Dial2` solver (`run_dial_u32_dense`) and point-to-point integer `Dial2` path (`shortest_path_dial_u32`).

## Changes Relative to `danalec/bpath-rs` (`bpath` v0.2.1)

### Rattle Porting Adaptations
- **`core::arch` (SSE2/NEON) → portable `core::simd`** (`f64x2`, `u32x4`, `f64x4`, `mask64x4`), since Rattle has neither `core::arch` nor `asm!`.
- **No `Option::then_some`, `Option::unwrap_unchecked`, `slice::windows`, or `f64::total_cmp`** (`total_cmp` is implemented via `bpath::f64_total_cmp`).
- **`fast_vec_push` uses `Vec::push_within_capacity`** (native to Rattle) instead of `set_len` with a raw pointer.
- **`Radix16` / `Radix2`** use `core::mem::take(&mut self.buckets[bidx])` + `Vec<Vec<RadixEnt>>` to avoid aliasing/UB during re-bucketing without needing `set_len(0)` before reads.
- **`proved = False`** on Bazel targets to focus on an eventual `-O3` benchmark; migrating to formal proofs in `.rt` + `specs/` + `proofs/` later is possible (by replacing `get_unchecked` with proved indexing).

### Upstream Features Not Ported Here
Compared to [`danalec/bpath-rs`](https://github.com/danalec/bpath-rs) and [`danalec/bpath`](https://github.com/danalec/bpath/), this repository omits:
- `bpath-simd` runtime `CPUID`/`XGETBV` dispatch and `AVX2` / `AVX-512` kernels.
- `BiCsrGraph`, `Landmarks`, `ALT` / `Bi-ALT` goal-directed queries, and A* / bidirectional point-to-point search.
- Time-dependent FIFO routing (`PiecewiseLinearProfile`), turn restrictions (`TurnRule`, `TurnTable`), and half-RAM `f32` `CompactGraph`.
- Optional `petgraph` adapters (`petgraph_ext`).
- Standalone Cargo packaging (`Cargo.toml`); this repository is Bazel-only and expects a local Rattle checkout at `../rattle`.
- Lean 4 formal proofs (see [`danalec/bpath`](https://github.com/danalec/bpath/)).

## Planned Benchmark Suite (`bench/src/main.rs`)

Once built and run, `bpath_bench` mirrors the 10 workloads (+ 50-hop P2P) from `bpath-0.2.1/benches/vs_petgraph.rs` with identical `splitmix64` seeds, compares `Scalar`, `Swar`, `SwarPipe`, `Simd128`, and explicit `Radix16` against `std::collections::BinaryHeap`, checks exactness across all four kernels (`|diff| < 1e-9` and matching infinities), and measures sparse isochrone queries (`query_sparse`, `reps * 3` iterations):

| Workload | Dimensions / Size | Weight Regime (`splitmix64` seed) | Full-SSSP Reps | Isochrone Budget | Notes |
| --- | --- | --- | :---: | :---: | --- |
| `Road Grid 250K` | `500 × 500` (250K nodes) | `int [1..100]` (`0x1234_5678`) | 7 | `900.0` | Full mode |
| `Road Grid 250K` | `500 × 500` (250K nodes) | `unif [0,100)` (`0x8765_4321`) | 7 | `900.0` | Full mode |
| `Road Grid 250K` | `500 × 500` (250K nodes) | `float 10^6 span` (`0xCAFE_BABE`) | 7 | `15.0` | Full mode |
| `Road Grid 500K` | `1000 × 500` (500K nodes) | `int [1..100]` (`0x1234_5678`) | 5 | `900.0` | Full mode + 50-hop P2P `shortest_path` (`reps * 3`) |
| `Road Grid 500K` | `1000 × 500` (500K nodes) | `unif [0,100)` (`0x8765_4321`) | 5 | `900.0` | Full mode |
| `Road Grid 500K` | `1000 × 500` (500K nodes) | `float 10^6 span` (`0xCAFE_BABE`) | 5 | `15.0` | Full mode |
| `Random 200K m=1M` | `n = 200,000`, `m = 1,000,000` | `int [1..100]` (`0x55AA_1234`) | 7 | `90.0` | Full mode |
| `Random 200K m=1M` | `n = 200,000`, `m = 1,000,000` | `unif [0,100)` (`0x99BB_4321`) | 7 | `90.0` | Full mode |
| `Random 500K m=2.5M` | `n = 500,000`, `m = 2,500,000` | `int [1..100]` (`0x55AA_1234`) | 5 | `80.0` | Full mode |
| `Random 500K m=2.5M` | `n = 500,000`, `m = 2,500,000` | `unif [0,100)` (`0x99BB_4321`) | 5 | `80.0` | Full mode |
| `Road Grid 10K` | `100 × 100` (10K nodes) | `int [1..100]` / `unif [0,100)` | 5 | `900.0` | `--quick` smoke mode only |

**No results from this suite have been collected yet.**

## Repository Structure

- `MODULE.bazel`, `.bazelversion`, `.bazelrc`, `BUILD.bazel` — external Bazel module (Bazel `9.3.1`) pointing to `../rattle` via `local_path_override` (based on `../rattle/tests/outside`), exposing `//:bpath` and `//:bpath_bench` aliases and `tier_v3` / `tier_v4` config settings.
- `bpath/` — `rattle_library(name = "bpath", crate_edition = "2021", proved = False)`:
  - `src/lib.rs` — public re-exports.
  - `src/error.rs` — `BpathError` enum and `Display` / `std::error::Error` impls.
  - `src/graph.rs` — `CsrGraph`, `Edge`, `NO_NODE`, exact-integer detection, packed SWAR arcs, and `Dial2` ring geometry.
  - `src/queue.rs` — `Heap4`, `Dial2`, `Radix16`, `Radix2`, `f64_to_ord64`, `ord64_to_f64`, and `f64_total_cmp`.
  - `src/workspace.rs` — `Workspace`, `GenStamp`, and `SparseBuffers`.
  - `src/solver.rs` — option validation, executor/kernel selection, dense/sparse runners, pure-`u32` `Dial2` fast paths, and high-level entry points.
- `bench/` — `rattle_binary(name = "bpath_bench", crate_edition = "2021", o3 = True, whole_program = True, fallback = False, proved = False)` and `src/main.rs` benchmark driver.
- `run-bench.sh` — builds `//:bpath_bench` via Bazel and runs it pinned to one physical core (`taskset -c "${CPU_CORE:-2}"`), with optional `TIER=v3|v4` and `BENCH_HOST=<user@host>` (staged under `/tmp` and removed on exit).

## Building and Running the `-O3` Benchmark (Not Yet Executed)

Prerequisites: x86-64 Linux with AVX2, `>= 32 GiB` RAM, `bazelisk` installed as `bazel`, and a sibling checkout of Rattle bootstrapped at `../rattle/build/rattle`.

1. **Bootstrap the Rattle `-O3` compiler** (one-time, ~4–6 h on 12 cores, `>= 32 GiB` RAM):
   ```bash
   cd ../antt && rustup target add x86_64-unknown-linux-musl
   cd ../rattle && ./bootstrap.sh
   ```
2. **Validate the Bazel graph (fast):**
   ```bash
   cd ../bpath-rattle
   bazel build --nobuild //:bpath_bench
   ```
3. **Build with `-O3` and run the benchmark:**
   ```bash
   chmod +x run-bench.sh
   ./run-bench.sh                                     # local, taskset -c 2
   ./run-bench.sh --quick                             # smoke test (10K grids)
   BENCH_HOST=<user@host> ./run-bench.sh              # run on a remote bare-metal host (staged in /tmp)
   TIER=v4 ./run-bench.sh                             # optional: pass --define=tier=v4
   CPU_CORE=0 ./run-bench.sh                          # optional: pin to a different core
   ```

> **Note on `processor` / `--define=tier=v3|v4`:** `BUILD.bazel` exposes `tier_v3` (`x86-64-v3`) and `tier_v4` (`x86-64-v4+vbmi2+vnni+vpopcntdq`) per `rattle/bazel/proofs.bzl`. Unproved builds (`proved = False`) ignore `processor`; builds with a proved verdict apply it to `asm fn` functions.

## References

- **Rust upstream (`bpath` & `bpath-simd`):** https://github.com/danalec/bpath-rs
- **C99 upstream & Lean 4 proofs:** https://github.com/danalec/bpath/

## License

Dual-licensed under **GNU AGPL-3.0-only** ([`LICENSE`](LICENSE)) for open-source use, or a **commercial license** ([`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)) for closed-source / proprietary / SaaS deployments (contact `danalec@gmail.com`).
