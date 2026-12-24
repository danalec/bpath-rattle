//! Rattle port of `bpath` v0.2.1 (portable core shortest-path engine).
//!
//! Uses Rattle's `.rs` Rust dialect (`crate_edition = "2021"`) and replaces
//! `core::arch` SSE2/NEON intrinsics with portable `core::simd` (`f64x4`,
//! `u32x4`, `mask64x4`) so the whole engine targets Rattle's `-O3` backend.

#![allow(dead_code)]

mod error;
mod graph;
mod queue;
mod solver;
mod workspace;

pub use error::BpathError;
pub use graph::{CsrGraph, Edge, NO_NODE};
pub use queue::f64_total_cmp;
pub use solver::{
    driving_distance, query_sparse, shortest_path, solve, sssp, voronoi, BoundMode, Executor,
    Kernel, Options, SettledEntry, SolveResult, TargetStop,
};
pub use workspace::Workspace;
