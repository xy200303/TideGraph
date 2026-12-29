//! Rigorous third-party ground-truth parity suite verifying all native CSR algorithms in
//! TideGraph against `rustworkx-core`, `petgraph::algo`, and exact combinatorial/exhaustion
//! solvers across deterministic corner cases, randomized graphs, and `InMemory` vs `DiskScanned`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod rustworkx;
