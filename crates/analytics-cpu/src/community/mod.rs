//! Community detection and cohesive subgraph kernels (`Leiden`, `Louvain`, `LPA`, `K-core`, `Triangles`).

mod k_core;
mod leiden;
mod lpa;
mod triangles;

pub(crate) use k_core::{KCORE_CSR, KCORE_STREAM};
pub use k_core::{k_core_cpu, k_core_ooc_stream};
pub use leiden::{
    compute_leiden_cpu_rayon, compute_leiden_with_objective_cpu_rayon, compute_louvain_cpu_rayon,
};
pub(crate) use lpa::{LPA_CSR, LPA_STREAM};
pub use lpa::{lpa_cpu_rayon, lpa_ooc_stream};
pub use tg_backend::{CommunityResult, QualityObjective, TriangleResult, compact_labels_inplace};
pub use triangles::{CpuIntersection, triangles_cpu_rayon};
pub(crate) use triangles::{TRIANGLES_CSR, TRIANGLES_STREAM};
