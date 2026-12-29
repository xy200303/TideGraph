//! General-graph maximum-weight matching (Edmonds blossom primal-dual solver).

mod blossom;
mod solve;

pub use solve::compute_max_weight_matching_cpu;
