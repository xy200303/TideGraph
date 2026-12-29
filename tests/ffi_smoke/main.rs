//! Zero-`ctx` C-ABI (`include/tidegraph.h`) boundary smoke tests:
//! lifecycle safety, null-pointer rejection, explicit-GPU fail-fast status codes,
//! existing-graph import & `mode=lazy`, computational builds (`tg_build_jaccard`, `tg_build_cosine_knn`),
//! routine topology queries, centralities, and Arrow C Data Interface zero-copy handoff.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod arrow;
mod handles;
mod operators;
mod remote;
