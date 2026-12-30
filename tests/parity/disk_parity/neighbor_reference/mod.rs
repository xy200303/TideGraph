//! Independent small-graph references. Run with a zero materialization
//! limit so a passing disk result cannot hide an import of the entire graph.
use super::{Engine, Result, tg};

mod community;
mod core;
mod reference;
mod triangles;

pub(super) use reference::check;
#[cfg(feature = "gpu")]
pub(super) use reference::{labels, triangles};
