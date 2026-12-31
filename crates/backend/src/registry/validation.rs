//! Registration-time checks for the typed native entry points. Function
//! addresses and display names do not distinguish two implementations of
//! the same algorithm and layout in one backend.
use crate::{Implementation, MstAlgorithm, SbmMethod};
use std::mem::{Discriminant, discriminant};
use tg_core::{Error, Result};

#[derive(Debug, PartialEq, Eq)]
enum Key {
    Graph(crate::AnalyticsOp, tg_model::BackingKind),
    Mst(MstAlgorithm, Discriminant<crate::MstEntry>),
    Sbm(SbmMethod, tg_model::BackingKind),
    Ergm(crate::AnalyticsOp, Option<crate::ErgmMethod>),
    Bfs(Discriminant<crate::BfsEntry>),
    MaskedBfs,
    MaskedRank,
    Wcc(crate::wcc::Layout),
    PageRank(Discriminant<crate::PageRankEntry>),
    Spectral(crate::AnalyticsOp, tg_model::BackingKind),
    Traversal(crate::traversal::Kind),
    Community(crate::community::Kind),
    Context(Discriminant<crate::ContextEntry>),
    Causal(Discriminant<crate::CausalEntry>),
}

pub(super) fn validate(backend: &str, entries: &[Implementation]) -> Result<()> {
    let mut keys = Vec::with_capacity(entries.len());
    for entry in entries {
        let (key, name) = match entry {
            Implementation::Graph(k) => {
                // A native family owns its cursor, layout and algorithm checks.
                // A whole-result entry for that family would never be selected.
                if entries.iter().any(|other| match other {
                    Implementation::Graph(_) => false,
                    Implementation::PageRank(_) => matches!(
                        k.operation(),
                        crate::AnalyticsOp::PageRank | crate::AnalyticsOp::Ppr
                    ),
                    _ => other.provides(k.operation()),
                }) {
                    return Err(Error::InvalidArgument(format!(
                        "backend '{backend}' mixes native and whole-result entries for {}",
                        k.operation().as_str()
                    )));
                }
                (
                    Key::Graph(k.operation(), k.backing()),
                    k.operation().as_str(),
                )
            }
            Implementation::ImplicitPpr(k) => (
                Key::Graph(crate::AnalyticsOp::ImplicitPpr, k.backing()),
                "implicit_ppr",
            ),
            Implementation::Mst(k) => (Key::Mst(k.algorithm, discriminant(&k.entry)), k.name),
            Implementation::Sbm(k) => (Key::Sbm(k.method, k.entry.backing()), k.name),
            Implementation::Ergm(k) => {
                if !k.entry.matches_operation(k.op, k.method) {
                    return Err(Error::InvalidArgument(format!(
                        "backend '{backend}' mismatched Ergm({:?}, {:?}) entry '{}'",
                        k.op, k.method, k.name
                    )));
                }
                (Key::Ergm(k.op, k.method), k.name)
            }
            Implementation::Wcc(k) => (Key::Wcc(k.layout()), k.name),
            Implementation::MaskedBfs(_) => (Key::MaskedBfs, "masked_bfs"),
            Implementation::MaskedRank(_) => (Key::MaskedRank, "masked_rank"),
            Implementation::Bfs(k) => (Key::Bfs(discriminant(&k.entry)), k.name),
            Implementation::Traversal(k) => (Key::Traversal(k.kind()), k.name),
            Implementation::Community(k) => (Key::Community(k.kind()), k.name),
            Implementation::Eigenvector(k) => (
                Key::Spectral(crate::AnalyticsOp::EigenvectorCentrality, k.backing()),
                k.name,
            ),
            Implementation::Katz(k) => (
                Key::Spectral(crate::AnalyticsOp::KatzCentrality, k.backing()),
                k.name,
            ),
            Implementation::Hits(k) => {
                (Key::Spectral(crate::AnalyticsOp::Hits, k.backing()), k.name)
            }
            Implementation::PageRank(k) => (Key::PageRank(discriminant(&k.entry)), k.name),
            Implementation::ContextSubgraph(k) => {
                (Key::Context(discriminant(k)), "context_subgraph")
            }
            Implementation::CausalSubgraph(k) => (Key::Causal(discriminant(k)), "causal_subgraph"),
        };
        if name.trim().is_empty() {
            return Err(Error::InvalidArgument(format!(
                "backend '{backend}' empty kernel name for {key:?}"
            )));
        }
        if let Some((_, previous)) = keys.iter().find(|(existing, _)| existing == &key) {
            return Err(Error::InvalidArgument(format!(
                "backend '{backend}' duplicate {key:?} entries '{previous}' and '{name}'"
            )));
        }
        keys.push((key, name));
    }
    Ok(())
}
