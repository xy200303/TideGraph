//! Registration-time checks for the typed native entry points. Function
//! addresses and display names do not distinguish two implementations of
//! the same algorithm and layout in one backend.
use crate::{
    BfsEntry, Implementation, MstAlgorithm, MstEntry, PageRankEntry, SbmEntry, SbmMethod,
    SubgraphEntry,
};
use tg_core::{Error, Result};

#[derive(Debug, PartialEq, Eq)]
enum Layout {
    Csr,
    Csc,
    Chunks,
    Delta,
    PagedScores,
    Paged,
}

fn subgraph_layout<O, R>(entry: &SubgraphEntry<O, R>) -> Layout {
    match entry {
        SubgraphEntry::Csr(_) => Layout::Csr,
        SubgraphEntry::Chunks(_) => Layout::Chunks,
        SubgraphEntry::Delta(_) => Layout::Delta,
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Key {
    Mst(MstAlgorithm, Layout),
    Sbm(SbmMethod, Layout),
    Ergm(crate::AnalyticsOp, Option<crate::ErgmMethod>, Layout),
    Bfs(Layout),
    Wcc(crate::wcc::Layout),
    PageRank(Layout),
    Spectral(crate::AnalyticsOp, tg_model::BackingKind),
    Traversal(crate::traversal::Kind),
    Community(crate::community::Kind),
    Context(Layout),
    Causal(Layout),
}

pub(super) fn validate(backend: &str, entries: &[Implementation]) -> Result<()> {
    let mut keys = Vec::with_capacity(entries.len());
    for entry in entries {
        let (key, name) = match entry {
            Implementation::Mst(k) => (
                Key::Mst(
                    k.algorithm,
                    match k.entry {
                        MstEntry::Csr(_) => Layout::Csr,
                        MstEntry::Chunks(_) => Layout::Chunks,
                    },
                ),
                k.name,
            ),
            Implementation::Sbm(k) => (
                Key::Sbm(
                    k.method,
                    match k.entry {
                        SbmEntry::Csr(_) => Layout::Csr,
                        SbmEntry::Chunks(_) => Layout::Chunks,
                    },
                ),
                k.name,
            ),
            Implementation::Ergm(k) => {
                if !k.entry.matches_operation(k.op, k.method) {
                    return Err(Error::InvalidArgument(format!(
                        "backend '{backend}' mismatched Ergm({:?}, {:?}) entry '{}'",
                        k.op, k.method, k.name
                    )));
                }
                (Key::Ergm(k.op, k.method, Layout::Csr), k.name)
            }
            Implementation::Wcc(k) => (Key::Wcc(k.layout()), k.name),
            Implementation::Bfs(k) => (
                Key::Bfs(match k.entry {
                    BfsEntry::Csr { .. } => Layout::Csr,
                    BfsEntry::Chunks { .. } => Layout::Chunks,
                }),
                k.name,
            ),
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
            Implementation::PageRank(k) => (
                Key::PageRank(match k.entry {
                    PageRankEntry::Csr(_) => Layout::Csr,
                    PageRankEntry::Csc(_) => Layout::Csc,
                    PageRankEntry::Chunks(_) => Layout::Chunks,
                    PageRankEntry::PagedScores(_) => Layout::PagedScores,
                    PageRankEntry::Paged(_) => Layout::Paged,
                }),
                k.name,
            ),
            Implementation::ContextSubgraph(k) => {
                (Key::Context(subgraph_layout(k)), "context_subgraph")
            }
            Implementation::CausalSubgraph(k) => {
                (Key::Causal(subgraph_layout(k)), "causal_subgraph")
            }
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
