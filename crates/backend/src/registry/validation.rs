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
        let (key, name, version, expected) = match entry {
            Implementation::Mst(k) => (
                Key::Mst(
                    k.algorithm,
                    match k.entry {
                        MstEntry::Csr(_) => Layout::Csr,
                        MstEntry::Chunks(_) => Layout::Chunks,
                    },
                ),
                k.name,
                k.contract_version,
                crate::mst::MST_CONTRACT_VERSION,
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
                k.contract_version,
                crate::SBM_CONTRACT_VERSION,
            ),
            Implementation::Ergm(k) => {
                if !k.entry.matches_operation(k.op, k.method) {
                    return Err(Error::InvalidArgument(format!(
                        "backend '{backend}' mismatched Ergm({:?}, {:?}) entry '{}'",
                        k.op, k.method, k.name
                    )));
                }
                (
                    Key::Ergm(k.op, k.method, Layout::Csr),
                    k.name,
                    k.contract_version,
                    crate::ERGM_CONTRACT_VERSION,
                )
            }
            Implementation::Wcc(k) => (
                Key::Wcc(k.layout()),
                k.name,
                k.contract_version,
                crate::wcc::CONTRACT_VERSION,
            ),
            Implementation::Bfs(k) => (
                Key::Bfs(match k.entry {
                    BfsEntry::Csr { .. } => Layout::Csr,
                    BfsEntry::Chunks { .. } => Layout::Chunks,
                }),
                k.name,
                k.contract_version,
                crate::bfs::BFS_CONTRACT_VERSION,
            ),
            Implementation::Traversal(k) => (
                Key::Traversal(k.kind()),
                k.name,
                k.contract_version,
                crate::traversal::CONTRACT_VERSION,
            ),
            Implementation::Community(k) => (
                Key::Community(k.kind()),
                k.name,
                k.contract_version,
                crate::community::CONTRACT_VERSION,
            ),
            Implementation::Eigenvector(k) => (
                Key::Spectral(crate::AnalyticsOp::EigenvectorCentrality, k.backing()),
                k.name,
                k.contract_version,
                crate::spectral::CONTRACT_VERSION,
            ),
            Implementation::Katz(k) => (
                Key::Spectral(crate::AnalyticsOp::KatzCentrality, k.backing()),
                k.name,
                k.contract_version,
                crate::spectral::CONTRACT_VERSION,
            ),
            Implementation::Hits(k) => (
                Key::Spectral(crate::AnalyticsOp::Hits, k.backing()),
                k.name,
                k.contract_version,
                crate::spectral::CONTRACT_VERSION,
            ),
            Implementation::PageRank(k) => (
                Key::PageRank(match k.entry {
                    PageRankEntry::Csr(_) => Layout::Csr,
                    PageRankEntry::Csc(_) => Layout::Csc,
                    PageRankEntry::Chunks(_) => Layout::Chunks,
                    PageRankEntry::PagedScores(_) => Layout::PagedScores,
                    PageRankEntry::Paged(_) => Layout::Paged,
                }),
                k.name,
                k.contract_version,
                crate::pagerank::PAGERANK_CONTRACT_VERSION,
            ),
            Implementation::ContextSubgraph(k) => {
                (Key::Context(subgraph_layout(k)), "context_subgraph", 1, 1)
            }
            Implementation::CausalSubgraph(k) => {
                (Key::Causal(subgraph_layout(k)), "causal_subgraph", 1, 1)
            }
        };
        if name.trim().is_empty() || version != expected {
            return Err(Error::InvalidArgument(format!(
                "backend '{backend}' invalid {key:?} entry '{name}' contract v{version}, expected v{expected}"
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
