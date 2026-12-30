//! Batagelj-Zaversnik $O(N + |E|)$ resident CSR peeling and out-of-core active-degree K-core peeling.
//! All memory admission and workspaces are supplied by `tg-runtime`.

use tg_backend::{
    Implementation,
    community::{CONTRACT_VERSION, Entry, KCoreCsrWork, KCoreStreamWork, Kernel},
    k_core::WorkspaceBuckets,
    symmetric::Rows,
};
use tg_core::{CsrGraph, Error, IncomingCscIndex, Result, workspace::PAGE_NODES};

pub(crate) const KCORE_CSR: Implementation = Implementation::Community(Kernel {
    name: "k_core_cpu",
    contract_version: CONTRACT_VERSION,
    entry: Entry::KCoreCsr(k_core_cpu),
});

pub(crate) const KCORE_STREAM: Implementation = Implementation::Community(Kernel {
    name: "k_core_ooc_stream",
    contract_version: CONTRACT_VERSION,
    entry: Entry::KCoreStream(k_core_ooc_stream),
});

/// Batagelj-Zaversnik $O(N + |E|)$ radix-bin K-core decomposition using actual observed simple
/// maximum degree to size degree buckets dynamically without an extra edge sweep.
pub fn k_core_cpu(
    graph: &CsrGraph,
    incoming: Option<&IncomingCscIndex>,
    work: KCoreCsrWork<'_>,
) -> Result<()> {
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(());
    }
    let KCoreCsrWork {
        workspace,
        degrees,
        seen,
    } = work;
    let neighbors = |u: usize| {
        let out = &graph.indices[graph.indptr[u] as usize..graph.indptr[u + 1] as usize];
        let reverse = incoming.map_or(&[][..], |csc| &csc.srcs[csc.indptr[u]..csc.indptr[u + 1]]);
        out.iter()
            .chain(reverse)
            .map(|&v| v as usize)
            .filter(move |&v| v != u)
    };
    let mut max_deg = 0u32;
    for (u, degree) in degrees.iter_mut().enumerate() {
        if u % PAGE_NODES == 0 {
            workspace.check_cancelled()?;
        }
        for v in neighbors(u) {
            if seen[v] != u as u32 {
                seen[v] = u as u32;
                *degree += 1;
            }
        }
        max_deg = max_deg.max(*degree);
    }
    let mut buckets = WorkspaceBuckets::build(workspace, degrees, max_deg)?;
    seen.fill(u32::MAX);
    for i in 0..n {
        if i % PAGE_NODES == 0 {
            workspace.check_cancelled()?;
        }
        let u = buckets.at(i);
        let k = degrees[u];
        for v in neighbors(u) {
            if seen[v] != u as u32 {
                seen[v] = u as u32;
                buckets.remove_neighbor(degrees, v, k);
            }
        }
    }
    Ok(())
}

/// Out-of-core active-degree K-core peeling over task workspace.
/// When a level is exhausted, jumps directly to the minimum surviving active degree.
pub fn k_core_ooc_stream(rows: &mut Rows<'_>, work: KCoreStreamWork<'_>) -> Result<()> {
    let KCoreStreamWork {
        workspace,
        core,
        seen,
    } = work;
    let n = core.len();
    if n == 0 {
        return Ok(());
    }
    let mut remaining = n;
    let mut k = 0;
    while remaining > 0 {
        workspace.check_cancelled()?;
        seen.fill(u32::MAX);
        let before = remaining;
        let mut min = u32::MAX;
        rows.visit(|u, indices, _, incoming| {
            if core[u] != u32::MAX {
                return Ok(());
            }
            let mut degree = 0u32;
            let mut count = |v: u32| {
                let v = v as usize;
                if u != v && core[v] == u32::MAX && seen[v] != u as u32 {
                    seen[v] = u as u32;
                    degree += 1;
                }
            };
            for &v in indices {
                count(v);
            }
            if let Some(reverse) = incoming {
                reverse.visit(u, |v, _| count(v))?;
            }
            if degree <= k {
                core[u] = k;
                remaining -= 1;
            } else {
                min = min.min(degree);
            }
            Ok(())
        })?;
        if remaining == before {
            if min == u32::MAX {
                return Err(Error::InvalidArgument("incomplete disk rows".into()));
            }
            k = min;
        }
    }
    Ok(())
}
