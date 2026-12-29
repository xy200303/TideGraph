//! Topological triangles ignore weights, direction, self-loops and multiplicity.
//! Orient each simple edge once. Intersecting two forward rows then enumerates
//! a triangle only on its edge between the two lowest-ranked vertices.
mod stream;
pub use stream::{Intersection, stream};

use crate::{TriangleResult, symmetric::column};
use tg_core::{CsrGraph, Error, Reservation, Result, ResultBuffer};

fn staging<T>(n: usize) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    Ok(out)
}

fn forward(degrees: &[u32], u: usize, v: u32) -> bool {
    (degrees[u], u) < (degrees[v as usize], v as usize)
}

/// Resident paths share a projection. Only the degree column survives a GPU
/// upload. Host indices use usize even if a particular device needs u32.
pub struct Dag {
    pub degrees: ResultBuffer<u32>,
    pub indptr: Vec<usize>,
    pub indices: Vec<u32>,
    _pointers: Reservation,
    _edges: Reservation,
}

impl Dag {
    pub fn new(graph: &CsrGraph) -> Result<Self> {
        let n = graph.num_nodes;
        let budget = graph.resource_budget();
        let reverse = graph.directed.then(|| graph.incoming_csc()).transpose()?;
        let max_row = if graph.directed || !graph.rows_sorted {
            graph
                .indptr
                .windows(2)
                .enumerate()
                .map(|(u, p)| {
                    (p[1] - p[0]) as usize
                        + reverse
                            .as_ref()
                            .map_or(0, |r| r.indptr[u + 1] - r.indptr[u])
                })
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let _scratch = budget.reserve_output::<u32>(max_row)?;
        let mut scratch = staging(max_row)?;
        let mut scan = |visit: &mut dyn FnMut(usize, &[u32])| {
            for (u, p) in graph.indptr.windows(2).enumerate() {
                let values = &graph.indices[p[0] as usize..p[1] as usize];
                if max_row == 0 {
                    visit(u, values);
                } else {
                    scratch.clear();
                    scratch.extend_from_slice(values);
                    if let Some(r) = &reverse {
                        scratch.extend_from_slice(&r.srcs[r.indptr[u]..r.indptr[u + 1]]);
                    }
                    scratch.sort_unstable();
                    visit(u, &scratch);
                }
            }
        };
        let degree_quota = budget.reserve_output::<u32>(n)?;
        let mut degrees = column(n, 0u32)?;
        scan(&mut |u, row| {
            degrees[u] = row
                .chunk_by(|a, b| a == b)
                .filter(|v| v[0] as usize != u)
                .count() as u32;
        });
        let edges = simple_edges(&degrees)?;
        let pointers = budget.reserve_output::<usize>(n + 1)?;
        let quota = budget.reserve_output::<u32>(edges)?;
        let mut indptr = staging(n + 1)?;
        indptr.push(0);
        let mut indices = staging(edges)?;
        let mut excess = false;
        scan(&mut |u, row| {
            for v in row.chunk_by(|a, b| a == b).map(|v| v[0]) {
                if forward(&degrees, u, v) {
                    if indices.len() == edges {
                        excess = true;
                        return;
                    }
                    indices.push(v);
                }
            }
            indptr.push(indices.len());
        });
        if excess || edges != indices.len() {
            return Err(Error::InvalidArgument(
                "asymmetric undirected adjacency".into(),
            ));
        }
        Ok(Self {
            degrees: degree_quota.into_buffer(degrees)?,
            indptr,
            indices,
            _pointers: pointers,
            _edges: quota,
        })
    }

    pub fn row(&self, u: usize) -> &[u32] {
        &self.indices[self.indptr[u]..self.indptr[u + 1]]
    }

    pub fn into_degrees(self) -> ResultBuffer<u32> {
        self.degrees
    }
}

fn simple_edges(degrees: &[u32]) -> Result<usize> {
    let arcs: u64 = degrees.iter().map(|&d| u64::from(d)).sum();
    if !arcs.is_multiple_of(2) {
        return Err(Error::InvalidArgument("odd simple degree sum".into()));
    }
    usize::try_from(arcs / 2).map_err(|_| Error::InvalidArgument("edge count overflow".into()))
}

/// For u32 IDs each vertex fits u64. Graph-wide sums need a wider accumulator.
/// Derive the total from the same column that determines local coefficients.
pub fn summary(
    per_node_triangles: Vec<u64>,
    degrees: &[u32],
    mut output: Reservation,
) -> Result<TriangleResult> {
    let n = degrees.len();
    if per_node_triangles.len() != n {
        return Err(Error::Internal("triangle count length mismatch".into()));
    }
    let mut local_clustering = staging(n)?;
    let mut sum_cc = 0.0;
    let mut triplets = 0u128;
    let mut hits = 0u128;
    for (&t, &d) in per_node_triangles.iter().zip(degrees) {
        let pairs = u64::from(d) * u64::from(d.saturating_sub(1)) / 2;
        if t > pairs {
            return Err(Error::Internal(
                "triangle count exceeds simple degree bound".into(),
            ));
        }
        hits += u128::from(t);
        triplets += u128::from(pairs);
        let cc = t as f64 / pairs.max(1) as f64;
        local_clustering.push(cc as f32);
        sum_cc += cc;
    }
    if !hits.is_multiple_of(3) {
        return Err(Error::Internal("incomplete triangle increments".into()));
    }
    Ok(TriangleResult {
        total_triangles: u64::try_from(hits / 3)
            .map_err(|_| Error::InvalidArgument("triangle total exceeds u64".into()))?,
        per_node_triangles: output.take_buffer(per_node_triangles)?,
        local_clustering: output.take_buffer(local_clustering)?,
        average_clustering: sum_cc / n.max(1) as f64,
        transitivity: hits as f64 / triplets.max(1) as f64,
    })
}
