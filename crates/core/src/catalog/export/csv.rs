//! Select only the requested entries. Keep the least desirable choice at
//! the root so most edges cost one comparison and no allocation.
use super::{DiskGraphCatalog, Result, Workspace, bytes, invalid};
use crate::{CsrGraph, Headroom, Resource, artifact::FileStage};
use std::{cmp::Ordering, collections::BinaryHeap, fmt::Write, fs::File, path::Path};

const OUTPUT: &[(&str, bool)] = &[("data", true)];

#[derive(Clone, Copy)]
struct Entry {
    u: u32,
    v: u32,
    weight: f32,
}

impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .weight
            .total_cmp(&self.weight)
            .then_with(|| (self.u, self.v).cmp(&(other.u, other.v)))
    }
}
impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Entry {}

struct Top {
    limit: usize,
    heap: BinaryHeap<Entry>,
}

impl Top {
    fn new(limit: usize) -> Result<Self> {
        let mut heap = BinaryHeap::new();
        heap.try_reserve_exact(limit).map_err(|_| invalid())?;
        Ok(Self { limit, heap })
    }
    fn rows(&mut self, start: usize, indptr: &[i64], indices: &[u32], weights: &[f32]) {
        for (row, span) in indptr.windows(2).enumerate() {
            let u = (start + row) as u32;
            for i in span[0] as usize..span[1] as usize {
                let edge = Entry {
                    u,
                    v: indices[i],
                    weight: weights[i],
                };
                if self.heap.len() < self.limit {
                    self.heap.push(edge);
                } else if let Some(mut worst) = self.heap.peek_mut()
                    && edge < *worst
                {
                    *worst = edge;
                }
            }
        }
    }
}

// The on-disk dictionary is sequential. Keep names only for the sorted
// distinct endpoints of the selected records, in one contiguous buffer.
struct Labels {
    starts: Vec<(u32, usize)>,
    text: String,
}
impl Labels {
    fn read(c: &DiskGraphCatalog, edges: &[Entry], work: &mut Workspace) -> Result<Self> {
        let mut starts =
            super::super::materialize::reserved(edges.len().checked_mul(2).ok_or_else(invalid)?)?;
        for edge in edges {
            starts.extend([(edge.u, 0), (edge.v, 0)]);
        }
        starts.sort_unstable();
        starts.dedup();
        let mut text = String::new();
        let mut next = 0;
        let mut id = 0usize;
        c.visit_node_names(&mut |name| {
            if let Some((u, at)) = starts.get_mut(next)
                && *u as usize == id
            {
                *at = text.len();
                let required = text.len().checked_add(name.len()).ok_or_else(invalid)?;
                if required > text.capacity() {
                    let cap = required.max(text.capacity().saturating_mul(2)).max(4096);
                    work.allow(cap)?;
                    text.try_reserve_exact(cap - text.len())
                        .map_err(|_| invalid())?;
                }
                text.push_str(name);
                next += 1;
            }
            id += 1;
            Ok(())
        })?;
        if next != starts.len() || id != c.num_nodes {
            return Err(invalid());
        }
        Ok(Self { starts, text })
    }

    fn name(&self, id: u32) -> Result<&str> {
        let i = self
            .starts
            .binary_search_by_key(&id, |v| v.0)
            .map_err(|_| invalid())?;
        let end = self.starts.get(i + 1).map_or(self.text.len(), |v| v.1);
        Ok(&self.text[self.starts[i].1..end])
    }
}

enum Names<'a> {
    Numeric,
    Resident(&'a [String]),
    Selected(Labels),
}

impl Names<'_> {
    fn field<'a>(&'a self, id: u32, buf: &'a mut String) -> Result<&'a str> {
        match self {
            Self::Numeric => {
                buf.clear();
                write!(buf, "{id}").map_err(|_| invalid())?;
                Ok(buf)
            }
            Self::Resident(names) => names
                .get(id as usize)
                .map(String::as_str)
                .ok_or_else(invalid),
            Self::Selected(labels) => labels.name(id),
        }
    }
}

fn output(
    stage: &FileStage,
    edges: &[Entry],
    names: Names<'_>,
    work: &mut Workspace,
) -> Result<()> {
    let mut a = String::with_capacity(16);
    let mut b = String::with_capacity(16);
    let mut w = String::with_capacity(64);
    if !matches!(names, Names::Numeric) {
        let mut payload = 0u128;
        for e in edges {
            payload +=
                names.field(e.u, &mut a)?.len() as u128 + names.field(e.v, &mut b)?.len() as u128;
        }
        // CSV can double every embedded quote. Repeated hubs contribute once per occurrence.
        work.quota
            .grow_measured(&[(Resource::Scratch(0), bytes(payload * 2)?)], || {
                [(
                    Resource::Scratch(0),
                    Headroom::local(Some(stage.path()))
                        .scratch_bytes
                        .unwrap_or(0),
                )]
            })?;
    }
    let mut writer = ::csv::Writer::from_writer(File::create_new(stage.path().join("data"))?);
    writer.write_record(["source", "destination", "weight"])?;
    for e in edges {
        w.clear();
        write!(w, "{}", e.weight).map_err(|_| invalid())?;
        writer.write_record([names.field(e.u, &mut a)?, names.field(e.v, &mut b)?, &w])?;
    }
    writer.flush()?;
    drop(writer);
    stage.publish(OUTPUT)
}

fn capacity(limit: usize, select_names: bool) -> (u128, u128) {
    let width = size_of::<Entry>()
        + if select_names {
            2 * size_of::<(u32, usize)>()
        } else {
            0
        };
    (
        (64 << 10) + limit as u128 * width as u128,
        4096 + limit as u128 * 96,
    )
}

/// Export the highest-weight stored entries in descending weight order.
/// Ties use ascending endpoint IDs. CSV is a projection, not a full snapshot.
pub fn export_graph_csv(
    graph: &CsrGraph,
    node_names: Option<&[String]>,
    path: &Path,
    max_edges: usize,
) -> Result<()> {
    let names = node_names.or(graph.node_names.as_deref());
    if names.is_some_and(|v| v.len() != graph.num_nodes) {
        return Err(invalid());
    }
    FileStage::preflight(path, OUTPUT)?;
    let limit = max_edges.min(graph.num_edges());
    let (host, disk) = capacity(limit, false);
    let mut work = Workspace::new(graph.resource_budget(), path, bytes(host)?, bytes(disk)?)?;
    let stage = FileStage::new(path)?;
    let mut top = Top::new(limit)?;
    if limit != 0 {
        top.rows(0, &graph.indptr, &graph.indices, &graph.weights);
    }
    output(
        &stage,
        &top.heap.into_sorted_vec(),
        names.map_or(Names::Numeric, Names::Resident),
        &mut work,
    )
}

impl DiskGraphCatalog {
    pub fn export_csv(&self, path: &Path, max_edges: usize) -> Result<()> {
        FileStage::preflight(path, OUTPUT)?;
        let limit = max_edges.min(self.num_edges);
        let (host, disk) = capacity(limit, self.has_node_names);
        let mut work = if limit == 0 {
            Workspace::new(self.resource_budget(), path, bytes(host)?, bytes(disk)?)?
        } else {
            self.export_workspace(path, host, disk)?
        };
        let stage = FileStage::new(path)?;
        let mut top = Top::new(limit)?;
        if limit != 0 {
            self.export_blocks(
                stage.path(),
                &mut work,
                &crate::CancellationToken::default(),
                |block, _| {
                    top.rows(
                        block.start_node,
                        &block.indptr,
                        &block.indices,
                        &block.weights,
                    );
                    Ok(())
                },
            )?;
        }
        let edges = top.heap.into_sorted_vec();
        let names = if self.has_node_names && limit != 0 {
            Names::Selected(Labels::read(self, &edges, &mut work)?)
        } else {
            Names::Numeric
        };
        output(&stage, &edges, names, &mut work)
    }
}
