//! Collect a single pass through decoded edges. Only the domain, labels,
//! per-bucket counts and the admitted row prefix survive input batch boundaries.
use super::{
    DiskRows, EdgeAdmission, EdgeConfig, EdgeLayout, StagedGraph,
    demand::{Limits, STAGING_BYTES},
};
use crate::{CsrGraph, Error, Result};
use ahash::AHashMap;
#[derive(Default)]
struct Rows {
    plain: Vec<(u32, u32, f32)>,
    timed: Vec<(u32, u32, f32, i64)>,
}
impl Rows {
    fn assemble(&self, n: usize, directed: bool, temporal: bool) -> Result<CsrGraph> {
        use crate::graph::edges::ordered_positions;
        let (indptr, order) = if temporal {
            ordered_positions(n, self.timed.iter().map(|e| (e.0, e.1)), directed, |i| {
                self.timed[i].3
            })?
        } else {
            ordered_positions(n, self.plain.iter().map(|e| (e.0, e.1)), directed, |_| ())?
        };
        let mut indices = Vec::with_capacity(order.len());
        let mut weights = Vec::with_capacity(order.len());
        let mut stamps = temporal.then(|| Vec::with_capacity(order.len()));
        for (v, pos) in order {
            indices.push(v);
            if let Some(output) = &mut stamps {
                weights.push(self.timed[pos].2);
                output.push(self.timed[pos].3);
            } else {
                weights.push(self.plain[pos].2);
            }
        }
        CsrGraph::new_with_direction(n, indptr, indices, weights, directed)?
            .with_timestamps_ms(stamps)
    }

    fn bytes(&self) -> usize {
        self.plain.capacity() * size_of::<(u32, u32, f32)>()
            + self.timed.capacity() * size_of::<(u32, u32, f32, i64)>()
    }
    fn spill(self, out: &mut DiskRows, cancel: &crate::CancellationToken) -> Result<()> {
        for (u, v, w) in self.plain {
            cancel.check()?;
            out.push(u, v, w, None)?;
        }
        for (u, v, w, t) in self.timed {
            cancel.check()?;
            out.push(u, v, w, Some(t))?;
        }
        Ok(())
    }
}

/// Input fields, isolated nodes and endpoints share one dictionary. No input
/// stream is reopened, including when the planner requests spill mid-batch.
pub(crate) struct Collector<F> {
    opts: EdgeConfig,
    temporal: bool,
    admit: F,
    granted: Limits,
    counts: Vec<usize>,
    nodes: usize,
    labels: usize,
    multiline: bool,
    keys: AHashMap<Vec<u8>, u32>,
    buffered: Rows,
    disk: Option<DiskRows>,
}

fn round_up(value: usize, step: usize) -> Result<usize> {
    value
        .checked_next_multiple_of(step)
        .ok_or_else(|| Error::InvalidArgument("edge stream import capacity overflow".into()))
}

impl<F: EdgeAdmission> Collector<F> {
    pub fn new(opts: EdgeConfig, temporal: bool, page_bytes: usize, admit: F) -> Result<Self> {
        opts.cancellation.check()?;
        if opts.chunk_nodes == 0
            || opts.chunk_nodes > u32::MAX as usize
            || opts
                .num_nodes_hint
                .is_some_and(|n| n > u32::MAX as usize || n == usize::MAX)
        {
            return Err(Error::InvalidArgument(
                "invalid edge stream chunk size or node count".into(),
            ));
        }
        let granted = Limits {
            page_bytes,
            ..Limits::initial(&opts)
        };
        let nodes = if opts.direct_node_ids {
            granted.nodes
        } else {
            0
        };
        let mut out = Self {
            opts,
            temporal,
            admit,
            granted,
            counts: Vec::new(),
            nodes,
            labels: 0,
            multiline: false,
            keys: AHashMap::new(),
            buffered: Rows::default(),
            disk: None,
        };
        out.grow()?;
        Ok(out)
    }

    fn grow(&mut self) -> Result<()> {
        let demand = self.granted.demand(
            &self.opts,
            self.temporal,
            self.buffered.bytes(),
            self.multiline,
        )?;
        match (self.admit.admit(demand)?, self.disk.is_some()) {
            (EdgeLayout::Buckets, false) => {
                if self.multiline {
                    return Err(Error::InvalidArgument(
                        "multiline edge stream labels require full mode".into(),
                    ));
                }
                let mut out = DiskRows::new(
                    self.opts.cache_dir.as_deref(),
                    self.opts.chunk_nodes,
                    self.opts.directed,
                    STAGING_BYTES,
                )?;
                let prefix_bytes = self.buffered.bytes();
                std::mem::take(&mut self.buffered).spill(&mut out, &self.opts.cancellation)?;
                self.disk = Some(out);
                if prefix_bytes > 0 {
                    let demand = self.granted.demand(&self.opts, self.temporal, 0, false)?;
                    if self.admit.admit(demand)? != EdgeLayout::Buckets {
                        return Err(Error::Internal("cannot reverse edge stream spill".into()));
                    }
                }
            }
            (EdgeLayout::Resident, true) => {
                return Err(Error::Internal("cannot reverse edge stream spill".into()));
            }
            _ => {}
        }
        Ok(())
    }

    pub fn check(&self) -> Result<()> {
        self.opts.cancellation.check()
    }

    pub fn input_page(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.granted.page_bytes {
            self.granted.page_bytes = bytes;
            self.grow()?;
        }
        Ok(())
    }

    pub fn field_width(&mut self, size: usize) -> Result<()> {
        if size > self.granted.field {
            self.granted.field = round_up(size, 4096)?;
            self.grow()?;
        }
        Ok(())
    }

    pub fn note_nodes(&mut self, n: usize) -> Result<()> {
        if n > u32::MAX as usize || self.opts.num_nodes_hint.is_some_and(|v| n > v) {
            return Err(Error::InvalidArgument(
                "edge stream vertex exceeds ID range or num_nodes_hint".into(),
            ));
        }
        self.nodes = self.nodes.max(n);
        if n > self.granted.nodes || self.labels > self.granted.labels {
            self.granted.nodes = self.granted.nodes.max(round_up(n, 256)?);
            self.granted.labels = self.granted.labels.max(round_up(self.labels, 64 << 10)?);
            self.grow()?;
        }
        Ok(())
    }

    pub fn seed(&mut self, key: &[u8]) -> Result<u32> {
        if let Some(&id) = self.keys.get(key) {
            return Ok(id);
        }
        let name = std::str::from_utf8(key)
            .map_err(|_| Error::InvalidArgument("invalid UTF-8 edge stream label".into()))?;
        if name.contains(['\r', '\n']) {
            if self.disk.is_some() {
                return Err(Error::InvalidArgument(
                    "multiline edge stream labels require full mode".into(),
                ));
            }
            self.multiline = true;
        }
        self.labels = self
            .labels
            .checked_add(key.len())
            .ok_or_else(|| Error::InvalidArgument("edge stream labels overflow".into()))?;
        let id = self.nodes;
        self.note_nodes(id + 1)?;
        self.keys.insert(key.to_vec(), id as u32);
        Ok(id as u32)
    }

    fn count(&mut self, id: u32) -> Result<()> {
        let block = id as usize / self.opts.chunk_nodes;
        if block >= self.counts.len() {
            self.counts
                .try_reserve(block + 1 - self.counts.len())
                .map_err(|e| Error::Runtime(e.to_string()))?;
            self.counts.resize(block + 1, 0);
        }
        self.counts[block] += 1;
        if self.counts[block] > self.granted.largest {
            self.granted.largest = round_up(self.counts[block], 1024)?;
            self.grow()?;
        }
        Ok(())
    }

    pub fn push(&mut self, row: usize, u: u32, v: u32, w: f32, t: Option<i64>) -> Result<()> {
        if row > self.granted.rows {
            self.granted.rows = round_up(row, 4096)?;
            self.grow()?;
        }
        self.count(u)?;
        if !self.opts.directed && u != v {
            self.count(v)?;
        }
        if let Some(out) = &mut self.disk {
            return out.push(u, v, w, t);
        }
        fn add<T>(rows: &mut Vec<T>, item: T, granted: Limits) -> Result<()> {
            if rows.len() == rows.capacity() {
                rows.try_reserve_exact(granted.capacity()? - rows.len())
                    .map_err(|e| Error::Runtime(e.to_string()))?;
            }
            rows.push(item);
            Ok(())
        }
        if let Some(t) = t {
            add(&mut self.buffered.timed, (u, v, w, t), self.granted)
        } else {
            add(&mut self.buffered.plain, (u, v, w), self.granted)
        }
    }

    pub fn finish(mut self) -> Result<(StagedGraph, F)> {
        self.opts.cancellation.check()?;
        drop(self.counts);
        let seen = self.nodes;
        self.nodes = self.opts.num_nodes_hint.unwrap_or(seen);
        let names = if self.opts.direct_node_ids {
            None
        } else {
            let mut names = vec![String::new(); self.nodes];
            for (id, label) in names.iter_mut().enumerate().skip(seen) {
                if id % 4096 == 0 {
                    self.opts.cancellation.check()?
                }
                *label = id.to_string();
                if self.keys.contains_key(label.as_bytes()) {
                    return Err(Error::InvalidArgument(
                        "generated isolated node label conflicts with an input key".into(),
                    ));
                }
            }
            for (key, id) in self.keys {
                names[id as usize] =
                    String::from_utf8(key).map_err(|e| Error::Internal(e.to_string()))?;
            }
            Some(names)
        };
        if let Some(out) = self.disk {
            return Ok((
                StagedGraph::Catalog(Box::new(out.finish(
                    self.nodes,
                    names,
                    self.temporal,
                    &self.opts.cancellation,
                )?)),
                self.admit,
            ));
        }
        let graph = self
            .buffered
            .assemble(self.nodes, self.opts.directed, self.temporal)?;
        self.opts.cancellation.check()?;
        Ok((
            StagedGraph::Resident(Box::new(graph.with_node_names(names)?)),
            self.admit,
        ))
    }
}
