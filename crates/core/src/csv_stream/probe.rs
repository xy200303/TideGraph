use super::CsvEdgeOpts;
use super::rows::{Row, walk};
use crate::{Error, Result};
use ahash::AHashMap;
use serde::Serialize;
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Copy)]
pub struct ProbeLimits {
    pub max_bytes: usize,
    pub max_rows: usize,
    pub max_record_bytes: usize,
    pub timeout: Duration,
}

impl Default for ProbeLimits {
    fn default() -> Self {
        Self {
            max_bytes: 4 << 20,
            max_rows: 100_000,
            max_record_bytes: 1 << 20,
            timeout: Duration::from_secs(2),
        }
    }
}

impl ProbeLimits {
    pub fn complete(max_record_bytes: usize) -> Self {
        Self {
            max_bytes: usize::MAX,
            max_rows: usize::MAX,
            max_record_bytes,
            timeout: Duration::MAX,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    Bytes,
    Rows,
    Record,
    Time,
    Metadata,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SourceStats {
    pub directed: Option<bool>,
    pub read_bytes: usize,
    pub read_rows: usize,
    pub stop: Option<StopReason>,
    pub source_version: Option<String>,
    pub max_record_bytes: usize,
    pub max_fields: usize,
    pub edge_rows: usize,
    pub entries: usize,
    pub self_loops: usize,
    pub nodes: usize,
    pub label_bytes: usize,
    /// Each reference outside the bounded ID dictionary can be a new label.
    pub untracked_labels: usize,
    pub untracked_bytes: usize,
    pub max_bucket_entries: usize,
    pub has_line_breaks: bool,
    pub temporal: bool,
}

impl SourceStats {
    pub fn upper_nodes(&self) -> usize {
        self.nodes
            .saturating_add(self.untracked_labels)
            .min(u32::MAX as usize)
    }
    pub fn upper_label_bytes(&self) -> usize {
        self.label_bytes.saturating_add(self.untracked_bytes)
    }
    pub fn complete(&self) -> bool {
        self.stop.is_none()
    }

    pub fn from_edges(
        hint: Option<usize>,
        edges: &[(u32, u32, f32)],
        directed: bool,
    ) -> Result<Self> {
        Self::from_rows(hint, edges.iter().copied(), directed, false)
    }

    pub fn from_temporal_edges(
        hint: Option<usize>,
        edges: &[(u32, u32, f32, i64)],
        directed: bool,
    ) -> Result<Self> {
        Self::from_rows(
            hint,
            edges.iter().map(|&(u, v, w, _)| (u, v, w)),
            directed,
            true,
        )
    }

    pub fn from_edge_columns(
        hint: Option<usize>,
        columns: crate::EdgeColumns<'_>,
        directed: bool,
    ) -> Result<Self> {
        Self::from_rows(hint, columns.rows(), directed, columns.temporal())
    }

    fn from_rows(
        hint: Option<usize>,
        edges: impl Iterator<Item = (u32, u32, f32)>,
        directed: bool,
        temporal: bool,
    ) -> Result<Self> {
        let mut stats = Self {
            directed: Some(directed),
            nodes: hint.unwrap_or(0),
            temporal,
            ..Self::default()
        };
        for (u, v, w) in edges {
            if !w.is_finite() {
                return Err(Error::InvalidArgument("non-finite edge weight".into()));
            }
            let required = (u.max(v) as usize).checked_add(1).ok_or_else(overflow)?;
            if hint.is_some_and(|n| n < required) {
                return Err(Error::InvalidArgument(
                    "num_nodes_hint smaller than max ID + 1".into(),
                ));
            }
            stats.nodes = stats.nodes.max(required);
            stats.add_edge(u == v, directed)?;
        }
        if stats.nodes > u32::MAX as usize {
            return Err(Error::InvalidArgument("vertex count exceeds u32".into()));
        }
        stats.read_rows = stats.edge_rows;
        Ok(stats)
    }

    pub(crate) fn add_edge(&mut self, same: bool, directed: bool) -> Result<()> {
        self.edge_rows = self.edge_rows.checked_add(1).ok_or_else(overflow)?;
        self.self_loops += usize::from(same);
        let entries = 1 + usize::from(!directed && !same);
        self.entries = self.entries.checked_add(entries).ok_or_else(overflow)?;
        Ok(())
    }

    pub(super) fn limits(&self) -> Result<ProbeLimits> {
        if !self.complete() || self.source_version.is_none() {
            return Err(Error::InvalidArgument("CSV probe was incomplete".into()));
        }
        Ok(ProbeLimits {
            max_bytes: self.read_bytes,
            max_rows: self.read_rows.saturating_add(1),
            max_record_bytes: self.max_record_bytes.saturating_add(2).max(4096),
            timeout: Duration::MAX,
        })
    }
    pub(super) fn verify(&self, progress: super::rows::Progress) -> Result<()> {
        if self.complete() && progress.stop.is_none() && self.source_version == progress.version {
            Ok(())
        } else {
            Err(Error::InvalidArgument(
                "CSV changed since preflight or exceeded read limits".into(),
            ))
        }
    }
}

fn overflow() -> Error {
    Error::InvalidArgument("graph statistics overflow".into())
}

// Only retain a prefix of the ID map. Beyond it, count references as distinct
// for the host upper bound and charge unplaced entries to the largest bucket.
#[derive(Default)]
struct Prefix {
    ids: AHashMap<Vec<u8>, usize>,
    buckets: Vec<usize>,
    unplaced: usize,
    stats: SourceStats,
}

impl Prefix {
    fn observe(&mut self, label: &[u8], chunk_nodes: usize, source: bool) -> Result<()> {
        let s = &mut self.stats;
        let id = if let Some(&id) = self.ids.get(label) {
            Some(id)
        } else {
            std::str::from_utf8(label)
                .map_err(|_| Error::InvalidArgument("invalid UTF-8 vertex label".into()))?;
            s.has_line_breaks |= label.iter().any(|b| matches!(b, b'\r' | b'\n'));
            if self.ids.len() < 65_536
                && s.label_bytes.saturating_add(label.len()) <= 4 << 20
                && s.untracked_labels == 0
            {
                let id = s.nodes;
                self.ids.insert(label.to_vec(), id);
                s.nodes += 1;
                s.label_bytes += label.len();
                Some(id)
            } else {
                s.untracked_labels = s.untracked_labels.checked_add(1).ok_or_else(overflow)?;
                s.untracked_bytes = s
                    .untracked_bytes
                    .checked_add(label.len())
                    .ok_or_else(overflow)?;
                None
            }
        };
        if source {
            if let Some(id) = id {
                let index = id / chunk_nodes;
                if self.buckets.len() <= index {
                    self.buckets.resize(index + 1, 0);
                }
                self.buckets[index] += 1;
                s.max_bucket_entries = s.max_bucket_entries.max(self.buckets[index]);
            } else {
                self.unplaced += 1;
            }
        }
        Ok(())
    }
}

pub fn probe_csv(path: &Path, opts: &CsvEdgeOpts, limits: ProbeLimits) -> Result<SourceStats> {
    let mut counter = Prefix::default();
    counter.stats.directed = Some(opts.directed);
    let chunk = opts.chunk_nodes.max(1);
    let progress = walk(path, opts, limits, |event| {
        match event {
            Row::Node(label) => counter.observe(label, chunk, false)?,
            Row::Edge { src, dst, .. } => {
                counter.stats.add_edge(src == dst, opts.directed)?;
                counter.observe(src, chunk, true)?;
                counter.observe(dst, chunk, !opts.directed && src != dst)?;
            }
        }
        Ok(())
    })?;
    let mut stats = counter.stats;
    stats.max_bucket_entries = stats.max_bucket_entries.saturating_add(counter.unplaced);
    stats.read_bytes = progress.bytes;
    stats.read_rows = progress.rows;
    stats.max_record_bytes = progress.max_record_bytes;
    stats.max_fields = progress.max_fields;
    stats.stop = progress.stop;
    stats.source_version = progress.version;
    stats.temporal = opts.timestamp_col.is_some();
    Ok(stats)
}
