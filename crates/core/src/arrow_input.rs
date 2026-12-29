//! Borrow the input pages, assign vertex IDs once and keep (batch, row)
//! provenance through CSR sorting. Graph ownership never retains input pages.
mod columns;
mod costs;
mod options;
mod project;
mod stream;
pub use stream::ArrowRows;

use crate::{CsrGraph, Error, Result, SourceStats, graph::edges::row_layout};
use ahash::AHashMap;
use arrow_array::RecordBatch;
use arrow_schema::{DataType, Schema};
use columns::Columns;
pub use options::ArrowEdgeOpts;
pub use project::{concat_record_batches, take_record_batch_rows};

struct Layout {
    src: usize,
    dst: usize,
    weight: Option<usize>,
    time: Option<usize>,
    kind: Option<usize>,
    sequence: Option<usize>,
    named: bool,
    properties: bool,
}

impl Layout {
    fn new(schema: &Schema, opts: &ArrowEdgeOpts) -> Result<Self> {
        let index = |name: &str| {
            schema
                .index_of(name)
                .map_err(|_| Error::InvalidArgument(format!("missing Arrow column '{name}'")))
        };
        let optional = |name: &Option<String>, defaults: &[&str]| -> Result<Option<usize>> {
            match name {
                Some(name) => index(name).map(Some),
                None => Ok(defaults.iter().find_map(|key| schema.index_of(key).ok())),
            }
        };
        for (i, f) in schema.fields().iter().enumerate() {
            if schema.index_of(f.name())? != i {
                return Err(Error::InvalidArgument(format!(
                    "ambiguous Arrow column '{}'",
                    f.name()
                )));
            }
        }
        let src = index(&opts.src_col)?;
        let dst = index(&opts.dst_col)?;
        let string = |i| {
            matches!(
                schema.field(i).data_type(),
                DataType::Utf8 | DataType::LargeUtf8
            )
        };
        if string(src) != string(dst) {
            return Err(Error::InvalidArgument(
                "Arrow endpoints must both be integer IDs or both be strings".into(),
            ));
        }
        let mut layout = Self {
            src,
            dst,
            weight: optional(&opts.weight_col, &[])?,
            time: optional(&opts.timestamp_col, &[])?,
            kind: optional(&opts.edge_type_col, &["edge_type"])?,
            sequence: optional(&opts.edge_seq_id_col, &["edge_seq_id", "seq_id"])?,
            named: string(src),
            properties: opts.retain_extra_properties,
        };
        let selected = layout.selected();
        for (i, col) in selected.iter().enumerate() {
            if col.is_some() && selected[..i].contains(col) {
                return Err(Error::InvalidArgument(
                    "Arrow graph columns must be distinct".into(),
                ));
            }
        }
        layout.properties = (0..schema.fields().len()).any(|i| layout.is_property(i));
        Ok(layout)
    }
    fn selected(&self) -> [Option<usize>; 6] {
        [
            Some(self.src),
            Some(self.dst),
            self.weight,
            self.time,
            self.kind,
            self.sequence,
        ]
    }
    fn is_property(&self, i: usize) -> bool {
        // Preserve the caller's original timestamp type and precision in the
        // property table even when algorithms consume integer milliseconds.
        self.properties
            && i != self.src
            && i != self.dst
            && ![self.weight, self.kind, self.sequence].contains(&Some(i))
    }
}

type Position<T> = (u32, T, u32, usize);
type AttributeKey = (u16, i64, i64);

impl Layout {
    fn streamable(&self) -> bool {
        !self.properties && self.kind.is_none() && self.sequence.is_none()
    }

    fn has_order_keys(&self) -> bool {
        self.kind.is_some() || self.sequence.is_some() || self.time.is_some()
    }
}

/// A checked input belongs to one borrow of its Arrow buffers. The runtime
/// covers the borrowed-key dictionary before growth, then admits CSR assembly.
pub struct ArrowInput<'a> {
    batches: &'a [RecordBatch],
    layout: Option<Layout>,
    stats: SourceStats,
    ids: AHashMap<&'a str, u32>,
    dictionary_bytes: usize,
    chunk_nodes: usize,
    cache_dir: Option<std::path::PathBuf>,
    cancel: crate::CancellationToken,
    directed: bool,
}

fn overflow() -> Error {
    Error::InvalidArgument("Arrow graph dimensions overflow".into())
}

impl<'a> ArrowInput<'a> {
    pub fn inspect(
        batches: &'a [RecordBatch],
        opts: &ArrowEdgeOpts,
        mut reserve_dictionary: impl FnMut(usize) -> Result<()>,
    ) -> Result<Self> {
        opts.cancellation.check()?;
        if opts.chunk_nodes == 0 || opts.chunk_nodes > u32::MAX as usize {
            return Err(Error::InvalidArgument("invalid Arrow chunk_nodes".into()));
        }
        if opts.src_col == opts.dst_col || batches.len() > u32::MAX as usize {
            return Err(Error::InvalidArgument(
                "invalid Arrow endpoints or batch count".into(),
            ));
        }
        project::common_schema(batches)?;
        let layout = batches
            .first()
            .map(|batch| Layout::new(batch.schema_ref(), opts))
            .transpose()?;
        let mut ids = AHashMap::new();
        let mut dictionary_bytes = 0;
        let mut label_bytes = 0usize;
        let mut has_line_breaks = false;
        // Merging distant buckets can only increase the bound. This keeps
        // planning memory independent of the maximum external integer ID.
        let mut buckets = [0usize; 1024];
        let mut stats = SourceStats {
            directed: Some(opts.directed),
            temporal: layout.as_ref().is_some_and(|l| l.time.is_some()),
            ..Default::default()
        };
        if let Some(layout) = &layout {
            let mut intern = |key: &'a str| -> Result<u32> {
                if let Some(&id) = ids.get(key) {
                    return Ok(id);
                }
                if ids.len() == ids.capacity() {
                    // Cover both hash tables during a resize and the control bytes.
                    let target = ids.len().checked_mul(2).ok_or_else(overflow)?.max(8);
                    dictionary_bytes = target
                        .checked_mul(4 * (size_of::<(&str, u32)>() + 1))
                        .ok_or_else(overflow)?;
                    reserve_dictionary(dictionary_bytes)?;
                    let extra = target - ids.len();
                    ids.try_reserve(extra)
                        .map_err(|e| Error::Runtime(e.to_string()))?;
                }
                let id = u32::try_from(ids.len()).map_err(|_| overflow())?;
                label_bytes = label_bytes.checked_add(key.len()).ok_or_else(overflow)?;
                has_line_breaks |= key.contains(['\r', '\n']);
                ids.insert(key, id);
                Ok(id)
            };
            for batch in batches {
                opts.cancellation.check()?;
                let cols = Columns::bind(batch, layout)?;
                columns::visit(batch, layout, &mut intern, |i, u, v| {
                    if i % 4096 == 0 {
                        opts.cancellation.check()?;
                    }
                    cols.weight(i)?;
                    cols.time(i)?;
                    cols.kind(i)?;
                    cols.sequence(i)?;
                    let nodes = u.max(v).checked_add(1).ok_or_else(overflow)? as usize;
                    stats.nodes = stats.nodes.max(nodes);
                    stats.add_edge(u == v, opts.directed)?;
                    buckets[u as usize / opts.chunk_nodes % buckets.len()] += 1;
                    if !opts.directed && u != v {
                        buckets[v as usize / opts.chunk_nodes % buckets.len()] += 1;
                    }
                    Ok(())
                })?;
            }
        }
        let nodes = opts.num_nodes_hint.unwrap_or(stats.nodes);
        if nodes < stats.nodes
            || nodes > u32::MAX as usize
            || nodes == usize::MAX
            || stats.entries > i64::MAX as usize
        {
            return Err(Error::InvalidArgument(
                "invalid Arrow num_nodes_hint or entry count".into(),
            ));
        }
        stats.nodes = nodes;
        stats.label_bytes = label_bytes;
        stats.max_bucket_entries = buckets.into_iter().max().unwrap_or(0);
        stats.has_line_breaks = has_line_breaks;
        stats.read_rows = stats.edge_rows;
        Ok(Self {
            batches,
            layout,
            stats,
            ids,
            dictionary_bytes,
            chunk_nodes: opts.chunk_nodes,
            cache_dir: opts.cache_dir.clone(),
            cancel: opts.cancellation.clone(),
            directed: opts.directed,
        })
    }

    pub fn stats(&self) -> &SourceStats {
        &self.stats
    }

    fn id(&self, key: &str) -> Result<u32> {
        self.ids
            .get(key)
            .copied()
            .ok_or_else(|| Error::Internal("Arrow key absent from dictionary".into()))
    }

    fn edges(
        &self,
        layout: &Layout,
        mut emit: impl FnMut(u32, u32, u32, usize) -> Result<()>,
    ) -> Result<()> {
        for (batch_id, batch) in self.batches.iter().enumerate() {
            self.cancel.check()?;
            columns::visit(
                batch,
                layout,
                |key| self.id(key),
                |i, u, v| {
                    if i % 4096 == 0 {
                        self.cancel.check()?;
                    }
                    emit(u, v, batch_id as u32, i)?;
                    if !self.directed && u != v {
                        emit(v, u, batch_id as u32, i)?
                    }
                    Ok(())
                },
            )?;
        }
        Ok(())
    }

    fn can_stage(&self) -> bool {
        !self.stats.has_line_breaks && self.layout.as_ref().is_none_or(Layout::streamable)
    }

    /// Stage original edges only. The bucket writer owns mirror expansion.
    pub fn build_lazy(self) -> Result<crate::DiskGraphCatalog> {
        self.cancel.check()?;
        if !self.can_stage() {
            return Err(Error::InvalidArgument(
                "lazy Arrow import cannot preserve all selected fields or labels".into(),
            ));
        }
        let mut out = crate::edge_stage::DiskRows::new(
            self.cache_dir.as_deref(),
            self.chunk_nodes,
            self.directed,
            self.stats.bucket_staging_bytes(self.chunk_nodes).0,
        )?;
        let names = if let Some(layout) = &self.layout {
            for batch in self.batches {
                self.cancel.check()?;
                let cols = Columns::bind(batch, layout)?;
                columns::visit(
                    batch,
                    layout,
                    |key| self.id(key),
                    |i, u, v| {
                        if i % 4096 == 0 {
                            self.cancel.check()?;
                        }
                        out.push(u, v, cols.weight(i)?, cols.time(i)?)
                    },
                )?;
            }
            self.names(layout)?
        } else {
            None
        };
        drop(self.ids);
        out.finish(self.stats.nodes, names, self.stats.temporal, &self.cancel)
    }

    fn names(&self, layout: &Layout) -> Result<Option<Vec<String>>> {
        if !layout.named {
            return Ok(None);
        }
        let mut names = vec![String::new(); self.stats.nodes];
        for (&label, &id) in &self.ids {
            if id % 4096 == 0 {
                self.cancel.check()?;
            }
            names[id as usize] = label.to_owned()
        }
        for (i, name) in names.iter_mut().enumerate().skip(self.ids.len()) {
            if i % 4096 == 0 {
                self.cancel.check()?;
            }
            *name = i.to_string();
            if self.ids.contains_key(name.as_str()) {
                return Err(Error::InvalidArgument(
                    "generated isolated node label conflicts with an Arrow key".into(),
                ));
            }
        }
        Ok(Some(names))
    }

    /// Assemble only after the caller has admitted the simultaneous peak.
    pub fn build(self) -> Result<CsrGraph> {
        self.cancel.check()?;
        let n = self.stats.nodes;
        let Some(layout) = &self.layout else {
            return CsrGraph::new_with_direction(n, vec![0; n + 1], vec![], vec![], self.directed);
        };
        if layout.has_order_keys() {
            self.assemble::<AttributeKey>(layout, |data, row| {
                Ok((
                    data.kind(row)?.unwrap_or_default(),
                    data.sequence(row)?.unwrap_or_default(),
                    data.time(row)?.unwrap_or_default(),
                ))
            })
        } else {
            self.assemble(layout, |_, _| Ok(()))
        }
    }

    fn assemble<T: Ord + Copy + Default>(
        &self,
        layout: &Layout,
        key: impl Fn(&Columns<'_>, usize) -> Result<T>,
    ) -> Result<CsrGraph> {
        let n = self.stats.nodes;
        let mut counts = vec![0usize; n];
        self.edges(layout, |u, _, _, _| {
            counts[u as usize] += 1;
            Ok(())
        })?;
        let (indptr, mut cursors, total) = row_layout(counts)?;
        let mut views = Vec::with_capacity(self.batches.len());
        for batch in self.batches {
            views.push(Columns::bind(batch, layout)?);
        }
        let mut order: Vec<Position<T>> = vec![(0, T::default(), 0, 0); total];
        self.edges(layout, |u, v, b, i| {
            let pos = &mut cursors[u as usize];
            order[*pos] = (v, key(&views[b as usize], i)?, b, i);
            *pos += 1;
            Ok(())
        })?;
        drop(cursors);
        for (i, range) in indptr.windows(2).enumerate() {
            if i % 4096 == 0 {
                self.cancel.check()?;
            }
            order[range[0] as usize..range[1] as usize].sort_unstable();
        }
        let mut indices = Vec::with_capacity(total);
        let mut weights = Vec::with_capacity(total);
        let mut times = layout.time.map(|_| Vec::with_capacity(total));
        let mut types = layout.kind.map(|_| Vec::with_capacity(total));
        let mut seq = layout.sequence.map(|_| Vec::with_capacity(total));
        let mut selection = layout.properties.then(|| Vec::with_capacity(total));
        for (dst, _, batch_id, row) in order {
            if indices.len() % 4096 == 0 {
                self.cancel.check()?;
            }
            let b = batch_id as usize;
            let data = &views[b];
            indices.push(dst);
            weights.push(data.weight(row)?);
            if let (Some(out), Some(v)) = (&mut times, data.time(row)?) {
                out.push(v)
            }
            if let (Some(out), Some(v)) = (&mut types, data.kind(row)?) {
                out.push(v)
            }
            if let (Some(out), Some(v)) = (&mut seq, data.sequence(row)?) {
                out.push(v)
            }
            if let Some(p) = &mut selection {
                p.push((b, row))
            }
        }
        drop(views);
        self.cancel.check()?;
        let props = selection
            .map(|rows| project::properties(self.batches, layout, &rows))
            .transpose()?;
        CsrGraph::new_with_direction(n, indptr, indices, weights, self.directed)?
            .with_timestamps_ms(times)?
            .with_edge_types(types)?
            .with_edge_seq_ids(seq)?
            .with_node_names(self.names(layout)?)?
            .with_edge_properties(props)
    }
}
