//! Versioned contracts shared by Rust and serialized SDK requests.
use crate::{
    CandidateBlocking, EdgeKernelSpec, KernelExpr, MAX_KERNEL_LOCALS, MAX_VM_STACK,
    NodeFeatureTable, PropagateSpec, TopKHeapWorkspace,
};
use serde::{Deserialize, Deserializer};
use std::{borrow::Cow, collections::BTreeSet};
use tg_core::{CsrGraph, Error, Result};

pub const RULE_IR_VERSION: u16 = 1;

/// Preparation binds the target and inputs. A tile receives only the
/// incoming range and the existing anchor workspace.
pub type EdgeTile<'a> =
    Box<dyn Fn(usize, usize, &mut TopKHeapWorkspace) -> Result<()> + Send + Sync + 'a>;
/// A prepared program borrows immutable columns and shares any target
/// index among source owners. The planner owns the heaps and output commits.
pub type RuleRows<'a> = Box<
    dyn Fn(&mut TopKHeapWorkspace, &tg_core::CancellationToken) -> Result<()> + Send + Sync + 'a,
>;

#[derive(Clone, Copy)]
pub struct RuleStreamEntry {
    /// Stable implementation and semantic version for cross-process resume.
    pub identity: &'static str,
    /// Validate supported candidate modes and bound shared, job-local allocations.
    pub workspace_bytes: fn(&NodeFeatureTable, &EdgeKernelSpec, &RuleInputs<'_>) -> Result<usize>,
    /// Bind once, after admission. The returned function may be called concurrently.
    pub prepare: for<'a> fn(&'a NodeFeatureTable, &'a EdgeKernelSpec) -> Result<RuleRows<'a>>,
}

/// The bounds are only a pruning hint. The kernel checks every matching
/// key in each overlapping page, including endpoints and global ID ties.
#[derive(Clone, Copy, Debug)]
pub enum RuleSpan {
    Integer(i64, i64),
    Float(f32, f32),
}

impl RuleSpan {
    pub fn intersects(self, target: Self, spec: &EdgeKernelSpec) -> bool {
        let width = match spec.blocking {
            CandidateBlocking::WindowBy { window, .. } => window,
            _ => 0.0,
        };
        match (self, target) {
            (Self::Integer(lo, hi), Self::Integer(a, b)) => {
                i128::from(a) - i128::from(hi) <= width as i128
                    && i128::from(lo) - i128::from(b) <= width as i128
            }
            (Self::Float(lo, hi), Self::Float(a, b)) => {
                f64::from(a) <= f64::from(hi) + width && f64::from(b) >= f64::from(lo) - width
            }
            _ => true,
        }
    }
}

/// A pair of pages occupies one compact table, sources first. Target IDs
/// in the permutation are relative to the start of the second page.
pub struct RuleBlockPair<'a> {
    pub columns: &'a NodeFeatureTable,
    pub target_start: usize,
    pub order: &'a [u32],
}

pub type RuleBlockKernel<'a> = Box<
    dyn Fn(RuleBlockPair<'_>, &mut TopKHeapWorkspace, &tg_core::CancellationToken) -> Result<()>
        + Send
        + Sync
        + 'a,
>;

#[derive(Clone, Copy)]
pub struct RuleBlockEntry {
    pub identity: &'static str,
    pub index: fn(&NodeFeatureTable, &EdgeKernelSpec, &mut [u32]) -> Result<RuleSpan>,
    pub prepare: for<'a> fn(&NodeFeatureTable, &'a EdgeKernelSpec) -> Result<RuleBlockKernel<'a>>,
}

/// Bound once before scoring, invoked on final global CSR rows.
pub type EdgeAttrsEntry = fn(
    &mut CsrGraph,
    Option<&NodeFeatureTable>,
    Option<&crate::EdgeFeatureTable>,
    &[(String, crate::CompiledExpr)],
) -> Result<()>;

pub type MapEdgesEntry =
    fn(&CsrGraph, Option<&NodeFeatureTable>, &EdgeKernelSpec) -> Result<CsrGraph>;

pub(crate) fn decode_version<'de, D: Deserializer<'de>>(
    decoder: D,
) -> std::result::Result<u16, D::Error> {
    let version = u16::deserialize(decoder)?;
    check_version(version).map_err(serde::de::Error::custom)?;
    Ok(version)
}

fn invalid(reason: impl Into<String>) -> Error {
    Error::InvalidArgument(reason.into())
}

fn check_version(version: u16) -> Result<()> {
    if version != RULE_IR_VERSION {
        return Err(invalid(format!(
            "unsupported rule ir_version {version}, expected {RULE_IR_VERSION}"
        )));
    }
    Ok(())
}

/// Inputs used by this expression set. In particular vertex statistics
/// require additional arrays or scans, even for an otherwise cheap rule.
#[derive(Default, Debug)]
pub struct RuleInputs<'a> {
    /// A message or activation reads the current state of its neighbor.
    pub neighbor_state: bool,
    pub in_degree: bool,
    pub out_degree: bool,
    pub out_weight_sum: bool,
    pub timestamp: bool,
    pub edge_weight: bool,
    pub edge_columns: BTreeSet<&'a str>,
    pub node_columns: BTreeSet<&'a str>,
    pub dense: bool,
    pub sparse: bool,
    vector_end: usize,
    state: bool,
    channels: usize,
    reduction: bool,
    count: usize,
}

pub(crate) fn check_expression(expr: &KernelExpr) -> Result<()> {
    RuleInputs::default().visit(expr, 1, 0, 0)
}

impl<'a> RuleInputs<'a> {
    pub fn vm_program_bytes(&self) -> usize {
        crate::CompiledExpr::rule_program_bytes(self.count)
    }

    fn add(&mut self, expr: &'a KernelExpr) -> Result<()> {
        self.visit(expr, 1, 0, 0)
    }

    /// Track lexical registers and the number of values already on the VM
    /// stack. A clamp, for example, holds two operands while running the third.
    fn visit(
        &mut self,
        expr: &'a KernelExpr,
        depth: usize,
        held: usize,
        locals: u16,
    ) -> Result<()> {
        use KernelExpr::*;
        self.count += 1;
        if depth > 48 || self.count > 4096 || held >= MAX_VM_STACK {
            return Err(invalid(
                "rule exceeds depth 48, 4096 expressions or VM stack capacity",
            ));
        }
        let next = depth + 1;
        match expr {
            Local { slot } => {
                if *slot as usize >= MAX_KERNEL_LOCALS || locals & (1 << slot) == 0 {
                    return Err(invalid(format!("unbound local slot {slot}")));
                }
            }
            Let { slot, value, body } => {
                if *slot as usize >= MAX_KERNEL_LOCALS || locals & (1 << slot) != 0 {
                    return Err(invalid(format!("invalid or shadowed local slot {slot}")));
                }
                self.visit(value, next, held, locals)?;
                self.visit(body, next, held, locals | (1 << slot))?;
            }
            Unary { arg, .. } => self.visit(arg, next, held, locals)?,
            Binary { lhs, rhs, .. } => {
                self.visit(lhs, next, held, locals)?;
                self.visit(rhs, next, held + 1, locals)?;
            }
            Clamp { val, lo, hi } => {
                self.visit(val, next, held, locals)?;
                self.visit(lo, next, held + 1, locals)?;
                self.visit(hi, next, held + 2, locals)?;
            }
            Select {
                cond,
                then_expr,
                else_expr,
            } => {
                for e in [cond, then_expr, else_expr] {
                    self.visit(e, next, held, locals)?;
                }
            }
            Const { val } => {
                if !val.is_finite() {
                    return Err(invalid("non-finite rule constant"));
                }
            }
            NodeAttr { col, .. } => {
                self.node_columns.insert(col);
            }
            DistHaversine { lat_col, lon_col } => {
                self.node_columns
                    .extend([lat_col.as_str(), lon_col.as_str()]);
            }
            VecElem { dim_idx, .. } => {
                self.dense = true;
                self.vector_end = self.vector_end.max(dim_idx.saturating_add(1));
            }
            VecRbf { gamma } if !gamma.is_finite() => {
                return Err(invalid("non-finite RBF coefficient"));
            }
            SimTversky { alpha, beta } if !alpha.is_finite() || !beta.is_finite() => {
                return Err(invalid("non-finite Tversky coefficient"));
            }
            SimCosine | VecDot | VecL2 | VecL1 | VecRbf { .. } => self.dense = true,
            SimJaccard | SimOverlap | SimDice | SimTversky { .. } | SharedFeatures => {
                self.sparse = true
            }
            State { side, channel } => {
                self.neighbor_state |= matches!(side, crate::NodeSide::U);
                self.state = true;
                self.channels = self.channels.max(*channel as usize + 1);
            }
            CurrentState { side } => {
                self.neighbor_state |= matches!(side, crate::NodeSide::U);
                self.state = true;
            }
            InitStateV | Iter => self.state = true,
            Agg | HasMsg => self.reduction = true,
            EdgeWeight => self.edge_weight = true,
            EdgeTimestamp => self.timestamp = true,
            EdgeAttr { col } => {
                self.edge_columns.insert(col);
            }
            InDegree { .. } => self.in_degree = true,
            OutDegree { .. } => self.out_degree = true,
            OutWeightSum { .. } => self.out_weight_sum = true,
        }
        Ok(())
    }

    fn check_nodes(&self, nodes: Option<&NodeFeatureTable>) -> Result<()> {
        for &name in &self.node_columns {
            if !nodes.is_some_and(|table| {
                table.find_f32_col(name).is_some() || table.find_i64_col(name).is_some()
            }) {
                return Err(invalid(format!("missing vertex column '{name}'")));
            }
        }
        if self.dense
            && !nodes
                .and_then(|t| t.raw_vectors.as_ref())
                .is_some_and(|(dim, _)| *dim >= self.vector_end)
        {
            return Err(invalid(
                "missing dense vectors or vector coordinate out of range",
            ));
        }
        if self.sparse && !nodes.is_some_and(|t| t.sparse_features.is_some()) {
            return Err(invalid("missing sparse features"));
        }
        Ok(())
    }
}

impl NodeFeatureTable {
    /// Check input dimensions without building derived columns or copying the table.
    pub fn validate_columns(&self) -> Result<()> {
        let n = self.num_nodes;
        if n > u32::MAX as usize
            || self.node_names.as_ref().is_some_and(|v| v.len() != n)
            || self.f32_cols.len() > u16::MAX as usize
            || self.i64_cols.len() > u16::MAX as usize
            || self
                .raw_vectors
                .as_ref()
                .is_some_and(|(dim, v)| *dim == 0 || n.checked_mul(*dim) != Some(v.len()))
        {
            return Err(invalid("invalid node feature table dimensions"));
        }
        if self.sparse_features.as_ref().is_some_and(|s| {
            s.num_nodes != n
                || s.indptr.len() != n + 1
                || s.num_entities != s.idf_weights.len()
                || s.indptr.first() != Some(&0)
                || s.indptr.last() != Some(&(s.indices.len() as i64))
                || s.degrees.len() != n
                || s.node_weight_sums.len() != n
        }) || self.norm_vectors.as_ref().is_some_and(|s| {
            s.num_nodes != n || s.dim == 0 || n.checked_mul(s.dim) != Some(s.normalized_data.len())
        }) {
            return Err(invalid("invalid derived feature dimensions"));
        }
        let mut names = BTreeSet::new();
        for (name, len) in self
            .f32_cols
            .iter()
            .map(|(name, col)| (name, col.len()))
            .chain(self.i64_cols.iter().map(|(name, col)| (name, col.len())))
        {
            if name.is_empty() || len != n || !names.insert(name) {
                return Err(invalid(format!(
                    "invalid or duplicated node column '{name}'"
                )));
            }
        }
        Ok(())
    }

    pub fn prepared(&self) -> Result<Cow<'_, Self>> {
        self.validate_columns()?;
        let n = self.num_nodes;
        let mut prepared = Cow::Borrowed(self);
        if self.raw_vectors.is_some() && self.norm_vectors.is_none() && n != 0 {
            prepared.to_mut().ensure_derived_caches()?;
        }
        Ok(prepared)
    }
}

impl EdgeKernelSpec {
    /// None binds candidate construction. Some binds an existing edge table.
    pub fn inputs(
        &self,
        nodes: Option<&NodeFeatureTable>,
        graph: Option<&CsrGraph>,
    ) -> Result<RuleInputs<'_>> {
        check_version(self.ir_version)?;
        if !self.threshold_tau.is_finite() || self.tile_nodes == 0 || self.top_k > u32::MAX as usize
        {
            return Err(invalid("invalid edge rule threshold, tile size or top_k"));
        }
        let mut inputs = RuleInputs::default();
        if let Some(predicate) = &self.where_expr {
            inputs.add(predicate)?;
        }
        inputs.add(&self.weight_expr)?;
        if graph.is_none() {
            if inputs.edge_weight
                || inputs.timestamp
                || !inputs.edge_columns.is_empty()
                || inputs.in_degree
                || inputs.out_degree
                || inputs.out_weight_sum
            {
                return Err(invalid("build_edges cannot read an existing graph"));
            }
            match &self.blocking {
                CandidateBlocking::AllPairs => {}
                CandidateBlocking::BucketBy { col } => {
                    inputs.node_columns.insert(col);
                }
                CandidateBlocking::WindowBy { col, window, .. } => {
                    if !window.is_finite() || *window < 0. {
                        return Err(invalid("invalid candidate window"));
                    }
                    inputs.node_columns.insert(col);
                }
                CandidateBlocking::SharedFeatures { min_shared } => {
                    if *min_shared == 0 {
                        return Err(invalid("min_shared must be positive"));
                    }
                    inputs.sparse = true;
                }
                CandidateBlocking::SimHashLsh {
                    num_tables,
                    bits_per_table,
                    ..
                } => {
                    if *num_tables == 0 || !(1..=24).contains(bits_per_table) {
                        return Err(invalid("invalid SimHash table dimensions"));
                    }
                    inputs.dense = true;
                }
            }
        } else if inputs.timestamp && graph.is_some_and(|csr| csr.timestamps_ms.is_none()) {
            return Err(invalid("map_edges requires edge timestamps"));
        }
        if inputs.state || inputs.reduction {
            return Err(invalid("edge rules cannot read propagation state"));
        }
        let mut names = BTreeSet::new();
        for (name, expr) in &self.edge_attrs {
            if name.is_empty() || !names.insert(name) {
                return Err(invalid("invalid or duplicated output edge attribute"));
            }
            let mut attr = RuleInputs::default();
            attr.add(expr)?;
            if attr.state
                || attr.reduction
                || attr.in_degree
                || attr.out_degree
                || attr.out_weight_sum
                || attr.timestamp
                || !attr.edge_columns.is_empty()
            {
                return Err(invalid(format!(
                    "output '{name}' can only read new weights and node features"
                )));
            }
            inputs.add(expr)?;
        }
        inputs.check_nodes(nodes)?;
        Ok(inputs)
    }
}

impl PropagateSpec {
    /// Symmetrization merges several arcs into one maximum weight. It
    /// defines no unique timestamp or attribute row for that synthetic edge.
    pub fn graph_inputs(
        &self,
        num_nodes: usize,
        has_times: bool,
        directed: bool,
    ) -> Result<RuleInputs<'_>> {
        let inputs = self.inputs(num_nodes, has_times)?;
        if directed
            && self.direction == crate::PropagateDirection::Undirected
            && (inputs.timestamp || !inputs.edge_columns.is_empty())
        {
            return Err(invalid(
                "undirected propagation on a directed graph merges edges without timestamp or attribute identity; use OutToIn or InToOut",
            ));
        }
        Ok(inputs)
    }

    pub fn inputs(&self, num_nodes: usize, has_times: bool) -> Result<RuleInputs<'_>> {
        check_version(self.ir_version)?;
        if self.channels == 0
            || self.max_iters == 0
            || !self.tol_l1.is_finite()
            || self.tol_l1 < 0.
            || num_nodes.checked_mul(self.channels) != Some(self.init_state.len())
        {
            return Err(invalid(
                "invalid propagation channels, initial shape, iterations or tolerance",
            ));
        }
        let mut inputs = RuleInputs::default();
        if let Some(expr) = &self.active_expr {
            inputs.add(expr)?;
        }
        inputs.add(&self.message_expr)?;
        if inputs.reduction {
            return Err(invalid("only the update rule may read aggregated messages"));
        }
        let mut update = RuleInputs::default();
        update.add(&self.update_expr)?;
        if update.edge_weight || update.timestamp || !update.edge_columns.is_empty() {
            return Err(invalid("vertex update cannot read an edge"));
        }
        // During the update U and V both name the target row.
        let neighbor_state = inputs.neighbor_state;
        inputs.add(&self.update_expr)?;
        inputs.neighbor_state = neighbor_state;
        if inputs.channels > self.channels {
            return Err(invalid("propagation state channel out of range"));
        }
        if inputs.timestamp && !has_times {
            return Err(invalid("propagation requires edge timestamps"));
        }
        if let Some(nodes) = &self.node_features {
            if nodes.num_nodes != num_nodes {
                return Err(invalid("propagation node count mismatch"));
            }
            inputs.check_nodes(Some(nodes))?;
        }
        Ok(inputs)
    }
}

impl EdgeKernelSpec {
    /// Fill a single anchor block without deciding how to retain the result.
    pub fn fill_edge_block(
        &self,
        nodes: usize,
        tile: &(dyn Fn(usize, usize, &mut TopKHeapWorkspace) -> Result<()> + Sync + Send),
        workspace: &mut TopKHeapWorkspace,
        cancel: &tg_core::CancellationToken,
    ) -> Result<()> {
        if self.tile_nodes == 0
            || workspace.top_k != self.top_k
            || !matches!(self.blocking, CandidateBlocking::AllPairs)
        {
            return Err(invalid("invalid bounded all-pairs block"));
        }
        for incoming in (0..nodes).step_by(self.tile_nodes) {
            cancel.check()?;
            RuleWork::tile();
            tile(incoming, self.tile_nodes.min(nodes - incoming), workspace)?;
        }
        Ok(())
    }

    /// Execute a bound all-pairs program on this worker's anchor interval.
    /// Anchor storage is reused, including the final short tile.
    pub fn run_edge_tiles(
        &self,
        nodes: usize,
        anchors: std::ops::Range<usize>,
        tile: &(dyn Fn(usize, usize, &mut TopKHeapWorkspace) -> Result<()> + Sync + Send),
    ) -> Result<CsrGraph> {
        if anchors.start > anchors.end
            || anchors.end > nodes
            || nodes > u32::MAX as usize
            || self.tile_nodes == 0
            || self.top_k == 0
            || !matches!(self.blocking, CandidateBlocking::AllPairs)
        {
            return Err(invalid("invalid bounded edge tile plan"));
        }
        if anchors.is_empty() {
            return CsrGraph::new(0, vec![0], vec![], vec![]);
        }
        let size = self.tile_nodes;
        let mut workspace =
            TopKHeapWorkspace::new(anchors.start as u32, size.min(anchors.len()), self.top_k)?;
        let rows = anchors.len();
        let mut indptr = Vec::with_capacity(rows + 1);
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        indptr.push(0);
        let end = anchors.end;
        let cancel = tg_core::CancellationToken::default();
        for start in anchors.step_by(size) {
            workspace.reset(start as u32, size.min(end - start))?;
            self.fill_edge_block(nodes, tile, &mut workspace, &cancel)?;
            let block = workspace.finish_tile()?;
            let start_edge = indices.len() as i64;
            indptr.extend(block.indptr.iter().skip(1).map(|&pos| start_edge + pos));
            indices.extend(block.indices);
            weights.extend(block.weights);
        }
        if rows == nodes {
            CsrGraph::new(rows, indptr, indices, weights)
        } else {
            CsrGraph::new_tile(rows, indptr, indices, weights)
        }
    }
}

/// Physical work on the synchronous submitting thread. Count successful
/// compilation and passes, never a cost estimate or a per-edge event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuleWork {
    pub expressions_compiled: u64,
    pub tile_pairs: u64,
    pub disk_passes: u64,
}

thread_local! {
    static WORK: std::cell::Cell<RuleWork> = const { std::cell::Cell::new(RuleWork{
        expressions_compiled:0,tile_pairs:0,disk_passes:0,
    }) };
}

impl RuleWork {
    pub fn current() -> Self {
        WORK.get()
    }

    /// Capture the difference for one synchronous call on this thread.
    pub fn since(self) -> Self {
        let end = Self::current();
        Self {
            expressions_compiled: end
                .expressions_compiled
                .saturating_sub(self.expressions_compiled),
            tile_pairs: end.tile_pairs.saturating_sub(self.tile_pairs),
            disk_passes: end.disk_passes.saturating_sub(self.disk_passes),
        }
    }

    pub(crate) fn compiled() {
        let mut work = WORK.get();
        work.expressions_compiled = work.expressions_compiled.saturating_add(1);
        WORK.set(work);
    }

    #[doc(hidden)]
    pub fn tile() {
        let mut work = WORK.get();
        work.tile_pairs = work.tile_pairs.saturating_add(1);
        WORK.set(work);
    }

    #[doc(hidden)]
    pub fn disk_pass() {
        let mut work = WORK.get();
        work.disk_passes = work.disk_passes.saturating_add(1);
        WORK.set(work);
    }
}
