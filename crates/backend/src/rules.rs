//! Rule types shared by Rust and serialized SDK requests.
use crate::{CandidateBlocking, EdgeKernelSpec, NodeFeatureTable, TopKHeapWorkspace};
use tg_core::{CsrGraph, Result};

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
    /// Stable implementation name for checkpoint matching. Different semantics need distinct names.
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

/// Bound once before scoring. The second argument is the global ID of row zero.
pub type EdgeAttrsEntry = fn(
    &mut CsrGraph,
    usize,
    Option<&NodeFeatureTable>,
    Option<&crate::EdgeFeatureTable>,
    &[(String, crate::CompiledExpr)],
) -> Result<()>;

pub type MapEdgesEntry =
    fn(&CsrGraph, Option<&NodeFeatureTable>, &EdgeKernelSpec) -> Result<CsrGraph>;

pub use crate::programmable::RuleInputs;
pub(crate) use crate::programmable::validate::{decode_version, invalid};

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
            return CsrGraph::new(
                0,
                tg_core::workspace::staging::filled(1, 0)?,
                Default::default(),
                Default::default(),
            );
        }
        let size = self.tile_nodes;
        let mut workspace =
            TopKHeapWorkspace::new(anchors.start as u32, size.min(anchors.len()), self.top_k)?;
        let rows = anchors.len();
        let ws = tg_core::Workspace::local();
        let mut indptr = ws.with_capacity(rows + 1)?;
        let mut indices = ws.buffer()?;
        let mut weights = ws.buffer()?;
        indptr.push(0)?;
        let end = anchors.end;
        let cancel = tg_core::CancellationToken::default();
        for start in anchors.step_by(size) {
            workspace.reset(start as u32, size.min(end - start))?;
            self.fill_edge_block(nodes, tile, &mut workspace, &cancel)?;
            let block = workspace.finish_tile()?;
            let start_edge = indices.len() as i64;
            for &pos in &block.indptr[1..] {
                indptr.push(start_edge + pos)?;
            }
            indices.extend_from_slice(&block.indices)?;
            weights.extend_from_slice(&block.weights)?;
        }
        let (indptr, indices, weights) = (
            indptr.into_column(),
            indices.into_column(),
            weights.into_column(),
        );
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
