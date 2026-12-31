//! The only implicit path from a disk catalog to an owned CSR.
//! All conversions reserve host capacity. An optional user ceiling can further restrict the CSR.

use super::{CatalogBacking, CatalogMeta, CsrChunk, DiskGraphCatalog};
use crate::graphar::properties;
use crate::{CsrGraph, Error, Reservation, Resource, ResourceBudget, Result};
use std::sync::Arc;

/// Pinned owner for implicit conversions. The quota is released after the CSR.
#[derive(Debug)]
pub struct MaterializedCsr {
    graph: CsrGraph,
}

impl std::ops::Deref for MaterializedCsr {
    type Target = CsrGraph;
    fn deref(&self) -> &Self::Target {
        &self.graph
    }
}

const LIMIT_ENV: &str = "TIDEGRAPH_MAX_MATERIALIZE_BYTES";
/// Read-only admission result. The ceiling applies only to conversion,
/// independently of the shared reservation for the joint operation peak.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct MaterializationPlan {
    pub required_bytes: usize,
    /// Explicit per-conversion limit. None still requires shared host admission.
    pub limit_bytes: Option<usize>,
    /// None when the per-conversion ceiling permits this layout.
    pub rejection: Option<&'static str>,
}

impl MaterializationPlan {
    pub(crate) fn for_layout(required_bytes: usize) -> Result<Self> {
        Self::new(required_bytes, std::env::var_os(LIMIT_ENV).as_deref())
    }

    fn new(required_bytes: usize, raw: Option<&std::ffi::OsStr>) -> Result<Self> {
        let limit_bytes = raw
            .map(|value| {
                value
                    .to_str()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "{LIMIT_ENV} must be a non-negative integer in bytes"
                        ))
                    })
            })
            .transpose()?;
        Ok(Self {
            required_bytes,
            limit_bytes,
            rejection: limit_bytes
                .is_some_and(|cap| required_bytes > cap)
                .then_some("exceeds_materialization_limit"),
        })
    }

    pub fn require(&self, backend: &str, algorithm: &str) -> Result<usize> {
        let Self {
            required_bytes,
            limit_bytes,
            ..
        } = *self;
        if let Some(limit_bytes) = limit_bytes
            && required_bytes > limit_bytes
        {
            return Err(Error::BackendUnsupported {
                backend: backend.into(),
                algorithm: algorithm.into(),
                reason: format!(
                    "disk execution requires a full CSR (at least {required_bytes} bytes), exceeding {LIMIT_ENV}={limit_bytes}. Select a subgraph or import explicitly if memory permits"
                ),
            });
        }
        Ok(required_bytes)
    }
}

pub(super) fn reserved<T>(count: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count)
        .map_err(|e| Error::Runtime(format!("cannot allocate CSR array: {e}")))?;
    Ok(v)
}

impl DiskGraphCatalog {
    pub(super) fn label_payload_bytes(&self) -> Result<usize> {
        if self.has_node_names {
            let path = match &self.backing {
                CatalogBacking::GraphArDir { root_dir } => root_dir.join("vertex/node/names.txt"),
                CatalogBacking::ArrowIpcPrefix { prefix, .. } => {
                    prefix.with_extension("names.arrow")
                }
            };
            usize::try_from(path.metadata()?.len())
                .map_err(|_| Error::InvalidArgument("node labels size overflow".into()))
        } else {
            Ok(0)
        }
    }

    /// Context queries read names and type codes but never the other
    /// property tables. GraphAr type decoding may hold two u16 buffers.
    pub(crate) fn context_column_bytes(&self) -> Result<usize> {
        let width = usize::from(self.has_node_names) * size_of::<String>()
            + usize::from(self.has_node_types) * 4;
        let payload = self.label_payload_bytes()?;
        width
            .checked_mul(self.num_nodes)
            .and_then(|bytes| bytes.checked_add(payload))
            .ok_or_else(|| Error::InvalidArgument("context column size overflow".into()))
    }

    /// Full scalar CSR plus known attributes. Text/IPC byte length bounds
    /// label payloads. This estimate excludes algorithm and disk I/O workspaces.
    pub fn csr_storage_bytes(&self) -> Result<usize> {
        let overflow = || Error::InvalidArgument("CSR storage size overflow".into());
        let node_bytes = 12
            + usize::from(self.has_node_types) * 2
            + usize::from(self.has_node_names) * size_of::<String>();
        let edge_bytes = 8
            + usize::from(self.has_timestamps) * 8
            + usize::from(self.has_edge_types) * 2
            + usize::from(self.has_edge_seq_ids) * 8;
        let labels = self.label_payload_bytes()?;
        self.num_edges
            .checked_mul(edge_bytes)
            .and_then(|edges| self.num_nodes.checked_mul(node_bytes)?.checked_add(edges))
            .and_then(|bytes| bytes.checked_add(8)?.checked_add(labels))
            .and_then(|bytes| {
                bytes
                    .checked_add(self.node_properties_bytes)?
                    .checked_add(self.edge_properties_bytes)
            })
            .ok_or_else(overflow)
    }

    /// A scan must never allocate the complete CSR implicitly without checking both quotas.
    pub fn materialize_for(&self, backend: &str, algorithm: &str) -> Result<MaterializedCsr> {
        self.materialize_with_budget(backend, algorithm, self.resource_budget())
    }

    pub fn materialize_with_budget(
        &self,
        backend: &str,
        algorithm: &str,
        budget: &Arc<ResourceBudget>,
    ) -> Result<MaterializedCsr> {
        let required_bytes = self.check_materialization(backend, algorithm)?;
        let peak_bytes = required_bytes
            .checked_add(self.materialization_workspace()?.0)
            .ok_or_else(|| Error::InvalidArgument("materialization peak overflow".into()))?;
        let mut quota = budget.reserve_measured(
            &[(Resource::Host, peak_bytes)],
            crate::Headroom::measure_host,
        )?;
        self.materialize_reserved(backend, algorithm, &mut quota)
    }

    /// Bound the CSR arrays in flight in the two-slot reader. Decoder internals
    /// and memory mapped source pages are separate from the decoded arrays.
    pub fn chunk_window_bytes(&self) -> Result<usize> {
        let slots = self.num_chunks.min(2);
        if let Some(changes) = &self.changes {
            return changes
                .window_bytes()
                .checked_mul(slots)
                .ok_or_else(|| Error::InvalidArgument("delta window size overflow".into()));
        }
        let rows = self.num_nodes.min(self.chunk_nodes.saturating_mul(slots));
        let entries = self
            .num_edges
            .min(rows.saturating_mul(self.max_degree as usize));
        let entry_bytes = 8
            + usize::from(self.has_timestamps) * 8
            + usize::from(self.has_edge_types) * 2
            + usize::from(self.has_edge_seq_ids) * 8;
        usize::try_from((rows as u128 + slots as u128) * 8 + entries as u128 * entry_bytes as u128)
            .map_err(|_| Error::InvalidArgument("chunk window size overflow".into()))
    }

    /// Inspect metadata only. An over-limit plan remains explainable.
    pub fn plan_materialization(&self) -> Result<MaterializationPlan> {
        MaterializationPlan::for_layout(self.csr_storage_bytes()?)
    }

    pub fn check_materialization(&self, backend: &str, algorithm: &str) -> Result<usize> {
        self.plan_materialization()?.require(backend, algorithm)
    }

    /// Take the CSR portion of an already admitted joint peak. Recheck the
    /// conversion ceiling before opening a block, even after a dry run.
    pub fn materialize_reserved(
        &self,
        backend: &str,
        algorithm: &str,
        reservation: &mut Reservation,
    ) -> Result<MaterializedCsr> {
        let required_bytes = self.check_materialization(backend, algorithm)?;
        let workspace = self.materialization_workspace()?.0;
        let available = reservation.held_bytes(Resource::Host);
        if available.saturating_sub(required_bytes) < workspace {
            return Err(Error::InvalidArgument(
                "joint plan omitted conversion workspace".into(),
            ));
        }
        let quota = reservation.split(Resource::Host, required_bytes)?;
        let graph = self.materialize_in_memory()?;
        // Derived layouts and operator state must share the conversion worker.
        Ok(MaterializedCsr {
            graph: graph.retain_import_quota(quota)?,
        })
    }

    /// Explicit full import. The caller opts into owning all graph arrays.
    pub fn materialize_in_memory(&self) -> Result<CsrGraph> {
        self.csr_storage_bytes()?;
        let graph = self.assemble(
            |consume| self.stream_chunks_ping_pong(consume),
            || self.load_node_names(),
            || self.load_node_types(),
        )?;
        crate::ExecutionWork::materialized();
        let CatalogBacking::GraphArDir { root_dir } = &self.backing else {
            return Ok(graph);
        };
        if self.has_pending_changes() && self.has_property_tables() {
            return graph
                .with_node_properties(self.node_properties()?.cloned())?
                .with_edge_properties(self.edge_properties()?.cloned());
        }
        graph
            .with_node_properties(properties::read(
                &root_dir.join(properties::NODES),
                self.node_properties_bytes,
                self.num_nodes,
                None,
            )?)?
            .with_edge_properties(properties::read(
                &root_dir.join(properties::EDGES),
                self.edge_properties_bytes,
                self.num_edges,
                None,
            )?)
    }
}

impl CatalogMeta {
    /// Each source validates its chunks before the common assembler consumes them.
    pub(crate) fn assemble(
        &self,
        stream: impl FnOnce(&mut dyn FnMut(CsrChunk) -> Result<()>) -> Result<()>,
        names: impl FnOnce() -> Result<Option<Vec<String>>>,
        types: impl FnOnce() -> Result<Option<Vec<u16>>>,
    ) -> Result<CsrGraph> {
        let mut indptr = reserved(self.num_nodes + 1)?;
        indptr.push(0_i64);
        let mut indices = reserved(self.num_edges)?;
        let mut weights = reserved(self.num_edges)?;
        let mut timestamps = self
            .has_timestamps
            .then(|| reserved::<i64>(self.num_edges))
            .transpose()?;
        let mut edge_types = self
            .has_edge_types
            .then(|| reserved(self.num_edges))
            .transpose()?;
        let mut edge_seq_ids = self
            .has_edge_seq_ids
            .then(|| reserved(self.num_edges))
            .transpose()?;
        stream(&mut |chunk| {
            if chunk.indices.len() > self.num_edges - indices.len() {
                return Err(Error::InvalidArgument(
                    "adjacency exceeds published counts".into(),
                ));
            }
            let base = indices.len() as i64;
            indptr.extend(chunk.indptr[1..].iter().map(|p| base + p));
            indices.extend_from_slice(&chunk.indices);
            weights.extend_from_slice(&chunk.weights);
            if let Some(ts) = chunk.timestamps_ms
                && let Some(v) = &mut timestamps
            {
                v.extend(ts);
            }
            if let (Some(values), Some(out)) = (chunk.edge_types, &mut edge_types) {
                out.extend(values);
            }
            if let (Some(values), Some(out)) = (chunk.edge_seq_ids, &mut edge_seq_ids) {
                out.extend(values);
            }
            Ok(())
        })?;
        let graph =
            CsrGraph::new_with_direction(self.num_nodes, indptr, indices, weights, self.directed)?
                .with_node_names(names()?)?
                .with_node_types(types()?)?
                .with_edge_types(edge_types)?
                .with_edge_seq_ids(edge_seq_ids)?
                .with_timestamps_ms(timestamps)?;
        if graph.node_names.is_some() != self.has_node_names
            || graph.node_types.is_some() != self.has_node_types
        {
            return Err(Error::InvalidArgument(
                "vertex columns disagree with catalog".into(),
            ));
        }
        if graph.edge_counts() != self.edge_counts() || graph.max_degree != self.max_degree {
            return Err(Error::InvalidArgument(
                "stored counts or maximum degree disagree with adjacency".into(),
            ));
        }
        graph.validate_undirected()?;
        Ok(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_csr_limit_only_tightens_worker_admission() -> Result<()> {
        // Exercise metadata over 1 GiB without allocating a graph of this size.
        let bytes = (1 << 30) + 1;
        let plan = MaterializationPlan::new(bytes, None)?;
        assert_eq!(plan.limit_bytes, None);
        assert_eq!(plan.rejection, None);
        let required = plan.require("cpu", "export_csv")?;
        let budget = ResourceBudget::new("worker", [(Resource::Host, 1 << 30)]);
        assert!(matches!(
            budget.reserve_measured(&[(Resource::Host, required)], || [(
                Resource::Host,
                usize::MAX
            )]),
            Err(Error::BudgetExceeded { .. })
        ));
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
        assert_eq!(
            MaterializationPlan::new(128, Some(" 128 ".as_ref()))?.require("cpu", "export_csv")?,
            128
        );
        for raw in ["127", "0"] {
            let denied = MaterializationPlan::new(128, Some(raw.as_ref()))?;
            assert!(denied.rejection.is_some());
            assert!(matches!(
                denied.require("cpu", "export_csv"),
                Err(Error::BackendUnsupported { .. })
            ));
        }
        for raw in ["", " ", "-1", "1GiB", "18446744073709551616"] {
            assert!(matches!(
                MaterializationPlan::new(1, Some(raw.as_ref())),
                Err(Error::InvalidArgument(_))
            ));
        }
        Ok(())
    }
}
