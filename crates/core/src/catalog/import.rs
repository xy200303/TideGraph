//! Admission facts for existing graph layouts. Opening a catalog reads the
//! GraphAr manifest or the IPC row index. Adjacency stays unopened.
use super::DiskGraphCatalog;
use crate::{
    ByteRange, Error, ImportCosts, ImportStage, Reservation, ResourceBudget, Result, SourceStats,
    artifact::{Fingerprint, check_entry},
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::UNIX_EPOCH,
};

pub const DEFAULT_IPC_CHUNK_NODES: usize = 250_000;

#[derive(Debug, Clone, Copy)]
pub enum CatalogSource<'a> {
    GraphAr {
        root_dir: &'a Path,
    },
    Ipc {
        prefix: &'a Path,
        chunk_nodes: usize,
    },
}

impl<'a> CatalogSource<'a> {
    /// Zero selects the IPC default. A GraphAr manifest defines its own partitioning.
    pub fn from_format(format: &str, path: &'a Path, chunk_nodes: usize) -> Result<Self> {
        match format {
            "graphar" if chunk_nodes == 0 => Ok(Self::GraphAr { root_dir: path }),
            "graphar" => Err(Error::InvalidArgument(
                "GraphAr chunk_nodes is fixed by the manifest".into(),
            )),
            "ipc" => Ok(Self::Ipc {
                prefix: path,
                chunk_nodes: if chunk_nodes == 0 {
                    DEFAULT_IPC_CHUNK_NODES
                } else {
                    chunk_nodes
                },
            }),
            _ => Err(Error::InvalidArgument("expected graphar or ipc".into())),
        }
    }

    pub fn index(self) -> PathBuf {
        match self {
            Self::GraphAr { root_dir } => root_dir.join("tidegraph.graph.yml"),
            Self::Ipc { prefix, .. } => prefix.with_extension("indptr.arrow"),
        }
    }

    pub fn index_bytes(self) -> Result<usize> {
        let index = self.index();
        check_entry(&index, false)?;
        let bytes = usize::try_from(index.metadata()?.len())
            .map_err(|_| Error::InvalidArgument("index exceeds address space".into()))?;
        if matches!(self, Self::GraphAr { .. }) && bytes > 1 << 20 {
            return Err(Error::InvalidArgument(
                "TG GraphAr manifest exceeds 1 MiB".into(),
            ));
        }
        Ok(bytes)
    }

    /// Allocation bound for the graph descriptor and the index touched on mount.
    /// Mapped adjacency pages, decoder state and future algorithm windows are separate.
    pub fn mount_bytes(self, index_bytes: usize) -> Result<usize> {
        index_bytes
            .checked_add(size_of::<DiskGraphCatalog>())
            .and_then(|n| n.checked_add(self.index().as_os_str().len()))
            .ok_or_else(|| Error::InvalidArgument("catalog size overflow".into()))
    }

    /// A cheap change detector for one admission, never a cache or checkpoint key.
    /// Inputs remain immutable for the lifetime of the mount.
    pub fn version(self) -> Result<String> {
        let mut hash = Fingerprint::new("tg-catalog-admission-v1");
        let mut add = |path: &Path| -> Result<()> {
            hash.bytes(path.as_os_str().as_encoded_bytes());
            match fs::symlink_metadata(path) {
                Ok(meta) => {
                    check_entry(path, meta.is_dir())?;
                    hash.number(1);
                    hash.number(meta.len());
                    let at = meta.modified()?.duration_since(UNIX_EPOCH).map_err(|_| {
                        Error::InvalidArgument("invalid catalog modification time".into())
                    })?;
                    hash.number(at.as_secs());
                    hash.number(at.subsec_nanos().into());
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => hash.number(0),
                Err(err) => return Err(err.into()),
            }
            Ok(())
        };
        match self {
            Self::GraphAr { root_dir } => {
                for relative in [
                    "tidegraph.graph.yml",
                    "vertex",
                    "vertex/node",
                    "vertex/node/names.txt",
                    "vertex/node/node_types.bin",
                    "tg_node_properties.arrow",
                    "tg_edge_properties.arrow",
                    "edge",
                    "edge/node_sim_node",
                    "edge/node_sim_node/ordered_by_source",
                    "edge/node_sim_node/ordered_by_source/offset",
                    "edge/node_sim_node/ordered_by_source/adj_list",
                ] {
                    add(&root_dir.join(relative))?;
                }
            }
            Self::Ipc { prefix, .. } => {
                for suffix in [
                    "indptr.arrow",
                    "edges.arrow",
                    "names.arrow",
                    "node_types.arrow",
                    "edge_types.arrow",
                    "edge_seq_ids.arrow",
                    "timestamps.arrow",
                ] {
                    add(&prefix.with_extension(suffix))?;
                }
            }
        }
        Ok(hash.finish())
    }

    pub fn open(self) -> Result<DiskGraphCatalog> {
        match self {
            Self::GraphAr { root_dir } => DiskGraphCatalog::scan_graphar(root_dir),
            Self::Ipc {
                prefix,
                chunk_nodes,
            } => {
                if chunk_nodes == 0 {
                    return Err(Error::InvalidArgument(
                        "chunk_nodes must be positive".into(),
                    ));
                }
                DiskGraphCatalog::scan_ipc(prefix, chunk_nodes)
            }
        }
    }

    pub fn verify(self, expected: &str) -> Result<()> {
        if self.version()? != expected {
            return Err(Error::InvalidArgument(
                "catalog changed during import".into(),
            ));
        }
        Ok(())
    }
}

fn exact(bytes: usize) -> ByteRange {
    ByteRange {
        lower_bytes: bytes,
        upper_bytes: Some(bytes),
    }
}

impl DiskGraphCatalog {
    pub fn retain_mount(
        mut self,
        quota: Reservation,
        bytes: usize,
        budget: Arc<ResourceBudget>,
    ) -> Result<Self> {
        self.mount = Some(Arc::new(super::Mount {
            _index: quota.into_resident(bytes)?,
            budget,
            properties: Default::default(),
        }));
        Ok(self)
    }

    pub fn import_stats(&self, index_bytes: usize, version: String) -> SourceStats {
        SourceStats {
            source_version: Some(version),
            read_bytes: index_bytes,
            nodes: self.num_nodes,
            entries: self.num_edges,
            edge_rows: self.edge_counts().logical,
            self_loops: self.edge_counts().self_loops,
            temporal: self.has_timestamps,
            directed: Some(self.directed),
            ..Default::default()
        }
    }

    pub(super) fn validation_workspace_bytes(
        &self,
        entries: usize,
        max_degree: usize,
    ) -> Result<usize> {
        if self.directed {
            return Ok(0);
        }
        // Unsorted input needs an index permutation. Parallel edges can
        // need two temporary buffers for a mirrored payload comparison.
        let payload = size_of::<(u32, Option<i64>, Option<u16>, Option<i64>)>();
        entries
            .checked_mul(size_of::<usize>())
            .and_then(|perm| perm.checked_add(max_degree.checked_mul(4 * payload)?))
            .ok_or_else(|| Error::InvalidArgument("CSR validation capacity overflow".into()))
    }

    /// Temporary arrays for conversion, shared by explicit import and operators.
    pub fn materialization_workspace(&self) -> Result<(usize, ImportStage)> {
        let overflow = || Error::InvalidArgument("catalog import size overflow".into());
        let window = self.chunk_window_bytes()?;
        // GraphAr decodes into growing vectors. IPC borrows mapped columns and
        // copies the selected row window. These costs are array capacities, not RSS.
        let decode = window.checked_mul(2).ok_or_else(overflow)?;
        let validate = self.validation_workspace_bytes(self.num_edges, self.max_degree as usize)?;
        let columns = self
            .node_properties_bytes
            .checked_add(self.edge_properties_bytes)
            .ok_or_else(overflow)?;
        let attribute_work = columns.checked_mul(2).ok_or_else(overflow)?;
        let transient = decode.max(validate).max(attribute_work);
        let stage = if validate > decode.max(attribute_work) {
            ImportStage::Validate
        } else {
            ImportStage::Decode
        };
        Ok((transient, stage))
    }

    pub fn import_costs(&self, mount_bytes: usize) -> Result<ImportCosts> {
        let overflow = || Error::InvalidArgument("catalog import size overflow".into());
        let csr = self.csr_storage_bytes()?;
        let (transient, peak_stage) = self.materialization_workspace()?;
        let peak = csr
            .checked_add(mount_bytes)
            .and_then(|v| v.checked_add(transient))
            .ok_or_else(overflow)?;
        Ok(ImportCosts {
            resident_bytes: exact(csr),
            peak_host_bytes: exact(peak),
            peak_stage,
            lazy_host_bytes: Some(exact(mount_bytes)),
            lazy_stage: Some(ImportStage::Mount),
            scratch_bytes: None,
        })
    }
}

impl DiskGraphCatalog {
    pub fn node_properties(&self) -> Result<Option<&crate::RecordBatch>> {
        self.property_table(
            0,
            super::properties::NODES,
            self.node_properties_bytes,
            self.num_nodes,
        )
    }
    pub fn edge_properties(&self) -> Result<Option<&crate::RecordBatch>> {
        self.property_table(
            1,
            super::properties::EDGES,
            self.edge_properties_bytes,
            self.num_edges,
        )
    }
    fn property_table(
        &self,
        index: usize,
        name: &str,
        bytes: usize,
        rows: usize,
    ) -> Result<Option<&crate::RecordBatch>> {
        if bytes == 0 {
            return Ok(None);
        }
        let mount = self.mount.as_ref().ok_or_else(|| {
            Error::InvalidArgument("property tables require a budgeted graph mount".into())
        })?;
        if self.remaps(index) {
            return self
                .edited_table(index, &crate::CancellationToken::default())
                .map(Some);
        }
        let slot = &mount.properties[index];
        if let Some(table) = slot.get() {
            return Ok(Some(&table.batch));
        }
        // Only cache successful loads. Racing readers pay for their own
        // decode and the losing allocation is released immediately.
        let peak = bytes
            .checked_mul(3)
            .ok_or_else(|| Error::InvalidArgument("property size overflow".into()))?;
        let quota = mount.budget.reserve_measured(
            &[(crate::Resource::Host, peak)],
            crate::Headroom::measure_host,
        )?;
        let batch = super::properties::read(&self.backing_path().join(name), bytes, rows)?
            .ok_or_else(|| Error::InvalidArgument("missing property table".into()))?;
        let held = quota.into_resident(batch.get_array_memory_size())?;
        let _ = slot.set(super::PropertyTable {
            batch,
            _quota: held,
        });
        slot.get()
            .map(|t| Some(&t.batch))
            .ok_or_else(|| Error::Internal("property table initialization failed".into()))
    }
}
