//! Replayable block I/O, remote request projection, and vertex name persistence for streaming Top-K builds.

use tg_backend::KernelOp;
use tg_core::{StreamingGraphArWriter, artifact::Fingerprint};
use tg_model::FeatureView;

use super::{
    BuildInput, BuildOpts, Error, Result, TopKInput, TopKRequest, TopKSource, VectorReader,
    shared_checkpoints,
};

pub(super) fn vector_block(
    start: usize,
    rows: usize,
    dim: usize,
    read: &VectorReader<'_>,
) -> Result<(Vec<f32>, String)> {
    let len = rows
        .checked_mul(dim)
        .ok_or_else(|| Error::InvalidArgument("vector block overflow".into()))?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    data.resize(len, 0.);
    if read(start, &mut data)? != len {
        return Err(Error::InvalidArgument(
            "short vector block or invalid element count".into(),
        ));
    }
    let mut h = Fingerprint::new("tg/raw-vector-block/v1");
    h.number(start as u64);
    h.number(rows as u64);
    h.number(dim as u64);
    for &value in &data {
        h.number(u64::from(value.to_bits()));
    }
    Ok((data, h.finish()))
}

impl<'a> TopKSource<'a> {
    pub(in super::super) fn request(
        self,
        backend: &str,
        opts: &BuildOpts,
    ) -> Result<(TopKRequest<'a>, BuildInput<'a>)> {
        let shared_checkpoints = shared_checkpoints(backend, opts)?;
        let (input, labels) = match self {
            Self::Features { features, mode } => (
                TopKInput::Features {
                    view: features.view(),
                    mode,
                    seed: opts.minhash_seed,
                },
                BuildInput::Features(features),
            ),
            Self::Normalized(v) => (
                TopKInput::Vectors {
                    vectors: &v.inner,
                    precision: opts.precision,
                },
                BuildInput::Vectors(&v.inner),
            ),
            Self::FrozenEmbeddings { .. } => {
                return Err(tg_backend::unsupported_kernel_op(
                    backend,
                    KernelOp::CosineKnn,
                    "remote workers cannot access pinned training pages",
                ));
            }
            Self::Rule { .. } | Self::RuleBlocks { .. } => {
                return Err(tg_backend::unsupported_kernel_op(
                    backend,
                    KernelOp::StreamEdgeKernel,
                    "remote workers cannot commit rule partitions",
                ));
            }
            _ => {
                return Err(Error::BackendUnsupported {
                    backend: backend.into(),
                    algorithm: "stream_top_k".into(),
                    reason: "callback readers require local execution".into(),
                });
            }
        };
        Ok((
            TopKRequest {
                shared_checkpoints,
                input,
                top_k: opts.top_k,
                threshold_tau: opts.threshold_tau,
                tile_nodes: opts.tile_nodes,
            },
            labels,
        ))
    }
}

pub(super) fn write_names(output: &StreamingGraphArWriter, input: BuildInput<'_>) -> Result<()> {
    let names = match input {
        BuildInput::Features(features) => match features.view() {
            FeatureView::InMemory(data) => data.node_names.as_deref(),
            FeatureView::DiskSharded(data) => {
                return output.copy_node_names_file(&data.cache_dir.join("node_names.txt"));
            }
        },
        BuildInput::Vectors(data) => data.node_names.as_deref(),
    };
    if let Some(names) = names {
        output.write_node_names(names)?;
    }
    Ok(())
}
