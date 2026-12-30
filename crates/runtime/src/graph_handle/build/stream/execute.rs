//! Tile comparison loops and feature/vector/score execution drivers for [`OutputJob`].

use tg_backend::{KernelOp, KernelPlugin, encode_doph_signatures};
use tg_core::{DenseVectorSet, VectorTileShard, artifact::Fingerprint};

use super::io::{vector_block, write_names};
use super::{
    BuildInput, Error, FeatureSet, Inputs, OutputJob, Result, ScoredRows, SimilarityMode,
    TopKExecution, TopKHeapWorkspace, VectorPrecision, VectorReader, VectorSet, compare_block,
    feature_op, shared,
};

impl OutputJob<'_> {
    pub(super) fn pairs<T: Send>(
        self,
        inputs: &Inputs,
        prepare: impl Fn(usize) -> Result<T> + Sync,
        capacity: impl Fn(&T) -> usize + Sync,
        compare: impl Fn(&T, &T, &mut TopKHeapWorkspace) -> Result<()> + Sync,
    ) -> Result<TopKExecution> {
        let count = self.admission.plan.tiles;
        let cancel = self.cancel;
        if self.cluster.is_some() {
            return self.rows(inputs, |i, ws| {
                compare_block(i, count, &prepare, &compare, ws, cancel)
            });
        }
        let peak = tg_backend::build::BufferPeak::default();
        // The lease follows the prepared arrays through the rendezvous channel.
        // A comparison against the anchor itself borrows its one existing lease.
        let load = |index| {
            let tile = prepare(index)?;
            let held = peak.hold(capacity(&tile));
            Ok((tile, held))
        };
        let mut result = self.write(inputs, |i, ws| {
            compare_block(
                i,
                count,
                &load,
                &|a, b, heap| compare(&a.0, &b.0, heap),
                ws,
                cancel,
            )
        })?;
        result.local_input_peak_bytes = Some(peak.peak_bytes());
        Ok(result)
    }

    pub(super) fn rows(
        mut self,
        inputs: &Inputs,
        fill: impl Fn(usize, &mut TopKHeapWorkspace) -> Result<()> + Sync,
    ) -> Result<TopKExecution> {
        let cancel = self.cancel;
        if let Some(builder) = &self.cluster {
            if self.opts.neighbors != tg_core::NeighborPolicy::Directed {
                let (partitions, pairs) = shared::write_pairs(
                    builder.as_ref(),
                    &self.admission.plan,
                    &self.output,
                    inputs,
                    self.opts,
                    cancel,
                    fill,
                )?;
                return self.publish(partitions, Some(pairs));
            }
            let partitions = shared::write(
                builder.as_ref(),
                &self.admission.plan,
                &mut self.output,
                inputs,
                self.opts,
                cancel,
                fill,
            )?;
            self.publish(partitions, None)
        } else {
            self.write(inputs, fill)
        }
    }

    pub(super) fn features(
        self,
        features: &FeatureSet,
        mode: SimilarityMode,
        kernel: &dyn KernelPlugin,
    ) -> Result<TopKExecution> {
        let (opts, cancel, output) = (self.opts, self.cancel, &self.output);
        let (n, size) = (features.num_nodes(), opts.tile_nodes);
        let inputs = Inputs::open(
            BuildInput::Features(features),
            opts,
            feature_op(mode),
            kernel.name(),
        )?;
        write_names(output, BuildInput::Features(features))?;
        let load = |index: usize| {
            cancel.check()?;
            let start = index * size;
            let tile = features.slice_tile(start, size.min(n - start))?;
            inputs.verify(index, &tile)?;
            Ok(tile)
        };
        let idf = features.idf_weights();

        match mode {
            SimilarityMode::Exact => self.pairs(
                &inputs,
                load,
                |tile| {
                    tile.indptr.capacity() * size_of::<i64>()
                        + tile.indices.capacity() * size_of::<u32>()
                        + tile.degrees.capacity() * size_of::<u32>()
                        + tile.node_weight_sums.capacity() * size_of::<f32>()
                },
                |a, b, ws| kernel.jaccard_tile(a, b, idf, opts.threshold_tau, ws),
            ),
            SimilarityMode::ApproxDoph => self.pairs(
                &inputs,
                |i| encode_doph_signatures(&load(i)?, idf, opts.minhash_seed),
                |tile| {
                    tile.signatures.capacity() * size_of::<u64>()
                        + tile.is_empty_node.capacity() * size_of::<bool>()
                },
                |a, b, ws| kernel.minhash_tile(a, b, opts.threshold_tau, ws),
            ),
        }
    }

    pub(super) fn normalized(
        self,
        vectors: &VectorSet,
        kernel: &dyn KernelPlugin,
    ) -> Result<TopKExecution> {
        let (opts, cancel, output) = (self.opts, self.cancel, &self.output);
        let (n, size) = (vectors.num_nodes(), opts.tile_nodes);
        let inputs = Inputs::open(
            BuildInput::Vectors(&vectors.inner),
            opts,
            KernelOp::CosineKnn,
            kernel.name(),
        )?;
        write_names(output, BuildInput::Vectors(&vectors.inner))?;
        let prepare = |i: usize| {
            cancel.check()?;
            vectors.slice_tile(i * size, size.min(n - i * size))
        };

        self.cosine(&inputs, prepare, kernel)
    }

    pub(super) fn vectors(
        self,
        read: &VectorReader<'_>,
        dim: usize,
        kernel: &dyn KernelPlugin,
        source_key: &str,
    ) -> Result<TopKExecution> {
        let (opts, cancel) = (self.opts, self.cancel);
        let (n, size) = (self.admission.plan.num_nodes, opts.tile_nodes);
        let load = |i: usize| {
            cancel.check()?;
            let start = i * size;
            vector_block(start, size.min(n - start), dim, read)
        };
        let inputs = Inputs::replay(opts, n, dim, source_key, true, |i| Ok(load(i)?.1))?;
        let prepare = |index| {
            let (data, digest) = load(index)?;
            inputs.verify_digest(index, &digest)?;
            let vectors = DenseVectorSet::normalize_owned(data, dim, None)?;
            Ok(VectorTileShard {
                start_node_id: (index * size) as u32,
                num_nodes: vectors.num_nodes,
                dim,
                normalized_data: vectors.normalized_data,
                is_zero_vec: vectors.is_zero_vec,
            })
        };

        self.cosine(&inputs, prepare, kernel)
    }

    fn cosine(
        self,
        inputs: &Inputs,
        prepare: impl Fn(usize) -> Result<VectorTileShard> + Sync,
        kernel: &dyn KernelPlugin,
    ) -> Result<TopKExecution> {
        let opts = self.opts;
        let compare = match opts.precision {
            VectorPrecision::F32 => KernelPlugin::cosine_knn_tile,
            VectorPrecision::F16 => KernelPlugin::cosine_knn_f16_tile,
        };
        self.pairs(
            inputs,
            prepare,
            |tile| {
                tile.normalized_data.capacity() * size_of::<f32>()
                    + tile.is_zero_vec.capacity() * size_of::<bool>()
            },
            |a, b, ws| compare(kernel, a, b, opts.threshold_tau, ws),
        )
    }

    pub(super) fn scores(
        self,
        read: &dyn Fn(&mut ScoredRows<'_>) -> Result<()>,
    ) -> Result<TopKExecution> {
        let (opts, cancel) = (self.opts, self.cancel);
        let (n, size) = (self.admission.plan.num_nodes, opts.tile_nodes);

        let load = |index: usize, heap: Option<&mut TopKHeapWorkspace>| -> Result<Option<String>> {
            cancel.check()?;
            let start = index * size;
            let mut block = ScoredRows {
                start,
                end: start.saturating_add(size).min(n),
                nodes: n,
                threshold: opts.threshold_tau,
                heap,
                cancel,
                fingerprint: opts
                    .work_dir
                    .as_ref()
                    .map(|_| Fingerprint::new("tg/scored-rows/v1")),
            };
            read(&mut block)?;
            cancel.check()?;
            Ok(block.fingerprint.map(Fingerprint::finish))
        };
        let inputs = Inputs::replay(opts, n, 0, &self.admission.plan.kernel, false, |i| {
            load(i, None)?.ok_or_else(|| Error::Internal("missing candidate digest".into()))
        })?;
        self.write(&inputs, |i, ws| {
            if let Some(digest) = load(i, Some(ws))? {
                inputs.verify_digest(i, &digest)?;
            }
            Ok(())
        })
    }
}
