//! Bind a checkpoint to the exact immutable data read by the rule. A new
//! destination or a different unused column does not change computation.
use super::{BuildOpts, Fingerprint, Inputs, Result, floats, names};
use tg_backend::{EdgeKernelSpec, NodeFeatureTable, RuleInputs};
use tg_core::CancellationToken;

// Stream the bounded IR into the digest. Length-delimited writes avoid a
// second, potentially large JSON allocation for operator and column names.
struct RuleDigest<'a>(&'a mut Fingerprint);
impl std::io::Write for RuleDigest<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.bytes(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn hash_values<T>(
    h: &mut Fingerprint,
    values: &[T],
    cancel: &CancellationToken,
    key: impl Fn(&T) -> u64,
) -> Result<()> {
    h.number(values.len() as u64);
    for block in values.chunks(16384) {
        cancel.check()?;
        for value in block {
            h.number(key(value));
        }
    }
    Ok(())
}

impl Inputs {
    pub(crate) fn paged_rule_key(
        backend: &str,
        implementation: &str,
        spec: &EdgeKernelSpec,
        schema: &NodeFeatureTable,
    ) -> Result<String> {
        let mut h = Fingerprint::new("tg/scalar-rule-pages/v1");
        h.bytes(backend.as_bytes());
        h.bytes(implementation.as_bytes());
        serde_json::to_writer(RuleDigest(&mut h), spec)?;
        for (name, _) in &schema.i64_cols {
            h.bytes(b"i64");
            h.bytes(name.as_bytes());
        }
        for (name, _) in &schema.f32_cols {
            h.bytes(b"f32");
            h.bytes(name.as_bytes());
        }
        Ok(h.finish())
    }

    pub(crate) fn rule(
        opts: &BuildOpts,
        backend: &str,
        implementation: &str,
        spec: &EdgeKernelSpec,
        nodes: &NodeFeatureTable,
        used: &RuleInputs<'_>,
        cancel: &CancellationToken,
    ) -> Result<Self> {
        let mut inputs = Self {
            checkpoints: None,
            disk_tiles: Vec::new(),
        };
        if opts.work_dir.is_none() {
            return Ok(inputs);
        }
        let mut h = Fingerprint::new("tg/directed-rule/row-ipc/v1");
        h.bytes(backend.as_bytes());
        h.bytes(implementation.as_bytes());
        h.number(nodes.num_nodes as u64);
        // A shared build may reduce the anchor size to balance workers.
        h.number(opts.tile_nodes as u64);
        serde_json::to_writer(RuleDigest(&mut h), spec)?;
        h.bytes(b"vertex-labels");
        names(&mut h, nodes.node_names.as_deref());
        h.number(used.node_columns.len() as u64);
        for &name in &used.node_columns {
            h.bytes(name.as_bytes());
            if let Some((_, values)) = nodes.find_f32_col(name) {
                h.bytes(b"f32");
                hash_values(&mut h, values, cancel, |v| v.to_bits().into())?;
            } else if let Some((_, values)) = nodes.find_i64_col(name) {
                h.bytes(b"i64");
                hash_values(&mut h, values, cancel, |&v| v as u64)?;
            }
        }
        if used.dense {
            h.bytes(b"dense");
            if let Some((dim, values)) = &nodes.raw_vectors {
                h.number(*dim as u64);
                hash_values(&mut h, values, cancel, |v| v.to_bits().into())?;
            }
            if let Some(v) = &nodes.norm_vectors {
                h.number(v.dim as u64);
                hash_values(&mut h, &v.normalized_data, cancel, |v| v.to_bits().into())?;
                hash_values(&mut h, &v.is_zero_vec, cancel, |&v| v.into())?;
            }
        }
        if used.sparse
            && let Some(f) = &nodes.sparse_features
        {
            h.bytes(b"sparse");
            h.number(f.num_entities as u64);
            hash_values(&mut h, &f.indptr, cancel, |&v| v as u64)?;
            hash_values(&mut h, &f.indices, cancel, |&v| v.into())?;
            floats(&mut h, &f.idf_weights);
            floats(&mut h, &f.node_weight_sums);
        }
        cancel.check()?;
        inputs.attach(h, opts, nodes.num_nodes)?;
        Ok(inputs)
    }
}
