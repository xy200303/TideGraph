//! Parallel IDF frequency counter and rarity-ascending feature encoder.

use ahash::AHashMap;
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::graph::BipartiteFeatureSet;

/// Encode in-memory string feature lists into a compact [`BipartiteFeatureSet`]
/// sorted by ascending global frequency (`0` = rarest feature, `M - 1` = super-hub feature).
pub fn encode_features_slice(
    node_names: &[String],
    raw_feature_sets: &[Vec<String>],
    weighted_idf: bool,
) -> Result<BipartiteFeatureSet> {
    if node_names.len() != raw_feature_sets.len() {
        return Err(Error::InvalidArgument(format!(
            "node_names length {} != raw_feature_sets length {}",
            node_names.len(),
            raw_feature_sets.len()
        )));
    }
    let num_nodes = raw_feature_sets.len();

    let deduped_rows: Vec<Vec<&str>> = raw_feature_sets
        .par_iter()
        .map(|row| {
            let mut refs: Vec<&str> = row.iter().map(String::as_str).collect();
            refs.sort_unstable();
            refs.dedup();
            refs
        })
        .collect();

    let mut df_map: AHashMap<&str, u32> = AHashMap::new();
    for row in &deduped_rows {
        for &sym in row {
            *df_map.entry(sym).or_insert(0) += 1;
        }
    }

    let mut vocab: Vec<(&str, u32)> = df_map.into_iter().collect();
    vocab.par_sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(b.0)));

    let num_entities = vocab.len();
    let mut sym_to_rarity_id: AHashMap<&str, u32> = AHashMap::with_capacity(num_entities);
    let mut entity_names = Vec::with_capacity(num_entities);
    let mut idf_weights = Vec::with_capacity(num_entities);

    let n_f64 = num_nodes as f64;
    for (new_id, (sym, df)) in vocab.into_iter().enumerate() {
        sym_to_rarity_id.insert(sym, new_id as u32);
        entity_names.push(sym.to_string());
        let w = if weighted_idf {
            (((n_f64 + 1.0) / (df as f64 + 1.0)).ln() + 0.1) as f32
        } else {
            1.0_f32
        };
        idf_weights.push(w);
    }

    let mapped_rows: Vec<Vec<u32>> = deduped_rows
        .par_iter()
        .map(|row| {
            let mut ids: Vec<u32> = row
                .iter()
                .filter_map(|sym| sym_to_rarity_id.get(sym).copied())
                .collect();
            ids.sort_unstable();
            ids
        })
        .collect();

    let total_nnz: usize = mapped_rows.iter().map(Vec::len).sum();
    let mut indptr = Vec::with_capacity(num_nodes + 1);
    let mut indices = Vec::with_capacity(total_nnz);
    indptr.push(0_i64);
    let mut offset = 0_i64;
    for row in &mapped_rows {
        offset += row.len() as i64;
        indptr.push(offset);
        indices.extend_from_slice(row);
    }

    BipartiteFeatureSet::new(
        num_nodes,
        num_entities,
        indptr,
        indices,
        idf_weights,
        Some(node_names.to_vec()),
        Some(entity_names),
    )
}

/// Encode pre-tokenized integer CSR feature sets (`indptr`, `indices`) by reordering feature IDs
/// in ascending document frequency order and computing optional IDF weights.
pub fn encode_features_csr(
    num_nodes: usize,
    raw_indptr: &[i64],
    raw_indices: &[u32],
    weighted_idf: bool,
) -> Result<BipartiteFeatureSet> {
    if raw_indptr.len() != num_nodes + 1 {
        return Err(Error::InvalidArgument(format!(
            "raw_indptr length {} != num_nodes + 1 ({})",
            raw_indptr.len(),
            num_nodes + 1
        )));
    }
    let last = *raw_indptr.last().unwrap_or(&0);
    if last < 0 || (last as usize) != raw_indices.len() {
        return Err(Error::InvalidArgument(
            "raw_indptr final offset does not match raw_indices length".into(),
        ));
    }

    let deduped_rows: Vec<Vec<u32>> = (0..num_nodes)
        .into_par_iter()
        .map(|i| {
            let s = raw_indptr[i] as usize;
            let e = raw_indptr[i + 1] as usize;
            let mut row = raw_indices[s..e].to_vec();
            row.sort_unstable();
            row.dedup();
            row
        })
        .collect();

    let mut df_map: AHashMap<u32, u32> = AHashMap::new();
    for row in &deduped_rows {
        for &eid in row {
            *df_map.entry(eid).or_insert(0) += 1;
        }
    }

    let mut vocab: Vec<(u32, u32)> = df_map.into_iter().collect();
    vocab.par_sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let num_entities = vocab.len();
    let mut id_remap: AHashMap<u32, u32> = AHashMap::with_capacity(num_entities);
    let mut idf_weights = Vec::with_capacity(num_entities);
    let n_f64 = num_nodes as f64;

    for (new_id, (orig_id, df)) in vocab.into_iter().enumerate() {
        id_remap.insert(orig_id, new_id as u32);
        let w = if weighted_idf {
            (((n_f64 + 1.0) / (df as f64 + 1.0)).ln() + 0.1) as f32
        } else {
            1.0_f32
        };
        idf_weights.push(w);
    }

    let mapped_rows: Vec<Vec<u32>> = deduped_rows
        .par_iter()
        .map(|row| {
            let mut ids: Vec<u32> = row
                .iter()
                .filter_map(|orig| id_remap.get(orig).copied())
                .collect();
            ids.sort_unstable();
            ids
        })
        .collect();

    let total_nnz: usize = mapped_rows.iter().map(Vec::len).sum();
    let mut indptr = Vec::with_capacity(num_nodes + 1);
    let mut indices = Vec::with_capacity(total_nnz);
    indptr.push(0_i64);
    let mut offset = 0_i64;
    for row in &mapped_rows {
        offset += row.len() as i64;
        indptr.push(offset);
        indices.extend_from_slice(row);
    }

    BipartiteFeatureSet::new(
        num_nodes,
        num_entities,
        indptr,
        indices,
        idf_weights,
        None,
        None,
    )
}
