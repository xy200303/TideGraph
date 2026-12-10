//! Parallel IDF frequency counter and rarity-ascending entity encoder.

use ahash::AHashMap;
use rayon::prelude::*;

use crate::error::{Result, TideGraphError};
use crate::graph::BipartiteEntitySets;

/// Encode raw string entity sets (e.g. patent IDs and extracted gene/target symbol lists)
/// into a compact [`BipartiteEntitySets`] sorted by ascending document frequency.
///
/// Sorting entities from rarest (`0`) to most frequent (`M - 1`) places super-hub genes
/// (such as `TP53` or `EGFR`) at the tail of every row, allowing prefix filters to bypass them.
pub fn encode_idf_rarity_strings(
    node_names: &[String],
    raw_entity_sets: &[Vec<String>],
    weighted_idf: bool,
) -> Result<BipartiteEntitySets> {
    if node_names.len() != raw_entity_sets.len() {
        return Err(TideGraphError::InvalidArgument(format!(
            "node_names length {} != raw_entity_sets length {}",
            node_names.len(),
            raw_entity_sets.len()
        )));
    }
    let num_nodes = raw_entity_sets.len();

    // Step 1: Deduplicate each node's entities in parallel so document frequency counts unique patents.
    let deduped_rows: Vec<Vec<&str>> = raw_entity_sets
        .par_iter()
        .map(|row| {
            let mut refs: Vec<&str> = row.iter().map(String::as_str).collect();
            refs.sort_unstable();
            refs.dedup();
            refs
        })
        .collect();

    // Step 2: Count global document frequency df(e).
    let mut df_map: AHashMap<&str, u32> = AHashMap::new();
    for row in &deduped_rows {
        for &sym in row {
            let counter = df_map.entry(sym).or_insert(0);
            *counter += 1;
        }
    }

    // Step 3: Sort unique entities by (df ascending, lexical name ascending) for deterministic IDs.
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
            // Smooth positive IDF weight: rare targets receive high weight, ubiquitous hubs near 0.1.
            (((n_f64 + 1.0) / (df as f64 + 1.0)).ln() + 0.1) as f32
        } else {
            1.0_f32
        };
        idf_weights.push(w);
    }

    // Step 4: Map each node's deduplicated strings to sorted rarity IDs in parallel.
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

    // Step 5: Flatten into contiguous CSR indptr and indices.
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

    BipartiteEntitySets::new(
        num_nodes,
        num_entities,
        indptr,
        indices,
        idf_weights,
        Some(node_names.to_vec()),
        Some(entity_names),
    )
}

/// Encode pre-tokenized integer CSR entity sets (`indptr`, `indices`) by reordering entity IDs
/// in ascending document frequency order and computing IDF weights.
pub fn encode_idf_rarity_csr(
    num_nodes: usize,
    raw_indptr: &[i64],
    raw_indices: &[u32],
    weighted_idf: bool,
) -> Result<BipartiteEntitySets> {
    if raw_indptr.len() != num_nodes + 1 {
        return Err(TideGraphError::InvalidArgument(format!(
            "raw_indptr length {} != num_nodes + 1 ({})",
            raw_indptr.len(),
            num_nodes + 1
        )));
    }
    let last = *raw_indptr.last().unwrap_or(&0);
    if last < 0 || (last as usize) != raw_indices.len() {
        return Err(TideGraphError::InvalidArgument(
            "raw_indptr final offset does not match raw_indices length".into(),
        ));
    }

    // Parallel per-row deduplication.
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

    BipartiteEntitySets::new(
        num_nodes,
        num_entities,
        indptr,
        indices,
        idf_weights,
        None,
        None,
    )
}
