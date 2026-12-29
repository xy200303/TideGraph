//! Flight pages end on a compute tile boundary, except for the last page.
//! Split once at installation. An anchor and its matching candidate then
//! share exactly the same owned tile, even when the two page sizes differ.
use super::Tile;
use tg_core::{EntityTileShard, Result, VectorTileShard};

pub(super) fn features(
    page: EntityTileShard,
    tile_nodes: usize,
    mut consume: impl FnMut(EntityTileShard) -> Result<()>,
) -> Result<()> {
    if page.num_nodes <= tile_nodes {
        return consume(page);
    }
    for first in (0..page.num_nodes).step_by(tile_nodes) {
        let end = (first + tile_nodes).min(page.num_nodes);
        let base = page.indptr[first];
        consume(EntityTileShard {
            start_node_id: page.start_node_id + first as u32,
            num_nodes: end - first,
            num_entities: page.num_entities,
            indptr: page.indptr[first..=end].iter().map(|v| v - base).collect(),
            indices: page.indices[base as usize..page.indptr[end] as usize].to_vec(),
            degrees: page.degrees[first..end].to_vec(),
            node_weight_sums: page.node_weight_sums[first..end].to_vec(),
        })?;
    }
    Ok(())
}

pub(super) fn vectors(page: VectorTileShard, tile_nodes: usize, tiles: &mut Vec<Tile>) {
    if page.num_nodes <= tile_nodes {
        tiles.push(Tile::Dense(page));
        return;
    }
    for first in (0..page.num_nodes).step_by(tile_nodes) {
        let end = (first + tile_nodes).min(page.num_nodes);
        tiles.push(Tile::Dense(VectorTileShard {
            start_node_id: page.start_node_id + first as u32,
            num_nodes: end - first,
            dim: page.dim,
            normalized_data: page.normalized_data[first * page.dim..end * page.dim].to_vec(),
            is_zero_vec: page.is_zero_vec[first..end].to_vec(),
        }));
    }
}
