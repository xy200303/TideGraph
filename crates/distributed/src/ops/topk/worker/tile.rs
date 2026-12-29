//! The private scratch file contains prepared native arrays. The worker never
//! sends these bytes or reuses them after the job. Signatures are computed
//! once, including when a candidate is read back for many anchors.
use super::{DophSignatureShard, EntityTileShard, VectorTileShard, capacity, invalid};
use std::io::{Read, Write};
use tg_backend::SIG_WORDS;
use tg_core::{Result, workspace::SpillBlock};

pub(super) enum Tile {
    Exact(EntityTileShard),
    Signatures(DophSignatureShard),
    Dense(VectorTileShard),
}

#[derive(Clone, Copy)]
pub(super) enum Shape {
    Exact { width: usize, entries: usize },
    Signatures,
    Dense { dim: usize },
}

fn values<T: Default + Copy + bytemuck::Pod>(src: &mut impl Read, count: usize) -> Result<Vec<T>> {
    let mut out = capacity(count)?;
    out.resize(count, T::default());
    src.read_exact(bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}

fn flags(src: &mut impl Read, count: usize) -> Result<Vec<bool>> {
    let mut out = capacity(count)?;
    let mut buf = [0u8; 4096];
    while out.len() < count {
        let n = buf.len().min(count - out.len());
        src.read_exact(&mut buf[..n])?;
        if buf[..n].iter().any(|&v| v > 1) {
            return Err(invalid("bad scratch flags"));
        }
        out.extend(buf[..n].iter().map(|&v| v != 0));
    }
    Ok(out)
}

impl SpillBlock for Tile {
    type Layout = (u32, usize, Shape);

    fn layout(&self) -> Self::Layout {
        match self {
            Self::Exact(t) => (
                t.start_node_id,
                t.num_nodes,
                Shape::Exact {
                    width: t.num_entities,
                    entries: t.indices.len(),
                },
            ),
            Self::Signatures(t) => (t.start_node_id, t.num_nodes, Shape::Signatures),
            Self::Dense(t) => (t.start_node_id, t.num_nodes, Shape::Dense { dim: t.dim }),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Exact(t) => {
                size_of_val(t.indptr.as_slice())
                    + size_of_val(t.indices.as_slice())
                    + size_of_val(t.node_weight_sums.as_slice())
                    + size_of_val(t.degrees.as_slice())
            }
            Self::Signatures(t) => size_of_val(t.signatures.as_slice()) + t.is_empty_node.len(),
            Self::Dense(t) => size_of_val(t.normalized_data.as_slice()) + t.is_zero_vec.len(),
        }
    }

    fn write(&self, dst: &mut impl Write) -> Result<()> {
        use bytemuck::cast_slice;
        match self {
            Self::Exact(t) => {
                dst.write_all(cast_slice(&t.indptr))?;
                dst.write_all(cast_slice(&t.indices))?;
                dst.write_all(cast_slice(&t.node_weight_sums))?;
                dst.write_all(cast_slice(&t.degrees))?;
            }
            Self::Signatures(t) => {
                dst.write_all(cast_slice(&t.signatures))?;
                dst.write_all(cast_slice(&t.is_empty_node))?;
            }
            Self::Dense(t) => {
                dst.write_all(cast_slice(&t.normalized_data))?;
                dst.write_all(cast_slice(&t.is_zero_vec))?;
            }
        }
        Ok(())
    }

    fn read((start_node_id, num_nodes, shape): Self::Layout, src: &mut impl Read) -> Result<Self> {
        Ok(match shape {
            Shape::Exact { width, entries } => Self::Exact(EntityTileShard {
                start_node_id,
                num_nodes,
                num_entities: width,
                indptr: values(src, num_nodes + 1)?,
                indices: values(src, entries)?,
                node_weight_sums: values(src, num_nodes)?,
                degrees: values(src, num_nodes)?,
            }),
            Shape::Signatures => Self::Signatures(DophSignatureShard {
                start_node_id,
                num_nodes,
                signatures: values(src, num_nodes * SIG_WORDS)?,
                is_empty_node: flags(src, num_nodes)?,
            }),
            Shape::Dense { dim } => Self::Dense(VectorTileShard {
                start_node_id,
                num_nodes,
                dim,
                normalized_data: values(src, num_nodes * dim)?,
                is_zero_vec: flags(src, num_nodes)?,
            }),
        })
    }
}
