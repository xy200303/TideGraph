use super::EdgeConfig;
use crate::{Error, Result};

pub(super) const STAGING_BYTES: usize = 1 << 20;

/// Upper bounds for the next admitted batch, including the rows already
/// in memory during a one-way transition to disk.
#[derive(Debug, Clone, Copy)]
pub struct EdgeDemand {
    pub full_bytes: usize,
    pub lazy_bytes: Option<usize>,
    pub scratch_bytes: usize,
}

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct Limits {
    pub rows: usize,
    pub nodes: usize,
    pub labels: usize,
    pub field: usize,
    pub page_bytes: usize,
    pub largest: usize,
}

impl Limits {
    pub(super) fn initial(opts: &EdgeConfig) -> Self {
        Self {
            nodes: opts.num_nodes_hint.unwrap_or(0),
            field: 64,
            ..Default::default()
        }
    }

    // Logical rows advance in batches for cost estimation. Doubling only the
    // input buffer keeps total reallocations logarithmic without doubling the
    // expected size of the output graph or the scratch files.
    pub(super) fn capacity(self) -> Result<usize> {
        if self.rows == 0 {
            return Ok(0);
        }
        self.rows
            .checked_next_power_of_two()
            .ok_or_else(|| Error::InvalidArgument("edge stream buffer capacity overflow".into()))
    }

    pub fn demand(
        self,
        opts: &EdgeConfig,
        temporal: bool,
        buffered_bytes: usize,
        multiline: bool,
    ) -> Result<EdgeDemand> {
        let cast = |v: u128| {
            usize::try_from(v)
                .map_err(|_| Error::InvalidArgument("edge stream import size overflow".into()))
        };
        let n = self.nodes as u128;
        let blocks = n.div_ceil(opts.chunk_nodes as u128);
        let r = self.rows as u128;
        let e = if opts.directed { r } else { 2 * r };
        let row = if temporal {
            size_of::<(u32, u32, f32, i64)>()
        } else {
            size_of::<(u32, u32, f32)>()
        } as u128;
        let raw = if temporal { 20 } else { 12 };
        // Named inputs with an explicit count may need generated decimal labels.
        let labels = self.labels as u128
            + if opts.direct_node_ids {
                0
            } else {
                10 * opts.num_nodes_hint.unwrap_or(0) as u128
            };
        let names = if opts.direct_node_ids {
            0
        } else {
            n * size_of::<String>() as u128 + labels
        };
        // The interning map releases its keys into the name array before assembly.
        let dictionary = if opts.direct_node_ids {
            0
        } else {
            192 * n + labels
        };
        let decode = self.page_bytes as u128
            + (384 << 10)
            + 5 * self.field as u128
            + dictionary
            + 32 * blocks;
        let order = e * size_of::<crate::graph::edges::EdgePosition>() as u128;
        let columns = e * if temporal { 16 } else { 8 };
        let assembly = 8 * (n + 1)
            + (order + (n * size_of::<usize>() as u128).max(columns)).max(columns + 4 * n);
        let rows = self.capacity()? as u128 * row;
        // A realloc can temporarily own both buffers. Once the new capacity
        // has been obtained, later metadata checks must not charge it twice.
        let old = if rows > buffered_bytes as u128 {
            buffered_bytes as u128
        } else {
            0
        };
        let full = (decode + rows + old)
            .max(rows + dictionary + names)
            .max(rows + names + assembly);
        // Flush a prefix once. The codec runs only after dictionary, row
        // buffers, COPY cursors and retained bucket capacities are released.
        let bucket =
            decode + STAGING_BYTES as u128 + (192 << 10) + 64 * blocks + buffered_bytes as u128;
        let encode = (8 << 20) + 64 * n.min(opts.chunk_nodes as u128) + 192 * self.largest as u128;
        let lazy = bucket
            .max(encode)
            .max(dictionary + names + STAGING_BYTES as u128 + 96 * blocks + (192 << 10));
        let scratch = e * raw + labels + 64 * n + 64 * e + blocks * 65536 + 131072;
        Ok(EdgeDemand {
            full_bytes: cast(full)?,
            lazy_bytes: if multiline { None } else { Some(cast(lazy)?) },
            scratch_bytes: cast(scratch)?,
        })
    }
}
