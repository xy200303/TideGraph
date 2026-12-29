//! Local, temporary storage. Host-native scalar arrays are never published or
//! sent over the wire. Verify the payload and permutation before each use.
use super::{
    Error, Inputs, NodeFeatureTable, Result, RuleColumn, RulePageStats, ScratchFile, TopKPlan,
    invalid,
};
use std::io::{Read, Seek, SeekFrom, Write};
use tg_core::{CancellationToken, artifact::Fingerprint};

pub(super) struct Pages {
    pub table: NodeFeatureTable,
    pub order: Vec<u32>,
    pub tile_nodes: usize,
    nodes: usize,
    stride: usize,
    scratch: ScratchFile,
}

fn allocate<T>(column: &mut Vec<T>, len: usize) -> Result<()> {
    column
        .try_reserve_exact(len)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    if column.capacity() != len {
        return Err(Error::Internal("unexpected rule page capacity".into()));
    }
    Ok(())
}

impl Pages {
    pub fn new(
        mut table: NodeFeatureTable,
        scratch: ScratchFile,
        plan: &TopKPlan,
        row_bytes: usize,
    ) -> Result<Self> {
        let rows = plan.num_nodes.min(plan.tile_nodes);
        let pair = rows.checked_mul(2).ok_or_else(invalid)?;
        for (_, values) in &mut table.i64_cols {
            allocate(values, pair)?;
        }
        for (_, values) in &mut table.f32_cols {
            allocate(values, pair)?;
        }
        let mut order = Vec::new();
        allocate(&mut order, rows)?;
        Ok(Self {
            table,
            order,
            tile_nodes: plan.tile_nodes,
            nodes: plan.num_nodes,
            stride: row_bytes + size_of::<u32>(),
            scratch,
        })
    }

    pub fn stats(&self) -> Result<RulePageStats> {
        let input_peak_bytes = self
            .table
            .i64_cols
            .iter()
            .map(|(_, c)| c.capacity() * size_of::<i64>())
            .sum::<usize>()
            + self
                .table
                .f32_cols
                .iter()
                .map(|(_, c)| c.capacity() * size_of::<f32>())
                .sum::<usize>();
        Ok(RulePageStats {
            staged_bytes: usize::try_from(self.scratch.file.metadata()?.len())
                .map_err(|_| invalid())?,
            input_peak_bytes,
            index_peak_bytes: self.order.capacity() * size_of::<u32>(),
            ..Default::default()
        })
    }

    fn resize(&mut self, start: usize, base: usize) -> Result<usize> {
        let count = self
            .nodes
            .checked_sub(start)
            .ok_or_else(invalid)?
            .min(self.tile_nodes);
        let end = base.checked_add(count).ok_or_else(invalid)?;
        if count == 0 || base > self.tile_nodes {
            return Err(invalid());
        }
        self.table.num_nodes = end;
        self.order.resize(count, 0);
        for (_, values) in &mut self.table.i64_cols {
            values.resize(end, 0);
        }
        for (_, values) in &mut self.table.f32_cols {
            values.resize(end, 0.);
        }
        Ok(count)
    }

    pub fn fill(
        &mut self,
        block: usize,
        columns: &[RuleColumn<'_>],
        cancel: &CancellationToken,
    ) -> Result<()> {
        let start = block * self.tile_nodes;
        let count = self.resize(start, 0)?;
        let mut integers = self.table.i64_cols.iter_mut();
        let mut floats = self.table.f32_cols.iter_mut();
        for &col in columns {
            cancel.check()?;
            let len = match col {
                RuleColumn::I64(_, read) => {
                    read(start, &mut integers.next().ok_or_else(invalid)?.1)?
                }
                RuleColumn::F32(_, read) => read(start, &mut floats.next().ok_or_else(invalid)?.1)?,
            };
            if len != count {
                return Err(Error::InvalidArgument(
                    "short rule column or invalid element count".into(),
                ));
            }
        }
        cancel.check()?;
        Ok(())
    }

    fn transfer(&mut self, block: usize, base: usize, write: bool) -> Result<String> {
        let mut digest = Fingerprint::new("tg/indexed-rule-block/v1");
        digest.number(block as u64);
        digest.number(self.order.len() as u64);
        let file = &mut self.scratch.file;
        let mut transfer = |bytes: &mut [u8]| -> Result<()> {
            if write {
                file.write_all(bytes)?;
            } else {
                file.read_exact(bytes)?;
            }
            digest.bytes(bytes);
            Ok(())
        };
        for (_, values) in &mut self.table.i64_cols {
            transfer(bytemuck::cast_slice_mut(&mut values[base..]))?;
        }
        for (_, values) in &mut self.table.f32_cols {
            transfer(bytemuck::cast_slice_mut(&mut values[base..]))?;
        }
        transfer(bytemuck::cast_slice_mut(&mut self.order))?;
        Ok(digest.finish())
    }

    pub fn persist(&mut self, block: usize) -> Result<String> {
        self.transfer(block, 0, true)
    }

    pub fn load(&mut self, inputs: &Inputs, block: usize, base: usize) -> Result<()> {
        let start = block * self.tile_nodes;
        self.resize(start, base)?;
        let position = start.checked_mul(self.stride).ok_or_else(invalid)?;
        self.scratch.file.seek(SeekFrom::Start(position as u64))?;
        let digest = self.transfer(block, base, false)?;
        inputs.verify_digest(block, &digest)
    }
}
