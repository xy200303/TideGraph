//! Reject oversized IPC metadata and data lengths before allocating a page.
//! Workers may stage validated pages while reading, but only the final
//! whole-file digest authorizes a commit.
use super::{Checkpoint, Header, KEY, Page, VERSION, batch, invalid};
use arrow_array::Float32Array;
use arrow_buffer::Buffer;
use arrow_ipc::{reader::read_footer_length, root_as_footer};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};
use tg_core::{Result, artifact::check_entry};

fn bad() -> tg_core::Error {
    invalid("invalid checkpoint IPC layout")
}

fn read_footer(file: &mut File, limit: usize) -> Result<(u64, Vec<u8>)> {
    let mut trailer = [0; 10];
    let end = file.seek(SeekFrom::End(-10))?;
    file.read_exact(&mut trailer)?;
    let len = read_footer_length(trailer)?;
    let start = end.checked_sub(len as u64).ok_or_else(bad)?;
    if len > limit || start < 8 {
        return Err(bad());
    }
    file.seek(SeekFrom::Start(start))?;
    let mut bytes = vec![0; len];
    file.read_exact(&mut bytes)?;
    Ok((start, bytes))
}

impl Checkpoint {
    pub(in crate::ops::rank) fn load(
        &self,
        max_iters: u32,
        mut stage: impl FnMut(u32, Page, Float32Array) -> Result<()>,
    ) -> Result<Option<u32>> {
        let path = self.work.path().join("scores.arrow");
        if !path.try_exists()? {
            return Ok(None);
        }
        check_entry(&path, false)?;
        let mut file = File::open(path)?;
        if file.metadata()?.len() > self.file_bytes() as u64 {
            return Err(bad());
        }
        let _quota = crate::memory::reserve(self.workspace_bytes())?;
        let mut magic = [0; 6];
        file.read_exact(&mut magic)?;
        if &magic != b"ARROW1" {
            return Err(bad());
        }
        let (limit, footer_data) = read_footer(&mut file, self.footer_bytes())?;
        let footer = root_as_footer(&footer_data).map_err(|_| bad())?;
        let blocks = footer
            .recordBatches()
            .filter(|b| b.len() == self.pages)
            .ok_or_else(bad)?;
        let metadata = footer
            .custom_metadata()
            .filter(|m| m.len() == 1)
            .ok_or_else(bad)?;
        let entry = metadata.get(0);
        let text = entry
            .value()
            .filter(|_| entry.key() == Some(KEY))
            .ok_or_else(bad)?;
        let header: Header = serde_json::from_str(text)?;
        batch::validate_schema(footer.schema().ok_or_else(bad)?)?;
        if footer.dictionaries().is_some_and(|d| !d.is_empty()) {
            return Err(bad());
        }
        if header.version != VERSION
            || header.identity != self.identity
            || header.round == 0
            || header.rows != self.rows
            || header.world != self.world
        {
            return Err(invalid("wrong checkpoint identity or generation"));
        }
        let mut hash = self.digest(header.round);
        let mut previous = 8;
        for (page, block) in self.layout().zip(blocks) {
            let pos = u64::try_from(block.offset()).map_err(|_| bad())?;
            let meta = usize::try_from(block.metaDataLength()).map_err(|_| bad())?;
            let body = usize::try_from(block.bodyLength()).map_err(|_| bad())?;
            let size = meta.checked_add(body).ok_or_else(bad)?;
            if meta < 8 || size > batch::max_encoded_bytes(page.rows) || pos < previous {
                return Err(bad());
            }
            previous = pos
                .checked_add(size as u64)
                .filter(|&end| end <= limit)
                .ok_or_else(bad)?;
            file.seek(SeekFrom::Start(pos))?;
            let mut payload = vec![0; size];
            file.read_exact(&mut payload)?;
            let values = batch::decode_record(Buffer::from(payload), Some((meta, page.rows)))?;
            page.append(&mut hash, &values)?;
            if header.round < max_iters {
                stage(header.round, page, values)?;
            }
        }
        if hash.finish() != header.digest {
            return Err(invalid("checkpoint checksum mismatch"));
        }
        Ok((header.round < max_iters).then_some(header.round))
    }
}
