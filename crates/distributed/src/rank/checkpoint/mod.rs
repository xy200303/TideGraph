//! A standard Arrow file with one score batch per owner page. Only a fully
//! written and synced file replaces the prior generation. Restore consumers
//! must keep pages private until load returns the verified generation.
mod reader;
use arrow_array::{Array, Float32Array, RecordBatch};
use arrow_ipc::writer::FileWriter;
use serde::{Deserialize, Serialize};
use std::{fs, path::Path, sync::Arc};
use tg_core::{
    Headroom, Resource, Result,
    artifact::{Fingerprint, WorkDir, check_entry, staging_dir, sync_directory},
    process_budget,
};

use super::{VERSION, batch, invalid};

const KEY: &str = "tg.pull.checkpoint";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    version: u16,
    identity: String,
    round: u32,
    rows: usize,
    world: usize,
    digest: String,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Page {
    pub rank: usize,
    pub index: usize,
    pub rows: usize,
}

impl Page {
    fn append(self, hash: &mut Fingerprint, array: &Float32Array) -> Result<()> {
        if array.len() != self.rows
            || array.null_count() != 0
            || array.values().iter().any(|x| !x.is_finite())
        {
            return Err(invalid("invalid checkpoint page"));
        }
        hash.number(self.rank as u64);
        hash.number(self.index as u64);
        hash.bytes(bytemuck::cast_slice(array.values()));
        Ok(())
    }
}

pub(super) struct Checkpoint {
    work: WorkDir,
    identity: String,
    rows: usize,
    world: usize,
    pages: usize,
}

impl Checkpoint {
    pub(super) fn new(root: &Path, identity: String, rows: usize, world: usize) -> Result<Self> {
        if rows == 0 || world == 0 || rows > u32::MAX as usize || world > u32::MAX as usize {
            return Err(invalid("invalid checkpoint domain"));
        }
        let width = rows.div_ceil(world);
        let full = rows / width;
        let tail = rows % width;
        let pages = full * width.div_ceil(batch::PAGE_ROWS)
            + tail.div_ceil(batch::PAGE_ROWS)
            + (world - rows.div_ceil(width));
        Ok(Self {
            work: WorkDir::acquire(root, &identity)?,
            identity,
            rows,
            world,
            pages,
        })
    }

    pub(super) fn page_count(&self) -> u64 {
        self.pages as u64
    }

    fn layout(&self) -> impl Iterator<Item = Page> {
        let width = self.rows.div_ceil(self.world);
        (0..self.world).flat_map(move |rank| {
            let rows = width.min(self.rows.saturating_sub(rank.saturating_mul(width)));
            (0..rows.div_ceil(batch::PAGE_ROWS).max(1)).map(move |index| Page {
                rank,
                index,
                rows: batch::PAGE_ROWS.min(rows - index * batch::PAGE_ROWS),
            })
        })
    }

    fn digest(&self, round: u32) -> Fingerprint {
        let mut h = Fingerprint::new("tg/pull-checkpoint/v3");
        h.bytes(self.identity.as_bytes());
        h.number(u64::from(round));
        h.number(self.rows as u64);
        h.number(self.world as u64);
        h
    }

    // Fixed-width scores and bitmap plus per-batch alignment, IPC block
    // descriptors and a bounded manifest. No single-frame cap on this file.
    fn file_bytes(&self) -> usize {
        self.rows
            .saturating_mul(4)
            .saturating_add(self.rows.div_ceil(8))
            .saturating_add(self.pages.saturating_mul(1024))
            .saturating_add(65536)
    }

    fn footer_bytes(&self) -> usize {
        self.pages.saturating_mul(32).saturating_add(65536)
    }

    fn workspace_bytes(&self) -> usize {
        let rows = self.rows.div_ceil(self.world).min(batch::PAGE_ROWS);
        // Account for reader alignment or writer buffer, plus block descriptors.
        batch::max_encoded_bytes(rows)
            .saturating_mul(2)
            .saturating_add(self.footer_bytes().saturating_mul(4))
    }

    pub(super) fn save(
        &self,
        round: u32,
        mut read: impl FnMut(Page) -> Result<Float32Array>,
    ) -> Result<()> {
        if round == 0 {
            return Err(invalid("zero checkpoint generation"));
        }
        let root = self.work.path();
        let path = root.join("scores.arrow");
        if path.try_exists()? {
            check_entry(&path, false)?;
        }
        let _quota = process_budget().reserve_measured(
            &[
                (Resource::Host, self.workspace_bytes()),
                (Resource::Scratch(0), self.file_bytes()),
            ],
            || {
                let live = Headroom::local(Some(root));
                [
                    (Resource::Host, live.default_host_bytes().unwrap_or(0)),
                    (Resource::Scratch(0), live.scratch_bytes.unwrap_or(0)),
                ]
            },
        )?;
        let stage = staging_dir(root)?;
        let temp = stage.join("scores.arrow");
        let result = (|| {
            let mut file = fs::File::create_new(&temp)?;
            let mut hash = self.digest(round);
            let schema = batch::schema();
            let mut writer = FileWriter::try_new(&mut file, &schema)?;
            for page in self.layout() {
                let array = read(page)?;
                page.append(&mut hash, &array)?;
                let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(array)])?;
                writer.write(&batch)?;
            }
            let header = Header {
                version: VERSION,
                identity: self.identity.clone(),
                round,
                rows: self.rows,
                world: self.world,
                digest: hash.finish(),
            };
            writer.write_metadata(KEY, serde_json::to_string(&header)?);
            writer.finish()?;
            drop(writer);
            if file.metadata()?.len() > self.file_bytes() as u64 {
                return Err(invalid("checkpoint writer exceeded disk allowance"));
            }
            file.sync_all()?;
            drop(file);
            fs::rename(&temp, &path)?;
            sync_directory(root)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        let _ = fs::remove_dir(&stage);
        result
    }

    pub(super) fn clear(&self) -> Result<()> {
        let path = self.work.path().join("scores.arrow");
        if path.try_exists()? {
            check_entry(&path, false)?;
            fs::remove_file(path)?;
            sync_directory(self.work.path())?;
        }
        Ok(())
    }
}
