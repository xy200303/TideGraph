//! Process-private spill storage. File contents are never a source of sizes,
//! paths or column types. Each immutable extent is checksummed on both paths.
use super::{SpillBlock, mismatch};
use crate::{
    Error, Headroom, Reservation, Resource, ResourceBudget, Result,
    artifact::{Fingerprint, ScratchFile},
};
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

const DISK: Resource = Resource::Scratch(0);

#[derive(Clone, Copy)]
pub(super) struct Region {
    start: u64,
    digest: [u8; 32],
}

pub(super) struct Backing {
    file: Option<ScratchFile>,
    root: PathBuf,
    end: u64,
    quota: Reservation,
}

struct Transfer<'a> {
    file: &'a mut File,
    remaining: usize,
    hash: Fingerprint,
}

impl<'a> Transfer<'a> {
    fn new(file: &'a mut File, start: u64, bytes: usize) -> Result<Self> {
        file.seek(SeekFrom::Start(start))?;
        let mut hash = Fingerprint::new("tg/scratch/immutable/v1");
        hash.number(start);
        hash.number(bytes as u64);
        Ok(Self {
            file,
            remaining: bytes,
            hash,
        })
    }

    fn finish(self) -> Result<[u8; 32]> {
        if self.remaining != 0 {
            return Err(mismatch());
        }
        Ok(self.hash.finish_bytes())
    }
}

impl Write for Transfer<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.remaining {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "oversized scratch block",
            ));
        }
        let n = self.file.write(bytes)?;
        self.hash.file_bytes(&bytes[..n]);
        self.remaining -= n;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl Read for Transfer<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let len = bytes.len().min(self.remaining);
        let n = self.file.read(&mut bytes[..len])?;
        self.hash.file_bytes(&bytes[..n]);
        self.remaining -= n;
        Ok(n)
    }
}

impl Backing {
    pub(super) fn new(root: &Path, budget: &Arc<ResourceBudget>) -> Result<Self> {
        Ok(Self {
            file: None,
            root: root.to_owned(),
            end: 0,
            quota: budget.reserve(&[])?,
        })
    }

    pub(super) fn save<T: SpillBlock>(&mut self, block: &T) -> Result<Region> {
        let size = block.bytes();
        let end = self.end.checked_add(size as u64).ok_or_else(mismatch)?;
        let start = self.end;
        self.quota.grow_measured(&[(DISK, size)], || {
            [(
                DISK,
                Headroom::local(Some(&self.root)).scratch_bytes.unwrap_or(0),
            )]
        })?;
        let result = (|| {
            if self.file.is_none() {
                self.file = Some(ScratchFile::create(&self.root)?);
            }
            let file = &mut self.file.as_mut().ok_or_else(mismatch)?.file;
            let mut stream = Transfer::new(file, start, size)?;
            block.write(&mut stream)?;
            stream.finish()
        })();
        match result {
            Ok(digest) => {
                self.end = end;
                Ok(Region { start, digest })
            }
            Err(error) => {
                if let Some(scratch) = &mut self.file {
                    scratch.file.set_len(start)?;
                }
                drop(self.quota.split(DISK, size)?);
                Err(error)
            }
        }
    }

    pub(super) fn load<T: SpillBlock>(
        &mut self,
        region: Region,
        layout: T::Layout,
        bytes: usize,
    ) -> Result<T> {
        let file = &mut self.file.as_mut().ok_or_else(mismatch)?.file;
        let mut stream = Transfer::new(file, region.start, bytes)?;
        let block = T::read(layout, &mut stream)?;
        if stream.finish()? != region.digest || block.bytes() != bytes {
            return Err(Error::InvalidArgument(
                "scratch block checksum mismatch".into(),
            ));
        }
        Ok(block)
    }
}
