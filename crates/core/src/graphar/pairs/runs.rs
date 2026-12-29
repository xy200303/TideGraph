//! Reverse choices may arrive from unrelated source partitions. Use fixed
//! length sorted runs in one file per pass. Each cursor owns its file offset.
//! At most FAN_IN input buffers and one output buffer are live per pass.
use super::{
    Bucket, CancellationToken, Choice, Fingerprint, GROUP, RECORD_BYTES, Result, check_entry, hash,
    invalid,
};
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const FAN_IN: usize = 8;

struct Run {
    first: usize,
    count: usize,
    digest: [u8; 32],
}

fn byte_len(count: usize) -> Result<u64> {
    count
        .checked_mul(RECORD_BYTES)
        .ok_or_else(invalid)
        .map(|v| v as u64)
}

pub(super) struct Cursor {
    reader: BufReader<File>,
    remaining: usize,
    digest: Fingerprint,
    expected: [u8; 32],
}

impl Cursor {
    fn open(path: &Path, run: &Run, total: usize) -> Result<Self> {
        check_entry(path, false)?;
        let mut file = File::open(path)?;
        if file.metadata()?.len() != byte_len(total)? {
            return Err(invalid());
        }
        if run.first != 0 {
            file.seek(SeekFrom::Start(byte_len(run.first)?))?;
        }
        Ok(Self {
            reader: BufReader::new(file),
            remaining: run.count,
            digest: hash(),
            expected: run.digest,
        })
    }

    pub(super) fn bucket(path: &Path, bucket: Bucket) -> Result<Option<Self>> {
        if bucket.count == 0 {
            return Ok(None);
        }
        let run = Run {
            first: 0,
            count: bucket.count,
            digest: bucket.digest.finish_bytes(),
        };
        Self::open(path, &run, run.count).map(Some)
    }

    pub(super) fn next(&mut self) -> Result<Option<Choice>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        let mut raw = [0u8; RECORD_BYTES];
        self.reader.read_exact(&mut raw)?;
        self.digest.file_bytes(&raw);
        self.remaining -= 1;
        if self.remaining == 0 && self.digest.clone().finish_bytes() != self.expected {
            return Err(invalid());
        }
        let ([u, v, w], []) = raw.as_chunks::<4>() else {
            return Err(invalid());
        };
        Ok(Some((
            u32::from_le_bytes(*u),
            u32::from_le_bytes(*v),
            f32::from_le_bytes(*w),
        )))
    }

    pub(super) fn fill(
        &mut self,
        entries: &mut Vec<Choice>,
        cancel: &CancellationToken,
    ) -> Result<()> {
        entries.clear();
        let n = self.remaining.min(GROUP);
        entries.try_reserve_exact(n).map_err(|_| invalid())?;
        for i in 0..n {
            if i.is_multiple_of(4096) {
                cancel.check()?;
            }
            entries.push(self.next()?.ok_or_else(invalid)?);
        }
        Ok(())
    }
}

type Head = Reverse<(u32, u32, usize, u32)>;

pub(super) struct Merge {
    inputs: Vec<Cursor>,
    heap: BinaryHeap<Head>,
}

impl Merge {
    fn open(path: &Path, runs: &[Run], total: usize) -> Result<Self> {
        let mut merge = Self {
            inputs: Vec::with_capacity(runs.len()),
            heap: BinaryHeap::with_capacity(runs.len()),
        };
        for (i, run) in runs.iter().enumerate() {
            merge.inputs.push(Cursor::open(path, run, total)?);
            merge.advance(i)?;
        }
        Ok(merge)
    }

    fn advance(&mut self, i: usize) -> Result<()> {
        if let Some((u, v, w)) = self.inputs[i].next()? {
            self.heap.push(Reverse((u, v, i, w.to_bits())));
        }
        Ok(())
    }

    pub(super) fn next(&mut self) -> Result<Option<Choice>> {
        let Some(Reverse((u, v, i, w))) = self.heap.pop() else {
            return Ok(None);
        };
        self.advance(i)?;
        Ok(Some((u, v, f32::from_bits(w))))
    }
}

struct Pass {
    file: BufWriter<File>,
    written: usize,
    runs: Vec<Run>,
}

impl Pass {
    fn create(path: &Path, count: usize) -> Result<Self> {
        let mut runs = Vec::new();
        runs.try_reserve_exact(count).map_err(|_| invalid())?;
        Ok(Self {
            file: BufWriter::new(File::create_new(path)?),
            written: 0,
            runs,
        })
    }

    fn append(
        &mut self,
        mut next: impl FnMut() -> Result<Option<Choice>>,
        cancel: &CancellationToken,
    ) -> Result<()> {
        let first = self.written;
        let mut h = hash();
        let mut raw = [0u8; RECORD_BYTES];
        while let Some((u, v, w)) = next()? {
            if self.written.is_multiple_of(4096) {
                cancel.check()?;
            }
            raw[..4].copy_from_slice(&u.to_le_bytes());
            raw[4..8].copy_from_slice(&v.to_le_bytes());
            raw[8..].copy_from_slice(&w.to_le_bytes());
            self.file.write_all(&raw)?;
            h.file_bytes(&raw);
            self.written += 1;
        }
        self.runs.push(Run {
            first,
            count: self.written - first,
            digest: h.finish_bytes(),
        });
        Ok(())
    }

    fn finish(mut self, expected: usize) -> Result<Vec<Run>> {
        if self.written != expected {
            return Err(invalid());
        }
        self.file.flush()?;
        Ok(self.runs)
    }
}

/// Replace the consumed private input on each pass. Final merge goes directly
/// into the pairing step, avoiding an extra read and write of all entries.
pub(super) fn sort(
    path: &Path,
    mut input: Cursor,
    cancel: &CancellationToken,
) -> Result<(PathBuf, Merge)> {
    let total = input.remaining;
    let mut src = path.to_owned();
    let mut dst = path.with_extension("runs");
    let mut pass = Pass::create(&dst, total.div_ceil(GROUP))?;
    let mut page = Vec::new();
    while input.remaining != 0 {
        input.fill(&mut page, cancel)?;
        page.sort_unstable_by_key(|&(u, v, _)| (u, v));
        let mut entries = page.drain(..);
        pass.append(|| Ok(entries.next()), cancel)?;
    }
    drop(page);
    drop(input);
    let mut runs = pass.finish(total)?;
    fs::remove_file(&src)?;
    std::mem::swap(&mut src, &mut dst);
    while runs.len() > FAN_IN {
        cancel.check()?;
        let mut pass = Pass::create(&dst, runs.len().div_ceil(FAN_IN))?;
        for group in runs.chunks(FAN_IN) {
            let mut merge = Merge::open(&src, group, total)?;
            pass.append(|| merge.next(), cancel)?;
        }
        runs = pass.finish(total)?;
        fs::remove_file(&src)?;
        std::mem::swap(&mut src, &mut dst);
    }
    let merge = Merge::open(&src, &runs, total)?;
    Ok((src, merge))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    #[test]
    fn sorted_run_checks_final_record_and_honors_cancellation() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("tg-run-check-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let path = dir.join("private");
        let token = CancellationToken::default();
        let mut pass = Pass::create(&path, 2)?;
        let mut first = [(0, 1, 0.25), (0, 3, 0.25)].into_iter();
        let mut second = [(0, 2, 0.5), (0, 4, 0.5)].into_iter();
        pass.append(|| Ok(first.next()), &token)?;
        pass.append(|| Ok(second.next()), &token)?;
        let runs = pass.finish(4)?;
        let mut file = fs::OpenOptions::new().write(true).open(&path)?;
        file.seek(SeekFrom::End(-4))?;
        file.write_all(&0.75f32.to_le_bytes())?;
        drop(file);
        let mut merged = Merge::open(&path, &runs, 4)?;
        assert_eq!(merged.next()?, Some((0, 1, 0.25)));
        assert!(
            matches!(merged.next(),Err(Error::InvalidArgument(msg)) if msg.contains("corrupt"))
        );
        drop(merged);
        let mut input = Cursor::open(&path, &runs[0], 4)?;
        token.cancel();
        assert!(matches!(
            input.fill(&mut Vec::new(), &token),
            Err(Error::Cancelled)
        ));
        drop(input);
        fs::remove_file(path)?;
        fs::remove_dir(dir)?;
        Ok(())
    }
}
