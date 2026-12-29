//! Graph CSV tokenizer shared by probing, resident import and disk indexing.
//! No path treats a partial record at a probe boundary as a real row.
use super::probe::{ProbeLimits, StopReason};
use super::{
    CsvEdgeOpts, find_header_index, parse_header_names, resolve_edge_columns, trim_ascii_and_bom,
    trim_ascii_bytes,
};
use crate::{Error, Result, artifact::Fingerprint};
use csv::ByteRecord;
use csv_core::{ReadRecordResult, ReaderBuilder};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

pub(super) enum Row<'a> {
    Node(&'a [u8]),
    Edge {
        src: &'a [u8],
        dst: &'a [u8],
        weight: f32,
        timestamp: Option<i64>,
    },
}

#[derive(Default)]
pub(super) struct Progress {
    pub bytes: usize,
    pub rows: usize,
    pub max_record_bytes: usize,
    pub max_fields: usize,
    pub stop: Option<StopReason>,
    pub version: Option<String>,
}

enum Columns {
    Node(usize),
    Edge {
        src: usize,
        dst: usize,
        weight: Option<usize>,
        named_weight: bool,
        time: Option<usize>,
    },
}

impl Columns {
    fn resolve(
        path: &Path,
        opts: &CsvEdgeOpts,
        nodes: bool,
        record: Option<&Fields<'_>>,
    ) -> Result<Self> {
        let mut header = ByteRecord::new();
        if let Some(fields) = record {
            for i in 0..fields.ends.len() {
                header.push_field(fields.get(i));
            }
        }
        let names = if record.is_some() {
            parse_header_names(&header, path)?
        } else {
            Vec::new()
        };
        if nodes {
            return Ok(Self::Node(match opts.node_col.as_deref() {
                Some(_) if !opts.nodes_has_header => {
                    return Err(Error::InvalidArgument(
                        "node_col requires nodes_has_header".into(),
                    ));
                }
                Some(col) => find_header_index(&names, col, path)?,
                None => 0,
            }));
        }
        let (src, dst, weight) = resolve_edge_columns(&names, path, opts)?;
        let time = match opts.timestamp_col.as_deref() {
            Some(_) if !opts.has_header => {
                return Err(Error::InvalidArgument(
                    "timestamp_col requires has_header".into(),
                ));
            }
            Some(col) => Some(find_header_index(&names, col, path)?),
            None => None,
        };
        // A named timestamp in position three supersedes positional weight inference.
        let weight = weight.filter(|idx| opts.weight_col.is_some() || Some(*idx) != time);
        if time.is_some_and(|idx| idx == src || idx == dst || Some(idx) == weight) {
            return Err(Error::InvalidArgument(
                "timestamp_col must be a distinct column".into(),
            ));
        }
        Ok(Self::Edge {
            src,
            dst,
            weight,
            named_weight: opts.weight_col.is_some(),
            time,
        })
    }

    fn parse<'a>(&self, fields: &Fields<'a>, row: usize) -> Result<Option<Row<'a>>> {
        let invalid =
            |what: &str| Error::InvalidArgument(format!("invalid {what} at CSV row {row}"));
        // Test the actual first field, even when the selected ID column is missing.
        if fields.ends.len() <= 1 && trim_ascii_and_bom(fields.get(0)).is_empty() {
            return Ok(None);
        }
        match *self {
            Self::Node(index) => {
                if index >= fields.ends.len() {
                    return Err(invalid("missing node_col field"));
                }
                let label = trim_ascii_and_bom(fields.get(index));
                if label.is_empty() {
                    return Err(invalid("empty node_col field"));
                }
                Ok(Some(Row::Node(label)))
            }
            Self::Edge {
                src,
                dst,
                weight,
                named_weight,
                time,
            } => {
                let src = trim_ascii_and_bom(fields.get(src));
                if src.is_empty() {
                    return Err(invalid("source vertex"));
                }
                let dst = trim_ascii_bytes(fields.get(dst));
                if dst.is_empty() {
                    return Err(invalid("destination vertex"));
                }
                if named_weight && weight.is_some_and(|i| i >= fields.ends.len()) {
                    return Err(invalid("missing weight_col field"));
                }
                let weight = match weight
                    .map(|i| trim_ascii_bytes(fields.get(i)))
                    .filter(|v| !v.is_empty())
                {
                    Some(raw) => {
                        fast_float2::parse::<f32, &[u8]>(raw).map_err(|_| invalid("weight"))?
                    }
                    None => 1.0,
                };
                if !weight.is_finite() {
                    return Err(invalid("weight"));
                }
                let timestamp = time
                    .map(|i| {
                        let raw = trim_ascii_bytes(fields.get(i));
                        std::str::from_utf8(raw)
                            .ok()
                            .and_then(|s| s.parse::<i64>().ok())
                            .ok_or_else(|| invalid("timestamp"))
                    })
                    .transpose()?;
                Ok(Some(Row::Edge {
                    src,
                    dst,
                    weight,
                    timestamp,
                }))
            }
        }
    }
}

struct Fields<'a> {
    data: &'a [u8],
    ends: &'a [usize],
}
impl<'a> Fields<'a> {
    fn get(&self, i: usize) -> &'a [u8] {
        let Some(&end) = self.ends.get(i) else {
            return &[];
        };
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.data[start..end]
    }
}

struct Scan<'a, F> {
    opts: &'a CsvEdgeOpts,
    limits: ProbeLimits,
    start: Instant,
    progress: Progress,
    hash: Fingerprint,
    emit: F,
}

impl<F: FnMut(Row<'_>) -> Result<()>> Scan<'_, F> {
    fn read_table(&mut self, path: &Path, nodes: bool) -> Result<()> {
        self.opts.cancellation.check()?;
        let mut file = File::open(path)?;
        let before = file.metadata()?;
        if !before.is_file() {
            return Err(Error::InvalidArgument(
                "CSV requires a replayable regular file".into(),
            ));
        }
        let mut remaining = before.len();
        self.hash.number(remaining);
        let has_header = if nodes {
            self.opts.nodes_has_header
        } else {
            self.opts.has_header
        };
        let mut columns = if has_header {
            None
        } else {
            Some(Columns::resolve(path, self.opts, nodes, None)?)
        };
        let mut reader = ReaderBuilder::new()
            .comment(Some(b'#'))
            .delimiter(if self.opts.delimiter == 0 {
                b','
            } else {
                self.opts.delimiter
            })
            .build();
        let mut input = [0u8; 32 * 1024];
        let mut pos = 0;
        let mut len = 0;
        let mut row_no = 0;
        let mut record_bytes = 0usize;
        let capacity = self.limits.max_record_bytes;
        let mut data = vec![0; capacity.min(4096)];
        let mut ends = vec![0usize; capacity.min(64)];
        let (mut used, mut count) = (0, 0);
        loop {
            if self.start.elapsed() >= self.limits.timeout {
                self.progress.stop = Some(StopReason::Time);
                return Ok(());
            }
            if self.progress.rows >= self.limits.max_rows && (pos != len || remaining > 0) {
                self.progress.stop = Some(StopReason::Rows);
                return Ok(());
            }
            if pos == len && remaining > 0 {
                self.opts.cancellation.check()?;
                let wanted = input
                    .len()
                    .min(remaining.min(usize::MAX as u64) as usize)
                    .min(self.limits.max_bytes.saturating_sub(self.progress.bytes));
                if wanted == 0 {
                    self.progress.stop = Some(StopReason::Bytes);
                    return Ok(());
                }
                file.read_exact(&mut input[..wanted])?;
                self.hash.file_bytes(&input[..wanted]);
                remaining -= wanted as u64;
                self.progress.bytes += wanted;
                pos = 0;
                len = wanted;
            }
            let (status, consumed, written, nfields) =
                reader.read_record(&input[pos..len], &mut data[used..], &mut ends[count..]);
            pos += consumed;
            used += written;
            count += nfields;
            record_bytes = record_bytes.saturating_add(consumed);
            if record_bytes > capacity {
                self.progress.stop = Some(StopReason::Record);
                return Ok(());
            }
            // Trailing comments can consume input without yielding another row.
            // Replay must admit every byte span accepted by the probe.
            self.progress.max_record_bytes = self.progress.max_record_bytes.max(record_bytes);
            match status {
                ReadRecordResult::InputEmpty => continue,
                ReadRecordResult::OutputFull if data.len() < capacity => {
                    data.resize(data.len().saturating_mul(2).min(capacity), 0);
                }
                ReadRecordResult::OutputEndsFull if ends.len() < capacity => {
                    ends.resize(ends.len().saturating_mul(2).min(capacity), 0);
                }
                ReadRecordResult::OutputFull | ReadRecordResult::OutputEndsFull => {
                    self.progress.stop = Some(StopReason::Record);
                    return Ok(());
                }
                ReadRecordResult::Record => {
                    let fields = Fields {
                        data: &data[..used],
                        ends: &ends[..count],
                    };
                    self.progress.max_fields = self.progress.max_fields.max(count);
                    row_no += 1;
                    if let Some(cols) = &columns {
                        self.progress.rows += 1;
                        if let Some(row) = cols.parse(&fields, row_no)? {
                            (self.emit)(row)?;
                        }
                    } else {
                        columns = Some(Columns::resolve(path, self.opts, nodes, Some(&fields))?);
                    }
                    (used, count, record_bytes) = (0, 0, 0);
                }
                ReadRecordResult::End => break,
            }
        }
        if columns.is_none() {
            Columns::resolve(path, self.opts, nodes, None)?;
        }
        let after = path.metadata()?;
        if before.len() != after.len() || before.modified().ok() != after.modified().ok() {
            return Err(Error::InvalidArgument(
                "CSV changed while being read".into(),
            ));
        }
        Ok(())
    }
}

pub(super) fn walk(
    path: &Path,
    opts: &CsvEdgeOpts,
    limits: ProbeLimits,
    emit: impl FnMut(Row<'_>) -> Result<()>,
) -> Result<Progress> {
    if opts.nodes_path.is_none() && opts.node_col.is_some() {
        return Err(Error::InvalidArgument("node_col requires nodes_csv".into()));
    }
    if limits.max_record_bytes == 0 {
        return Err(Error::InvalidArgument(
            "max_record_bytes must be positive".into(),
        ));
    }
    let mut scan = Scan {
        opts,
        limits,
        start: Instant::now(),
        progress: Progress::default(),
        hash: super::graph_options(opts)?,
        emit,
    };
    if let Some(nodes) = opts.nodes_path.as_deref() {
        scan.read_table(nodes, true)?;
    }
    if scan.progress.stop.is_none() {
        scan.read_table(path, false)?;
    }
    if scan.progress.stop.is_none() {
        scan.progress.version = Some(scan.hash.finish());
    }
    opts.cancellation.check()?;
    Ok(scan.progress)
}
