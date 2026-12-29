use super::{FeatureFormat, FeatureLoadOpts};
use crate::{
    Error, Result,
    csv_stream::{find_header_index, parse_header_names, trim_ascii_and_bom},
};
use arrow_array::{Array, ListArray, StringArray};
use arrow_schema::DataType;
use csv::{ByteRecord, ReaderBuilder};
use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};
use std::{fs::File, path::Path};

fn resolve_feature_columns(
    rdr: &mut csv::Reader<File>,
    path: &Path,
    opts: &FeatureLoadOpts,
) -> Result<(usize, usize)> {
    let any_named = opts.node_col.is_some() || opts.features_col.is_some();
    if !opts.has_header {
        if any_named {
            return Err(Error::InvalidArgument(
                "explicit CSV column names (node_col/features_col) require has_header = true"
                    .into(),
            ));
        }
        return Ok((0, 1));
    }
    let hdr = rdr.byte_headers()?.clone();
    let headers = parse_header_names(&hdr, path)?;
    let node_idx = match opts.node_col.as_deref() {
        Some(name) => find_header_index(&headers, name, path)?,
        None => 0,
    };
    let feat_idx = match opts.features_col.as_deref() {
        Some(name) => find_header_index(&headers, name, path)?,
        None => 1,
    };
    if node_idx == feat_idx {
        return Err(Error::InvalidArgument(format!(
            "node_col and features_col cannot resolve to the same column index {}",
            node_idx
        )));
    }
    Ok((node_idx, feat_idx))
}

// Keep full loading and both shard passes on exactly the same row policy.
// A missing named column is not an explicitly empty set of features.
fn feature_row(
    record: &ByteRecord,
    node_idx: usize,
    feat_idx: usize,
    named_features: bool,
    row_no: usize,
) -> Result<Option<(&str, &str)>> {
    if record.len() <= 1 && trim_ascii_and_bom(record.get(0).unwrap_or_default()).is_empty() {
        return Ok(None);
    }
    let node = trim_ascii_and_bom(record.get(node_idx).unwrap_or_default());
    if node.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "missing node ID at feature CSV row {row_no} (col {node_idx})"
        )));
    }
    let items = match record.get(feat_idx) {
        Some(items) => items,
        None if named_features => {
            return Err(Error::InvalidArgument(format!(
                "missing features_col field at feature CSV row {row_no} (col {feat_idx})"
            )));
        }
        None => &[],
    };
    let node = std::str::from_utf8(node)
        .map_err(|e| Error::InvalidArgument(format!("invalid UTF-8 at row {row_no}: {e}")))?;
    let items = std::str::from_utf8(items).map_err(|e| {
        Error::InvalidArgument(format!("invalid UTF-8 features at row {row_no}: {e}"))
    })?;
    Ok(Some((node, items)))
}

pub(super) struct Source<'a> {
    pub path: &'a Path,
    pub format: FeatureFormat,
    pub opts: &'a FeatureLoadOpts,
}

/// The callback borrows either one CSV record or a slice of the current
/// Parquet batch. Neither case allocates an Arrow array or a list per row.
pub(super) enum Items<'a> {
    Delimited(&'a str, char),
    List(&'a StringArray, std::ops::Range<usize>),
}

impl Items<'_> {
    pub fn visit(self, mut consume: impl FnMut(&str) -> Result<()>) -> Result<()> {
        match self {
            Self::Delimited(items, sep) => {
                for symbol in items.split(sep).map(str::trim).filter(|s| !s.is_empty()) {
                    consume(symbol)?;
                }
            }
            Self::List(items, range) => {
                for i in range {
                    if !items.is_null(i) {
                        consume(items.value(i))?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl Source<'_> {
    pub fn visit(&self, mut row: impl FnMut(&str, Items<'_>) -> Result<()>) -> Result<()> {
        let opts = self.opts;
        opts.cancellation.check()?;
        match self.format {
            FeatureFormat::Csv => {
                let mut rdr = ReaderBuilder::new()
                    .has_headers(opts.has_header)
                    .delimiter(if opts.delimiter == 0 {
                        b','
                    } else {
                        opts.delimiter
                    })
                    .comment(Some(b'#'))
                    .flexible(true)
                    .from_path(self.path)?;
                let (node, features) = resolve_feature_columns(&mut rdr, self.path, opts)?;
                let mut record = ByteRecord::new();
                let mut n = usize::from(opts.has_header);
                while rdr.read_byte_record(&mut record)? {
                    opts.cancellation.check()?;
                    n += 1;
                    if let Some((name, items)) =
                        feature_row(&record, node, features, opts.features_col.is_some(), n)?
                    {
                        row(name, Items::Delimited(items, opts.item_sep))?;
                    }
                }
            }
            FeatureFormat::Parquet => {
                let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(self.path)?)?;
                let fields = builder.schema().fields();
                let column = |name: Option<&str>, default: usize| -> Result<usize> {
                    let Some(name) = name else {
                        return (default < fields.len()).then_some(default).ok_or_else(|| {
                            Error::InvalidArgument("missing positional feature column".into())
                        });
                    };
                    let mut matches = fields.iter().enumerate().filter(|(_, f)| f.name() == name);
                    match (matches.next(), matches.next()) {
                        (Some((i, _)), None) => Ok(i),
                        _ => Err(Error::InvalidArgument(format!(
                            "missing or ambiguous Parquet column '{name}'"
                        ))),
                    }
                };
                let id = column(opts.node_col.as_deref(), 0)?;
                let items = column(opts.features_col.as_deref(), 1)?;
                if fields[id].data_type() != &DataType::Utf8
                    || !matches!(fields[items].data_type(), DataType::List(f) if f.data_type()==&DataType::Utf8)
                {
                    return Err(Error::InvalidArgument(
                        "feature Parquet requires Utf8 nodes and List<Utf8> features".into(),
                    ));
                }
                // ProjectionMask preserves file order even with reversed column names.
                let projection = ProjectionMask::roots(builder.parquet_schema(), [id, items]);
                let reader = builder
                    .with_projection(projection)
                    .with_batch_size(opts.tile_nodes.clamp(1, 1024))
                    .build()?;
                for batch in reader {
                    opts.cancellation.check()?;
                    let batch = batch?;
                    let names = batch
                        .column(usize::from(id > items))
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .ok_or_else(|| Error::InvalidArgument("expected Utf8 nodes".into()))?;
                    let lists = batch
                        .column(usize::from(items > id))
                        .as_any()
                        .downcast_ref::<ListArray>()
                        .ok_or_else(|| Error::InvalidArgument("expected List features".into()))?;
                    let values = lists
                        .values()
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .ok_or_else(|| Error::InvalidArgument("expected Utf8 features".into()))?;
                    let indptr = lists.value_offsets();
                    for i in 0..batch.num_rows() {
                        opts.cancellation.check()?;
                        if names.is_null(i) || names.value(i).trim().is_empty() {
                            return Err(Error::InvalidArgument(
                                "missing node ID in feature Parquet".into(),
                            ));
                        }
                        let range = if lists.is_null(i) {
                            0..0
                        } else {
                            indptr[i] as usize..indptr[i + 1] as usize
                        };
                        row(names.value(i), Items::List(values, range))?;
                    }
                }
            }
        }
        opts.cancellation.check()
    }
}
