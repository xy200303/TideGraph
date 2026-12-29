//! Optional TG GraphAr extension. Each IPC table has one record batch whose
//! row order is the immutable CSR order. Scalar-only scans never decode it.

use crate::{Error, RecordBatch, Result};
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use std::fs::File;
use std::io::{Read, Seek};
use std::path::Path;

pub(crate) const NODES: &str = "tg_node_properties.arrow";
pub(crate) const EDGES: &str = "tg_edge_properties.arrow";

pub(crate) fn size(path: &Path) -> Result<usize> {
    if !path.try_exists()? {
        return Ok(0);
    }
    let bytes = usize::try_from(path.metadata()?.len())
        .map_err(|_| Error::InvalidArgument("property table exceeds address space".into()))?;
    if bytes == 0 {
        return Err(Error::InvalidArgument("empty property file".into()));
    }
    Ok(bytes)
}

pub(super) fn write(path: &Path, properties: Option<&RecordBatch>) -> Result<()> {
    if let Some(batch) = properties {
        let file = File::create_new(path)?;
        let mut writer = FileWriter::try_new(file, batch.schema_ref())?;
        writer.write(batch)?;
        writer.finish()?;
    }
    Ok(())
}

pub(crate) fn decode(input: impl Read + Seek, rows: usize) -> Result<RecordBatch> {
    let mut reader = FileReader::try_new(input, None)?;
    let batch = reader
        .next()
        .transpose()?
        .ok_or_else(|| Error::InvalidArgument("missing graph property record batch".into()))?;
    if batch.num_rows() != rows || reader.next().transpose()?.is_some() {
        return Err(Error::InvalidArgument(
            "property table does not match CSR rows".into(),
        ));
    }
    Ok(batch)
}

pub(crate) fn read(path: &Path, expected_bytes: usize, rows: usize) -> Result<Option<RecordBatch>> {
    if size(path)? != expected_bytes {
        return Err(Error::InvalidArgument(
            "property file size disagrees with catalog".into(),
        ));
    }
    if expected_bytes == 0 {
        return Ok(None);
    }
    decode(File::open(path)?, rows).map(Some)
}
