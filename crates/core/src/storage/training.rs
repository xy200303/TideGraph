//! Fixed-width training pages. Only a checksum-verified page reaches
//! the Arrow decoder. Each IPC file contains exactly one global range.
use crate::{
    Error, Result,
    artifact::{Fingerprint, check_entry},
};
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int64Array, RecordBatch, UInt8Array,
};
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use arrow_schema::{DataType, Field, Schema};
use std::{
    fs::File,
    io::{Cursor, Read},
    path::Path,
    sync::Arc,
};

fn invalid() -> Error {
    Error::InvalidArgument("invalid training partition or checksum".into())
}

pub struct Page {
    pub width: usize,
    pub values: Vec<f32>,
    pub targets: Option<(Vec<i64>, Vec<u8>)>,
}

impl Page {
    /// IDs are implicit in the contiguous global range. The schema binds the
    /// entire revision, range, mapping and graph identity, even for equal rows.
    pub fn write(self, path: &Path, binding: &str) -> Result<String> {
        let width = i32::try_from(self.width).map_err(|_| invalid())?;
        if width <= 0 || !self.values.len().is_multiple_of(self.width) {
            return Err(invalid());
        }
        let matrix = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            width,
            Arc::new(Float32Array::from(self.values)),
            None,
        )?;
        let mut columns: Vec<ArrayRef> = vec![Arc::new(matrix)];
        let mut fields = vec![Field::new("values", columns[0].data_type().clone(), false)];
        if let Some((labels, split)) = self.targets {
            fields.push(Field::new("label", DataType::Int64, false));
            fields.push(Field::new("split", DataType::UInt8, false));
            columns.push(Arc::new(Int64Array::from(labels)));
            columns.push(Arc::new(UInt8Array::from(split)));
        }
        let schema =
            Schema::new_with_metadata(fields, [("tg.training".into(), binding.into())].into());
        let batch = RecordBatch::try_new(Arc::new(schema), columns)?;
        let file = File::create_new(path)?;
        let mut writer = FileWriter::try_new(&file, batch.schema_ref())?;
        writer.write(&batch)?;
        writer.finish()?;
        drop(writer);
        file.sync_all()?;
        let mut fingerprint = Fingerprint::new("tg/training-ipc/v1");
        fingerprint.file(path)?;
        Ok(fingerprint.finish())
    }
}

pub struct Decoded(RecordBatch);

impl Decoded {
    /// Check the exact bytes consumed, even if the file was replaced after open.
    pub fn read(
        path: &Path,
        max_bytes: usize,
        digest: &str,
        binding: &str,
        nodes: usize,
        width: usize,
        tables: bool,
    ) -> Result<Self> {
        check_entry(path, false)?;
        let mut file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len()).map_err(|_| invalid())?;
        if len > max_bytes {
            return Err(invalid());
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        bytes.resize(len, 0);
        file.read_exact(&mut bytes)?;
        let mut fingerprint = Fingerprint::new("tg/training-ipc/v1");
        fingerprint.bytes(&bytes);
        if fingerprint.finish() != digest {
            return Err(invalid());
        }
        let mut reader = FileReader::try_new(Cursor::new(bytes), None)?;
        let batch = reader.next().ok_or_else(invalid)??;
        if reader.next().is_some()
            || batch.num_rows() != nodes
            || batch.num_columns() != if tables { 3 } else { 1 }
            || batch
                .schema_ref()
                .metadata()
                .get("tg.training")
                .map(String::as_str)
                != Some(binding)
            || batch.columns().iter().any(|c| c.null_count() != 0)
        {
            return Err(invalid());
        }
        let decoded = Self(batch);
        let values = decoded.matrix()?;
        if values.value_length() as usize != width
            || values.values().null_count() != 0
            || nodes.checked_mul(width) != Some(decoded.values()?.len())
        {
            return Err(invalid());
        }
        if tables {
            decoded.targets()?;
        }
        Ok(decoded)
    }

    fn matrix(&self) -> Result<&FixedSizeListArray> {
        self.0.column(0).as_any().downcast_ref().ok_or_else(invalid)
    }

    pub fn values(&self) -> Result<&[f32]> {
        let matrix = self.matrix()?;
        let array = matrix
            .values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(invalid)?;
        Ok(array.values())
    }

    pub fn targets(&self) -> Result<(&[i64], &[u8])> {
        if self.0.num_columns() != 3 {
            return Err(invalid());
        }
        let labels = self
            .0
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(invalid)?;
        let split = self
            .0
            .column(2)
            .as_any()
            .downcast_ref::<UInt8Array>()
            .ok_or_else(invalid)?;
        Ok((labels.values(), split.values()))
    }
}
