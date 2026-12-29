//! The borrowed input is already resident. Account for CSR assembly, the
//! dictionary, typed columns and the selected rows held during Arrow projection.
use super::{ArrowInput, AttributeKey, Columns, Position, overflow};
use crate::{ByteRange, Error, ImportCosts, ImportStage, Result};
use arrow_array::{ArrayRef, BinaryArray, LargeBinaryArray, LargeStringArray, StringArray};
use arrow_schema::DataType;

fn payload(column: &ArrayRef) -> Result<usize> {
    macro_rules! span {
        ($ty:ty) => {{
            let values = column.as_any().downcast_ref::<$ty>().ok_or_else(overflow)?;
            let ids = values.value_offsets();
            usize::try_from(ids[ids.len() - 1] - ids[0]).map_err(|_| overflow())
        }};
    }
    match column.data_type() {
        DataType::Utf8 => span!(StringArray),
        DataType::LargeUtf8 => span!(LargeStringArray),
        DataType::Binary => span!(BinaryArray),
        DataType::LargeBinary => span!(LargeBinaryArray),
        _ => Err(overflow()),
    }
}

impl ArrowInput<'_> {
    fn property_bytes(&self) -> Result<u128> {
        let Some(layout) = &self.layout else {
            return Ok(0);
        };
        let mut bytes = 0u128;
        let n = self.stats.entries as u128;
        for (i, f) in self.batches[0].schema_ref().fields().iter().enumerate() {
            if !layout.is_property(i) {
                continue;
            }
            // Space for validity, alignment and the Arrow array object.
            bytes += n.div_ceil(8) + 1024;
            bytes += match f.data_type() {
                DataType::Utf8 | DataType::Binary | DataType::LargeUtf8 | DataType::LargeBinary => {
                    let mut data = 0u128;
                    for batch in self.batches {
                        data += payload(batch.column(i))? as u128;
                    }
                    if !self.directed {
                        data *= 2
                    }
                    let small = matches!(f.data_type(), DataType::Utf8 | DataType::Binary);
                    if data
                        > if small {
                            i32::MAX as u128
                        } else {
                            i64::MAX as u128
                        }
                    {
                        return Err(Error::InvalidArgument(
                            "Arrow property exceeds offset range".into(),
                        ));
                    }
                    data + (n + 1) * if small { 4 } else { 8 }
                }
                DataType::Boolean => n.div_ceil(8),
                ty => {
                    ty.primitive_width().ok_or_else(|| {
                        Error::InvalidArgument(format!("unsupported Arrow property {ty:?}"))
                    })? as u128
                        * n
                }
            };
        }
        Ok(bytes)
    }

    pub fn costs(&self) -> Result<ImportCosts> {
        let n = self.stats.nodes as u128;
        let e = self.stats.entries as u128;
        let b = self.batches.len() as u128;
        let index = 8 * (n + 1);
        let mut width = 8;
        let mut names = 0;
        if let Some(layout) = &self.layout {
            width += 8 * u128::from(layout.time.is_some())
                + 8 * u128::from(layout.sequence.is_some())
                + 2 * u128::from(layout.kind.is_some());
            if layout.named {
                names = n * size_of::<String>() as u128
                    + self.stats.label_bytes as u128
                    + 10 * (n - self.ids.len() as u128);
            }
        }
        let props = self.property_bytes()?;
        let order = e * if self.layout.as_ref().is_some_and(|l| l.has_order_keys()) {
            size_of::<Position<AttributeKey>>()
        } else {
            size_of::<Position<()>>()
        } as u128;
        let cursors = n * size_of::<usize>() as u128;
        let selection = if props == 0 {
            0
        } else {
            e * size_of::<(usize, usize)>() as u128
        };
        let columns = width * e;
        let base = index + columns + 4 * n + names;
        let resident = base + props;
        let place = index + cursors + order + b * size_of::<Columns<'_>>() as u128;
        let split = index + order + columns + selection + b * size_of::<Columns<'_>>() as u128;
        let project = if props == 0 {
            0
        } else {
            index + columns + selection + props + b * 64
        };
        let peak = self.dictionary_bytes as u128 + resident.max(place).max(split).max(project);
        let range = |low: u128, high: u128| -> Result<ByteRange> {
            if high > isize::MAX as u128 {
                return Err(overflow());
            }
            Ok(ByteRange {
                lower_bytes: low as usize,
                upper_bytes: Some(high as usize),
            })
        };
        let lower = index + columns + 4 * n;
        let mut costs = ImportCosts {
            resident_bytes: range(lower, resident)?,
            peak_host_bytes: range(lower.max(place).max(split), peak)?,
            peak_stage: ImportStage::Assemble,
            lazy_host_bytes: None,
            lazy_stage: None,
            scratch_bytes: None,
        };
        if self.can_stage() {
            let named = self.layout.as_ref().is_some_and(|l| l.named);
            self.stats.graphar_costs(
                &mut costs,
                self.chunk_nodes,
                self.dictionary_bytes as u128 + names,
                named,
                if named {
                    10 * (n - self.ids.len() as u128)
                } else {
                    0
                },
            )?;
        }
        Ok(costs)
    }
}
