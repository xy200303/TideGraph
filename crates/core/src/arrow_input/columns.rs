//! Resolve physical column types once per batch. Keep external keys borrowed
//! until CSR ownership is transferred and reject lossy integer conversions.
use super::Layout;
use crate::{Error, Result};
use arrow_array::{
    Array, ArrayRef, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    LargeStringArray, RecordBatch, StringArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, TimeUnit};

fn array<T: Array + 'static>(col: &ArrayRef) -> Result<&T> {
    col.as_any()
        .downcast_ref()
        .ok_or_else(|| Error::InvalidArgument("invalid physical Arrow column".into()))
}

#[derive(Clone, Copy)]
enum Integer<'a> {
    I8(&'a [i8]),
    I16(&'a [i16]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    U8(&'a [u8]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    U64(&'a [u64]),
    Seconds(&'a [i64]),
    Micros(&'a [i64]),
    Nanos(&'a [i64]),
}

impl<'a> Integer<'a> {
    fn bind(col: &'a ArrayRef, time: bool) -> Result<Self> {
        Ok(match col.data_type() {
            DataType::Int8 => Self::I8(array::<Int8Array>(col)?.values()),
            DataType::Int16 => Self::I16(array::<Int16Array>(col)?.values()),
            DataType::Int32 => Self::I32(array::<Int32Array>(col)?.values()),
            DataType::Int64 => Self::I64(array::<Int64Array>(col)?.values()),
            DataType::UInt8 => Self::U8(array::<UInt8Array>(col)?.values()),
            DataType::UInt16 => Self::U16(array::<UInt16Array>(col)?.values()),
            DataType::UInt32 => Self::U32(array::<UInt32Array>(col)?.values()),
            DataType::UInt64 => Self::U64(array::<UInt64Array>(col)?.values()),
            DataType::Timestamp(unit, _) if time => match unit {
                TimeUnit::Second => Self::Seconds(array::<TimestampSecondArray>(col)?.values()),
                TimeUnit::Millisecond => {
                    Self::I64(array::<TimestampMillisecondArray>(col)?.values())
                }
                TimeUnit::Microsecond => {
                    Self::Micros(array::<TimestampMicrosecondArray>(col)?.values())
                }
                TimeUnit::Nanosecond => {
                    Self::Nanos(array::<TimestampNanosecondArray>(col)?.values())
                }
            },
            t => {
                return Err(Error::InvalidArgument(format!(
                    "invalid integer column {t:?}"
                )));
            }
        })
    }

    #[inline]
    fn get(self, i: usize) -> Result<i64> {
        Ok(match self {
            Self::I8(v) => i64::from(v[i]),
            Self::I16(v) => i64::from(v[i]),
            Self::I32(v) => i64::from(v[i]),
            Self::I64(v) => v[i],
            Self::U8(v) => i64::from(v[i]),
            Self::U16(v) => i64::from(v[i]),
            Self::U32(v) => i64::from(v[i]),
            Self::U64(v) => i64::try_from(v[i])
                .map_err(|_| Error::InvalidArgument("Arrow integer exceeds i64".into()))?,
            Self::Seconds(v) => v[i].checked_mul(1000).ok_or_else(|| {
                Error::InvalidArgument("Arrow timestamp exceeds i64 milliseconds".into())
            })?,
            Self::Micros(v) => v[i].div_euclid(1000),
            Self::Nanos(v) => v[i].div_euclid(1_000_000),
        })
    }
}

#[derive(Clone, Copy)]
enum Labels<'a> {
    Utf8(&'a StringArray),
    Large(&'a LargeStringArray),
}

impl<'a> Labels<'a> {
    fn bind(col: &'a ArrayRef) -> Result<Self> {
        match col.data_type() {
            DataType::Utf8 => Ok(Self::Utf8(array(col)?)),
            DataType::LargeUtf8 => Ok(Self::Large(array(col)?)),
            _ => Err(Error::InvalidArgument(
                "expected two string endpoint columns".into(),
            )),
        }
    }
    fn get(self, i: usize) -> &'a str {
        match self {
            Self::Utf8(v) => v.value(i),
            Self::Large(v) => v.value(i),
        }
    }
}

#[derive(Clone, Copy)]
enum Weight<'a> {
    Unit,
    F32(&'a [f32]),
    F64(&'a [f64]),
    Int(Integer<'a>),
}

pub(super) struct Columns<'a> {
    weight: Weight<'a>,
    time: Option<Integer<'a>>,
    kind: Option<Integer<'a>>,
    sequence: Option<Integer<'a>>,
}

impl<'a> Columns<'a> {
    pub fn bind(batch: &'a RecordBatch, layout: &Layout) -> Result<Self> {
        for idx in layout.selected().into_iter().flatten() {
            if batch.column(idx).null_count() != 0 {
                return Err(Error::InvalidArgument(format!(
                    "null values in Arrow column '{}'",
                    batch.schema_ref().field(idx).name()
                )));
            }
        }
        let weight = match layout.weight.map(|wi| batch.column(wi)) {
            None => Weight::Unit,
            Some(col) => match col.data_type() {
                DataType::Float32 => Weight::F32(array::<Float32Array>(col)?.values()),
                DataType::Float64 => Weight::F64(array::<Float64Array>(col)?.values()),
                _ => Weight::Int(Integer::bind(col, false)?),
            },
        };
        let integer = |index: Option<usize>, time| {
            index
                .map(|i| Integer::bind(batch.column(i), time))
                .transpose()
        };
        Ok(Self {
            weight,
            time: integer(layout.time, true)?,
            kind: integer(layout.kind, false)?,
            sequence: integer(layout.sequence, false)?,
        })
    }
    pub fn weight(&self, i: usize) -> Result<f32> {
        let value = match self.weight {
            Weight::Unit => 1.,
            Weight::F32(v) => v[i],
            Weight::F64(v) => v[i] as f32,
            Weight::Int(v) => v.get(i)? as f32,
        };
        if !value.is_finite() {
            return Err(Error::InvalidArgument("non-finite Arrow weight".into()));
        }
        Ok(value)
    }
    pub fn time(&self, i: usize) -> Result<Option<i64>> {
        self.time.map(|col| col.get(i)).transpose()
    }
    pub fn kind(&self, i: usize) -> Result<Option<u16>> {
        self.kind
            .map(|col| {
                u16::try_from(col.get(i)?)
                    .map_err(|_| Error::InvalidArgument("edge type exceeds u16".into()))
            })
            .transpose()
    }
    pub fn sequence(&self, i: usize) -> Result<Option<i64>> {
        self.sequence.map(|col| col.get(i)).transpose()
    }
}

/// Each endpoint loop is specialized at the batch boundary. The dictionary
/// is shared by all batches and the first source/destination occurrence wins.
pub(super) fn visit<'a>(
    batch: &'a RecordBatch,
    layout: &Layout,
    mut intern: impl FnMut(&'a str) -> Result<u32>,
    mut row: impl FnMut(usize, u32, u32) -> Result<()>,
) -> Result<()> {
    visit_with(
        batch,
        layout,
        &mut (),
        |_, key| intern(key),
        |_, i, u, v| row(i, u, v),
    )
}

pub(super) fn visit_with<'a, T>(
    batch: &'a RecordBatch,
    layout: &Layout,
    state: &mut T,
    mut intern: impl FnMut(&mut T, &'a str) -> Result<u32>,
    mut row: impl FnMut(&mut T, usize, u32, u32) -> Result<()>,
) -> Result<()> {
    let src = batch.column(layout.src);
    let dst = batch.column(layout.dst);
    if layout.named {
        let a = Labels::bind(src)?;
        let b = Labels::bind(dst)?;
        for i in 0..batch.num_rows() {
            let u = intern(state, a.get(i))?;
            let v = intern(state, b.get(i))?;
            row(state, i, u, v)?
        }
    } else {
        let a = Integer::bind(src, false)?;
        let b = Integer::bind(dst, false)?;
        let id = |x: i64| {
            u32::try_from(x)
                .map_err(|_| Error::InvalidArgument("Arrow endpoint outside u32 range".into()))
        };
        for i in 0..batch.num_rows() {
            row(state, i, id(a.get(i)?)?, id(b.get(i)?)?)?
        }
    }
    Ok(())
}
