//! On-disk workspace pages store only fixed-width little-endian numbers.
//! Decode into preallocated slices. No cast from a potentially unaligned I/O buffer.
use super::PAGE_NODES;

mod sealed {
    pub trait Sealed {}
}

pub trait PageValue: sealed::Sealed + Default + Copy + PartialEq {
    const PAGE_BYTES: usize = PAGE_NODES * size_of::<Self>();
    fn encode(values: &[Self], bytes: &mut [u8]);
    fn decode(bytes: &[u8], values: &mut [Self]);
}

macro_rules! scalar {
    ($ty:ty) => {
        impl sealed::Sealed for $ty {}
        impl PageValue for $ty {
            fn encode(values: &[Self], bytes: &mut [u8]) {
                for (dst, v) in bytes
                    .as_chunks_mut::<{ size_of::<$ty>() }>()
                    .0
                    .iter_mut()
                    .zip(values)
                {
                    *dst = v.to_le_bytes();
                }
            }

            fn decode(bytes: &[u8], values: &mut [Self]) {
                for (v, src) in values
                    .iter_mut()
                    .zip(bytes.as_chunks::<{ size_of::<$ty>() }>().0)
                {
                    *v = Self::from_le_bytes(*src);
                }
            }
        }
    };
}

scalar!(u32);
scalar!(u64);
scalar!(f32);
scalar!(f64);
