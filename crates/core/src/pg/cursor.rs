use crate::{Error, Result};
use std::io::{BufReader, Read};
/// PostgreSQL binary `COPY` stream signature (`11 bytes`: `"PGCOPY\n\xff\r\n\0"`).
pub const PG_COPY_BINARY_SIGNATURE: &[u8; 11] = b"PGCOPY\n\xff\r\n\0";
/// Streaming cursor with reusable field buffers over a PostgreSQL `COPY TO STDOUT (FORMAT BINARY)` byte stream.
pub(super) struct PgBinaryCopyCursor<R: Read> {
    rdr: BufReader<R>,
    has_oids: bool,
    eof: bool,
}

impl<R: Read> PgBinaryCopyCursor<R> {
    pub(super) fn new(reader: R) -> Result<Self> {
        let mut rdr = BufReader::with_capacity(256 * 1024, reader);
        let mut sig = [0_u8; 11];
        rdr.read_exact(&mut sig).map_err(|e| {
            Error::InvalidArgument(format!(
                "failed to read PostgreSQL binary COPY signature: {}",
                e
            ))
        })?;
        if &sig != PG_COPY_BINARY_SIGNATURE {
            return Err(Error::InvalidArgument(
                "stream does not start with PostgreSQL PGCOPY binary header".into(),
            ));
        }
        let mut hdr = [0_u8; 8];
        rdr.read_exact(&mut hdr)?;
        let flags = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let ext_len = i32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        if ext_len < 0 {
            return Err(Error::InvalidArgument(
                "negative header extension length in PostgreSQL binary COPY stream".into(),
            ));
        }
        if ext_len > 0 {
            let copied = std::io::copy(&mut (&mut rdr).take(ext_len as u64), &mut std::io::sink())?;
            if copied != ext_len as u64 {
                return Err(Error::InvalidArgument(
                    "truncated PostgreSQL COPY extension".into(),
                ));
            }
        }
        // Bit 16 indicates legacy per-tuple OID presence; bits 17..31 are critical unknown flags.
        if (flags & 0xFFFE_0000) != 0 {
            return Err(Error::InvalidArgument(format!(
                "unsupported critical flags 0x{:08x} in PostgreSQL binary COPY header",
                flags
            )));
        }
        Ok(Self {
            rdr,
            has_oids: (flags & (1 << 16)) != 0,
            eof: false,
        })
    }

    /// Read the field count of the next row (`None` at trailer `-1`).
    #[inline]
    pub(super) fn next_row_fields(&mut self) -> Result<Option<usize>> {
        if self.eof {
            return Ok(None);
        }
        let mut fc_buf = [0_u8; 2];
        self.rdr.read_exact(&mut fc_buf)?;
        let fc = i16::from_be_bytes(fc_buf);
        if fc == -1 {
            self.eof = true;
            return Ok(None);
        }
        if fc < 0 {
            return Err(Error::InvalidArgument(format!(
                "invalid negative field count {} in PostgreSQL binary COPY row",
                fc
            )));
        }
        if self.has_oids {
            let mut oid_skip = [0_u8; 4];
            self.rdr.read_exact(&mut oid_skip)?;
        }
        Ok(Some(fc as usize))
    }

    /// Read the next field payload into `scratch`, returning `Ok(false)` when SQL `NULL` (`len == -1`).
    #[inline]
    pub(super) fn read_field_into(&mut self, scratch: &mut Vec<u8>) -> Result<bool> {
        self.read_field_checked(scratch, |_| Ok(()))
    }

    pub(super) fn read_field_checked(
        &mut self,
        scratch: &mut Vec<u8>,
        admit: impl FnOnce(usize) -> Result<()>,
    ) -> Result<bool> {
        let mut len_buf = [0_u8; 4];
        self.rdr.read_exact(&mut len_buf)?;
        let len = i32::from_be_bytes(len_buf);
        if len == -1 {
            scratch.clear();
            return Ok(false);
        }
        if len < -1 {
            return Err(Error::InvalidArgument(format!(
                "invalid negative field byte length {} in PostgreSQL binary COPY stream",
                len
            )));
        }
        let n = len as usize;
        if n > 16 << 20 {
            return Err(Error::InvalidArgument("COPY field exceeds 16 MiB".into()));
        }
        if n > scratch.capacity() {
            admit(n)?;
            scratch
                .try_reserve_exact(n - scratch.len())
                .map_err(|e| Error::Runtime(e.to_string()))?;
        }
        scratch.resize(n, 0);
        self.rdr.read_exact(&mut scratch[..n])?;
        Ok(true)
    }
}
