//! Adapt PostgreSQL binary COPY to the shared one-pass edge collector.
use super::{EdgeDemand, EdgeLayout, Error, PgEdgeOpts, Result, StagedGraph};
use crate::{
    edge_stage::Collector as EdgeCollector,
    pg::{
        PgColKind,
        cursor::PgBinaryCopyCursor,
        decode::{
            decode_direct_u32, decode_node_key_bytes, decode_timestamp_ms, decode_weight_f32,
        },
    },
};
use std::io::Read;

pub(in crate::pg) struct Collector<F> {
    sink: EdgeCollector<F>,
    direct: bool,
    temporal: bool,
}

impl<F: FnMut(EdgeDemand) -> Result<EdgeLayout>> Collector<F> {
    pub fn new(opts: &PgEdgeOpts, columns: &[PgColKind], admit: F) -> Result<Self> {
        super::edge_columns(columns, opts.direct_node_ids)?;
        let temporal = columns.len() == 4;
        Ok(Self {
            sink: EdgeCollector::new(opts.into(), temporal, 0, admit)?,
            direct: opts.direct_node_ids,
            temporal,
        })
    }

    pub fn seed(&mut self, key: &[u8]) -> Result<u32> {
        self.sink.seed(key)
    }

    fn field<R: Read>(
        &mut self,
        cursor: &mut PgBinaryCopyCursor<R>,
        buf: &mut Vec<u8>,
    ) -> Result<bool> {
        cursor.read_field_checked(buf, |size| self.sink.field_width(size))
    }

    fn id(&mut self, kind: PgColKind, bytes: &[u8], row: usize) -> Result<u32> {
        if self.direct {
            let id = decode_direct_u32(kind, bytes, row)?;
            if id == u32::MAX {
                return Err(Error::InvalidArgument("PG vertex exceeds ID range".into()));
            }
            self.sink.note_nodes(id as usize + 1)?;
            Ok(id)
        } else {
            self.seed(decode_node_key_bytes(
                kind,
                bytes,
                &mut [0; 40],
                &mut [0; 36],
                row,
            )?)
        }
    }

    #[cfg(any(test, feature = "postgres"))]
    pub fn nodes(&mut self, reader: impl Read, kind: PgColKind) -> Result<()> {
        let mut cur = PgBinaryCopyCursor::new(reader)?;
        let mut field = Vec::with_capacity(64);
        let mut row = 0;
        while let Some(count) = cur.next_row_fields()? {
            self.sink.check()?;
            row += 1;
            if count != 1 || !self.field(&mut cur, &mut field)? {
                return Err(Error::InvalidArgument(format!(
                    "expected one non-null PG vertex at row {row}"
                )));
            }
            self.id(kind, &field, row)?;
        }
        Ok(())
    }

    pub fn edges(&mut self, reader: impl Read, columns: &[PgColKind]) -> Result<()> {
        let mut cur = PgBinaryCopyCursor::new(reader)?;
        let mut field = Vec::with_capacity(64);
        let mut row = 0;
        while let Some(n) = cur.next_row_fields()? {
            self.sink.check()?;
            row += 1;
            if n != columns.len() {
                return Err(Error::InvalidArgument(format!(
                    "unexpected PG column count at row {row}"
                )));
            }
            let mut endpoint = |kind| {
                if !self.field(&mut cur, &mut field)? {
                    return Err(Error::InvalidArgument(format!(
                        "NULL vertex at PG row {row}"
                    )));
                }
                self.id(kind, &field, row)
            };
            let u = endpoint(columns[0])?;
            let v = endpoint(columns[1])?;
            let w = if n >= 3 && self.field(&mut cur, &mut field)? {
                decode_weight_f32(columns[2], &field, row)?
            } else {
                1.
            };
            let t = if self.temporal {
                Some(if self.field(&mut cur, &mut field)? {
                    decode_timestamp_ms(columns[3], &field, row)?
                } else {
                    0
                })
            } else {
                None
            };
            self.sink.push(row, u, v, w, t)?;
        }
        Ok(())
    }

    pub fn finish(self) -> Result<StagedGraph> {
        self.sink.finish().map(|(graph, _)| graph)
    }
}
