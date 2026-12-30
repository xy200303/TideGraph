//! JSON `DoGet` / `GetFlightInfo` ticket schema and RoaringBitmap mask decoding.
#![allow(clippy::result_large_err)]

use serde::Deserialize;
use tonic::Status;

/// Hard ceiling on iterative solver steps per online `DoGet` query (`10_000`).
const MAX_ONLINE_QUERY_ITERS: u32 = 10_000;

pub(crate) fn default_true() -> bool {
    true
}
fn default_alpha() -> f32 {
    0.85
}
fn default_max_iters() -> u32 {
    50
}
fn default_tol() -> f32 {
    1e-6
}
fn default_hops() -> usize {
    1
}
fn default_resolution() -> f32 {
    1.0
}

fn null_as_empty_vec<'de, D, T>(deserializer: D) -> std::result::Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Option::<Vec<T>>::deserialize(deserializer)?.unwrap_or_default())
}

fn decode_hex_bytes(hex_str: &str) -> std::result::Result<Vec<u8>, Status> {
    let trimmed = hex_str.trim();
    if !trimmed.len().is_multiple_of(2) {
        return Err(Status::invalid_argument(
            "roaring_mask_hex must have an even number of hex digits",
        ));
    }
    let mut out = Vec::with_capacity(trimmed.len() / 2);
    let bytes = trimmed.as_bytes();
    for pair in bytes.as_chunks::<2>().0 {
        let hi = (pair[0] as char)
            .to_digit(16)
            .ok_or_else(|| Status::invalid_argument("invalid hex character in roaring_mask_hex"))?;
        let lo = (pair[1] as char)
            .to_digit(16)
            .ok_or_else(|| Status::invalid_argument("invalid hex character in roaring_mask_hex"))?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

const QUERY_VERSION: u16 = 1;
fn default_version() -> u16 {
    QUERY_VERSION
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct QueryTicket {
    #[serde(default = "default_version")]
    version: u16,
    pub(crate) graph: String,
    pub(crate) op: String,
    #[serde(default)]
    pub(crate) min_required_seq: i64,
    #[serde(default)]
    pub(crate) engine: Option<String>,
    #[serde(default = "default_alpha")]
    pub(crate) alpha: f32,
    #[serde(default = "default_max_iters")]
    pub(crate) max_iters: u32,
    #[serde(default = "default_tol")]
    pub(crate) tol_l1: f32,
    #[serde(default)]
    pub(crate) tol: Option<f32>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    pub(crate) seeds: Vec<u32>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    pub(crate) seed_keys: Vec<String>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    pub(crate) nodes: Vec<u32>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    pub(crate) node_keys: Vec<String>,
    #[serde(default)]
    pub(crate) source: Option<u32>,
    #[serde(default)]
    pub(crate) source_key: Option<String>,
    #[serde(default)]
    pub(crate) target: Option<u32>,
    #[serde(default)]
    pub(crate) target_key: Option<String>,
    #[serde(default)]
    pub(crate) sink: Option<u32>,
    #[serde(default)]
    pub(crate) sink_key: Option<String>,
    #[serde(default)]
    pub(crate) k: Option<usize>,
    #[serde(default)]
    pub(crate) metric: Option<String>,
    #[serde(default)]
    pub(crate) max_cardinality: bool,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    pub(crate) terminals: Vec<u32>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    pub(crate) terminal_keys: Vec<String>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    pub(crate) pairs: Vec<[u32; 2]>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    pub(crate) pair_keys: Vec<[String; 2]>,
    #[serde(default)]
    pub(crate) delta: f32,
    #[serde(default)]
    pub(crate) k_samples: usize,
    #[serde(default = "default_true")]
    pub(crate) normalized: bool,
    #[serde(default)]
    pub(crate) spec: Option<serde_json::Value>,
    #[serde(default)]
    pub(crate) include_external_id: bool,
    #[serde(default = "default_hops")]
    pub(crate) hops: usize,
    #[serde(default = "default_resolution")]
    pub(crate) resolution: f32,
    #[serde(default)]
    pub(crate) top_k: Option<usize>,
    #[serde(default)]
    pub(crate) only_nonzero: bool,
    #[serde(default)]
    pub(crate) roaring_mask_hex: Option<String>,
    #[serde(default)]
    pub(crate) roaring_mask: Option<Vec<u8>>,
}

impl QueryTicket {
    /// Validate before lookup or dispatch. Graph queries do not accept an
    /// algorithm override. The statistics solvers have their own typed spec.
    pub(crate) fn parse(raw: &[u8]) -> Result<Self, Status> {
        let ticket: Self = serde_json::from_slice(raw)
            .map_err(|e| Status::invalid_argument(format!("invalid query ticket JSON: {e}")))?;
        if ticket.version != QUERY_VERSION {
            return Err(Status::invalid_argument("unsupported query ticket version"));
        }
        Ok(ticket)
    }

    pub(crate) fn effective_source(&self) -> u32 {
        self.source
            .or_else(|| self.seeds.first().copied())
            .unwrap_or(0)
    }

    pub(crate) fn effective_max_iters(&self) -> u32 {
        self.max_iters.clamp(1, MAX_ONLINE_QUERY_ITERS)
    }

    pub(crate) fn effective_tol(&self) -> f32 {
        self.tol.filter(|&v| v > 0.0).unwrap_or(self.tol_l1)
    }

    pub(crate) fn take_roaring_mask(&mut self) -> std::result::Result<Option<Vec<u8>>, Status> {
        if let Some(raw) = self.roaring_mask.take()
            && !raw.is_empty()
        {
            return Ok(Some(raw));
        }
        if let Some(ref hex_s) = self.roaring_mask_hex
            && !hex_s.trim().is_empty()
        {
            return Ok(Some(decode_hex_bytes(hex_s)?));
        }
        Ok(None)
    }
}
