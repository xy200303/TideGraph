//! CSV header resolution and content-addressed graph input fingerprinting.

use std::path::Path;

use csv::ByteRecord;

use super::CsvEdgeOpts;
use crate::artifact::Fingerprint;
use crate::error::{Error, Result};

#[inline]
pub(crate) fn trim_ascii_and_bom(mut s: &[u8]) -> &[u8] {
    if s.starts_with(&[0xEF, 0xBB, 0xBF]) {
        s = &s[3..];
    }
    trim_ascii_bytes(s)
}

pub(crate) fn parse_header_names(hdr: &ByteRecord, path: &Path) -> Result<Vec<String>> {
    let mut cols = Vec::with_capacity(hdr.len());
    for (idx, raw) in hdr.iter().enumerate() {
        let cleaned = if idx == 0 {
            trim_ascii_and_bom(raw)
        } else {
            trim_ascii_bytes(raw)
        };
        let s = std::str::from_utf8(cleaned).map_err(|e| {
            Error::InvalidArgument(format!(
                "invalid UTF-8 in CSV header column {} of '{}': {}",
                idx,
                path.display(),
                e
            ))
        })?;
        cols.push(s.to_string());
    }
    Ok(cols)
}

#[inline]
pub(super) fn trim_ascii_bytes(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if first.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

pub(crate) fn find_header_index(headers: &[String], target: &str, _path: &Path) -> Result<usize> {
    let want = target.trim();
    // A unique exact spelling wins. Duplicate exact names must not silently
    // select the first column, even if every row has compatible types.
    if !want.is_empty() {
        let mut exact = headers
            .iter()
            .enumerate()
            .filter(|(_, h)| h.as_str() == want);
        if let Some((i, _)) = exact.next() {
            if exact.next().is_none() {
                return Ok(i);
            }
        } else {
            let mut folded = headers
                .iter()
                .enumerate()
                .filter(|(_, h)| h.eq_ignore_ascii_case(want));
            if let Some((i, _)) = folded.next()
                && folded.next().is_none()
            {
                return Ok(i);
            }
        }
    }
    Err(Error::InvalidArgument(format!(
        "column '{want}' missing or ambiguous in CSV header"
    )))
}

pub(super) fn resolve_edge_columns(
    headers: &[String],
    path: &Path,
    opts: &CsvEdgeOpts,
) -> Result<(usize, usize, Option<usize>)> {
    let any_named = opts.src_col.is_some() || opts.dst_col.is_some() || opts.weight_col.is_some();
    if !opts.has_header {
        if any_named {
            return Err(Error::InvalidArgument(
                "explicit CSV column names (src_col/dst_col/weight_col) require has_header = true"
                    .into(),
            ));
        }
        return Ok((0, 1, Some(2)));
    }

    let src_idx = match opts.src_col.as_deref() {
        Some(name) => find_header_index(headers, name, path)?,
        None => 0,
    };
    let dst_idx = match opts.dst_col.as_deref() {
        Some(name) => find_header_index(headers, name, path)?,
        None => 1,
    };
    if src_idx == dst_idx {
        return Err(Error::InvalidArgument(format!(
            "src_col and dst_col cannot resolve to the same column index {}",
            src_idx
        )));
    }
    let weight_idx = match opts.weight_col.as_deref() {
        Some(name) => Some(find_header_index(headers, name, path)?),
        None if opts.src_col.is_none() && opts.dst_col.is_none() => {
            if headers.len() >= 3 {
                Some(2)
            } else {
                None
            }
        }
        None => None,
    };
    if weight_idx.is_some_and(|idx| idx == src_idx || idx == dst_idx) {
        return Err(Error::InvalidArgument(
            "weight_col must be distinct from src_col and dst_col".into(),
        ));
    }
    Ok((src_idx, dst_idx, weight_idx))
}

pub(super) fn graph_options(opts: &CsvEdgeOpts) -> Result<Fingerprint> {
    let mut h = Fingerprint::new("tg/csv-graph/v8");
    h.number(u64::from(opts.nodes_path.is_some()));
    h.bytes(&serde_json::to_vec(&(
        opts.has_header,
        opts.delimiter,
        opts.directed,
        &opts.src_col,
        &opts.dst_col,
        &opts.weight_col,
        &opts.timestamp_col,
        &opts.node_col,
        opts.nodes_has_header,
        opts.chunk_nodes.max(1),
    ))?);
    Ok(h)
}

pub(super) fn graph_identity(path: &Path, opts: &CsvEdgeOpts) -> Result<String> {
    let mut h = graph_options(opts)?;
    if let Some(nodes) = opts.nodes_path.as_deref() {
        h.file_checked(nodes, Some(&opts.cancellation))?;
    }
    h.file_checked(path, Some(&opts.cancellation))?;
    Ok(h.finish())
}
