use crate::{Error, Result};
/// Validate and normalize a read-only `SELECT` query before wrapping in `COPY (<query>) TO STDOUT`.
pub fn sanitize_pg_select_query(query: &str) -> Result<&str> {
    let mut trimmed = query.trim();
    while let Some(stripped) = trimmed.strip_suffix(';') {
        trimmed = stripped.trim_end();
    }
    if trimmed.is_empty() {
        return Err(Error::InvalidArgument(
            "PostgreSQL query must not be empty".into(),
        ));
    }
    Ok(trimmed)
}

fn validate_sql_identifier_segment(seg: &str) -> Result<()> {
    if seg.is_empty() {
        return Err(Error::InvalidArgument(
            "empty SQL identifier segment in PostgreSQL table target".into(),
        ));
    }
    if seg.starts_with('"') && seg.ends_with('"') && seg.len() >= 2 {
        let inner = &seg[1..seg.len() - 1];
        if inner.is_empty() {
            return Err(Error::InvalidArgument(
                "empty quoted SQL identifier in PostgreSQL table target".into(),
            ));
        }
        let bytes = inner.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    i += 2;
                    continue;
                }
                return Err(Error::InvalidArgument(format!(
                    "unescaped double quote inside SQL identifier '{}'",
                    seg
                )));
            }
            i += 1;
        }
        return Ok(());
    }
    let mut chars = seg.chars();
    let first = chars
        .next()
        .ok_or_else(|| Error::InvalidArgument("empty SQL identifier".into()))?;
    if !(first.is_ascii_alphabetic() || first == '_') {
        return Err(Error::InvalidArgument(format!(
            "invalid SQL identifier '{}': must start with ASCII letter, '_', or '\"'",
            seg
        )));
    }
    for ch in chars {
        if !(ch.is_ascii_alphanumeric() || ch == '_' || ch == '$') {
            return Err(Error::InvalidArgument(format!(
                "invalid character '{}' in SQL identifier '{}'",
                ch, seg
            )));
        }
    }
    Ok(())
}

/// Validate a PostgreSQL `COPY` table target (`table`, `schema.table`, or `schema.table (c1, c2, c3)`)
/// and return `(select_limit0_sql, copy_stdin_sql)`.
pub fn parse_pg_copy_target(target: &str) -> Result<(String, String)> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err(Error::InvalidArgument(
            "PostgreSQL export target table must not be empty".into(),
        ));
    }

    let (table_part, cols_part) = match trimmed.find('(') {
        Some(open_idx) => {
            if !trimmed.ends_with(')') {
                return Err(Error::InvalidArgument(format!(
                    "malformed column list in PostgreSQL export target '{}'",
                    target
                )));
            }
            let tbl = trimmed[..open_idx].trim();
            let inside = trimmed[open_idx + 1..trimmed.len() - 1].trim();
            if inside.is_empty() {
                return Err(Error::InvalidArgument(
                    "PostgreSQL export target column list must not be empty".into(),
                ));
            }
            (tbl, Some(inside))
        }
        None => {
            if trimmed.contains(')') {
                return Err(Error::InvalidArgument(format!(
                    "unexpected ')' in PostgreSQL export target '{}'",
                    target
                )));
            }
            (trimmed, None)
        }
    };

    let mut table_segments = Vec::new();
    for seg in table_part.split('.') {
        let s = seg.trim();
        validate_sql_identifier_segment(s)?;
        table_segments.push(s);
    }
    if table_segments.len() > 2 {
        return Err(Error::InvalidArgument(format!(
            "PostgreSQL table reference '{}' may have at most schema.table",
            table_part
        )));
    }
    let qualified_table = table_segments.join(".");

    if let Some(cols_raw) = cols_part {
        let mut cols = Vec::new();
        for c in cols_raw.split(',') {
            let cs = c.trim();
            validate_sql_identifier_segment(cs)?;
            cols.push(cs);
        }
        let col_list = cols.join(", ");
        let select_sql = format!("SELECT {} FROM {} LIMIT 0", col_list, qualified_table);
        let copy_sql = format!(
            "COPY {} ({}) FROM STDIN (FORMAT BINARY)",
            qualified_table, col_list
        );
        Ok((select_sql, copy_sql))
    } else {
        let select_sql = format!("SELECT * FROM {} LIMIT 0", qualified_table);
        let copy_sql = format!("COPY {} FROM STDIN (FORMAT BINARY)", qualified_table);
        Ok((select_sql, copy_sql))
    }
}
