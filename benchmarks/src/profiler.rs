//! Warmup/median wall-clock timing profilers shared across `tg-bench` suites.

use serde::Serialize;
use std::time::Instant;
use tidegraph::{self as tg, Error, Result};

pub fn median_ms<T>(
    warmup: usize,
    runs: usize,
    mut f: impl FnMut() -> tg::Result<T>,
) -> tg::Result<(T, f64)> {
    if runs == 0 {
        return Err(tg::Error::InvalidArgument(
            "expected at least one measured run".into(),
        ));
    }
    for _ in 0..warmup {
        std::hint::black_box(f()?);
    }
    let mut times = Vec::with_capacity(runs);
    let mut last_out = None;
    for _ in 0..runs {
        let t0 = Instant::now();
        let out = f()?;
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        last_out = Some(out);
    }
    times.sort_by(f64::total_cmp);
    let last = last_out.ok_or_else(|| tg::Error::Internal("no measured output".into()))?;
    Ok((last, times[times.len() / 2]))
}

#[derive(Debug, Clone, Serialize)]
pub struct TimingStat {
    pub median_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub runs: usize,
    pub warmups: usize,
    pub samples_ms: Vec<f64>,
    pub note: String,
}

pub fn measure_runs<T, F>(
    warmup: usize,
    runs: usize,
    note: &str,
    mut f: F,
) -> Result<(TimingStat, T)>
where
    F: FnMut() -> Result<T>,
{
    for _ in 0..warmup {
        let _ = std::hint::black_box(f()?);
    }
    let mut samples = Vec::with_capacity(runs.max(1));
    let mut last_out: Option<T> = None;
    for _ in 0..runs.max(1) {
        let t0 = Instant::now();
        let val = f()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        samples.push(ms);
        last_out = Some(val);
    }
    let mut ordered = samples.clone();
    ordered.sort_by(f64::total_cmp);
    let median_ms = (ordered[(ordered.len() - 1) / 2] + ordered[ordered.len() / 2]) / 2.0;
    let min_ms = ordered[0];
    let max_ms = ordered[ordered.len() - 1];
    let out = last_out.ok_or_else(|| Error::InvalidArgument("empty benchmark runs".into()))?;
    Ok((
        TimingStat {
            median_ms,
            min_ms,
            max_ms,
            runs: samples.len(),
            warmups: warmup,
            samples_ms: samples,
            note: note.to_string(),
        },
        out,
    ))
}
