//! Keep raw samples in execution order. Sorting is confined to the quantile copy.
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, io::Write, path::Path, process::Command};
use tidegraph::Result;

pub fn fingerprint(chunks: impl IntoIterator<Item = impl AsRef<[u8]>>) -> String {
    let mut digest = Sha256::new();
    for chunk in chunks {
        digest.update(chunk);
    }
    let mut text = String::with_capacity(64);
    for byte in digest.finalize() {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        text.push(HEX[(byte >> 4) as usize] as char);
        text.push(HEX[(byte & 15) as usize] as char);
    }
    text
}

#[derive(Serialize)]
struct Row {
    case_id: String,
    case_version: u32,
    strategy: String,
    edges: usize,
    input_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    execution: Option<Value>,
    samples_ms: Vec<f64>,
    p50_ms: f64,
    p95_ms: f64,
}

pub struct Report {
    pub warmups: usize,
    pub samples: usize,
    rows: Vec<Row>,
}

impl Report {
    pub fn new(verify: bool) -> Self {
        Self {
            warmups: if verify { 0 } else { 3 },
            samples: if verify { 1 } else { 31 },
            rows: Vec::new(),
        }
    }

    pub fn record(
        &mut self,
        case: &str,
        strategy: &str,
        edges: usize,
        hash: &str,
        times: Vec<f64>,
    ) {
        let mut ordered = times.clone();
        ordered.sort_unstable_by(f64::total_cmp);
        let percentile = |p: usize| ordered[(ordered.len() * p).div_ceil(100) - 1];
        self.rows.push(Row {
            case_id: case.into(),
            case_version: 1,
            strategy: strategy.into(),
            edges,
            input_sha256: hash.into(),
            execution: None,
            samples_ms: times,
            p50_ms: percentile(50),
            p95_ms: percentile(95),
        });
    }

    pub fn record_execution(
        &mut self,
        case: &str,
        strategy: &str,
        edges: usize,
        hash: &str,
        times: Vec<f64>,
        execution: Value,
    ) {
        self.record(case, strategy, edges, hash, times);
        if let Some(row) = self.rows.last_mut() {
            row.execution = Some(execution);
            row.case_version = 2;
        }
    }

    pub fn finish(&self, name: &str, output: Option<&Path>, verify: bool) -> Result<()> {
        if self.rows.is_empty() {
            return Err(tidegraph::Error::InvalidArgument(
                "no benchmark cases".into(),
            ));
        }
        if verify {
            println!("verified {} {name} cases", self.rows.len());
            return Ok(());
        }
        let mut csv = String::from("distribution,strategy,edges,p50_ms,p95_ms\n");
        for row in &self.rows {
            csv.push_str(&format!(
                "{},{},{},{:.3},{:.3}\n",
                row.case_id, row.strategy, row.edges, row.p50_ms, row.p95_ms
            ));
        }
        if let Some(dir) = output {
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
            let metadata = |tool: &str, args: &[&str]| {
                Command::new(tool)
                    .args(args)
                    .current_dir(&root)
                    .output()
                    .ok()
                    .filter(|r| r.status.success())
                    .map(|r| String::from_utf8_lossy(&r.stdout).trim().to_owned())
            };
            let exe = fs::read(env::current_exe()?)?;
            let data = json!({
                "schema_version":1, "operator":name, "warmups":self.warmups,
                "samples_per_case":self.samples, "engine_request":"cpu",
                "kernel":Value::Null, "unit":"ms", "verified":true,
                "os":env::consts::OS,"arch":env::consts::ARCH,
                "processor":env::var("PROCESSOR_IDENTIFIER").ok(),
                "logical_cpus":std::thread::available_parallelism().ok().map(|v|v.get()),
                "rayon_num_threads":env::var("RAYON_NUM_THREADS").ok(),
                "rustc":metadata("rustc",&["-Vv"]),
                "revision":metadata("git",&["rev-parse","HEAD"]),
                "dirty":metadata("git",&["status","--porcelain"]).map(|s|!s.is_empty()),
                "debug_assertions":cfg!(debug_assertions),
                "executable_sha256":fingerprint([exe]),
                "lock_sha256":fingerprint([include_bytes!("../Cargo.lock")]),
                "cases": self.rows
            });
            // Refuse to overwrite an existing run, even if another writer races us.
            fs::create_dir(dir)?;
            fs::File::create_new(dir.join("summary.csv"))?.write_all(csv.as_bytes())?;
            fs::File::create_new(dir.join("samples.json"))?
                .write_all(&serde_json::to_vec_pretty(&data)?)?;
        }
        print!("{csv}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_preserves_the_original_samples() {
        let mut report = Report::new(false);
        let input: Vec<_> = (1..=31).rev().map(f64::from).collect();
        report.record("demo", "test", 1, "digest", input);
        let row = &report.rows[0];
        assert_eq!(row.p50_ms, 16.);
        assert_eq!(row.p95_ms, 30.);
        assert_eq!(row.samples_ms[0], 31.);
    }
}
