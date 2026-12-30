//! Offline reporting. Recompute nearest ranks from raw samples and validate
//! the entire run before printing any comparison.
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path};
use tidegraph::{Error, Result};

#[derive(Deserialize)]
struct Case {
    case_id: String,
    strategy: String,
    case_version: u32,
    edges: usize,
    input_sha256: String,
    samples_ms: Vec<f64>,
    execution: Option<Value>,
}

struct Run {
    conditions: Value,
    cases: BTreeMap<(String, String), Case>,
}

fn invalid(msg: &str) -> Error {
    Error::InvalidArgument(format!("benchmark report: {msg}"))
}

impl Run {
    fn read(path: &Path) -> Result<Self> {
        let file = if path.is_dir() {
            path.join("samples.json")
        } else {
            path.into()
        };
        Self::decode(serde_json::from_reader(fs::File::open(file)?)?)
    }

    fn decode(mut data: Value) -> Result<Self> {
        if data["schema_version"] != 1 || data["unit"] != "ms" || data["verified"] != true {
            return Err(invalid("expected verified schema v1 in milliseconds"));
        }
        let mut conditions = json!({});
        for field in [
            "operator",
            "os",
            "arch",
            "processor",
            "logical_cpus",
            "rayon_num_threads",
            "warmups",
            "samples_per_case",
            "engine_request",
            "debug_assertions",
            "rustc",
        ] {
            conditions[field] = data.get(field).ok_or_else(|| invalid(field))?.clone();
        }
        let samples = data["samples_per_case"]
            .as_u64()
            .filter(|n| *n > 0)
            .ok_or_else(|| invalid("sample count"))?;
        let rows: Vec<Case> = serde_json::from_value(data["cases"].take())?;
        let mut cases = BTreeMap::new();
        for mut row in rows {
            if row.case_id.is_empty()
                || row.strategy.is_empty()
                || row.case_version == 0
                || row.input_sha256.len() != 64
                || !row.input_sha256.bytes().all(|c| c.is_ascii_hexdigit())
                || row.samples_ms.len() as u64 != samples
                || row.samples_ms.iter().any(|v| !v.is_finite() || *v < 0.)
            {
                return Err(invalid("malformed case or incomplete samples"));
            }
            row.samples_ms.sort_unstable_by(f64::total_cmp);
            let key = (row.case_id.clone(), row.strategy.clone());
            if cases.insert(key, row).is_some() {
                return Err(invalid("duplicate case and strategy"));
            }
        }
        if cases.is_empty() {
            return Err(invalid("empty run"));
        }
        Ok(Self { conditions, cases })
    }

    fn check(&self, other: &Self) -> Result<()> {
        if self.conditions != other.conditions {
            let different: Vec<_> = self
                .conditions
                .as_object()
                .into_iter()
                .flat_map(|v| v.keys())
                .filter(|k| self.conditions[*k] != other.conditions[*k])
                .collect();
            return Err(invalid(&format!("different conditions {different:?}")));
        }
        if self.cases.keys().ne(other.cases.keys()) {
            return Err(invalid("different cases or strategies"));
        }
        for (key, row) in &self.cases {
            let r = &other.cases[key];
            if (row.case_version, row.edges, &row.input_sha256)
                != (r.case_version, r.edges, &r.input_sha256)
            {
                return Err(invalid(&format!("changed input or version for {key:?}")));
            }
        }
        Ok(())
    }
}

impl Case {
    fn percentile(&self, p: usize) -> f64 {
        self.samples_ms[(p * self.samples_ms.len()).div_ceil(100) - 1]
    }
}

fn delta(old: f64, new: f64) -> Option<f64> {
    (old > 0.)
        .then(|| (new / old - 1.) * 100.)
        .filter(|x| x.is_finite())
}

pub fn compare(base: &Path, current: &Path) -> Result<()> {
    let before = Run::read(base)?;
    let after = Run::read(current)?;
    before.check(&after)?;
    for (key, a) in before.cases {
        let b = &after.cases[&key];
        println!(
            "{}",
            json!({"case_id":key.0,"strategy":key.1,
            "base_ms":[a.percentile(50),a.percentile(95)],"current_ms":[b.percentile(50),b.percentile(95)],
            "p50_change_pct":delta(a.percentile(50),b.percentile(50)),
            "p95_change_pct":delta(a.percentile(95),b.percentile(95))})
        );
    }
    Ok(())
}

/// Per-case tail latency and recorded execution metadata, without rerunning a kernel.
pub fn profile(path: &Path) -> Result<()> {
    let run = Run::read(path)?;
    let mut rows: Vec<_> = run.cases.into_values().collect();
    rows.sort_by(|a, b| b.percentile(95).total_cmp(&a.percentile(95)));
    for row in rows {
        println!(
            "{}",
            json!({"case_id":row.case_id,"strategy":row.strategy,"p50_ms":row.percentile(50),
            "p95_ms":row.percentile(95),"max_ms":row.samples_ms.last(),"execution":row.execution})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Value {
        json!({"schema_version":1,"unit":"ms","verified":true,"operator":"bfs","os":"linux","arch":"x86_64",
            "processor":null,"logical_cpus":2,"rayon_num_threads":null,"warmups":3,"samples_per_case":3,
            "engine_request":"cpu","debug_assertions":false,"rustc":"test",
            "cases":[{"case_id":"hub","case_version":1,"strategy":"full","edges":1,
            "input_sha256":"0".repeat(64),"samples_ms":[7,1,3],"p50_ms":90}]})
    }
    #[test]
    fn recomputes_and_rejects_drift() -> Result<()> {
        let run = Run::decode(fixture())?;
        let row = &run.cases[&("hub".into(), "full".into())];
        assert_eq!((row.percentile(50), row.percentile(95)), (3., 7.));
        assert_eq!(delta(0., 1.), None);
        assert_eq!(delta(4., 2.), Some(-50.));
        run.check(&Run::decode(fixture())?)?;
        let mut a = fixture();
        a["cases"][0]["input_sha256"] = json!("a".repeat(64));
        assert!(run.check(&Run::decode(a)?).is_err());
        let mut b = fixture();
        b["logical_cpus"] = json!(4);
        assert!(run.check(&Run::decode(b)?).is_err());
        let mut c = fixture();
        c["cases"] = json!([c["cases"][0], c["cases"][0]]);
        assert!(Run::decode(c).is_err());
        let mut d = fixture();
        d["cases"][0]["samples_ms"][1] = json!(-1);
        assert!(Run::decode(d).is_err());
        Ok(())
    }
}
