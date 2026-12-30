//! Benchmarks are consumers of the public Rust SDK. No production crate depends on this workspace.
use tg_bench::{comparison, operators, report};

use std::{env, path::Path, process::Command};
use tidegraph::{Error, Result};

const USAGE: &str = "tg-bench verify <bfs_cache|mst|operator_cost|pagerank|sbm> or tg-bench bench <bfs_cache|mst|operator_cost|pagerank|sbm> [--out NEW_DIRECTORY]\ntg-bench profile RUN\ntg-bench compare BASE CURRENT";

fn verify_parity() -> Result<()> {
    const TEST: &str = "mst_reference::both_layouts_match_the_input_forest";
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let result = Command::new("cargo")
        .current_dir(root)
        .args([
            "test",
            "--locked",
            "-p",
            "tidegraph",
            "--test",
            "disk_parity",
            TEST,
            "--",
            "--exact",
            "--test-threads=1",
        ])
        .output()?;
    let stdout = String::from_utf8_lossy(&result.stdout);
    if !result.status.success()
        || !stdout.contains(&format!("test {TEST} ... ok"))
        || !stdout.contains("test result: ok. 1 passed;")
    {
        return Err(Error::Runtime(format!(
            "expected exactly one passing MST reference test\n{stdout}\n{}",
            String::from_utf8_lossy(&result.stderr)
        )));
    }
    eprintln!("{TEST} passed");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let (verify, name, output) = match args.as_slice() {
        [cmd] if cmd == "--help" || cmd == "-h" => {
            println!("{USAGE}");
            return Ok(());
        }
        [cmd, path] if cmd == "profile" => return comparison::profile(Path::new(path)),
        [cmd, base, current] if cmd == "compare" => {
            return comparison::compare(Path::new(base), Path::new(current));
        }
        [cmd, name] if cmd == "verify" => (true, name, None),
        [cmd, name] if cmd == "bench" => (false, name, None),
        [cmd, name, flag, dir] if cmd == "bench" && flag == "--out" && !dir.is_empty() => {
            (false, name, Some(Path::new(dir)))
        }
        _ => return Err(Error::InvalidArgument(USAGE.into())),
    };
    if output.is_some_and(Path::exists) {
        return Err(Error::InvalidArgument(
            "output directory already exists".into(),
        ));
    }
    let mut report = report::Report::new(verify);
    match name.as_str() {
        "sbm" => operators::sbm::run(&mut report)?,
        "pagerank" => operators::pagerank::run(&mut report)?,
        "bfs_cache" => operators::bfs_cache::run(&mut report)?,
        "operator_cost" => operators::operator_cost::run(&mut report)?,
        "mst" => {
            if verify {
                verify_parity()?;
            }
            operators::mst::run(&mut report)?;
        }
        _ => return Err(Error::InvalidArgument(USAGE.into())),
    }
    report.finish(name, output, verify)
}
