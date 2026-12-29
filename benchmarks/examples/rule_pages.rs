//! External-memory rule construction. One file-backed column, no resident
//! table or full reference graph. Run each case in a separate process.
#[path = "support/rss.rs"]
mod rss;

use std::{
    cell::{Cell, RefCell},
    fs::{self, File},
    io::{BufWriter, Read, Write},
    path::PathBuf,
    time::Instant,
};
use tidegraph::{
    BuildOpts, CancellationToken, CandidateBlocking, EdgeKernelSpec, Engine, Error,
    ExecutionPlanner, KernelExpr,
    Resource::{Host, Scratch},
    ResourceBudget, Result, RuleColumn, RuleWork, TopKSource,
};

const ROWS: usize = 1 << 22;
const BLOCK: usize = 8192;
const HUB: usize = BLOCK + 5;
const HOST: usize = 15 << 20;
const DISK: usize = 512 << 20;

struct Owned(PathBuf);
impl Drop for Owned {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn main() -> Result<()> {
    let case = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "bucket".to_owned());
    let policy = match case.as_str() {
        "bucket" => CandidateBlocking::BucketBy { col: "key".into() },
        "window" => CandidateBlocking::WindowBy {
            col: "key".into(),
            window: 1.,
            forward_only: true,
        },
        _ => return Err(Error::InvalidArgument("expected bucket or window".into())),
    };
    let bucket = case == "bucket";
    let path = std::env::temp_dir().join(format!("tg-rule-pages-{}", std::process::id()));
    fs::create_dir(&path)?;
    let root = Owned(path);
    let input = root.0.join("key.i64");
    {
        let mut out = BufWriter::new(File::create(&input)?);
        for id in 0..ROWS {
            let key = if bucket {
                if id < HUB { 0 } else { id.div_ceil(2) as i64 }
            } else {
                (1i64 << 55) + id as i64
            };
            out.write_all(&key.to_ne_bytes())?;
        }
        out.flush()?;
    }
    let file = RefCell::new(File::open(&input)?);
    let cursor = Cell::new(0);
    let read = |start: usize, values: &mut [i64]| -> Result<usize> {
        if start != cursor.get() || values.len() > BLOCK {
            return Err(Error::Internal("input replayed or oversized".into()));
        }
        file.borrow_mut()
            .read_exact(bytemuck::cast_slice_mut(values))?;
        cursor.set(start + values.len());
        Ok(values.len())
    };
    let columns = [RuleColumn::I64("key", &read)];
    let spec = EdgeKernelSpec::new(KernelExpr::constant(1.))
        .with_tile_nodes(BLOCK)
        .with_top_k(1)
        .with_blocking(policy);
    let opts = BuildOpts::from_rule(&spec).with_out_dir(root.0.join("graph"));
    let budget = ResourceBudget::new("paged-rule", [(Host, HOST), (Scratch(0), DISK)]);
    let planner = ExecutionPlanner::new(budget.clone());
    let work = RuleWork::current();
    let start = Instant::now();
    let result = planner.build_top_k_stream(
        TopKSource::RuleBlocks {
            num_nodes: ROWS,
            columns: &columns,
            spec: &spec,
        },
        &opts,
        Some(Engine::Cpu),
        &CancellationToken::default(),
    )?;
    let elapsed_ms = start.elapsed().as_millis();
    let observed = work.since();
    let peak = rss::peak_working_set_bytes();
    let stats = result
        .rule_pages
        .ok_or_else(|| Error::Internal("no page stats".into()))?;
    let plan = &result.plan;
    let host = budget.usage(Host)?;
    let disk = budget.usage(Scratch(0))?;
    if cursor.get() != ROWS
        || file.borrow().metadata()?.len() != (ROWS * 8) as u64
        || observed.expressions_compiled != 1
        || observed.tile_pairs as usize != stats.target_reads
        || host.peak_bytes > HOST * 4 / 5
        || disk.peak_bytes > DISK
        || disk.reserved_bytes != 0
        || stats.target_reads + stats.skipped_pairs != plan.tiles * plan.tiles
        || stats.staged_bytes != 12 * ROWS
        || stats.source_reads != plan.tiles
        || stats.input_peak_bytes != 16 * BLOCK
        || stats.index_peak_bytes != 4 * BLOCK
        || stats.heap_peak_bytes != 12 * BLOCK
        || result.local_tile_peak_bytes != Some(16 * BLOCK + 8)
    {
        return Err(Error::Internal(format!(
            "invalid rule measurements: {stats:?}, {host:?}, {disk:?}"
        )));
    }
    let graph = result
        .graph
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("expected disk graph".into()))?;
    let mut verified = 0;
    for block in 0..graph.num_chunks {
        let page = graph.read_chunk(block)?;
        if page.start_node != verified {
            return Err(Error::Internal("non-contiguous output".into()));
        }
        for u in page.start_node..page.start_node + page.num_nodes {
            let (ids, weights) = page.neighbors_of_global(u);
            let next = if bucket && u < HUB {
                usize::from(u == 0)
            } else if bucket && u.is_multiple_of(2) {
                u - 1
            } else {
                u + 1
            };
            if if next == ROWS {
                !ids.is_empty() || !weights.is_empty()
            } else {
                ids != [next as u32] || weights != [1.]
            } {
                return Err(Error::Internal(format!("wrong paged edge at {u}")));
            }
            verified += 1;
        }
    }
    if verified != ROWS || graph.num_edges != ROWS - 1 {
        return Err(Error::Internal("incorrect output dimensions".into()));
    }
    println!(
        "{}",
        serde_json::json!({
            "case":case, "debug_assertions":cfg!(debug_assertions), "plan":plan,
            "input_file_bytes":ROWS*8, "full_index_bytes":ROWS*4,
            "host_limit_bytes":HOST, "scratch_limit_bytes":DISK,
            "observed":stats, "output_tile_peak_bytes":result.local_tile_peak_bytes,
            "peak_host_reserved_bytes":host.peak_bytes, "peak_scratch_reserved_bytes":disk.peak_bytes,
            "peak_working_set_bytes":peak, "elapsed_ms":elapsed_ms,
            "verified_rows":verified, "verified_edges":graph.num_edges,
            "compiled":observed.expressions_compiled, "tile_pairs":observed.tile_pairs,
        })
    );
    Ok(())
}
