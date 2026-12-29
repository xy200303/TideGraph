//! Subgraph comparison driver for benchmarks/suites/storage_compare.py.
//! Synchronize before the first query and after the last to sample the process
//! working set separately from the elapsed time of each Rust call.
use std::{
    io::{self, Write},
    path::Path,
    time::Instant,
};
use tidegraph as tg;

const N: u32 = 262144;
const STEP: u32 = 4099;
const CHUNK: usize = 4096;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let [_, base, source, case] = args.as_slice() else {
        return Err("missing arguments".into());
    };
    let path = Path::new(base).join(source);
    if case == "write" {
        let edges: Vec<_> = (0..N).map(|u| (u, (u + STEP) % N, 1.0)).collect();
        let graph = tg::import_edges(Some(N as usize), &edges, true)?;
        graph.export_ipc(&path.join("plain"))?;
        graph.export_graphar(&path.join("ar"), CHUNK)?;
        let temporal: Vec<_> = edges
            .iter()
            .map(|&(s, d, w)| (s, d, w, s as i64 + 1))
            .collect();
        tg::import_temporal_edges(Some(N as usize), &temporal, true)?
            .export_ipc(&path.join("timed"))?;
        return Ok(());
    }
    let graph = if source == "ar" {
        tg::import_graphar(&path, tg::LoadMode::Lazy)?
    } else {
        tg::import_ipc(&path, CHUNK, tg::LoadMode::Lazy)?
    };
    let context = tg::ContextSubgraphOpts {
        anchors: vec![(0, 1.)],
        max_hops: if case == "reverse" { 1 } else { 3 },
        reverse_weight_scale: if case == "reverse" { 1. } else { 0. },
        bridge_anchors: false,
        degree_penalty: 0.,
        ..Default::default()
    };
    let causal = tg::CausalSubgraphOpts {
        seeds: vec![(0, None)],
        max_hops: 3,
        order: if source == "timed" {
            tg::CausalTimeOrder::StrictlyIncreasing
        } else {
            tg::CausalTimeOrder::None
        },
        ..Default::default()
    };
    let mut buffer = String::new();
    println!("ready");
    io::stdout().flush()?;
    io::stdin().read_line(&mut buffer)?;
    for _ in 0..34 {
        let start = Instant::now();
        let (ns, mut nodes, edges) = if case == "causal" {
            let result = graph.causal_subgraph(&causal)?;
            (
                start.elapsed().as_nanos(),
                result.nodes.iter().map(|v| v.node_id).collect::<Vec<_>>(),
                result.edges,
            )
        } else {
            let result = graph.context_subgraph(&context)?;
            (
                start.elapsed().as_nanos(),
                result.nodes.iter().map(|v| v.node_id).collect::<Vec<_>>(),
                result.edges,
            )
        };
        nodes.sort_unstable();
        let mut pairs: Vec<_> = edges
            .iter()
            .map(|e| (e.src, e.dst, e.weight, e.timestamp_ms))
            .collect();
        pairs.sort_by_key(|e| (e.0, e.1));
        println!("{}", serde_json::json!([ns, nodes, pairs]));
    }
    io::stdout().flush()?;
    io::stdin().read_line(&mut buffer)?;
    Ok(())
}
