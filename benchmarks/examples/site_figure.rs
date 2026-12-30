//! Computes the karate-club figure shown on the documentation home page.
//!
//! Input: an undirected edge list CSV (`src,dst`, no header) with integer node IDs `0..n`.
//! Output (stdout): JSON with Leiden labels, modularity and PageRank scores, indexed by the
//! original node IDs. `import_edges` keeps IDs as given; `import_csv` would renumber them in
//! order of first appearance.
//! Regenerate with `python website/scripts/karate_figure.py`.

use std::error::Error;
use std::path::PathBuf;

use serde::Serialize;
use tidegraph as tg;

#[derive(Serialize)]
struct Figure {
    num_nodes: usize,
    num_edges: usize,
    num_communities: usize,
    modularity: f64,
    labels: Vec<u32>,
    pagerank: Vec<f32>,
}

fn main() -> Result<(), Box<dyn Error>> {
    let path: PathBuf = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: site_figure <edges.csv>")?;

    let text = std::fs::read_to_string(&path)?;
    let mut edges: Vec<(u32, u32, f32)> = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (u, v) = line.split_once(',').ok_or("expected `src,dst` per line")?;
        edges.push((u.trim().parse()?, v.trim().parse()?, 1.0));
    }

    let g = tg::import_edges(None, &edges, false)?;
    let communities = g.leiden(1.0)?;
    let pr = g.pagerank(0.85, 100, 1e-6)?;

    let fig = Figure {
        num_nodes: g.num_nodes(),
        num_edges: g.num_edges(),
        num_communities: communities.num_communities,
        modularity: communities.modularity,
        labels: communities.labels.into_vec(),
        pagerank: pr.scores.into_vec(),
    };
    println!("{}", serde_json::to_string(&fig)?);
    Ok(())
}
