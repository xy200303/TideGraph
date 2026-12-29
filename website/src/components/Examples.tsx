import { ServerCodeBlock } from 'fumadocs-ui/components/codeblock.rsc'
import { Tab, Tabs } from 'fumadocs-ui/components/tabs'
import { sdkVersions, version } from '../site'

const snippets = [
  {
    label: 'Python',
    lang: 'python',
    install: 'pip install -U tidegraph',
    code: `import tidegraph as tg

# 1. Read CSV by column names, run PageRank & Leiden, and export WebGL HTML
g = tg.import_csv("edges.csv", src_col="from_id", dst_col="to_id", directed=False)
scores = g.pagerank(alpha=0.85)
labels, modularity = g.leiden(resolution=1.0)
g.export_html("communities.html", communities=labels, node_scores=scores)

# 2. Or define your own edge-building rule over node features (CPU / GPU / Cluster)
@tg.edge_kernel
def connect(u, v):
    dt = abs(u.ts_ms - v.ts_ms)
    return tg.edge(1.0 / (1.0 + dt * 0.001)) if dt <= 300_000 else tg.no_edge()

sim = tg.build_edges(connect, nodes=events, blocking=tg.block_bucket("city"), top_k=16)`,
  },
  {
    label: 'Rust',
    lang: 'rust',
    install: `cargo add --git https://github.com/xy200303/TideGraph \\\n  --tag v${version} tidegraph`,
    code: `use std::path::Path;
use tidegraph::{self as tg, CsvEdgeOpts, Engine};

fn main() -> tg::Result<()> {
    let opts = CsvEdgeOpts::new()
        .with_columns("from_id", "to_id", Some("score"))
        .with_cache_dir("./edge_cache");

    // 0.6 development API. Build the chunk index and read a 2-hop neighborhood.
    let huge = tg::import_csv_with(Path::new("100gb_edges.csv"), &opts, tg::LoadMode::Lazy)?;
    let pr = huge.pagerank_on(0.85, 50, 1e-6, Engine::Auto)?;
    let local = huge.subgraph(&[42, 1024], 2)?;
    println!("nodes={}, pr[0]={:.6}", local.num_nodes(), pr.scores[0]);
    Ok(())
}`,
  },
  {
    label: 'Go',
    lang: 'go',
    install: `go get github.com/xy200303/TideGraph/sdks/go@v${sdkVersions.go}`,
    code: `package main

import (
    "context"
    "fmt"
    "log"
    "github.com/xy200303/TideGraph/sdks/go/tidegraph"
)

func main() {
    ctx := context.Background()
    g, err := tidegraph.ImportCSVWithOptions(ctx, "edges.csv", tidegraph.CSVEdgeOptions{
        HasHeader: true,
        SrcCol:    "from_id",
        DstCol:    "to_id",
    })
    if err != nil { log.Fatal(err) }
    defer g.Close()

    scores, err := g.PageRank(ctx, 0.85, 50, 1e-6, tidegraph.EngineAuto)
    if err != nil { log.Fatal(err) }
    fmt.Printf("nodes=%d pr[0]=%.6f\\n", g.Nodes, scores[0])
}`,
  },
  {
    label: 'C++20',
    lang: 'cpp',
    install: 'cmake -S sdks/cpp -B build/cpp && cmake --build build/cpp',
    code: `#include <iostream>
#include <tidegraph/tidegraph.hpp>

int main() {
    tidegraph::CsvEdgeOpts opts{};
    opts.src_col = "from_id";
    opts.dst_col = "to_id";

    auto g = tidegraph::import_csv("edges.csv", opts);
    auto pr = g.pagerank(0.85f);
    auto [labels, modularity] = g.leiden(1.0f);
    std::cout << "nodes=" << g.num_nodes() << " Q=" << modularity << "\\n";
    return 0;
}`,
  },
]

export function Examples() {
  return (
    <Tabs items={snippets.map(s => s.label)} groupId="tidegraph-sdk" persist className="tg-examples">
      {snippets.map(({ label, lang, install, code }) => (
        <Tab key={label} value={label}>
          <ServerCodeBlock code={install} lang="bash" />
          <ServerCodeBlock code={code} lang={lang} />
        </Tab>
      ))}
    </Tabs>
  )
}
