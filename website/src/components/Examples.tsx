import { ServerCodeBlock } from 'fumadocs-ui/components/codeblock.rsc'
import { Tab, Tabs } from 'fumadocs-ui/components/tabs'

const snippets = [
  {
    label: 'Python',
    lang: 'python',
    code: `import tidegraph as tg

g = tg.import_csv(
    "edges.csv", has_header=True, directed=True,
    src_col="from_id", dst_col="to_id", mode="auto",
)
scores = g.pagerank(alpha=0.85, engine="cpu")
print(scores[2])`,
  },
  {
    label: 'Rust',
    lang: 'rust',
    code: `use std::path::Path;
use tidegraph::{self as tg, CsvEdgeOpts, Engine};

fn main() -> tg::Result<()> {
    let opts = CsvEdgeOpts::new()
        .with_directed(true)
        .with_columns("from_id", "to_id", None);
    let g = tg::import_csv_with(Path::new("edges.csv"), &opts, tg::LoadMode::Auto)?;
    let pr = g.pagerank_on(0.85, 50, 1e-6, Engine::Cpu)?;
    println!("{}", pr.scores[2]);
    Ok(())
}`,
  },
  {
    label: 'Go',
    lang: 'go',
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
        HasHeader: true, Directed: true,
        SrcCol:    "from_id",
        DstCol:    "to_id",
    })
    if err != nil { log.Fatal(err) }
    defer g.Close()

    scores, err := g.PageRank(ctx, 0.85, 50, 1e-6, tidegraph.EngineCPU)
    if err != nil { log.Fatal(err) }
    fmt.Printf("nodes=%d pr[2]=%.6f\\n", g.Nodes, scores[2])
}`,
  },
  {
    label: 'C++20',
    lang: 'cpp',
    code: `#include <iostream>
#include <tidegraph/tidegraph.hpp>

int main() {
    tidegraph::CsvEdgeOpts opts{};
    opts.directed = true;
    opts.src_col = "from_id";
    opts.dst_col = "to_id";

    auto g = tidegraph::import_csv("edges.csv", opts);
    auto pr = g.pagerank(0.85f, 50, 1e-6f, TG_ENGINE_CPU);
    std::cout << pr[2] << "\\n";
}`,
  },
]

export function Examples() {
  return (
    <Tabs items={snippets.map(s => s.label)} groupId="tidegraph-sdk" persist className="tg-examples">
      {snippets.map(({ label, lang, code }) => (
        <Tab key={label} value={label}>
          <ServerCodeBlock code={code} lang={lang} />
        </Tab>
      ))}
    </Tabs>
  )
}
