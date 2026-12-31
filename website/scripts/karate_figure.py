"""Builds website/src/data/karate.json for the archived 0.5.7 illustration.

Communities and PageRank come from TideGraph (`cargo run --manifest-path benchmarks/Cargo.toml --locked --example site_figure`).
networkx only supplies the dataset and the drawing positions.
"""

import json
import pathlib
import subprocess
import tempfile

import networkx as nx

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "website" / "src" / "data" / "karate.json"

W, H, PAD = 600, 340, 24


def main() -> None:
    g = nx.karate_club_graph()
    edges = sorted((min(u, v), max(u, v)) for u, v in g.edges())

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = pathlib.Path(tmp) / "karate.csv"
        csv_path.write_text("".join(f"{u},{v}\n" for u, v in edges), encoding="utf-8")
        run = subprocess.run(
            ["cargo", "run", "--quiet", "--release", "--locked", "--manifest-path", "benchmarks/Cargo.toml", "--example", "site_figure", "--", str(csv_path)],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    fig = json.loads(run.stdout.strip().splitlines()[-1])

    pos = nx.kamada_kawai_layout(g)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)

    def sx(x: float) -> float:
        return round(PAD + (x - min_x) / (max_x - min_x) * (W - 2 * PAD), 1)

    def sy(y: float) -> float:
        return round(PAD + (y - min_y) / (max_y - min_y) * (H - 2 * PAD), 1)

    nodes = [
        {"id": n, "x": sx(pos[n][0]), "y": sy(pos[n][1]), "c": fig["labels"][n], "pr": round(fig["pagerank"][n], 5)}
        for n in g.nodes()
    ]
    data = {
        "width": W,
        "height": H,
        "num_nodes": fig["num_nodes"],
        "num_edges": len(edges),
        "num_communities": fig["num_communities"],
        "modularity": round(fig["modularity"], 3),
        "nodes": nodes,
        "edges": edges,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT}: {fig['num_communities']} communities, Q = {fig['modularity']:.4f}")


if __name__ == "__main__":
    main()
