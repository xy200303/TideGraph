"""Compute the interactive homepage network and the single-host partition check."""

import json
import math
import random
from pathlib import Path
import tidegraph as tg


def build():
    rng = random.Random(604)
    points, edges, anchors = [], set(), []
    for x, y, n, size in [
        (304, 204, 32, 108),
        (118, 144, 22, 87),
        (191, 335, 17, 73),
        (447, 91, 23, 82),
        (505, 281, 27, 98),
        (334, 381, 9, 50),
        (253, 52, 10, 49),
    ]:
        hub = len(points)
        anchors.append(hub)
        points.append([x, y])
        for i in range(1, n):
            for _ in range(500):
                angle = rng.uniform(0, math.tau)
                radius = size * math.sqrt(rng.random())
                p = [
                    round(x + radius * math.cos(angle)),
                    round(y + radius * math.sin(angle)),
                ]
                if min(math.dist(p, v) for v in points) > 19:
                    break
            points.append(p)
        for i in range(hub + 1, hub + n):
            closest = sorted(
                (j for j in range(hub, hub + n) if i != j),
                key=lambda j: math.dist(points[i], points[j]),
            )
            for j in closest[: rng.choice([2, 3, 3, 4])]:
                edges.add(tuple(sorted((i, j))))
            if i % 3 == 0 or math.dist(points[i], points[hub]) < size * 0.45:
                edges.add((hub, i))
    ends = anchors[1:] + [len(points)]
    for a, b in [
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 5),
        (0, 6),
        (1, 6),
        (1, 2),
        (2, 5),
        (4, 5),
        (3, 4),
        (3, 6),
    ]:
        links = sorted(
            (math.dist(points[i], points[j]), i, j)
            for i in range(anchors[a], ends[a])
            for j in range(anchors[b], ends[b])
        )
        for _, i, j in links[: 4 if a == 0 else 2]:
            edges.add((i, j))
    edges = sorted(edges)
    graph = tg.import_edges([(u, v, 1.0) for u, v in edges], directed=False)
    scores = graph.pagerank(engine="cpu")
    cluster = tg.register_inproc_cluster(2, name="demo_partitions")
    parallel = graph.pagerank(engine=cluster.name)
    if max(abs(a - b) for a, b in zip(scores, parallel, strict=True)) > 1e-5:
        raise ValueError("Partitioned PageRank disagrees with CPU")
    distances = [graph.bfs(v, engine="cpu") for v in range(len(points))]
    if max(map(max, distances)) >= len(points):
        raise ValueError("Disconnected graph")
    return dict(
        points=points,
        edges=edges,
        anchors=anchors,
        distances=distances,
        scores=[round(s, 7) for s in scores],
        parallel=[round(s, 7) for s in parallel],
    )


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "src/data/neighborhood.json"
    out.write_text(json.dumps(build(), separators=(",", ":")) + "\n", encoding="utf8")
