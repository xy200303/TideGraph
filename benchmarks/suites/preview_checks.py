"""Independent correctness fixtures for the 0.6.0 report. No timing claims."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import tidegraph as tg
import tidegraph._native as native


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    path = parser.parse_args().out
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise ValueError("Run in a clean checkout")
    results = {}

    def reject(key, call, expected=tg.InvalidArgumentError):
        try:
            call()
        except expected as error:
            results[key] = type(error).__name__
        else:
            raise ValueError(f"{key} accepted invalid input")

    for value, key in [(float("nan"), "NaN"), (float("inf"), "infinity")]:
        reject(key, lambda v=value: tg.import_edges([(0, 1, v)], directed=True))
    reject(
        "endpoint", lambda: tg.import_edges([(0, 3, 1.0)], directed=True, num_nodes=3)
    )
    reject("indptr", lambda: tg.import_csr(2, [0, 1, 0], [1], [1.0]))
    reject("indices", lambda: tg.import_csr(2, [0, 1, 1], [3], [1.0]))
    isolated = tg.import_edges([], num_nodes=4, directed=True)
    reject("source", lambda: isolated.bfs(4, engine="cpu"))
    reject("GPU SCC", lambda: isolated.scc(engine="gpu"), tg.BackendUnsupportedError)
    n = 65536
    chain = [(i, i + 1, 1.0) for i in range(n - 1)]
    for key, graph, expected, components in [
        ("isolates", isolated, [0] + [2**32 - 1] * 3, 4),
        ("chain", tg.import_edges(chain, directed=True), list(range(n)), n),
        (
            "cycle",
            tg.import_edges([*chain, (n - 1, 0, 1.0)], directed=True),
            list(range(n)),
            1,
        ),
        (
            "star",
            tg.import_edges([(0, i, 1.0) for i in range(1, n)], directed=True),
            [0] + [1] * (n - 1),
            n,
        ),
    ]:
        distances = graph.bfs(0, engine="cpu")
        labels = graph.scc(engine="cpu")
        if (
            distances != expected
            or len(labels) != len(expected)
            or len(set(labels)) != components
        ):
            raise ValueError(key)
        results[key] = {"bfs_matches": len(distances), "scc_count": len(set(labels))}
    with path.open("x", encoding="utf8") as f:
        json.dump(
            {
                "revision": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "native_sha256": hashlib.sha256(
                    Path(native.__file__).read_bytes()
                ).hexdigest(),
                "results": results,
            },
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
