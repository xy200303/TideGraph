# TideGraph vs GraphScope: single-machine head-to-head

Answers one question with numbers: **on one machine, is TideGraph's local path faster than
GraphScope, and by how much?** The answer decides two things: what `Engine::Auto` should route to,
and what we are allowed to claim in the README.

## What runs where

| Side | Requirements |
| --- | --- |
| **GraphScope** | Linux or macOS; on Windows use **WSL2**. Docker must be running: the standalone client (`cluster_type="hosts"`) still starts every engine in a container on localhost. Minimum 4 cores / 8 GB. First run pulls GB-scale images. |
| **TideGraph** | Any platform. `pip install tidegraph` (the published wheel) or `maturin develop` from `sdks/python`. |

GraphScope does not run natively on Windows, so the fair setup is: **both sides inside the same
WSL2 distro**, same CPU quota, data on the WSL native filesystem (not `/mnt/c`, which is slow
enough to distort the load timings).

## Steps

```bash
# 1. One deterministic graph for both sides (seeded, sha256 recorded in dataset.json)
python gen_graph.py --nodes 1000000 --avg-degree 10 --out-dir data/1m

# 2. GraphScope side (inside WSL2, Docker running)
pip install graphscope
python bench_gs.py --data data/1m --workers 1 --runs 5 --out results/gs-1m-w1.json

# 3. TideGraph side (same WSL2 distro, same core count)
pip install tidegraph==0.3.0
python bench_tg.py --csv data/1m/edges.csv --threads 1 --runs 5 --out results/tg-1m-w1.json

# 4. Join
python compare.py results/tg-1m-w1.json results/gs-1m-w1.json
```

Repeat with `--workers 4` / `--threads 4` (and 8) to see how each side scales. The interesting
number is not the absolute time but **the ratio at 1, 4 and 8 cores**.

## Fairness rules

1. **Same input file.** Both sides load `edges.csv` (no GraphAr or schema advantage for either).
2. **Same machine and CPU budget.** Run both in the same WSL2 distro; keep `num_workers` and
   thread counts paired (1↔1, 4↔4). Do not compare 1 worker against 16 threads.
3. **Cold start means "process or session ready", warm means "after one warm-up".** Report both.
4. **GraphScope's `project()` is measured separately.** It projects the property graph into the
   analytical engine; it belongs to setup, not to the algorithm.
5. **Every result records**: CPU model, RAM, both versions, both flags, and the `dataset.json`
   sha256. A number without those is not admissible.

## Known differences to state in the report

- PageRank convergence criteria differ; record `max_iters` / `tol` for both and compare the
  resulting vectors (sum ≈ 1, top-K overlap), not just the runtime.
- GraphScope's `triangles` (and `louvain`) only exist in recent releases; `bench_gs.py` records
  `unsupported` instead of failing so older versions still produce a usable table.
- Container memory limits and cgroup accounting make "peak RAM" not directly comparable; for
  GraphScope report the container limit and the configured engine memory.

## Outputs

`results/*.json` hold raw measurements and are meant to be committed next to the README claim they
support. `compare.py` prints the join; nothing else reads these files.
