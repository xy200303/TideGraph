---
description: Engineering standards for the TideGraph Rust engine, distributed execution, C ABI, SDKs, and contributor workflow
---

# TideGraph engineering guide

TideGraph is a high-performance graph computing engine written in Rust with support for distributed execution. These rules apply to everyone writing code, reviewing changes, or maintaining documentation in this repository.

## Contents

| Section | Quick links |
| --- | --- |
| [1. Engineering principles](#1-engineering-principles) | [Design decisions](#11-design-decisions) · [Architecture and safety](#12-architecture-and-safety) |
| [2. Repository layout](#2-repository-layout) | [Project tree](#21-project-tree) · [Rust packages](#22-rust-packages) · [Module organization](#23-module-organization) |
| [3. Operator and API contracts](#3-operator-and-api-contracts) | [Graph semantics](#31-graph-semantics) · [Dispatch](#32-dispatch) · [Workspaces](#33-workspaces) · [Extensions](#34-extensions) · [Naming](#35-naming) |
| [4. Quality gates and documentation standards](#4-quality-gates-and-documentation-standards) | [Collaboration](#41-collaboration) · [Checks](#42-pre-commit-checks) · [Evidence](#43-correctness-and-performance) · [Releases](#44-versions-and-releases) · [Writing](#45-documentation) |

## 1. Engineering principles

Follow the [project and operator development standards](docs/README.md#%E9%A1%B9%E7%9B%AE%E4%B8%8E%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E6%A0%87%E5%87%86). Protect correctness, data integrity, resource limits, and explicit user choices first. When performance differences fall within measurement noise, keep the simpler implementation.

### 1.1 Design decisions

| Principle | What to verify in review |
| --- | --- |
| Keep the public API simple | One `Graph` works across import, construction, and analysis. Test both defaults and explicit constraints. Report which constraint prevented execution. |
| Make operators easy to extend | An equivalent kernel needs only an implementation, registration, and tests. Keep the public signature stable and backend selection out of SDKs and hot loops. |
| Make execution easy to diagnose | Explain a plan without executing the operator. Trace a slow or failed run to its snapshot, stage, actual kernel, conversions, resource peaks, and failure point. |
| Make performance reproducible | Check results and execution constraints first. Compare cold and warm runs on identical inputs. Keep the benchmark harness independent of production code. |

- Identify the current caller and what would break if a layer disappeared. Prefer a function, borrow, enum, or mature library. Introduce a generic interface only for interchangeable implementations or a security, device, or process boundary.
- Keep one source of truth. Derive capabilities from typed entry points and read algorithm and kernel names from the bound plan. Never register layouts twice, run an operator to probe support, or assign versions to individual operators, algorithms, or kernels.
- Remove unused placeholders, forwarding layers, ineffective locks, and compatibility branches with no callers. Preserve diagnostic errors, explicit backend constraints, integrity checks, and resource release tests. See the [architecture simplification decisions](docs/releases/0.6.0/%E6%9E%B6%E6%9E%84%E7%B2%BE%E7%AE%80%E5%86%B3%E7%AD%96.md#%E9%81%BF%E5%85%8D%E8%BF%87%E5%BA%A6%E8%AE%BE%E8%AE%A1).

### 1.2 Architecture and safety

1. **Run without GPU drivers by default.**
   - Keep `cargo build` CPU-only (`arrow-rs`, `parquet`, `memmap2`, `rayon`, `roaring`, `pulp`, `lru`, `petgraph`, `csv`). Gate PTX via `cudarc` and shaders via `wgpu` behind `gpu`. Load `libcugraph_c`, `libhipgraph_c`, and `libgraphblas` only on demand via `libloading`.
   - Only `Engine::Auto` may fall back to Rust CPU. Honor explicit `Engine::Gpu`, `"cuda"`, and `"wgpu"` at every [configuration level](#32-dispatch), including `TIDEGRAPH_ENGINE=gpu`. Reject `DeviceType::Cpu` adapters such as `WARP / llvmpipe`.
   - Immediately return `Error::BackendNotAvailable` or `Error::BackendUnsupported` for missing GPU support, absent physical hardware, device memory or register limits, or unsupported algorithms such as `leiden`, `louvain`, `scc`, `astar`, and `mst`.
2. **Contain panics at every FFI boundary.**
   - Protect every `extern "C"` entry point in `crates/ffi` with `std::panic::catch_unwind`. Map panics to `TgStatus` through [ffi_guard](crates/ffi/src/guard.rs) for status-returning functions. Use the `Arrow C Data Interface` (`ArrowArray` / `ArrowSchema`) for zero-copy transfer of large arrays.
   - Never call `.unwrap()` or `.expect()` outside tests in core crates. Define errors with `thiserror` and return `tidegraph::Result<T>` (`std::result::Result<T, tidegraph::Error>`).
3. **Keep execution local unless the caller requests distributed work.**
   - Register pluggable engines through `BackendRegistry`. `Engine::Auto` compares only `LocalCpu` and `LocalGpu` by cost. Explicit distributed requests (`"graphscope"`, `"distributed"`) must fail immediately with the typed backend errors above if unavailable or unsupported.
   - Serve `TideGraphService` and `Apache Arrow Flight` on one `tonic` HTTP/2 endpoint (`--listen`) with `/readyz`. By default `tidegraphd` binds to `127.0.0.1:7687` without credentials and `0.0.0.0:7687` with a token or explicit `--insecure-no-auth`.
   - Use `FlightService::do_exchange` for supersteps and large tables. Exchange sparse boundary data directly between peers and use $O(\log P)$ collective reductions. External engines such as GraphScope may consume `Apache GraphAr` directly.
   - Allowed transports are `inproc`, Arrow Flight over gRPC, PostgreSQL `COPY (FORMAT BINARY)`, same-host `memmap` or Vineyard, and `object_store` reading `GraphAr` Parquet shards from S3, OSS, or COS.
   - Document each new cross-host path in code and [`TrafficModel`](crates/distributed/src/transport.rs). Record messages per round, total byte complexity, and scaling with boundary vertices. Count bytes and messages in both directions. Prune partitions to avoid broadcasts.
   - Never use a unidirectional ring with $O(P)$ serial hop latency. Do not implement general-purpose transactional storage, private binary RPC framing, or application-level token buckets for artificial network limits.
4. **Keep vertex and edge loops allocation-free.**
   - Never allocate on the heap, probe system headroom, or lock a global budget per item. Reuse buffers and Top-$K$ min-heaps per batch. Grow capacity through the [workspace](#33-workspaces).
   - Fuse intersection, threshold filtering at $\tau$, and in-place Top-$K$ updates inside the kernel. Never materialize an unpruned dense `Tile x Tile` matrix.
5. **Keep SDKs thin.** Limit `sdks/go`, `sdks/python`, and `sdks/cpp` to idiomatic bindings, lifetimes, error conversion, zero-copy Arrow bridges, and remote clients. Implement algorithms, scheduling, and flow control in Rust.

## 2. Repository layout

### 2.1 Project tree

Start with the [architecture overview](docs/README.md). Check the [directory conventions and target tree](docs/architecture/%E9%A1%B9%E7%9B%AE%E7%9B%AE%E5%BD%95%E4%B8%8E%E6%A8%A1%E5%9D%97%E4%BE%9D%E8%B5%96.md#%E7%9B%AE%E5%BD%95%E7%BB%84%E7%BB%87%E8%A7%84%E8%8C%83) before adding files. The tree groups tracked paths by purpose. The [package table](#22-rust-packages) expands `crates/` in dependency order.

```text
TideGraph/
├── Cargo.toml  Cargo.lock  versions.toml
├── AGENTS.md  README.md  README.zh-CN.md  CHANGELOG.md
├── LICENSE-APACHE  LICENSE-MIT  .gitignore  .dockerignore
├── crates/                              Rust workspace packages
├── include/tidegraph.h                  Public C99 ABI
├── proto/tidegraph/v1/tidegraph.proto   gRPC service contract
├── sdks/
│   ├── python/                          PyO3 and maturin, Python API and Flight client
│   ├── go/                              Local cgo bindings and pure Go remote client
│   └── cpp/                             C++20 headers and CMake package
├── tests/
│   ├── parity/                          Backends and storage modes
│   ├── ffi_smoke/                       Native interface checks
│   ├── fixtures/operators/              Shared reference inputs and outputs
│   └── learning/                        Graph learning integration
├── benchmarks/                          Independent Cargo project and reproduction scripts
├── docs/
│   ├── README.md                        Architecture and development standards
│   ├── architecture/                    Design guides and module boundaries
│   ├── adr/                             Architecture decision records
│   ├── releases/                        Plans, migrations, and acceptance evidence
│   ├── benchmarks/                      Methods, measurements, and technical reports
│   └── assets/                          Architecture diagrams
├── website/
│   ├── src/content/docs/                Bilingual user documentation
│   ├── src/pages/                       Website pages
│   └── public/                          Static files
├── assets/                              Project artwork
├── scripts/                             Architecture, ABI, version, and release checks
├── .github/workflows/                   CI, documentation, and distribution
├── Dockerfile                           Container build
└── deploy/docker-compose.yml            Service deployment
```

### 2.2 Rust packages

Use short directory names under `crates/` without a `tidegraph-` prefix. Internal packages use `tg-*` to avoid names such as Rust's `::core`. The sole public Rust facade is `crates/tidegraph` (`use tidegraph as tg;`).

| Directory under `crates/` | Cargo package | Responsibility |
| --- | --- | --- |
| [core](crates/core/) | `tg-core` | Arrow CSR, IDF, CSV, GraphAr, mmap, snapshots, budgets, and workspace containers. Provides the zero-copy `petgraph::visit` adapter. |
| [model](crates/model/) | `tg-model` | Borrowed `GraphView`, `Fragment`, schema, and snapshot-scoped backend caches |
| [statistics](crates/statistics/) | `tg-statistics` | Statistical model definitions, parameters, results, and validation |
| [backend](crates/backend/) | `tg-backend` | Typed operator contracts, capabilities, engine registry, and routing |
| [kernels-cpu](crates/kernels-cpu/) | `tg-kernels-cpu` | CPU graph construction kernels |
| [kernels-gpu](crates/kernels-gpu/) | `tg-kernels-gpu` | GPU graph construction, device programs, and buffers |
| [statistics-cpu](crates/statistics-cpu/) | `tg-statistics-cpu` | CPU statistical solvers and numerical kernels |
| [analytics-cpu](crates/analytics-cpu/) | `tg-analytics-cpu` | CPU analytics, out-of-core operators, and statistical plugin integration |
| [analytics-gpu](crates/analytics-gpu/) | `tg-analytics-gpu` | GPU analytics, out-of-core operators, and partitioned computation |
| [runtime](crates/runtime/) | `tg-runtime` | Graph handles, plans, task resources, checkpoints, and learning batches |
| [distributed](crates/distributed/) | `tg-distributed` | Partitioning, workers, exchange, reductions, and cluster plugins |
| [tidegraph](crates/tidegraph/) | `tidegraph` | Public Rust API and explicit registration |
| [ffi](crates/ffi/) | `tg-ffi` | C exports and the `tidegraph_ffi` library target |
| [server](crates/server/) | `tg-server` | `tidegraphd`, listeners, authentication, and service adapters |

Arrows point from a consumer to its dependencies. One path through the dependency graph is `tidegraph / tg-server / tg-ffi` → `tg-distributed` → `tg-runtime` → `tg-analytics-{cpu,gpu}` or `tg-kernels-{cpu,gpu}` → `tg-backend` → `tg-model` → `tg-core`.

Check direct edges against the [per-package dependency table](docs/architecture/%E9%A1%B9%E7%9B%AE%E7%9B%AE%E5%BD%95%E4%B8%8E%E6%A8%A1%E5%9D%97%E4%BE%9D%E8%B5%96.md#%E7%94%9F%E4%BA%A7%E5%8C%85%E4%BE%9D%E8%B5%96) and `cargo metadata --locked --no-deps --format-version 1`. Within the workspace, production packages may depend only on approved packages listed above them.

- `tg-backend` depends on `tg-statistics` for contracts. `tg-analytics-cpu` calls solvers through `tg-statistics-cpu`. GPU analytics may reuse the device context from GPU graph construction.
- Both construction kernel packages operate only on host or device memory. They must never access files, environment variables, or the network.
- Workers use `tg-runtime` for local execution. The runtime calls registered cluster plugins through backend contracts. Keep `tg-distributed` out of the runtime's dependencies.
- Production packages must never depend on `benchmarks/`. The Rust workspace, Python extension, and benchmark project have separate lockfiles.

### 2.3 Module organization

- Keep implementation, private types, tests, and resources together. Export only required contracts. Avoid new packages, reverse dependencies, or forwarding layers for directory cleanup.
- **Use `foo.rs` for a leaf and `foo/mod.rs` for a multi-file module.** Never keep `foo.rs` beside `foo/`. Move the parent in the same change as its first child. Apply recursively to all Rust code, including tests, examples, Python bindings, and benchmarks.
- Reserve `lib.rs` for declarations, assembly, and exports, `main.rs` for process entry, and `mod.rs` for declarations, controlled exports, and essential shared types. Give algorithms, I/O, codecs, workspace policy, and large tests named files. Default to private, widening to `pub(super)` or `pub(crate)` as needed.
- Multi-file Cargo targets use `tests/foo/main.rs` or `examples/foo/main.rs`. Helpers use `mod.rs`. Update explicit targets in manifests. Follow language conventions for Go, Python, C++, and resources. Never bypass layout checks with `#[path]`, `include!`, or duplicate entry points.
- Separate moves from behavior changes. Update resource paths, test discovery, scripts, and links together. Verify exports, features, test lists, and dependency direction.
- Review handwritten files at 1,000 physical lines in the [responsibility review list](docs/releases/0.6.0/%E5%A4%A7%E5%9E%8B%E6%96%87%E4%BB%B6%E6%8B%86%E5%88%86%E4%B8%8E%E9%AA%8C%E6%94%B6.md#%E5%89%A9%E4%BD%99%E5%A4%A7%E6%96%87%E4%BB%B6%E6%B8%85%E5%8D%95). Moving code into `mod.rs` or splitting by line count alone cannot resolve a review item. Do not extend the [migration baseline](docs/releases/0.6.0/0.6.0%E9%98%B6%E6%AE%B5%E9%AA%8C%E6%94%B6%E8%AE%B0%E5%BD%95.md#%E7%9B%AE%E5%BD%95%E4%B8%8E%E5%A4%A7%E6%96%87%E4%BB%B6%E5%9F%BA%E7%BA%BF). See [D0 through D5](docs/releases/0.6.0/%E5%88%86%E9%98%B6%E6%AE%B5%E9%87%8D%E6%9E%84%E8%AE%A1%E5%88%92.md#%E7%9B%AE%E5%BD%95%E8%BF%81%E7%A7%BB%E4%B8%8E%E8%87%AA%E5%8A%A8%E6%A3%80%E6%9F%A5).

## 3. Operator and API contracts

### 3.1 Graph semantics

Keep direction, loading mode, algorithm, and engine independent. `mode=auto` never infers direction. Use the same `Graph` for directed and undirected inputs.

- `import_*` reads an existing graph topology. File and database entry points use `mode=auto|full|lazy`. The `auto` mode chooses based on resources and input. The `full` mode requires full residency. The `lazy` mode reads blocks on demand. `CSV` supports named columns and a separate vertex table. In-memory edge lists and CSR build resident graphs directly.
- `export_*` persists graph topology through `export_graphar`, `export_ipc`, or `export_csv`.
- `load_features_csv` and `load_features_parquet` take `FeatureLoadOpts` to specify `node_col`, `features_col`, `mode`, and resource limits. With `lazy`, retain global IDF and read Arrow IPC feature blocks on demand. `encode_features_slice` and `load_vectors` accept in-memory data.
- `build_*` functions **compute a new `Graph`** from features or dense vectors through operators such as `build_jaccard`, `build_minhash`, and `build_cosine_knn`.

The field groups below describe the existing Rust types. Use the linked definitions when implementing an operator.

| Contract | Fields and invariants |
| --- | --- |
| [EdgeCounts](crates/core/src/counts.rs) | `(entries, logical, self_loops)`. `num_edges` counts CSR entries. `logical_num_edges` counts each retained relationship once. Directed entries equal logical edges. Undirected entries equal `2 * logical - self_loops`. Count parallel edges separately. |
| [BackendCache](crates/model/src/cache.rs) | Key by `(TypeId, CacheScope)` within one immutable snapshot. Scope includes device, layout, precision, partition version, and optional feature version. A mutation must isolate the new snapshot's cache. |
| [KernelBinding](crates/runtime/src/planner/mod.rs) | `(engine, engine_source, backend, backend_generation, kernel)` identifies the bound implementation. A backend replacement must leave in-flight calls attached to the original owner. |

Use CSR for outgoing adjacency and build CSC when incoming traversal needs it. Neither a reverse index nor a device copy adds logical edges. Load small and medium inputs directly from CSV edge or feature tables or in-memory edge lists. Persist very large graphs in chunked `Apache GraphAr` (Parquet) and `Arrow IPC mmap`. Use Arrow Flight for cross-host batches.

### 3.2 Dispatch

Single-host users need no engine `Context` or manual `.to_gpu()` or `.to_cpu()` calls. Keep Go cancellation contexts separate from engine setup. Resolve `Engine` in descending priority from the call argument, `use_engine` scope, global `set_engine`, `TIDEGRAPH_ENGINE`, then `Auto`. Use `engine=` in Python or `*_on(Engine)` in Rust for a single call.

- Preserve the requested algorithm, precision, sample count, graph version, loading mode, device, and execution scope. Match kernels by typed signature, algorithm, and layout. Bind the concrete entry point before the hot loop. Split kernels only when their computation or access contracts differ.
- `Graph` exposes `InMemory` and `DiskScanned` storage through borrowed views. Block kernels must never import the entire graph. Disk paths that require full CSR must declare materialization, check the budget, and test zero-budget behavior. See [ADR 0002](docs/adr/0002-operator-dispatch-and-memory.md).

### 3.3 Workspaces

Operators decide **when and how much to allocate**. The [runtime](crates/runtime/src/planner/) coordinates shared resources. The [workspace](crates/core/src/workspace/) manages capacity and release. Storage protects active borrows and releases dirty pages only after successful writeback.

- **Plan with estimates.** Use estimates to select an implementation, initial batch size, and concurrency. Never enforce an estimated peak as a hard cap, require worst-case preallocation, or duplicate kernel buffer lists in the runtime. Enforce explicit limits, device limits, input integrity, and ownership checks.
- **Allocate on demand.** Prefer borrowed slices. Use the task's `Workspace` to allocate, grow, reuse, and release frontiers, queues, hash tables, batches, and results. Group same-phase columns when useful. Reuse current and next columns across iterations.
- **Use the [workspace API](docs/architecture/%E7%AE%97%E5%AD%90%E5%B9%B6%E5%8F%91%E4%B8%8E%E5%86%85%E5%AD%98%E7%AE%A1%E7%90%86.md#%E7%AE%97%E5%AD%90%E7%9A%84%E5%88%86%E9%85%8D%E6%8E%A5%E5%8F%A3).** Production operators must never allocate state with `Vec::new`, `Vec::with_capacity`, `vec!`, `to_vec()`, direct `collect()`, or native queues, heaps, or hash tables. Do not bypass this with aliases, copies, or placeholder arrays. Scalars, fixed stack arrays, and fixed registration handles are allowed. Limit fixed-column factories to transport and output adapters with clear ownership.
- **Keep the fast path local.** Compute within granted capacity without per-item accounting. The runtime coordinates reclamation for large increases. Kernels never probe global headroom, change limits, or evict other tasks' data. Optional diagnostics must add no per-item counters, computation, or full-data transfers to the default path.
- **Account for live capacity.** Allocate and charge in one operation across vertices, edges, threads, partitions, and in-flight batches. Count overlapping buffers during growth and capacity retained after `clear()` or pooling. On failure preserve valid data and roll back unused grants.
- **Transfer ownership once.** Never reserve by row count and collect separately. Move the result and its actual capacity grant together through routing, backend, and FFI. Use `adopt_column` to validate and take over plugin output. Release grants only after transfers, device work, and borrows finish.
- **Preserve semantics [under pressure](docs/architecture/%E7%AE%97%E5%AD%90%E5%B9%B6%E5%8F%91%E4%B8%8E%E5%86%85%E5%AD%98%E7%AE%A1%E7%90%86.md#%E5%B8%B8%E6%80%81%E4%B8%8E%E5%8E%8B%E5%8A%9B%E4%B8%8B%E7%9A%84%E6%89%A7%E8%A1%8C%E8%A7%84%E5%88%99).** Skip failed optional prefetches. At safe points, shrink windows, reduce concurrency, or use an existing equivalent spill path. Spilling is optional. Bound retries, then return a typed error. Never advance a partial iteration, repeat callbacks, or publish partial results.

### 3.4 Extensions

- **Custom rules and native kernels.** Compile SDK rules to a shared intermediate representation. Validate it in Rust. Use the registry and planner for both rule execution and native implementations. Keep language callbacks out of per-edge loops.
- **Statistical models.** Keep model semantics and diagnostics separate from solvers. Preserve the requested estimator, terms, and sampling policy under pressure. For example, an ERGM fit using all dyads cannot switch to sampled dyads to save memory.
- **Graph learning.** TG builds graphs and delivers sampled batches with consistent node IDs, features, and labels. PyTorch and PyG own model layers, gradient computation, optimization, and distributed training.
- **Language bindings.** Python supports `import tidegraph as tg` and external plugin bridges such as GraphScope. Go supports remote calls with `CGO_ENABLED=0` and local bindings with `tidegraph_cgo`. C++ exposes `tidegraph/tidegraph.hpp` and the `tidegraph::tidegraph` CMake target.

### 3.5 Naming

| Scope | Convention |
| --- | --- |
| Rust (`crates/`) | `snake_case` modules, functions, and variables. `PascalCase` structs, enums, and `Trait` names. `UPPER_SNAKE_CASE` constants. Omit redundant `TideGraph` prefixes on `Error`, `Result<T>`, `Graph`, `CsrGraph`, `FeatureSet`, `VectorSet`, `Engine`, and `BuildOpts`. |
| C99 (`include/tidegraph.h`) | `tg_` functions (`tg_import_csv`, `tg_graph_free`) and `Tg` types (`TgStatus`, `TgGraph`, `TgEngine`). |
| Go (`sdks/go/`) | `PascalCase` exports. Long-running methods take `ctx context.Context` first. Handles implement `Close() error`. |
| Python (`sdks/python/`) | `snake_case` functions and variables, `PascalCase` classes. Declare public symbols in `__all__` in `__init__.py`. |
| Sparse arrays | `indptr` for row offsets (`i64/u64`, length $N+1$), `indices` for neighbor IDs (`u32`), `weights` for weights, `degrees` for vertex degrees. Never mix in `offsets / row_ptr` or `dsts / cols`. |
| Units | Suffix rates, byte counts, node counts, and durations with `_bps` (bytes per second), `_bytes`, `_nodes`, `_ms`, or `_sec`. |

- Expose topology metrics, vertex and edge queries, and graph mining algorithms directly as methods on `Graph` or `FeatureSet`.
  - **Properties and neighborhood subgraphs** include `num_nodes`, `num_edges`, `is_directed`, `density`, `average_degree`, `max_degree`, `degree`, `in_degree`, `out_degree`, `weighted_degree`, `degrees`, `degree_histogram`, `neighbors`, `has_edge`, `edge_weight`, `subgraph`, `context_subgraph`, `causal_subgraph`, `induced_subgraph`, `filter_edges`, and `transpose`.
  - **Centrality and graph mining algorithms** include `degree_centrality`, `eigenvector_centrality`, `katz_centrality`, `pagerank`, `ppr`, `implicit_ppr`, `hits`, `betweenness_centrality`, `closeness_centrality`, `harmonic_centrality`, `bfs`, `sssp`, `astar`, `wcc`, `scc`, `toposort`, `mst`, `articulation_points`, `bridges`, `leiden`, `louvain`, `lpa`, `k_core`, `triangles`, and `clustering_coefficient`.
- `as_*` functions provide **zero-copy borrows or view conversions** in $O(1)$ time without copying large underlying arrays. Examples include `as_arrow_csr` and `as_indptr`. Use `*_inplace` for in-place updates to preallocated buffers or min-heaps.
- **Backend-specific operator functions must carry a hardware or implementation suffix.** Examples include `*_cpu_simd`, `*_cpu_roaring`, `*_cpu_rayon`, `*_ooc_stream`, `*_gpu_cuda_ptx`, `*_gpu_wgpu`, `*_plugin_cugraph`, `*_plugin_hipgraph`, and `*_plugin_graphblas`.

Use Rust 2024 `#[unsafe(no_mangle)]` on C exports. See [tg_import_csv](crates/ffi/src/api/import.rs) for pointer validation, error handling, and ownership transfer.

## 4. Quality gates and documentation standards

### 4.1 Collaboration

- **Use English for commits, pull requests, and issues.** This includes commit subjects, bodies, and footers, as well as GitHub titles, descriptions, discussions, and review comments. Keep localized content in the language of its audience.
- **Follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).** TideGraph requires a scope in every new commit subject. Use `type(scope): summary`, for example `docs(readme): add cross-library benchmarks`.
  - Choose a lowercase type that describes the change. Use `feat` for features, `fix` for bug fixes, `perf` for performance work, `refactor` for restructuring, `docs` for documentation, `test` for tests, `ci` for automation, `build` for builds and dependencies, `style` for formatting, `chore` for maintenance, and `revert` for reversions.
  - Name the affected component in the scope, such as `runtime`, `storage`, `python`, `website`, or `readme`. Start the summary with an imperative verb, describe the concrete change, and omit the final period. For example, use `fix(runtime): release workspace grants after cancellation`.
  - For a breaking change, use `type(scope)!: summary` and explain the impact and migration in a `BREAKING CHANGE:` footer. Separate the subject, optional body, and footers with blank lines.
  - Check the final message for every commit, including automatically generated merge and squash commits. Edit generated titles and bodies to meet these rules before submitting them.

### 4.2 Pre-commit checks

Run the pre-commit checks below. For native library setup and the full feature matrix, see the [CI workflow](.github/workflows/ci.yml).

| Area | Working directory | Commands |
| --- | --- | --- |
| Architecture and layout | Repository root | `python scripts/test_check_architecture.py` and `python scripts/check_architecture.py --layout strict` |
| Versions and ABI | Repository root | `python scripts/check_versions.py` and `python scripts/check_abi.py` |
| Rust | Repository root | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` |
| Go | `sdks/go/` | `go test -race ./...`. For the native path, also run `go test -race -tags tidegraph_cgo ./...` with the library linked. |
| Python | `sdks/python/` | `ruff check`, `pyright`, and `pytest` |
| C++ | Repository root | `cmake -S sdks/cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release`, `cmake --build build/cpp`, and `ctest --test-dir build/cpp --output-on-failure` |

Keep `include/tidegraph.h`, `sdks/go/internal/ffi/include/tidegraph.h`, and the exports from `crates/ffi` in sync symbol for symbol. CI enforces strict directory checks. All required checks must pass before release.

### 4.3 Correctness and performance

- **Cross-backend parity.** For every new or modified compute kernel or graph analytics operator, add or update tests under `tests/parity/` using synthetic power-law data with very high-degree hubs. Assert matching results across CPU, GPU, single-host in-memory execution, double-buffered out-of-core execution, and distributed backends.
- **Workspace acceptance.** `python scripts/check_architecture.py` detects direct allocations through raw containers in production operators. Add both positive and negative cases for each new entry point. When changing resource handling, follow the [operator benchmarking guide](docs/benchmarks/%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E8%80%85%E8%AF%84%E6%B5%8B%E6%8C%87%E5%8D%97.md#pr-%E9%AA%8C%E6%94%B6%E6%B8%85%E5%8D%95) to verify the resident fast path, concurrent contention, constrained execution, rollback on failure, and result release. Report memory held by TG, actual peak process memory, and end-to-end time separately. List untested backends explicitly. Microbenchmarks cannot replace operator acceptance tests.
- **Benchmark evidence.** Record the measured commit, actual kernel, dataset and input version, environment, cache state, throughput, latency, and transfer volume. Separate local loopback runs from multi-host measurements. Keep published figures traceable to raw data.

### 4.4 Versions and releases

When selecting dependencies, review only the licenses of third-party dependencies that each module declares directly. Prefer permissive licenses such as MIT, Apache-2.0, and BSD. The [direct dependency inventory](docs/releases/0.6.0/0.6.0%E9%98%B6%E6%AE%B5%E9%AA%8C%E6%94%B6%E8%AE%B0%E5%BD%95.md#rust-%E4%BE%9D%E8%B5%96%E6%B8%85%E5%8D%95) is informational. Do not audit transitive dependency licenses, require license approvals, or gate releases on licensing checks. Check lockfiles and the minimum supported Rust version against the full resolved dependency graph.

- **Versions.** The root `versions.toml` is the sole version source for `core`, `sdks.python`, `sdks.go`, and `sdks.cpp`. Update all versions together or bump one SDK independently. Run `python scripts/release.py bump ...` or edit the version file and run `python scripts/release.py sync` to synchronize repository configuration, C headers, and lockfiles.
- **Dependency locking.** Commit the root `Cargo.lock`, `sdks/python/Cargo.lock`, and `benchmarks/Cargo.lock`. All CI and release builds must use `--locked`. Update the lockfiles before committing dependency changes or the build will fail. Refresh `sdks/python/Cargo.lock` after release version changes as well, since its path dependency versions change with the release.
- **Release tags.** Verify the acceptance record and use `python scripts/release.py tag --apply --push` for an authorized release.

### 4.5 Documentation

**Write documentation and comments in plain language.** Focus on design rationale, inputs and outputs, memory ownership constraints, boundary conditions, and quantified benefits with the test environment specified. Omit drafting history such as "previously", "now fixed", and "in this change". Avoid empty phrases such as "empower", "close the loop", "leverage", "ecosystem positioning", and "it is worth noting".
