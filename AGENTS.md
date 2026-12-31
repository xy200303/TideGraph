---
description: Engineering standards for the TideGraph Rust core, cross-language C ABI, and Go, Python, and C++ SDKs
---

# TideGraph — AGENTS.md

TideGraph is a library for streaming graph construction and complex graph computation at very large scale. Its native **Rust** engine lives in a `Cargo Workspace`. A pure C interface (`include/tidegraph.h` and the `Arrow C Data Interface`) exposes the engine to **Go, Python, C++**, and other languages. All agents and developers must follow these rules when writing code, refactoring, or documenting this repository. Start with the [architecture overview](docs/README.md). Before adding files, check the [directory conventions and target tree](docs/architecture/%E9%A1%B9%E7%9B%AE%E7%9B%AE%E5%BD%95%E4%B8%8E%E6%A8%A1%E5%9D%97%E4%BE%9D%E8%B5%96.md#%E7%9B%AE%E5%BD%95%E7%BB%84%E7%BB%87%E8%A7%84%E8%8C%83).

Follow the [project and operator development standards](docs/README.md#%E9%A1%B9%E7%9B%AE%E4%B8%8E%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E6%A0%87%E5%87%86) when implementing or reviewing changes. Users specify the semantics of the computation. Operators decide what state they need. The runtime coordinates shared resources. Unified storage manages data residency.

## 1. Five mandatory architecture and safety rules

1. **Keep the default core independent of GPU drivers. Never silently fall back to CPU when the user explicitly requests a GPU.**
   - The default build (`cargo build`) must depend only on CPU components (`arrow-rs`, `parquet`, `memmap2`, `rayon`, `roaring`, `pulp`, `lru`, `petgraph`, `csv`). Machines with no GPU or GPU drivers must be able to run it without driver errors.
   - Gate GPU graph construction and compute kernels behind the `gpu` Cargo feature. This covers dynamically loaded PTX kernels via `cudarc` and portable shader kernels via `wgpu`. Load external C graph acceleration libraries (`libcugraph_c`, `libhipgraph_c`, `libgraphblas`) dynamically on demand at runtime through `libloading`.
   - **Only `Engine::Auto` may fall back to the pure Rust CPU implementation.** An explicit `Engine::Gpu` request, including `"cuda"` or `"wgpu"`, is binding whether it comes from a call argument, `use_engine`, `set_engine`, or `TIDEGRAPH_ENGINE=gpu`. **Immediately return a typed error (`Error::BackendNotAvailable` or `Error::BackendUnsupported`)** if the build lacks the `gpu` feature, no physical GPU is available, the algorithm lacks a GPU implementation (such as `leiden`, `louvain`, `scc`, `astar`, or `mst`), or the computation exceeds device memory or register limits. Exclude `DeviceType::Cpu` software adapters such as `WARP / llvmpipe`.
2. **Never unwind across an FFI boundary or call `.unwrap()` outside tests.**
   - Wrap every `extern "C"` function in `crates/ffi` (`tg-ffi`) with `std::panic::catch_unwind` and convert panics to `TgStatus` error codes. Transfer large arrays across languages without copying through the **Arrow C Data Interface (`ArrowArray` / `ArrowSchema`)**.
   - Core crates must never use `.unwrap()` or `.expect()` in non-test code. A panic can bring down a Go or Python host service. Define errors with `thiserror` and return them through `tidegraph::Result<T>` (`std::result::Result<T, tidegraph::Error>`).
3. **Keep compute and distributed backends pluggable. Declare and measure cross-host traffic and reduce it through partition pruning.**
   - Register CPU, GPU, and distributed engines through the `BackendRegistry` plugin contract. `Engine::Auto` chooses between `LocalCpu` and `LocalGpu` by cost on a single host. It must never initiate a cross-host call. If an explicitly selected distributed backend such as `"graphscope"` or `"distributed"` is unavailable or does not support the operator, immediately return `Error::BackendNotAvailable` or `Error::BackendUnsupported`.
   - Do not use a unidirectional ring with $O(P)$ serial hop latency, build a general-purpose transactional storage engine or private binary RPC framing protocol, or impose artificial network rate limits with application-level token buckets.
   - `tidegraphd` serves the strongly typed `TideGraphService` (`proto/tidegraph/v1/tidegraph.proto`) and standard `Apache Arrow Flight` on one `tonic` HTTP/2 endpoint (`--listen`, default `0.0.0.0:7687`, with the `/readyz` HTTP probe). Use `FlightService::do_exchange` for superstep exchanges over the worker mesh and for streaming large tables. Across hosts, use a peer mesh with targeted exchanges for sparse boundary vertices and $O(\log P)$ collective reductions, or delegate to an external distributed graph engine such as GraphScope with a conversion-free handoff through standard `Apache GraphAr`.
   - Permitted transports are an in-memory exchange mesh (`inproc`), an `Apache Arrow Flight` / gRPC HTTP/2 mesh, direct PostgreSQL `COPY (FORMAT BINARY)`, same-host shared memory (`memmap` / Vineyard), and object storage (`object_store` reading `GraphAr` Parquet shards directly from S3, OSS, or COS).
   - For every new cross-host path, document the traffic model in code comments and `TrafficModel`. Specify the number of messages per round, the asymptotic total byte count, and whether traffic scales linearly with the number of boundary vertices. Expose counters for bytes and messages sent and received. Prune partitions in the algorithm to eliminate unnecessary broadcasts to all workers.
4. **Do not allocate on the heap per vertex in hot paths or materialize dense similarity matrices.**
   - In $O(N)$ vertex loops and $O(|E|)$ edge loops on hot paths, never allocate on the heap, probe system headroom, or acquire a global budget lock per item. Prepare and reuse work buffers and Top-$K$ min-heaps per batch. Operators may grow capacity on demand during execution under the [workspace rules](#22-operators-and-workspaces).
   - Fuse intersection $\rightarrow$ threshold filtering at $\tau$ $\rightarrow$ in-place Top-$K$ heap updates inside the kernel for tiled comparisons. Never materialize an unpruned dense `Tile x Tile` matrix. Support direct loading of small and medium graphs from `CSV` edge or feature tables and in-memory edge lists. For full persistence of graphs at the tens-of-billions scale, use `Apache GraphAr` (chunked Parquet) and `Arrow IPC mmap`.
5. **Keep computation and scheduling out of language SDKs.**
   - Keep `sdks/go`, `sdks/python`, and `sdks/cpp` thin and idiomatic. Limit them to resource lifetimes, error translation, zero-copy Arrow bridges, or a pure Go Flight client. Implement all core algorithms and flow control in the Rust `crates/` directory.

## 2. Repository layout, crate names, and dependency direction

Do not prefix subdirectories of `crates/` with `tidegraph-`. Use the short `tg-*` prefix for internal Cargo packages to avoid conflicts between `core` and Rust's built-in `::core` library. Export the public Rust API through the single facade at `crates/tidegraph` (package `tidegraph`).

When selecting dependencies, review only the licenses of third-party dependencies that each module declares directly. Prefer permissive licenses such as MIT, Apache-2.0, and BSD. The [direct dependency inventory](docs/releases/0.6.0/0.6.0%E9%98%B6%E6%AE%B5%E9%AA%8C%E6%94%B6%E8%AE%B0%E5%BD%95.md#rust-%E4%BE%9D%E8%B5%96%E6%B8%85%E5%8D%95) is informational. Do not audit transitive dependency licenses, require license approvals, or gate releases on licensing checks. Check lockfiles and the minimum supported Rust version against the full resolved dependency graph.

```text
TideGraph/
├── Cargo.toml                  # Rust workspace configuration
├── include/tidegraph.h         # Pure C99 ABI header. `scripts/check_abi.py` matches each symbol to `crates/ffi`.
├── crates/
│   ├── tidegraph/              # [pkg: tidegraph] Sole public Rust facade (`use tidegraph as tg;`)
│   ├── core/                   # [pkg: tg-core] Base types, Arrow CSR (zero-copy `petgraph::visit` adapter), IDF encoding, CSV/GraphAr/mmap I/O
│   ├── model/                  # [pkg: tg-model] GraphView, Fragment, Schema, backend caches
│   ├── statistics/             # [pkg: tg-statistics] Statistical models, parameters, and result contracts
│   ├── statistics-cpu/         # [pkg: tg-statistics-cpu] CPU statistical solvers and numerical kernels
│   ├── backend/                # [pkg: tg-backend] Operator contracts, capability declarations, engine registration and routing
│   ├── kernels-cpu/            # [pkg: tg-kernels-cpu] CPU graph construction kernels
│   ├── kernels-gpu/            # [pkg: tg-kernels-gpu] Graph construction kernels for physical GPUs
│   ├── analytics-cpu/          # [pkg: tg-analytics-cpu] CPU graph analytics and out-of-core operators
│   ├── analytics-gpu/          # [pkg: tg-analytics-gpu] GPU graph analytics and out-of-core operators
│   ├── distributed/            # [pkg: tg-distributed] Partitioning, exchange, reduction, and cluster plugins
│   ├── runtime/                # [pkg: tg-runtime] Graph handles, execution plans, workspaces, checkpoints, and graph learning batches
│   ├── server/                 # [pkg: tg-server] Lightweight distributed worker daemon `tidegraphd`
│   └── ffi/                    # [pkg: tg-ffi] `extern "C"` exports, builds libtidegraph(.dll/.so/.a)
├── sdks/
│   ├── go/                     # Local cgo bindings and pure Go (CGO_ENABLED=0) remote cluster client
│   ├── python/                 # PyO3 + maturin bindings (`import tidegraph as tg`) and external engine plugin bridge (e.g. GraphScope)
│   └── cpp/                    # C++20 header-only library and CMake package (`tidegraph/tidegraph.hpp`, target `tidegraph::tidegraph`)
├── tests/                      # parity/, ffi_smoke/, learning/, and fixtures/
├── benchmarks/                 # Independent Cargo project, samples, and reproduction scripts. Production packages must never depend on it.
├── proto/                      # gRPC contracts
├── scripts/                    # Architecture, ABI, version, and release checks
├── docs/                       # Design, migration, and acceptance records
├── website/                    # Standalone website
└── deploy/                     # Deployment configuration
```

The [per-package dependency table](docs/architecture/%E9%A1%B9%E7%9B%AE%E7%9B%AE%E5%BD%95%E4%B8%8E%E6%A8%A1%E5%9D%97%E4%BE%9D%E8%B5%96.md#%E7%94%9F%E4%BA%A7%E5%8C%85%E4%BE%9D%E8%B5%96) defines the direct dependencies. `tg-backend` depends on `tg-statistics`, and `tg-analytics-cpu` calls solvers through `tg-statistics-cpu`. The main dependency chain is

`tidegraph / tg-server / tg-ffi` → `tg-distributed` → `tg-runtime` → `tg-analytics-{cpu,gpu}`, `tg-kernels-{cpu,gpu}` → `tg-backend` → `tg-model` → `tg-core`.

GPU analytics may reuse the device context from GPU graph construction. Both kernel packages operate only on data in host or device memory. They must never access files, environment variables, or the network.

See [ADR 0002](docs/adr/0002-operator-dispatch-and-memory.md) for operator dispatch and the boundary between disk and memory. Block kernels must never invoke a full-graph import. Disk paths that need a full CSR must declare that limitation, check the budget, and test behavior with a zero budget.

### 2.1 Directory and module organization

- Keep each feature's implementation, private types, unit tests, and dedicated resources within the same module boundary. Expose only the contracts other packages need. Do not introduce packages, reverse dependencies, or empty forwarding layers just to reorganize directories.
- **Use `foo/mod.rs` for every multi-file Rust module. Never keep `foo.rs` alongside a sibling `foo/` directory.** When adding a submodule, move the parent entry point in the same change. Keep single-file leaves as `foo.rs` without creating a directory for one file. Apply these rules recursively to production packages, tests, examples, the Rust bindings for Python, and the independent benchmark project.
- Limit `lib.rs` to module declarations, assembly, and public exports. Keep `main.rs` focused on process entry. Use `mod.rs` for declarations, controlled exports, and necessary shared types. Put algorithms, I/O, protocol encoding and decoding, workspace policies, and substantial tests in named files. Keep items private by default and use `pub(super)` or `pub(crate)` as needed.
- When a standalone Cargo test or example grows to multiple files, use `tests/foo/main.rs` or `examples/foo/main.rs`. Ordinary helper modules still use `mod.rs`. Update the manifest for explicitly declared targets. Follow the conventions of each language for resource directories and Go, Python, and C++ sources. Do not bypass these rules with `#[path]`, `include!`, or duplicate entry points.
- Separate file moves from behavior changes. Update relative resource paths, test discovery, scripts, and documentation links together. Verify exports, features, test lists, and dependency direction. Add handwritten source files that reach 1,000 physical lines to the [responsibility review list](docs/releases/0.6.0/%E5%A4%A7%E5%9E%8B%E6%96%87%E4%BB%B6%E6%8B%86%E5%88%86%E4%B8%8E%E9%AA%8C%E6%94%B6.md#%E5%89%A9%E4%BD%99%E5%A4%A7%E6%96%87%E4%BB%B6%E6%B8%85%E5%8D%95). Moving code into `mod.rs` or splitting it mechanically does not resolve a review item.
- During migration, only unmigrated legacy paths in the [baseline](docs/releases/0.6.0/0.6.0%E9%98%B6%E6%AE%B5%E9%AA%8C%E6%94%B6%E8%AE%B0%E5%BD%95.md#%E7%9B%AE%E5%BD%95%E4%B8%8E%E5%A4%A7%E6%96%87%E4%BB%B6%E5%9F%BA%E7%BA%BF) qualify for exceptions. New code must comply immediately. Remove the remaining exceptions in batches following [D0 through D5](docs/releases/0.6.0/%E5%88%86%E9%98%B6%E6%AE%B5%E9%87%8D%E6%9E%84%E8%AE%A1%E5%88%92.md#%E7%9B%AE%E5%BD%95%E8%BF%81%E7%A7%BB%E4%B8%8E%E8%87%AA%E5%8A%A8%E6%A3%80%E6%9F%A5). Never expand their scope.

### 2.2 Operators and workspaces

- **Fix the semantics before choosing an implementation.** Preserve the algorithm, precision, sample count, graph version, loading mode, and the user's device and execution scope. For a new kernel with identical semantics, add only its implementation, registration, and tests. Do not assign separate versions to operators, algorithms, or kernels. Match kernels by type signature, algorithm, and layout. Manage instances by backend registration generation. Benchmarks must record the actual kernel name and measured commit. Split kernels only when their access contracts or computation differ. Do not duplicate implementations mechanically by file format, residency, or device.
- **Operators decide when and how much to allocate.** Prefer borrowed slices. During execution, use the task's `Workspace` to allocate, grow, reuse, and release frontiers, queues, hash tables, batches, and results as the algorithm requires. Operators may request columns together for the same execution phase as an optimization. Do not require every operator to reserve its worst-case peak or implement spilling.
- **Estimates guide scheduling only.** Estimates may inform implementation choice, initial batch size, and concurrency. Never enforce the planned peak as a hard limit for the entire run. Allocate and register capacity through the same workspace entry point. Never reserve a quota by result row count and then collect the results separately. Reuse the current and next columns across iterations. Transfer the result with its actual capacity. When an external plugin returns a column it owns, use `adopt_column` to validate the row count and take ownership of its capacity. Always enforce explicit limits, device limits, input integrity, and ownership checks.
- **Production operators must allocate through the workspace.** Do not allocate computation state directly with `Vec::new`, `Vec::with_capacity`, `vec!`, `to_vec()`, a direct `collect()`, or native queues, heaps, hash tables, or similar containers. Use the [workspace API](docs/architecture/%E7%AE%97%E5%AD%90%E5%B9%B6%E5%8F%91%E4%B8%8E%E5%86%85%E5%AD%98%E7%AE%A1%E7%90%86.md#%E7%AE%97%E5%AD%90%E7%9A%84%E5%88%86%E9%85%8D%E6%8E%A5%E5%8F%A3). Scalars, fixed-size stack arrays, and fixed registration handles may be used directly. Account for capacity accumulated across vertices, edges, threads, partitions, or in-flight batches in aggregate. Fixed-column factories are allowed only in transport and output adapters where ownership is already clear. Never use aliases, copies, or placeholder arrays to bypass capacity management.
- **Compute directly within approved capacity.** Do not update the shared budget per item. The runtime approves large capacity increases and coordinates reclamation when necessary. Kernels must never query global headroom, change limits, or evict another task's data. Storage protects active borrows and releases dirty pages only after successful writeback.
- **Each allocation has one owner.** Account for the peak while both old and new buffers are live. If growth fails, preserve valid data and roll back unused additional capacity grants. Capacity retained by `clear()` or a pool still counts against the budget. Transfer ownership of the result and its grant together. The routing layer, backend, and FFI must never request multiple grants for the same buffer. Release the grant only after device operations and in-flight transfers finish and all outstanding borrows end.
- **Preserve semantics under pressure.** Skip optional prefetches if they fail. If a required allocation fails, shrink the window, reduce concurrency, or use an existing equivalent spill path where the algorithm permits. Bound retries. Never advance a partially completed iteration, repeat callbacks, or publish partial results. Return a typed error if the minimum requirements still cannot be met. See the [execution rules for normal operation and resource pressure](docs/architecture/%E7%AE%97%E5%AD%90%E5%B9%B6%E5%8F%91%E4%B8%8E%E5%86%85%E5%AD%98%E7%AE%A1%E7%90%86.md#%E5%B8%B8%E6%80%81%E4%B8%8E%E5%8E%8B%E5%8A%9B%E4%B8%8B%E7%9A%84%E6%89%A7%E8%A1%8C%E8%A7%84%E5%88%99).

### 2.3 Avoiding overengineering

- First identify the current caller and describe the specific failure that removing the layer would cause. Choose the simplest solution when a function, borrow, enum, or mature library suffices. Introduce a generic interface only for genuinely interchangeable implementations or when a security, device, or process boundary requires isolation.
- Keep one source of truth for each fact. Derive capabilities from typed entry points. Read algorithm and kernel names from the bound plan. Never register layouts twice, run an operator to probe support, or assign a version to each operator. Validate graph snapshots, registration generations, files, and network protocols only at the boundaries that require those checks.
- Operators choose algorithm state and allocation timing. The workspace manages capacity and its release. Storage manages borrows and paging. Transfer each result with its grant. The runtime must never duplicate a kernel's internal list of temporary arrays. Optional diagnostics must not add per-item counters, extra computation, or full-data transfers to the default path.
- Remove unused placeholders, empty forwarding layers, ineffective locks, and compatibility branches with no callers. When simplifying, keep errors diagnosable and preserve explicit backend constraints, data integrity, and tests for resource release. Base performance claims on reproducible comparisons. Report elapsed time, memory use, and transfer volume separately. See the [architecture simplification decisions](docs/releases/0.6.0/%E6%9E%B6%E6%9E%84%E7%B2%BE%E7%AE%80%E5%86%B3%E7%AD%96.md#%E9%81%BF%E5%85%8D%E8%BF%87%E5%BA%A6%E8%AE%BE%E8%AE%A1).

## 3. Cross-language naming conventions

### 3.1 Naming by language

- **Rust (`crates/`)** uses `snake_case` for modules, functions, and variables, and `PascalCase` for structs, enums, and `Trait` names. **Do not add a redundant `TideGraph` prefix.** Use `Error`, `Result<T>`, `Graph`, `CsrGraph`, `FeatureSet`, `VectorSet`, `Engine`, and `BuildOpts` directly. Use `UPPER_SNAKE_CASE` for constants.
- **C ABI (`include/tidegraph.h`)** uses the `tg_` prefix for functions such as `tg_import_csv` and `tg_graph_free`, and `Tg` for types such as `TgStatus`, `TgGraph`, and `TgEngine`, because C99 has no namespaces.
- **Go SDK (`sdks/go/`)** uses `PascalCase` for exported symbols. Long-running methods take `ctx context.Context` as their first argument. Resource handles implement `Close() error`.
- **Python SDK (`sdks/python/`)** uses `snake_case` for functions and variables and `PascalCase` for classes. Declare public symbols explicitly in `__all__` in `__init__.py`.

### 3.2 Function prefixes and dispatch contracts

- **No mandatory `ctx` or manual `to_gpu`.** On a single host, never require users to create a `Context` first or manually call `.to_gpu()` or `.to_cpu()`. `Graph` maintains a type-erased backend cache and encapsulates both `InMemory` (fully resident) and `DiskScanned` (disk blocks paged in on demand). Route to registered CPU, GPU, or distributed plugins using four levels of `Engine` configuration, in descending priority. A call argument overrides the `use_engine` scope, which overrides the global `set_engine` setting, which overrides the `TIDEGRAPH_ENGINE` environment variable. The default is `Auto`.
- `import_*` reads an existing graph topology. File and database entry points use `mode=auto|full|lazy`. The `auto` mode chooses based on resources and input. The `full` mode requires full residency. The `lazy` mode reads blocks on demand. CSV supports named columns and a separate vertex table. In-memory edge lists and CSR build resident graphs directly.
- `export_*` persists graph topology through `export_graphar`, `export_ipc`, or `export_csv`.
- `load_features_csv` and `load_features_parquet` take `FeatureLoadOpts` to specify `node_col`, `features_col`, `mode`, and resource limits. With `lazy`, retain global IDF and read Arrow IPC feature blocks on demand. `encode_features_slice` and `load_vectors` accept in-memory data.
- `build_*` functions **compute a new `Graph`** from features or dense vectors through operators such as `build_jaccard`, `build_minhash`, and `build_cosine_knn`.
- Expose topology metrics, vertex and edge queries, and graph mining algorithms directly as methods on `Graph` or `FeatureSet`.
  - **Properties and neighborhood subgraphs** include `num_nodes`, `num_edges`, `is_directed`, `density`, `average_degree`, `max_degree`, `degree`, `in_degree`, `out_degree`, `weighted_degree`, `degrees`, `degree_histogram`, `neighbors`, `has_edge`, `edge_weight`, `subgraph`, `context_subgraph`, `causal_subgraph`, `induced_subgraph`, `filter_edges`, and `transpose`.
  - **Centrality and graph mining algorithms** include `degree_centrality`, `eigenvector_centrality`, `katz_centrality`, `pagerank`, `ppr`, `implicit_ppr`, `hits`, `betweenness_centrality`, `closeness_centrality`, `harmonic_centrality`, `bfs`, `sssp`, `astar`, `wcc`, `scc`, `toposort`, `mst`, `articulation_points`, `bridges`, `leiden`, `louvain`, `lpa`, `k_core`, `triangles`, and `clustering_coefficient`. Use `engine=` in Python or `*_on(Engine)` in Rust to specify the engine for one call.
- `as_*` functions provide **zero-copy borrows or view conversions** in $O(1)$ time without copying large underlying arrays. Examples include `as_arrow_csr` and `as_indptr`. Use `*_inplace` for in-place updates to preallocated buffers or min-heaps.
- **Backend-specific operator functions must carry a hardware or implementation suffix.** Examples include `*_cpu_simd`, `*_cpu_roaring`, `*_cpu_rayon`, `*_ooc_stream`, `*_gpu_cuda_ptx`, `*_gpu_wgpu`, `*_plugin_cugraph`, `*_plugin_hipgraph`, and `*_plugin_graphblas`.

```rust
// Incorrect. This unwraps outside tests, lets panics cross FFI, omits units,
// and uses a nonstandard name for the row pointer array.
#[no_mangle]
pub extern "C" fn build_graph(row_ptr: *const i64, chunk: u32) {
    let g = import_csr(row_ptr, chunk).unwrap();
}

// Correct. Use Rust 2024 #[unsafe(no_mangle)], the tg_ prefix, catch_unwind
// protection, standard sparse array names, and explicit unit suffixes.
#[unsafe(no_mangle)]
pub extern "C" fn tg_scan_ipc(
    ipc_path: *const c_char,
    chunk_nodes: usize,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| { /* Convert safely to a TgStatus error code. */ })
}
```

### 3.3 Domain variables and unit suffixes

- **Use consistent names for sparse matrix and graph arrays throughout the repository.** Use `indptr` for row offsets (`i64/u64`, length $N+1$), `indices` for column or neighbor IDs (`u32`), `weights` for weights, and `degrees` for vertex degrees. Do not mix in `offsets / row_ptr` or `dsts / cols`.
- **Include units in parameter names** for all rates, byte counts, node counts, and durations. Use suffixes such as `_bps` (bytes per second), `_bytes`, `_nodes`, `_ms`, and `_sec`.

## 4. Quality gates and documentation standards

- **Use English for commits, pull requests, and issues.** Write every Git commit subject, body, and footer in English. Use English for GitHub pull request and issue titles, descriptions, discussions, and review comments. Keep documentation and localized content in the language of the intended audience.

- **Follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).** TideGraph requires a scope in every new commit subject. Use `type(scope): summary`, for example `docs(readme): add cross-library benchmarks`.
  - Choose a lowercase type that describes the change. Use `feat` for features, `fix` for bug fixes, `perf` for performance work, `refactor` for restructuring, `docs` for documentation, `test` for tests, `ci` for automation, `build` for builds and dependencies, `style` for formatting, `chore` for maintenance, and `revert` for reversions.
  - Name the affected component in the scope, such as `runtime`, `storage`, `python`, `website`, or `readme`. Start the summary with an imperative verb, describe the concrete change, and omit the final period. For example, use `fix(runtime): release workspace grants after cancellation`.
  - For a breaking change, use `type(scope)!: summary` and explain the impact and migration in a `BREAKING CHANGE:` footer. Separate the subject, optional body, and footers with blank lines.
  - Check the final message for every commit, including automatically generated merge and squash commits. Edit generated titles and bodies to meet these rules before submitting them.

- **Run these checks before committing.**
  - **Layout and dependencies.** Run `python scripts/test_check_architecture.py` and `python scripts/check_architecture.py`. Until directory checks are integrated, verify the [directory conventions](docs/architecture/%E9%A1%B9%E7%9B%AE%E7%9B%AE%E5%BD%95%E4%B8%8E%E6%A8%A1%E5%9D%97%E4%BE%9D%E8%B5%96.md#%E7%9B%AE%E5%BD%95%E7%BB%84%E7%BB%87%E8%A7%84%E8%8C%83) manually. Once integrated, CI must reject new violations. All checks must pass before release.
  - **Rust.** Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test`. Use `python scripts/check_abi.py` to verify that `include/tidegraph.h` and `sdks/go/internal/ffi/include/tidegraph.h` match the exports from `crates/ffi` symbol for symbol.
  - **Contracts and versions.** The root `versions.toml` is the sole version source for `core`, `sdks.python`, `sdks.go`, and `sdks.cpp`. Update all versions together or bump one SDK independently. Run `python scripts/release.py bump ...` or edit the version file and run `python scripts/release.py sync` to synchronize repository configuration, C headers, and lockfiles. Before committing, run `python scripts/check_versions.py` and `python scripts/check_abi.py`. The header, `tg-ffi` exports, and the header copy in the Go module must agree. Create release tags with `python scripts/release.py tag --apply --push`.
  - **Dependency locking.** Commit the root `Cargo.lock`, `sdks/python/Cargo.lock`, and `benchmarks/Cargo.lock`. All CI and release builds must use `--locked`. Update the lockfiles before committing dependency changes or the build will fail. Refresh `sdks/python/Cargo.lock` after release version changes as well, since its path dependency versions change with the release.
  - **SDKs.** Run `go test -race ./...` for Go. Run `ruff check`, `pyright`, and `pytest` for Python.
- **Cross-backend parity.** For every new or modified compute kernel or graph analytics operator, add or update tests under `tests/parity/` using synthetic power-law data with very high-degree hubs. Assert matching results across CPU, GPU, single-host in-memory execution, double-buffered out-of-core execution, and distributed backends.
- **Workspace acceptance.** `python scripts/check_architecture.py` detects direct allocations through raw containers in production operators. Add both positive and negative cases for each new entry point. When changing resource handling, follow the [operator benchmarking guide](docs/benchmarks/%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91%E8%80%85%E8%AF%84%E6%B5%8B%E6%8C%87%E5%8D%97.md#pr-%E9%AA%8C%E6%94%B6%E6%B8%85%E5%8D%95) to verify the resident fast path, concurrent contention, constrained execution, rollback on failure, and result release. Report memory held by TG, actual peak process memory, and end-to-end time separately. List untested backends explicitly. Microbenchmarks cannot replace operator acceptance tests.
- **Write documentation and comments in plain language.** Focus on design rationale, inputs and outputs, memory ownership constraints, boundary conditions, and quantified benefits with the test environment specified. Omit drafting history such as "previously", "now fixed", and "in this change". Avoid empty phrases such as "empower", "close the loop", "leverage", "ecosystem positioning", and "it is worth noting".
