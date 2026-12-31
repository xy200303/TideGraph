# Changelog

Notable changes to TideGraph and its SDKs. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Release tags: versions are managed centrally in `versions.toml` and synchronized via
`python scripts/release.py`. Unified releases create `vX.Y.Z` (Rust crates, C/C++ FFI & Python
wheel when aligned with core) and `sdks/go/vX.Y.Z` (Go subdirectory module); SDK-only releases use
`sdks/python/vX.Y.Z`, `sdks/go/vX.Y.Z`, or `sdks/cpp/vX.Y.Z` (with optional `## [python-X.Y.Z]` /
`## [go-X.Y.Z]` / `## [cpp-X.Y.Z]` headings).

## [Unreleased]

## [0.6.1] - 2026-12-31

> **Two-host Flight recovery remains unverified.** Single-host recovery tests passed. The 0.6.1 release waives only the independent-host recovery check in [#19](https://github.com/xy200303/TideGraph/issues/19). The issue stays open.
>
> **双机 Flight 中断恢复尚未验收。** 本机恢复测试已通过。0.6.1 仅豁免 [#19](https://github.com/xy200303/TideGraph/issues/19) 中的独立双机恢复实测，该问题继续保留。

### Applications and SDKs

- SSSP rejects a non-finite `delta` during preflight and execution. Implicit personalized PageRank allocates its columns on demand. BFS uses the same frontier sizing for planning and allocation.
- Worker selection checks the requested operation and its input uploader before device setup. An explicit GPU request still fails if a matching GPU kernel is unavailable.
- Native builds and Python wheels share the [v0.6.1 source](https://github.com/xy200303/TideGraph/tree/v0.6.1), including the macOS memory detection and DirectX 12 shader fixes from the 0.6.0 Python build. DirectX 12 still excludes partitioned WCC, out-of-core GPU SSSP and push SpMV.

### Breaking changes for Rust plugin authors

- Handle `Implementation::Graph` and `Implementation::ImplicitPpr` in exhaustive matches. Register each input layout once. See the [BFS example](https://github.com/xy200303/TideGraph/blob/v0.6.1/tests/parity/disk_parity/registration.rs). Use `register_local` to opt into local automatic routing. Plain `register` keeps a plugin available by name.
- Return the supported upload and compute functions from `ShardComputePlugin::kernels` and pass a `ShardOp` to `resolve_shard_plugin`.

### 升级说明

- 单源最短路在预检和执行时统一拒绝非有限的 `delta`。隐式个性化 PageRank 按需申请工作列，BFS 的规划和分配共用前沿容量计算。
- Rust 插件需要适配新增的 `Implementation` 枚举分支。Worker 通过 `kernels()` 注册上传与计算函数，解析时指定 `ShardOp`。详见[插件迁移指南](https://tg.xyun.dev/developers/extend)。
- 原生包与 Python 包使用同一份源码。Windows DirectX 12 仍不支持分区 WCC、核外 GPU 单源最短路和推送式 SpMV。

## [0.6.0] - 2026-12-31

> **Distributed recovery is not verified across two independent hosts.** Single-host Flight and local recovery tests passed. The cross-host interruption and recovery test remains open in [#19](https://github.com/xy200303/TideGraph/issues/19). This exception applies only to 0.6.0.
>
> **双机恢复尚未验收。** 本机 Flight 和中断恢复测试已通过。两台独立主机的跨机恢复实测保留在 [#19](https://github.com/xy200303/TideGraph/issues/19)，仅 0.6.0 豁免这一项。

### Changes for application developers

- Use `import_*` with `mode=auto`, `full` or `lazy` to choose how a graph is read. Check directedness, logical edge counts and node IDs when migrating. Batch APIs can deliver results without retaining an entire output column.
- Select the algorithm and execution scope explicitly. Automatic placement stays local. The runtime binds the kernel, coordinates task workspaces and keeps borrowed data resident. Unsupported explicit backends report an error.
- Build similarity networks from features, vectors or compiled edge rules. Fit stochastic block models and ERGMs or sample timestamped neighborhoods for PyTorch. Training and gradient computation remain in the training framework.
- Use in-process partitions or connect workers over Arrow Flight. Independent-host interruption and recovery verification remains tracked in [#19](https://github.com/xy200303/TideGraph/issues/19).

### Fixes

- Implicit PageRank, personalized PageRank, HITS, eigenvector and Katz centrality now reuse workspace columns. Graphs with one to three vertices no longer fail while transferring an overallocated result.
- Plugin output checks distinguish invalid row counts from spare capacity. Transfers retain the original allocation and account for extra slots under the task budget.

### Evaluation

- The bilingual developer guides and technical reports cover five public graphs, synthetic graphs up to 100 million arcs and cross-library checks. Measurements identify their source revision and distinguish single-host Flight from separate hosts.

## [0.5.7] - 2026-12-26

### Added

- Native 64B-CSR multi-core parallel ERGM Goodness-of-Fit diagnostics (`ergm_gof`, Hunter, Goodreau & Handcock, *JASA* 2008, matching R `statnet::ergm::gof(fit)`) across Rust (`Graph::ergm_gof`, `ErgmGofOpts`, `ErgmGofResult`, `ErgmGofBin`), 144-symbol C99 ABI (`tg_graph_ergm_gof_json`), `tidegraphd` `Apache Arrow Flight` `DoGet` (`op = "ergm_gof"` with `RoaringBitmap` tenant subgraph & covariate slicing), Python (`Graph.ergm_gof`, `ErgmGofOutput`, `ErgmGofBin`), Go (`(*Graph).ERGMGof`, and `CGO_ENABLED=0` `(*Client).ERGMGof`), and C++20 (`Graph::ergm_gof_json`):
  - Simulates `nsim` synthetic networks across parallel Rayon Tie-No-Tie (`TNT`) Markov chains with zero hot-loop heap allocations and evaluates four structural diagnostic families: `"model"` sufficient statistics (`max_model_abs_t_ratio`), `"degree"` (or directed `"out_degree"` + `"in_degree"`), `"esp"` Edgewise Shared Partners (undirected common neighbors or directed `OTP`), and `"distance"` geodesic shortest-path hop distribution (exact all-sources CSR BFS for `N <= 512`, unbiased stratified pivot BFS above, plus `"unreachable"` dyads).
  - Outputs `observed`, `sim_mean`, `sim_sd`, 95% Monte Carlo confidence envelopes (`sim_q025`, `sim_median`, `sim_q975`), `z_score`, and two-sided empirical Monte Carlo `p_value` per bin, plus top-level `pass_rate_05` and `min_p_value`.
- Enhanced `mcmc_mle` chain convergence diagnostics (`mcmc.diagnostics(fit)` parity) and Python R-style ergonomics:
  - `ErgmTermEstimate` / `ErgmTermResult` now reports pooled within-chain lag-1 sample autocorrelation (`mcmc_lag1_autocorr`) and effective sample size (`mcmc_ess`) alongside `mcmc_t_ratio` at zero extra MCMC cost.
  - Python `g.ergm_gof(fit, nsim=100)` and `g.ergm_simulate(fit)` accept a fitted `ErgmFitOutput` directly, and both `ErgmFitOutput.summary_text()` and `ErgmGofOutput.summary_text()` format R-style diagnostic tables.
- Added well-specified curved ERGM & misspecified caveman-clique GOF parity tests in `tests/parity/ergm_parity.rs`, live Go Arrow Flight `ERGMGof` tests, and R `statnet::ergm` cross-reference documentation on `/guide/ergm`.

## [0.5.6] - 2026-12-26

### Added

- Native 64B-CSR Exponential Random Graph Model (`ERGM`) statistical inference (`ergm_fit`) and Tie-No-Tie (`TNT`) Markov chain network simulation (`ergm_simulate`) across Rust (`tidegraph`), 143-symbol C99 ABI (`tg_graph_ergm_fit_json`, `tg_graph_ergm_simulate_json`), `tidegraphd` `Apache Arrow Flight` `DoGet` (`op = "ergm" | "ergm_fit"` with `RoaringBitmap` covariate slicing), Python (`Graph.ergm_fit`, `Graph.ergm_simulate`), Go (`(*Graph).ERGMFit`, `(*Graph).ERGMSimulate`, and `CGO_ENABLED=0` `(*Client).ERGMFit`), and C++20 (`Graph::ergm_fit_json`, `Graph::ergm_simulate_json`):
  - **15 structural & vertex covariate terms** (shorthand strings and tagged JSON specs): `Edges`, `Mutual`, `TwoStar`, `OutStar2`, `InStar2`, `TwoPath`, `Triangles` (`ttriad`), `CyclicTriads` (`ctriad`), curved `Gwdegree { decay }`, curved `Gwesp { decay }` (undirected common neighbors & directed outgoing two-path shared partners `OTP`), categorical homophily `NodeMatch` (auto-reusing built-in `CsrGraph::node_types` when `values` is omitted), `NodeCov`, `NodeOutCov`, `NodeInCov`, and `AbsDiff`.
  - **3 statistical estimation modes**: full-dyad damped Newton-Raphson Maximum Pseudolikelihood (`"exact_mple"`, matching `f64` brute-force dyad-flip ground truth within `<= 2.29e-14`, plus optional parallel vertex-cluster bootstrap SEs via `bootstrap_reps`), Raftery Horvitz-Thompson inverse-probability weighted (`N_0 / M`) Case-Control pseudolikelihood with Huber-White Godambe sandwich covariance and zero-matrix streaming normal equations (`"sampled_mple"`, fitting a 4-term curved `GWESP` model on `100,000` nodes / `4,999,950,000` dyads in `1.69 s` and `33.64 MB` RAM—`6,803×` less memory than a `223.52 GiB` dense GLM matrix), and 8-chain parallel detailed-balance `TNT` Geyer-Thompson `MCMC-MLE` (`"mcmc_mle"`) with Hummel partial stepping, 5-point thermodynamic path bridge log-likelihood, `mcmc_t_ratio`, and `degeneracy_warning`.
- Added programmatic 6-tier `OpPrecision` classification (`Exact`, `IterativeConvergent`, `ExactOrSampled`, `ApproximationBound`, `Heuristic`, `StatisticalEstimator`) on `AnalyticsOp` (37 operators) and `KernelOp` (4 construction kernels), paired with explicit precision labeling across Rust, Python, Go, C/C++ docstrings and bilingual operator documentation.
- Added standalone bilingual ERGM guide chapter (`/guide/ergm` & `/en/guide/ergm`), 15-term + `2^10 = 1,024`-graph exact partition-function parity suite (`tests/parity/ergm_parity.rs`), 100K-node accuracy & scaling benchmark (`benchmarks/ergm_eval.rs`, `docs/benchmarks/figures/fig11_ergm_accuracy_and_scaling.{pdf,svg}`), and updated 30-page PDF technical report (`docs/benchmarks/tidegraph_benchmark_report.pdf`).

## [0.5.5] - 2026-12-26

### Added

- Upgraded built-in single-file interactive HTML graph visualization (`export_html`, `to_html`, `crates/runtime/src/viz_template.html`) to the `@cosmos.gl/graph@3.6.2` (MIT / Apache-2.0) WebGL2 Nebula Atlas workspace:
  - Continuous swirling cosmic nebula particle synthesis (`~240K` WebGL2 GPU particles combining 3-arm logarithmic spiral cluster clouds with cross-community quadratic-arch filament streams), crisp white-ringed hub beacons (`○`) with minimum-separation anti-clumping relaxation, breathing star-core halos, curved Bezier comet pulses, and collision-free haloed HiDPI Canvas2D typography.
  - Multi-view exploration header (`全景` overview, `局部邻域` 1–2 hop concentric orbit inspection, `探索路径` client-side CSR unweighted BFS & weighted Dijkstra shortest-path solver, and `社区超图` community coupling supergraph drill-down), `/` instant search combobox, single-row community filter pills, and non-disruptive floating right-hand hub/property inspector sheet.
  - Floating bottom control dock with live statistics receipt, 3-tier density toggle (`核心骨架` / `拓扑网络` / `星云视图`), `深空` / `浅色` theme toggle, `动效` simulation switch, visual tuning sliders, composite HiDPI PNG snapshot export, `< 30 ms` synchronous Canvas2D first-paint preview, and offline air-gapped Canvas2D fallback.
- Added multi-community Nebula Atlas example (`crates/tidegraph/examples/viz_atlas.rs`).

### Changed

- Balanced `layout_forceatlas2` (`crates/runtime/src/viz.rs`) short-range personal-space repulsion, closed-form annular cluster seeding, and linear ForceAtlas2 central gravity so multi-community topologies form cohesive interlocking galaxies without intra-cluster hub overlap while strictly preserving zero-compute `export_html` serialization.

## [0.5.4] - 2026-12-26

### Added

- Expanded built-in native 64B CSR analytics operators from 26 to **35** across Rust (`tidegraph`), 141-symbol C99 ABI (`include/tidegraph.h`), `tidegraphd` `Apache Arrow Flight` `DoGet` (with portable `RoaringBitmap` masks & external string-key resolution), Python, Go (`CGO_ENABLED=0` Flight + `cgo`), and C++20 SDKs:
  - `bellman_ford`: single-source negative-weight shortest paths and reachable negative-cycle detection supporting both `InMemory` active-bitmap frontier queues and `< 1 MB` `DiskScanned` out-of-core chunk streaming (`5.47×` faster than `rustworkx-core`).
  - `k_shortest_paths`: Reverse-Dijkstra consistent A\* lower-bound guided Yen Top-$K$ loopless simple shortest paths returning full vertex sequences (`1.19×` faster than `rustworkx-core`'s scalar non-simple walk distance).
  - `find_cycle`: iterative 3-color stack-safe directed and undirected cycle witness extraction (`3.67×` faster than `rustworkx-core`, zero stack overflow on 60,000-hop chains).
  - `max_flow`: iterative Dinic level-graph blocking flow with current-arc pruning, returning both `max_flow` and minimum `s-t` cut `source_partition` (`2.03×` faster than `petgraph::ford_fulkerson`).
  - `k_truss`: Wang-Cheng $O(|E|^{1.5})$ bin-sort triangle-support edge peeling with $O(1)$ cross-linked CSR slot IDs (`143.61 ms` on 100K-node scale-free graphs).
  - `greedy_coloring`: Welsh-Powell degree-descending 64-bit word `trailing_ones` bitset vertex coloring (`4.99×` faster than `rustworkx-core`).
  - `link_prediction`: Rayon parallel sorted-CSR two-pointer scoring supporting `CommonNeighbors`, `Jaccard`, `AdamicAdar`, and `ResourceAllocation` (`9.20 ms` for 100,000 vertex pairs).
  - `max_weight_matching`: primal-dual Edmonds Blossom general non-bipartite graph matching over flat `Vec` workspaces supporting native `f32`/`f64` weights and `max_cardinality` (`1.10×` faster than `rustworkx-core`, verified across 220 randomized certified-optimum trials).
  - `steiner_tree`: $|T|$-terminal parallel CSR Dijkstras, Kruskal terminal closure, and XOR-linked non-terminal leaf pruning (`8.94×` faster than `rustworkx-core`).
- Added 11-suite mathematical ground-truth parity suite (`tests/parity/rustworkx_parity.rs`), same-process Rust `--release` head-to-head benchmark (`benchmarks/rustworkx_head_to_head.rs`, `1.10×–22.46×` speedup across all 17 comparable operators), and updated the 28-page PDF technical report (`docs/benchmarks/tidegraph_benchmark_report.pdf`) and bilingual documentation site.

### Changed

- Replaced the last two runtime `rustworkx-core` delegations in `tg-analytics-cpu` (`betweenness_centrality` via lock-free Rayon `fold/reduce` Brandes, `1.33×` faster; `astar` via flat `g_score` binary heap, `2.60×` faster) with 100% native 64B CSR implementations and removed `rustworkx-core` / `petgraph` from `tg-analytics-cpu` runtime dependencies (retaining them strictly in `[dev-dependencies]` as third-party verification oracles).

## [0.5.3] - 2026-12-26

### Added

- Infrastructure-native multi-tier scoped API keys and independent cluster `Join Token` plane separation in `tidegraphd` (`tg-server`):
  - Primary Master Token (`--token` / `TIDEGRAPH_TOKEN`) mints, lists, and revokes scoped sub-tokens (`tg_<8hex_id>_<32hex_secret>`) online with zero restart via `TideGraphService` (`CreateToken`, `ListTokens`, `RevokeToken`), `tidegraphd token create|list|revoke`, or Go SDK `(*Client).CreateToken` / `ListTokens` / `RevokeToken`.
  - Lock-free `< 50 ns` verification combining `arc-swap`, `RustCrypto` (`sha2::Sha256` hash-only persistence in `redb` `api_tokens` + `subtle::ConstantTimeEq` + `zeroize` + `getrandom`), `bitflags` roles (`read`, `write`, `admin`), and `globset` multi-tenant space patterns (e.g. `["tenant_a:*"]`, automatically hiding unauthorized spaces from `Ping`, `ListSpaces`, and `ListFlights`), plus optional static `--readonly-token` (`TIDEGRAPH_READONLY_TOKEN`).
  - Independent cluster worker token (`--join-token` / `TIDEGRAPH_JOIN_TOKEN`, generated via `tidegraphd join-token` as `tgj_<48hex>`) restricted strictly to `FlightService::do_exchange` superstep streams and rejected on all business/admin endpoints.
- Default-safe network & filesystem sandboxing and OOM-proof space hibernation:
  - Unauthenticated `tidegraphd` now binds loopback `127.0.0.1:7687` by default and refuses non-loopback exposure without a token unless `--insecure-no-auth` (`TIDEGRAPH_INSECURE_NO_AUTH=1`) is explicitly set; RPC local file paths are constrained inside `--data-dir` (`TIDEGRAPH_DATA_DIR`) and remote URIs/DSNs block cloud-metadata SSRF targets (`169.254.169.254`, `fd00:ec2::254`, `metadata.google.internal`).
  - Added `--max-resident-bytes` (`TIDEGRAPH_MAX_RESIDENT_BYTES`) byte-budgeted LRU `mmap` hibernation (`CsrGraph::estimated_heap_bytes`, `SpaceInfo.resident_bytes`), bounded `DoExchange` backpressure channels, pre-stream `DoPut` authorization & `512 MiB` batch caps, collision-free FNV-1a64 snapshot filenames, and automatic recovery of hibernated spaces across `tidegraphd` restarts via `redb` `space_manifests`.
- Ergonomic string vertex keys on Arrow Flight & Prometheus observability:
  - Flight `DoGet` tickets now resolve external string/UUID vertex keys directly (`seed_keys`, `node_keys`, `source_key`), paired with new Go `CGO_ENABLED=0` helpers (`PPRByKeys`, `BFSByKey`, `SSSPByKey`, `SubgraphByKeys`).
  - Co-hosted `GET /metrics` Prometheus exposition endpoint on `tidegraphd`'s unified port (Go `(*Client).Metrics`), reporting resident memory bytes, space states, active scoped tokens, RPC authorization counters, and distributed worker traffic.

### Fixed

- Fixed a race condition in `.github/workflows/docker.yml` multi-arch container smoke test where `docker-proxy` reset early `curl` probes before `tidegraphd` finished binding `:7687`.

### Removed

- Removed legacy `TIDEGRAPH_CLUSTER_TOKEN` environment variable, non-standard `x-tidegraph-token` metadata header, `TIDEGRAPH_HEALTHCHECK_ADDR`, duplicate `PingResponse.graphs` / `HealthStatus.HostedGraphs` fields, and unused Rust compatibility aliases (`BipartiteEntitySets`, `CsrSimGraph`, `Engine::label`) in favor of `TIDEGRAPH_TOKEN` (business/admin API), `TIDEGRAPH_READONLY_TOKEN` (optional static read-only API), `TIDEGRAPH_JOIN_TOKEN` (worker `DoExchange`), and standard `Authorization: Bearer <token>`.

## [0.5.2] - 2026-12-26

### Added

- Exposed space-scoped `redb` dictionary FFI and SDK methods (`tg_meta_intern_space_nodes`, `tg_meta_resolve_space_nodes`, Python `MetaStore.intern_space_nodes` / `resolve_space_nodes`, Go `(*MetaStore).InternSpaceNodes` / `ResolveSpaceNodes`, and C++20 `MetaStore::intern_space_nodes` / `resolve_space_nodes`).
- Extended `SpaceManager` (`SpaceResidency::DiskScanned`) and `TideGraphService.MountSpace` to natively host `< 1 MB` out-of-core disk-scanned spaces (`scan_csv`, `scan_graphar`, `scan_ipc`, `scan_pg`) with on-demand `QueryContextSubgraph` and `QueryCausalSubgraph` traversal.
- Expanded the bilingual documentation site (`https://tg.xyun.dev`) to 40 pages (285 full-text search entries) with plain-language guides, side-by-side Python / Rust / Go / C++20 examples, dedicated chapters on `tidegraphd` server deployment, programmable kernels, GraphRAG/causal subgraphs, system architecture, and technology stack trade-offs, plus complete 132-symbol C99 ABI and multi-language SDK API references.

### Changed

- Eliminated per-vertex heap allocations in `GraphSnapshot` / `ContextSubgraph` / `CausalSubgraph` / `compact_with_hole_reclaim` by precomputing `RoaringBitmap` touched-vertex indexes on `MicroDeltaSegment` and reusing `SnapshotRowScratch` row-merge workspaces (`0` allocations and `0` binary searches on untouched vertices).
- Added lazy `OnceLock<AHashMap<String, u32>>` vertex-key lookup caches on `CsrGraph` and `GraphSnapshot`, reducing external node-key resolution during `MountSpace` and online queries from $O(N)$ linear scans to $O(1)$.
- Unified `tidegraphd` onto a single `--listen` port and single `SpaceManager` graph registry across `TideGraphService` gRPC and `Apache Arrow Flight` (`DoPut` / `DoGet`), and consolidated Go remote clients onto `tidegraph.Dial(ClientConfig) -> *Client`.

### Removed

- Removed legacy transitional APIs superseded by faster, cross-backend primitives: Python-callback `build_pairwise` (use `@edge_kernel` / `build_edges`), in-graph mini-SQL `PropertyPredicate` filtering (use portable 32-bit `RoaringBitmap` masks), hand-rolled binary `redb` `DELTA_LOG` WAL (upstream PostgreSQL watermarks remain the single source of truth), `tidegraphd --flight-listen` secondary port, and Go `FlightClient` / `DialFlight` / `DialCluster` aliases.

## [0.5.1] - 2026-12-25

### Added

- Expanded `Apache Arrow Flight` (`FlightService::do_get` / `get_flight_info`) in-place operator dispatcher across multi-tenant `SpaceManager` snapshots (`<tenant_id>:<space_id>`) and hosted graphs, with Read-Your-Writes `min_required_seq` enforcement (`FailedPrecondition` on stale watermarks), portable 32-bit `roaring_mask_hex` pushdown, explicit `engine` fail-fast validation, zero-copy `GraphSnapshot::materialize_csr_arc` / `Graph::from_csr_arc` base CSR borrowing, and optional `"include_external_id": true` `Utf8` column attachment:
  - `"propagate"`: synchronous single- and multi-channel generalized semiring / message passing (`(node_id: UInt32, ch_0..ch_{C-1}: Float32)`, Schema Metadata `"iterations"`, `"residual_l1"`, `"channels"`), supporting both full `init_state` vectors and ergonomic `"seed_keys"` / `"seeds"` + `"seed_init"` / `"default_init"` initialization as well as `"func"` / `"bin_op"` expression aliases.
  - `"sssp"`: weighted Single-Source Shortest Paths (`(node_id: UInt32, distance: Float32)`, `+Inf` on unreachable or masked-out vertices).
  - `"kcore"` (`"k_core"`): K-Core decomposition (`(node_id: UInt32, coreness: UInt32)`, Schema Metadata `"max_core"`, `u32::MAX` outside `RoaringBitmap` mask).
  - `"scc"` (and masked `"wcc"`): iterative stack-safe Strongly / Weakly Connected Components (`(node_id: UInt32, component: UInt32)`, Schema Metadata `"num_components"`, `u32::MAX` outside `RoaringBitmap` mask).
  - `"betweenness"` (`"betweenness_centrality"`): exact (`k_samples = 0`) and parallel $K$-pivot sampled (`k_samples > 0`) Brandes Betweenness Centrality (`(node_id: UInt32, score: Float32)`, optional `only_nonzero` & `top_k`).
  - `"hits"`: Kleinberg Hub & Authority centrality (`(node_id: UInt32, hub: Float32, authority: Float32)`, Schema Metadata `"iterations"`, `"residual_l1"`).
- Added symmetric $O(K)$ reverse vertex dictionary RPC `TideGraphService.ResolveSpaceNodes(space_id, ids: []uint32) -> keys: []string` (`LocalMetaStore::resolve_space_nodes` & `SpaceManager::resolve_space_nodes`, resolving in $O(1)$ slice indexing when resident or in a single lock-free `redb` read transaction even while hibernated) and typed Go `CGO_ENABLED=0` SDK methods (`ResolveSpaceNodes`, `SSSP`, `KCore`, `SCC`, `Betweenness`, `HITS`, `Propagate`).
- Multi-arch (`linux/amd64`, `linux/arm64`) `tidegraphd` container image (`Dockerfile`, `deploy/docker-compose.yml`, `.github/workflows/docker.yml`) published to Docker Hub (`xy200303/tidegraph`) and GHCR (`ghcr.io/xy200303/tidegraph`) with `TIDEGRAPH_*` environment variable configuration and Unix `SIGTERM`/`SIGINT` graceful shutdown.
- Added 134-case adversarial dirty-data, degenerate boundary, 8-shape pathological topology, and online MVCC/GraphRAG torture benchmark suite (`benchmarks/robustness_eval.rs`) and upgraded the 26-page PDF technical report (`docs/benchmarks/tidegraph_benchmark_report.pdf`).

### Fixed

- Hardened `CsrGraph::build_validated` to reject non-finite (`NaN` / `±Inf`) edge weights in microseconds before iterative analytics propagation, upgraded inner PageRank / PPR / distributed Pull accumulators to `f64` to eliminate 50K-degree hub mantissa summation drift, and eliminated full-`N` buffer clears on sparse `RoaringBitmap` masked PageRank/PPR walks.

## [0.5.0] - 2026-12-24

### Added

- Unified single-port `tidegraphd --listen` server (`mimalloc` global allocator) co-hosting two standard `tonic` services and HTTP health probes on one HTTP/2 port with zero private framing:
  - Strongly-typed Protobuf v3 `tidegraph.v1.TideGraphService` (`proto/tidegraph/v1/tidegraph.proto`): multi-tenant MVCC graph space lifecycle (`MountSpace`, `UnmountSpace`, `GetSpace`, `ListSpaces`, `HibernateSpace`, `InternSpaceNodes`), atomic micro-CSR delta mutations (`ApplyDelta`), PostgreSQL delta catch-up (`SyncSpaceDelta`), background compaction & `u32` hole reclamation (`CompactSpace`), single-flight Zero-ETL PostgreSQL build/analytics pipelines with streaming stage progress and cooperative cancellation (`RunPGPipeline`), and online subgraphs (`QueryContextSubgraph`, `QueryCausalSubgraph`).
  - Co-hosted `Apache Arrow Flight` (`FlightService`): zero-copy `RecordBatch` edge/result streaming (`DoPut`, `DoGet`, `GetFlightInfo`) and multi-worker distributed superstep execution over persistent `DoExchange` streams.
  - Co-hosted HTTP/1.1 `GET /readyz` (`GET /healthz`) `200 OK` JSON probes plus `tidegraphd healthcheck` and `tidegraphd ping` CLI subcommands.
- Read-Your-Writes watermark consistency (`space.head_seq` + `min_required_seq`):
  - Mounted spaces (`SnapshotSpace` / `SpaceManager`) publish lock-free `ArcSwap<GraphSnapshot>` MVCC snapshots (`L0` 64B-aligned base CSR + `L1` immutable `MicroDeltaSegment`s) with idle `mmap` Arrow IPC hibernation and instant wakeup.
  - Read RPCs (`QueryContextSubgraph`, `QueryCausalSubgraph`, `GetSpace`, and Arrow Flight tickets) verify `applied_seq >= min_required_seq`, automatically pulling missing `seq_id > applied_seq` rows from PostgreSQL via `COPY (FORMAT BINARY)` under a single-flight lock or returning gRPC `FailedPrecondition` on unreachable watermarks.
- Anti-context-explosion GraphRAG `ContextSubgraph` and monotonic temporal `CausalSubgraph` across Rust, C99 ABI, Go, Python, and C++20:
  - `context_subgraph` / `QueryContextSubgraph`: sublinear bidirectional Andersen-Chung-Lang local forward push (`reverse_weight_scale` traverses zero-out-degree sink entities while outputting true edge directions), hub degree damping, exponential recency half-life, multi-anchor Steiner bridge retention (`is_bridge`), and simultaneous `RoaringBitmap` + 64-bit `node_type_mask`/`edge_type_mask` filtering under strict `max_nodes`/`max_edges` budgets.
  - `causal_subgraph` / `QueryCausalSubgraph`: cross-hop monotonic temporal causal traversal (`NonDecreasing` `t_{k+1} >= t_k` and `StrictlyIncreasing` `t_{k+1} > t_k`) with optional `[min_ts_ms, max_ts_ms]` window and `max_hop_lag_ms` per-hop delay bounds.
- Typed temporal provenance 64B CSR & 10B-edge distributed scale-out:
  - Optional 64B-aligned `node_types: Option<Vec<u16>>`, `edge_types: Option<Vec<u16>>`, and `edge_seq_ids: Option<Vec<i64>>` (1:1 upstream `kg_edges.seq_id` provenance, zero RAM overhead when `None`) persisted across Arrow IPC `mmap`, `GraphAr`, and `DiskGraphCatalog`.
  - Optional Apache `object_store` (`--features object-store`, `import_graphar_uri`) direct `GraphAr` Parquet reader (`s3://`, `oss://`, `cos://`, `http(s)://`, `file://`, `memory://`), 2-stage distributed owner edge shuffle (`pagerank_shuffled_edges`), cross-shard `distributed_subgraph` / `distributed_context_subgraph` frontier fan-out, and multi-level coarsening distributed `Leiden` community detection.
- Expanded C99 ABI (`include/tidegraph.h` / `tg-ffi`) from 127 to 134 exported functions across all SDKs, and unified Go `tidegraph.Dial` / `DialFlight` (`100% CGO_ENABLED=0`) over a single shared `*grpc.ClientConn`.

### Removed

- Removed the custom 24-byte `TGD1` binary TCP framing protocol from `tg-distributed` and deleted `sdks/go/internal/wire`; all client-to-server and worker-to-worker RPCs now run exclusively over `tonic` (`TideGraphService` gRPC + `Apache Arrow Flight`).

## [0.4.7] - 2026-12-24

### Added

- Standard portable 32-bit `RoaringBitmap` node-mask filtering and zero-copy masked graph analytics across `InMemory`, uncompacted `DeltaOverlay`, and `< 1 MB` `DiskScanned` graphs:
  - Added `encode_roaring`, `decode_roaring`, and `Graph::{filter_nodes_roaring, subgraph_roaring, bfs_roaring, pagerank_roaring, ppr_roaring, leiden_roaring}` across Rust, C99 ABI, Python, Go, and C++20, byte-for-byte compatible with PostgreSQL `pg_roaringbitmap`, Go `github.com/RoaringBitmap/roaring`, Python `pyroaring`, and C/C++ `CRoaring`.
  - Masked `pagerank_roaring` and `ppr_roaring` evaluate exact edge-weighted transitions strictly inside the allowed bitmap without copying or compacting the underlying CSR (`0.0` outside the bitmap).
- Pure-Rust embedded `redb` ACID MVCC local metadata & delta store (`--features redb`, bundled in prebuilt Python wheels and release binaries):
  - Added `LocalMetaStore` / `MetaStore` (`intern_nodes`, `lookup_id`, `lookup_key`, `num_interned_nodes` / `num_nodes`, `set_watermark`, `get_watermark`, `append_delta`, `clear_delta`, and `Graph::apply_meta_delta`) for lock-free MVCC `external_key <-> u32` vertex dictionaries, upstream PostgreSQL `last_seq_id` snapshot watermarks, and crash-safe uncompacted `DeltaOverlay` replay.
- Standard `Apache Arrow Flight` (gRPC / HTTP2) service in `tidegraphd` (`--features flight`, `--flight-listen <host:port>`, `--meta-db <redb_path>`) and pure-Go (`CGO_ENABLED=0`) `tidegraph.FlightClient` (`DialFlight`) built on official `github.com/apache/arrow-go/v18/arrow/flight`:
  - Supports streaming Arrow `RecordBatch` edge uploads (`DoPut` / `PutEdges` / `PutArrowRecords`), Arrow `RecordBatch` analytics and `RoaringBitmap`-masked retrieval (`DoGet` / `PageRank`, `PPR`, `BFS`, `Leiden`, `WCC`, `Subgraph`, `FilterNodes`), and control actions (`DoAction`: `ping`, `list_graphs`, `load_graph` [CSV/GraphAr/IPC/PostgreSQL], `mutate_delta`, `drop_graph`, `intern_nodes`), keeping raw `TGD1` TCP framing internal to distributed worker supersteps.
- Expanded C99 ABI (`include/tidegraph.h` / `tg-ffi`) from 105 to 127 exported functions across all SDKs.

## [0.4.6] - 2026-12-24

### Changed

- Reorganized the Go SDK (`sdks/go`) into a clean layered layout with zero source files at the module root:
  - Public API now lives under `sdks/go/tidegraph` (`import "github.com/xy200303/TideGraph/sdks/go/tidegraph"`), eliminating the package-vs-directory alias mismatch and exposing `tidegraph.SDKVersion` in both `CGO_ENABLED=0` and `cgo` builds.
  - Encapsulated all C99 ABI `cgo` pointer marshaling, pure-Go fallback stubs, and the bundled `tidegraph.h` inside `sdks/go/internal/ffi`, and isolated `TGD1` binary TCP worker framing inside `sdks/go/internal/wire`.
  - Added standalone runnable examples under `sdks/go/examples/quickstart` and `sdks/go/examples/remote_cluster`, and installed finalizers uniformly across `Graph`, `FeatureSet`, `VectorSet`, and `ImplicitGraph`.
- Centralized core and per-SDK version management in `versions.toml` with one-command synchronization, independent or unified version bumping, changelog release-note extraction, and tag preflight verification (`scripts/release.py` and `scripts/check_versions.py`), and added standalone version fallback in `sdks/cpp/CMakeLists.txt`.

## [0.4.5] - 2026-12-24

### Added

- Optional pure-Rust PostgreSQL binary `COPY (FORMAT BINARY)` streaming connector (`--features postgres`, bundled in prebuilt Python wheels and release shared libraries with zero `libpq` dependency):
  - `import_pg` / `import_pg_with` and out-of-core `< 1 MB` `scan_pg` / `scan_pg_with` execute inside a database-enforced `READ ONLY` transaction, automatically interning `INT2`/`INT4`/`INT8`/`OID`/`UUID`/`TEXT` vertex keys (or accepting compact `0..N-1` `u32` IDs via `direct_node_ids`), with optional `nodes_query` to preserve isolated vertices.
  - `load_vectors_pg` streams `pgvector` (`vector` and `halfvec`) as well as native PostgreSQL `real[]` / `float8[]` columns directly into an L2-normalized `VectorSet` for `build_cosine_knn` and `@edge_kernel`.
  - `export_pg`, `export_node_scores_pg`, and `export_node_labels_pg` bulk-write edges, centrality scores, and community labels back to PostgreSQL via `COPY ... FROM STDIN (FORMAT BINARY)` with strict SQL identifier validation and automatic external vertex ID mapping.
- Zero-base-copy incremental `DeltaOverlay` local subgraph traversal and streaming snapshot compaction:
  - `Graph::subgraph` and `Graph::induced_subgraph` now merge buffered `add_edges` / `remove_edges` mutations only across visited local frontier vertices without compacting or duplicating the base CSR.
  - Added `Graph::compact_to_ipc` across Rust, C99 ABI (`tg_graph_compact_to_ipc`), Go (`CompactToIPC`), Python (`compact_to_ipc`), and C++20 (`compact_to_ipc`) to stream a single-pass two-pointer linear merge directly to 64-byte aligned Arrow IPC files in bounded batches.
- Expanded C99 ABI (`include/tidegraph.h` / `tg-ffi`) from 97 to 105 exported functions across all SDKs, and rebuilt the bilingual documentation website (`website/`) on Fumapress with full-text search and monochrome ink-on-paper design.

## [0.4.4] - 2026-12-15

### Fixed

- Fixed `TgPairScoreFn` callback typedef spelling in C++20 `tidegraph::build_pairwise` (`sdks/cpp/include/tidegraph/tidegraph.hpp`).
- Moved blocking peer socket calls and multi-worker barriers in `tg-distributed` onto scoped OS threads (`std::thread::scope`) instead of the global Rayon pool so multi-worker clusters sharing a process on low-core (`1..=4`-vCPU) machines never starve Rayon compute workers.

## [0.4.3] - 2026-12-15

### Added

- Programmable node-feature edge construction and two-stage edge refinement (`NodeFeatureTable`,
  `EdgeKernelSpec`, `build_from_kernel` / Python `@tg.edge_kernel` + `tg.build_edges`, `Graph::map_edges_kernel`
  / Python `Graph.map_edges`, and native closure/callback `build_pairwise`): supports candidate pruning
  (`AllPairs`, `SameGroup`, `SlidingWindow1D`, `SpatialGrid2D`, `SharedSparseToken`) without materializing
  dense $N \times N$ matrices, dynamic edge orientation (`Directed`, `Undirected`, `Custom`), custom Arrow
  edge property outputs, runtime-generated `wgpu` WGSL shaders on physical GPUs, and distributed tile
  execution across `tg-distributed` CPU/GPU worker clusters.
- Synchronous programmable message passing and generalized semirings (`PropagateSpec`, `Graph::propagate`
  / Python `@tg.message_kernel` + `@tg.update_kernel` + `Graph.propagate`): supports scalar and multi-channel
  vertex states across `Sum`, `Mean`, `Max`, `Min`, `Prod`, and `NoisyOr` reducers on in-memory CPU,
  `< 1 MB` out-of-core disk-scanned graphs, physical GPU runtime WGSL pipelines (including 64-thread
  cooperative super-hub reduction), and distributed sparse-boundary worker clusters.
- Zero-edge factorized virtual operator graph (`ImplicitGraph` across Rust, C99 ABI, C++20, Go, and
  Python): executes `pagerank`, `ppr`, `hits`, `eigenvector_centrality`, `katz_centrality`, `diffuse`,
  and bounded `materialize_topk` directly in $O(N \cdot D)$ memory over `Identity`, `ReluNormalized`,
  `ShiftedCosine`, and `PositiveRandomRbf` feature maps without storing explicit edges.
- Expanded C99 ABI (`include/tidegraph.h` / `tg-ffi`) from 88 to 97 exported functions, with full
  wrappers in C++20 (`tidegraph/tidegraph.hpp`), Go (`sdks/go`), and Python (`sdks/python`, including
  zero-GIL `ctypes.CFUNCTYPE` / Numba `@cfunc` support in `tg.build_pairwise`).

## [0.4.2] - 2026-12-15

### Added

- Distributed GPU worker shard execution (`ShardComputePlugin` in `tg-backend`, `WgpuShardComputePlugin`
  and `CudaShardComputePlugin` in `tg-analytics-gpu`, `register_inproc_cluster_with_engine` in Rust,
  and `register_inproc_cluster(..., worker_engine=...)` in Python): when `tidegraphd --engine gpu`
  (or `start_worker(..., engine="gpu")` / `worker_engine="gpu"`) is configured, all 17 distributed
  operators (all 3 `build_*` kernels plus all 14 iterative/structural distributed analytics operators)
  execute on each worker's physical GPU with persistent per-job `1/P` VRAM shard caching and typed
  `TGD1` wire propagation of `BackendNotAvailable` / `BackendUnsupported`.

## [0.4.1] - 2026-12-14

### Added

- Incremental dynamic graph overlay (`DeltaOverlay` on `Graph`): $O(1)$ per-edge `add_edges`,
  `add_temporal_edges` and tombstone `remove_edges`, immediate $O(\log d)$ overlay neighborhood/edge
  queries without rebuilding the base CSR, and linear two-pointer sorted-row `compact` (lazy on
  analytics execution or explicit).
- Temporal edge timestamp storage and slicing (`import_temporal_edges`, `timestamp_col` on CSV/Arrow
  ingestion, `.timestamps.arrow` IPC `mmap` persistence, `edge_timestamp_ms`, `filter_time_window`).
- Multi-column Apache Arrow `RecordBatch` graph ingestion (`import_arrow`, `ArrowEdgeOpts`) and
  conjunctive vertex/edge property predicate filtering (`PropertyPredicate` / Python `PropertyFilter`,
  `set_node_properties`, `set_edge_properties`, `filter_nodes_by_properties`,
  `filter_edges_by_properties`).
- Physical GPU track expanded from 10 to 15 operators across `tg-kernels-gpu` and `tg-analytics-gpu`:
  owner-computes PPJoin rarity-prefix exact `build_jaccard` (`wgpu` WGSL + `cudarc` CUDA PTX),
  IEEE-754 `f16` mixed-precision (`f16x2` packed + `f32` accumulation) `build_cosine_knn`
  (`VectorPrecision::F16` / `precision="f16"`), Degree-Ordered DAG GPU `triangles` and
  `clustering_coefficient` (64-bit split lock-free atomic counters), parallel Montresor $h$-index GPU
  `k_core`, and synchronous weighted GPU `lpa` (both VRAM-cached `InMemory` and out-of-core
  `DiskScanned`).
- Python zero-copy memory interchange under `abi3-py310` (`BufferView`, `ArrowRecordBatchView`):
  `__dlpack__` / `__dlpack_device__` (`torch.from_dlpack`, `numpy.from_dlpack`),
  `__array_interface__` (`numpy.asarray`), `__arrow_c_array__` / `__arrow_c_stream__` (`pyarrow`,
  `polars`, `duckdb`, `pandas`), `csr_views`, `timestamps_view`, `edge_index_view`, `to_scipy_csr`
  and `to_pyg_data`.
- Pure zero-compute Cosmograph (`@cosmograph/cosmos` v2.6.1 WebGL GPU force engine) interactive HTML
  export (`export_html`, `export_html_with`, `to_html`, `to_html_with`, `VizOpts`), optional Jupyter
  widget bridge (`Graph.to_cosmograph`), and standalone explicit 2D Barnes-Hut ForceAtlas2 layout
  (`layout_forceatlas2`, `layout_forceatlas2_with`, `Layout2D`). Export strictly serializes existing
  graph topology (`InMemory` and `DiskScanned`) plus caller-supplied `coords`, `communities` or
  `node_scores` without triggering hidden algorithm execution, with 2D/3D GPU layout, Community
  Super-Graph drill-down, 1-hop ego highlighting, live weight filtering, node search and PNG export.
- C99 ABI expanded from 77 to 88 functions (`tg_import_temporal_edges`, `tg_import_arrow_batch`,
  `tg_build_cosine_knn_f16`, `tg_graph_filter_time_window`, `tg_graph_add_edges`,
  `tg_graph_add_temporal_edges`, `tg_graph_remove_edges`, `tg_graph_compact`,
  `tg_graph_pending_delta_edges`, `tg_export_html`, `tg_graph_layout_forceatlas2`), mirrored across
  C++20 (`tidegraph.hpp`) and Go (`sdks/go`).
- GitHub Actions workflow `.github/workflows/release-binaries.yml` packaging prebuilt relocatable
  `tidegraphd` + `libtidegraph_ffi` + C/C++ headers + CMake/`pkg-config` archives with `SHA256SUMS.txt`
  for Linux (`x86_64`, `aarch64`) and Windows (`x86_64`), plus complete `crates.io` manifest metadata
  and `tidegraphd --version`.

## [0.4.0] - 2026-12-14

### Added

- Pluggable compute and distributed backend architecture (`tg-model`, `tg-backend`,
  `tg-kernels-cpu`, `tg-kernels-gpu`, `tg-analytics-cpu`, `tg-analytics-gpu`, `tg-distributed`):
  dynamic `BackendRegistry`, open `Engine::Named`, type-erased per-`Graph` `BackendCache`, and
  `list_backends` introspection across Rust, C ABI, C++20, Go and Python.
- `tidegraph.backends.graphscope` (`register_graphscope`, `GraphScopeBackend`) in Python: attaches a
  `graphscope.Session` directly to Rust's `BackendRegistry` (`engine="graphscope"`) via in-memory
  DataFrames or `Apache GraphAr` Parquet chunks without staging temporary CSV files.
- Single-process `tg-distributed` peer-to-peer distributed engine (`tidegraphd`,
  `python -m tidegraph worker`, `connect_cluster`, `connect_cluster_with_options`,
  `register_inproc_cluster`): 24-byte `TGD1` binary wire protocol (zero JSON on the wire),
  persistent per-peer `TcpConnectionPool`, optional constant-time shared-secret token authentication
  (`--token` / `TIDEGRAPH_CLUSTER_TOKEN`), atomic superstep checkpointing, `VertexCut2DGrid`, and
  direct worker-side `GraphAr` / Arrow IPC disk shard streaming (`O(N + |E|/P)` RAM), covering 17
  distributed operators (`build_jaccard`, `build_minhash`, `build_cosine_knn`, `implicit_ppr`,
  `degree_centrality`, `pagerank`, `ppr`, `eigenvector_centrality`, `katz_centrality`, `hits`,
  `bfs`, `sssp`, `wcc`, `lpa`, `k_core`, `triangles`, `clustering_coefficient`).
- GPU analytics hardening in `tg-analytics-gpu`: degree-split 64-thread cooperative workgroup WGSL
  shaders for high-degree power-law hubs (`degree >= 64`), 2D workgroup dispatch beyond 4.19M
  vertices, and true out-of-core streaming GPU execution (`*_ooc_gpu_wgpu`) on `DiskScanned` graphs
  without full-graph materialization.
- Standard Apache GraphAr `gar/v1` `property_groups` metadata and chunked `vertex/node/id/` Parquet
  primary-key tables in `export_graphar`, `scan_csv` and `StreamingGraphArWriter`.
- C ABI grew to 77 functions with `tg_set_engine_name`, `tg_current_engine_name`,
  `tg_list_backends_json`, `tg_connect_cluster` and `tg_string_free`; pure-Go `DialCluster` and
  `(*Cluster).PingWorkersRPC` speak `TGD1` frames with `CGO_ENABLED=0`.
- Track-separated 20-page performance and IEEE-754 `float64` precision report
  (`docs/benchmarks/tidegraph_benchmark_report.pdf`) evaluating CPU, physical GPU and single-process
  `tg-distributed` tracks independently with 17 publication-grade vector PDF/SVG figures.

### Changed

- CPU and GPU crates are physically separated (`default-members` builds pure CPU with zero
  `wgpu`/`cudarc`/`tokio`/`tonic`/`arrow-flight`/`governor` dependencies).
- Capability checking runs before availability checking in `BackendRegistry`, eliminating all silent
  CPU fallbacks when an explicit GPU or distributed engine is requested on an unsupported operator.

### Removed

- Retired the unidirectional Arrow Flight ring (`Engine::Ring`, `RingCluster`, `connect_ring`,
  `DialRing`) and the `governor` token-bucket network bandwidth limiter (`max_net_bw_bps`).

### Fixed

- macOS wheels are built only when the `MACOS_WHEELS` repository variable is set. This repository
  cannot schedule the arm64 macOS runner configuration, and the release jobs no longer depend on
  macOS, so a missing runner cannot block a PyPI upload any more.

## [0.3.0] - 2026-12-11

### Added

- `tg_version_string()` in the C ABI and one binding per SDK: `tidegraph::version()` (C++),
  `Version()` (Go, `-tags tidegraph_cgo`) and `tidegraph.__version__` (Python). Each one reads the
  crate manifest, so a release bump cannot leave a stale copy behind.
- `TG_VERSION_MAJOR`, `TG_VERSION_MINOR`, `TG_VERSION_PATCH` and `TG_VERSION_STRING` in the C
  header, for compile-time checks without calling into the library.
- C ABI: `tg_graph_mst`, `tg_graph_astar`, `tg_graph_articulation_points`, `tg_graph_bridges`,
  `tg_graph_harmonic_centrality`, `tg_graph_clustering_coefficient`, `tg_graph_transpose`,
  `tg_graph_induced_subgraph`, `tg_graph_filter_edges`, `tg_graph_degree_histogram`,
  `tg_graph_neighbors` and `tg_graph_node_names` (`tg_node_names_free` releases the array), so C,
  C++ and Go reach the operators the Rust facade already had.
- C++: `louvain`, the structural operators above, and `export_arrow_csr` returning a move-only
  `ArrowCsr` that owns the Arrow C Data Interface release callbacks.
- Go: `ImportEdges`, `ImportCSR`, `ImportIPCMmap`, `ScanIPC`, the feature CSV/Parquet loaders, the
  full algorithm and query surface, CSR accessors, and finalizers on `Graph`, `FeatureSet` and
  `VectorSet` so a forgotten `Close` no longer leaks native memory.
- Python: `import_edges_bytes`, `Graph.csr_buffers`, and `bytes` input for `load_vectors`, which
  skip building one Python object per value.
- Cross-SDK parity tests: Python, Go and C++ now assert the same node/edge/triangle/bridge numbers
  on one canonical two-triangle graph.
- `LICENSE-APACHE` and `LICENSE-MIT` inside `sdks/go` (a Go module archive only contains the module
  directory) and in the C++ install tree under `share/doc/tidegraph`.
- `scripts/check_versions.py` and `scripts/check_abi.py`, both wired into CI: a version bump that
  misses a manifest, or a `tg_*` declaration that drifts from the `tg-ffi` exports, fails the build
  instead of shipping.
- The Python CI job builds the wheel with maturin and runs the test suite against it on every pull
  request. Until now those tests only ran when a release tag was pushed.
- `sdks/python/Cargo.lock` is committed and every build in CI passes `--locked`, so a wheel is the
  same dependency set on every run instead of whatever resolves that day.
- This changelog.

### Changed

- The C++ CMake package reads its version from the workspace `Cargo.toml`. Building against a
  prebuilt library still accepts `-DTIDEGRAPH_VERSION=x.y.z`.
- `sdks/python/pyproject.toml` declares a dynamic version, which maturin fills from the Cargo
  manifest; `tidegraph.__version__` is the compiled module attribute rather than a literal.
- The C++ build instructions say when `CMAKE_BUILD_TYPE` applies, which is only for single-config
  generators such as Makefiles and Ninja.
- Python releases the GIL for every long-running call, so other threads keep running and `Ctrl-C`
  is delivered while `pagerank` or `import_csv` is in flight.
- Python raises specific exception classes (`TideGraphError` and its subclasses) instead of
  `ValueError` for every failure.
- Go reports `*StatusError` carrying the C ABI status; the previous plain `errors.New(message)`
  discarded it.
- The FFI error message lives in one process-wide slot that every guarded call clears on entry, so
  the Go binding cannot read an empty or stale message after a goroutine moves between OS threads.

## [0.2.0] - 2026-12-11

### Added

- Zero-`Context` unified `Graph`: `import_*` keeps a 64-byte-aligned CSR in memory with a lazily
  cached VRAM copy, `scan_*` mounts chunked disk graphs in under 1 MB of RAM, and both answer the
  same query and algorithm methods.
- `scan_csv` and `scan_features_csv`: two-pass bounded-memory external bucketing for edge and
  feature CSVs, with column mapping by name (`src_col`, `dst_col`, `weight_col`, `node_col`,
  `features_col`) and companion `nodes.csv` support.
- Streaming graph construction from sparse features and dense vectors (`build_jaccard`,
  `build_minhash`, `build_cosine_knn`) with fused Top-K pruning and no dense similarity matrix.
- Centrality, traversal, connectivity and community operators on both in-memory and out-of-core
  graphs, plus `subgraph(seeds, hops)` over disk chunk indexes.
- `cudarc`-loaded CUDA PTX and `wgpu` kernels behind the `gpu` feature, with typed
  `BackendNotAvailable` / `BackendUnsupported` errors whenever a caller explicitly asks for a GPU
  that cannot run the request. `Engine::Auto` remains the only mode allowed to pick the CPU.
- `tidegraphd` Arrow Flight worker daemon and the rate-limited ring client, both paced by a
  `governor` token bucket (`max_net_bw_bps`).
- Multi-library benchmark harness, numerical accuracy suites and the LaTeX technical report.

### Changed

- Workspace moved to Rust 2024 edition and resolver v3.
- Python SDK restructured to the PEP 517 `src/` layout with maturin, typed stubs and abi3 wheels
  for Linux, Windows and macOS.

## [0.1.0] - 2026-12-10

### Added

- First public release: Rust core with 64-byte-aligned CSR, similarity kernels, GPU and Flight ring
  tracks, and the Python, Go and C++ SDKs.

[Unreleased]: https://github.com/xy200303/TideGraph/compare/v0.6.1...HEAD
[0.6.1]: https://github.com/xy200303/TideGraph/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/xy200303/TideGraph/compare/v0.5.7...v0.6.0
[0.5.5]: https://github.com/xy200303/TideGraph/compare/v0.5.4...v0.5.5
[0.5.4]: https://github.com/xy200303/TideGraph/compare/v0.5.3...v0.5.4
[0.5.3]: https://github.com/xy200303/TideGraph/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/xy200303/TideGraph/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/xy200303/TideGraph/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/xy200303/TideGraph/compare/v0.4.6...v0.5.0
[0.4.6]: https://github.com/xy200303/TideGraph/compare/v0.4.5...v0.4.6
[0.4.5]: https://github.com/xy200303/TideGraph/compare/v0.4.4...v0.4.5
[0.4.4]: https://github.com/xy200303/TideGraph/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/xy200303/TideGraph/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/xy200303/TideGraph/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/xy200303/TideGraph/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/xy200303/TideGraph/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/xy200303/TideGraph/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/xy200303/TideGraph/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/xy200303/TideGraph/releases/tag/v0.1.0
