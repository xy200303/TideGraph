<div align="center">
  <img src="https://raw.githubusercontent.com/xy200303/TideGraph/main/assets/logo.svg" width="72" height="72" alt="TideGraph logo" />
  <h1>TideGraph 汐图</h1>
  <p><strong>基于 Rust、支持分布式计算的高性能图计算引擎。</strong></p>
  <p>
    用同一个 <code>Graph</code> 接口读取 CSV、PostgreSQL、GraphAr 和 Arrow IPC。<br />
    通过 Rust、Python、C/C++ 或 Go 运行图算法和自定义算子。
  </p>

  <p>
    <a href="https://tg.xyun.dev"><img src="https://img.shields.io/badge/website-tg.xyun.dev-0369A1?style=flat-square&amp;labelColor=344054" alt="Website" /></a>
    <a href="https://github.com/xy200303/TideGraph/releases"><img src="https://img.shields.io/badge/release-v0.6.1-15803D?style=flat-square&amp;labelColor=344054&amp;logo=github&amp;logoColor=white" alt="Release v0.6.1" /></a>
    <a href="https://pypi.org/project/tidegraph/"><img src="https://img.shields.io/badge/PyPI-tidegraph-315E99?style=flat-square&amp;labelColor=344054&amp;logo=pypi&amp;logoColor=white" alt="PyPI" /></a>
    <img src="https://img.shields.io/badge/Core-Rust_%2B_C99_ABI-B74721?style=flat-square&amp;labelColor=344054&amp;logo=rust&amp;logoColor=white" alt="Rust + C99 ABI" /><br />
    <img src="https://img.shields.io/badge/GPU-CUDA_PTX_%7C_Vulkan_%7C_DX12_%7C_Metal-7041AD?style=flat-square&amp;labelColor=344054" alt="CUDA PTX | Vulkan | DX12 | Metal" />
    <img src="https://img.shields.io/badge/Platform-Windows_%7C_macOS_%7C_Linux-0F766E?style=flat-square&amp;labelColor=344054" alt="Windows | macOS | Linux" />
    <img src="https://img.shields.io/badge/License-Apache--2.0_%2F_MIT-995816?style=flat-square&amp;labelColor=344054" alt="Apache-2.0 / MIT" />
  </p>

  <p>
    <a href="https://tg.xyun.dev/overview/quickstart">快速开始</a> ·
    <a href="https://tg.xyun.dev/storage/loading-graphs">图数据加载</a> ·
    <a href="https://tg.xyun.dev/operators/algorithms">算法清单</a> ·
    <a href="https://tg.xyun.dev/operators/ergm">ERGM 推断</a> ·
    <a href="https://tg.xyun.dev/evaluation/benchmarks">性能基准</a> ·
    <a href="docs/benchmarks/0.6.0/report.pdf">技术报告</a> ·
    <a href="CHANGELOG.md">更新日志</a>
  </p>

  <p><a href="README.md">English</a> · <strong>简体中文</strong></p>
</div>

---

## 一亿条有向边，五个图计算库实测

在 **500 万个节点、1 亿条有向边**的合成图上，TideGraph 用 **0.95 秒**返回从一个起点到所有节点的最少跳数，排名第二的 igraph 用时 **4.50 秒**。TideGraph 的进程峰值工作集在五个库中最低。加权最短路用时最短的是 SciPy，弱连通分量用时最短的是 igraph。

| 任务 | TideGraph | SciPy | NetworKit | igraph | rustworkx |
| --- | ---: | ---: | ---: | ---: | ---: |
| 最少跳数（秒） | **0.95** | 5.48 | 5.21 | 4.50 | 7.24 |
| 加权最短路（秒） | 10.51 | **7.75** | 11.08 | 21.16 | 16.02 |
| 弱连通分量（秒） | 0.74 | 8.93 | 7.99 | **0.41** | 23.41 |
| 强连通分量（秒） | **3.92** | 5.90 | 6.92 | 14.09 | 22.78 |
| 峰值工作集（GiB） | **2.26** | 3.11 | 6.43 | 6.68 | 3.50 |

[0.6.0 评测](docs/benchmarks/0.6.0/README.md)在 Windows 和 Ryzen 7 H 255 上通过 Python 单线程调用。每项预热一次，取随后三次调用的中位数，耗时不含加载。SciPy 用无权 Dijkstra 计算最少跳数。内存取四项任务所在进程的峰值。**粗体**表示该行最小值。

[加载成本、真实网络与 GPU 对比](#分轨性能cpu--gpu--分布式) · [0.6.0 技术报告](docs/benchmarks/0.6.0/report.pdf) · [原始数据](docs/benchmarks/0.6.0/resources.json)

<details>
<summary>引擎、存储与 SDK 功能概览</summary>

> **可插拔计算后端、单端口同源 `TideGraphService` gRPC + `Apache Arrow Flight`、PostgreSQL 二进制流直连（含 `pgvector`）、原生 ERGM 指数随机图统计推断与 GOF 拟合优度检测、防爆窗 `ContextSubgraph` 与时序因果 `CausalSubgraph`、`RoaringBitmap` 位图过滤、`redb` 本地字典、`object_store` 对象存储分片 + 144 函数 C ABI** —— CPU（`tg-kernels-cpu`、`tg-analytics-cpu` 38 个零外部算法依赖原生 CSR 算子）、物理 GPU
> （`tg-kernels-gpu`、`tg-analytics-gpu`，覆盖精确 PPJoin `build_jaccard`、`f16` 混合精度余弦 KNN、
> `triangles`、`k_core`、`lpa` 以及自定义连边 `@edge_kernel` 与消息传播 `propagate` 共 17 个 GPU 算子）、GraphScope（`tg.backends.register_graphscope`）与纯 Arrow Flight 分布式网格
> `tg-distributed`（`tidegraphd --listen` / `python -m tidegraph worker`，支持多级粗化分布式 `Leiden` 与两阶段 Hash Shuffle）统一挂载到 `BackendRegistry`。支持免装 `libpq` 的 PostgreSQL 原生二进制 `COPY` 流式读写（`import_pg`、`preflight_pg`、`load_vectors_pg` 直拉 `pgvector` 向量、`export_pg` 秒级回写结果表）、多租户强一致读水位图空间（`space.head_seq` + `min_required_seq` Read-Your-Writes、`ArcSwap` 无锁 MVCC 快照与闲置 `mmap` 休眠唤醒）、面向大模型的防爆窗核心子图 `ContextSubgraph` 与跨跳单调时序因果子图 `CausalSubgraph`、直读 S3/OSS/COS 的 `import_graphar_uri`、跨语言标准 32 位 `RoaringBitmap` 零拷贝位图过滤算子（`*_roaring`）、纯 Rust 嵌入式 `redb` MVCC 多空间节点字典与水位线（`LocalMetaStore` / `MetaStore`）、单端口同时承载 `TideGraphService` 强类型 gRPC + `Apache Arrow Flight` + `/readyz` 探针与 Go `CGO_ENABLED=0` 同连接池客户端（`tidegraphd --listen` + `Dial`）、按节点特征自定义规则连边（`build_edges` / `build_from_kernel`）、
> 自定义多轮消息传播算法（`Graph.propagate`）、零边内存虚拟图计算（`ImplicitGraph`）、$O(1)$
> 增量动态图 `DeltaOverlay`（含零底图复制局部 `subgraph` 与流式快照落盘 `compact_to_ipc`）、时序窗口切片、Python `__dlpack__` /
> `__arrow_c_stream__` / `__array_interface__` 零拷贝桥接，以及基于 `@cosmos.gl/graph`（WebGL2 GPU 星云图谱工作台）的纯零计算交互式 HTML 导出（`export_html`、`to_cosmograph`）。详见[更新日志](CHANGELOG.md)。

</details>

## 目录

- [为什么是 TideGraph](#为什么是-tidegraph)
- [安装](#安装)
- [快速开始](#快速开始)
- [能力清单](#能力清单)
- [性能](#分轨性能cpu--gpu--分布式)
- [精度](#分轨精度cpu--gpu--分布式)
- [多语言 SDK](#多语言-sdk)
- [仓库结构](#仓库结构)
- [开发](#开发)

## 为什么是 TideGraph

在实际落地大规模图分析与知识图谱（GraphRAG）时，现有工具最容易让开发者踩进五个坑：

| 同类产品常见痛点 | 实际踩坑后果 | TideGraph 的解法 |
| --- | --- | --- |
| **重型独立图库与双写同步噩梦**（`Neo4j`、`NebulaGraph`、`JanusGraph`） | 动辄吃掉几十 GB JVM 内存或维护多组件集群；业务数据在 PostgreSQL 还要再搭一套双写管道，多跳查询极易触发 GC 卡顿或直接 OOM 崩进程 | **以 PostgreSQL 18 + `pgvector` 为唯一事实源**：免装非标插件直连 PG 二进制 `COPY` 流，靠 `space.head_seq` + `MinRequiredSeq` 保证刚写就能查到（Read-Your-Writes）；内置 `--max-resident-bytes` 字节级内存上限，超预算冷空间自动无损休眠为 `mmap`，绝不拖垮宿主机。 |
| **默认公网裸奔与“一把密钥管所有”**（`Redis`、`Chroma`、`Qdrant` 等单密钥服务） | 默认绑 `0.0.0.0` 无鉴权导致全库暴露；或全服务共用一个静态 Token，只读 Agent 泄露密钥就等于全租户可删改、集群内部节点被接管 | **未配密钥默认仅绑本机 `127.0.0.1`**，自带 `--data-dir` 路径沙箱与云元数据 SSRF 拦截；**1 个主密钥 `TIDEGRAPH_TOKEN`** 免重启在线签发/吊销 `tg_<ID>_<密钥>`（按 `read`/`write`/`admin` 与 `tenant_a:*` 空间前缀硬隔离，`< 50 ns` 无锁校验），并物理隔离集群内部专用的 **`TIDEGRAPH_JOIN_TOKEN`（`tgj_...`）**。 |
| **大规模相似图构建** | 保存所有节点对的相似度，空间随节点数平方增长 | 构图核在打分时过滤候选，只保留前 K 项。局部查询可用 `mode="lazy"` 按需读取图块。 |
| **强制 `0..N-1` 整数编号与超节点撑爆上下文**（`rustworkx`、`cuGraph`、朴素 2 跳 GraphRAG） | 业务层得自己维护 `UUID <-> int` 映射表且删点就错位；2 跳扩展碰到几万度的大户节点会瞬间拉出几万条噪声撑爆大模型窗口 | **内置 `redb` 多空间 `UUID <-> u32` 字典**，gRPC 与 Arrow Flight 直接传业务字符串 ID（`SrcKey`、`SeedKeys`、`SourceKey`）；**`ContextSubgraph`** 自动压制大户噪声并保留多锚点桥接路径，**`CausalSubgraph`** 严格校验跨跳时间先后顺序。 |
| **强绑 NVIDIA 驱动与静默降级陷阱**（`cuGraph`、各类 GPU 封装库） | 没装十几个 GB CUDA SDK 连包都装不上；或者显存/算子不支持时悄悄退回单核 CPU，让你误以为显卡就这么慢 | **默认安装零显卡驱动依赖**；双轨支持动态加载 CUDA PTX 与跨厂商 `wgpu`（Vulkan / DX12 / Apple Metal）。只有 `auto` 允许自动挑硬件，显式指定 `gpu` 或 `distributed` 不可用时**立刻返回类型化错误，绝不静默降级**。 |

一个 `Graph` 句柄同时覆盖单机内存、核外磁盘分块与多机集群，无需初始化 `Context`，也不用手动调用 `.to_gpu()`：
- **`import_*`** 导入已有拓扑。支持模式选择的来源可以用 `mode="full"` 装配常驻 CSR。
- CSV、GraphAr 和 IPC 支持 `mode="lazy"`。内存默认按 80% 水位准入。IPC 行索引开销随节点数增长。
- **`build_*`** 把稀疏标签、`pgvector` 向量或自定义 `@edge_kernel` 规则直接算成 Top-K 关系图。

## 安装

| 语言 | 命令 | 说明 |
| --- | --- | --- |
| Python | `pip install tidegraph` | 预编译 `abi3` 轮子覆盖 Linux `x86_64`/`aarch64`、macOS `arm64`/`x86_64`、Windows `x64` 及 sdist（内置 CPU SIMD、`wgpu`、动态 CUDA PTX、PostgreSQL 二进制流连接器、`redb` `MetaStore`、`object_store` 对象存储与 Arrow Flight 分布式网格） |
| Rust | `tidegraph = { git = "https://github.com/xy200303/TideGraph", tag = "v0.6.1" }` | 可选特性：`gpu`、`postgres`、`redb`、`object-store`、`flight`；尚未发布到 crates.io |
| Go | `go get github.com/xy200303/TideGraph/sdks/go@v0.6.1` | 默认 `CGO_ENABLED=0` 即支持 `Dial`（单连接池共享 `TideGraphService` gRPC 与 Apache Arrow Flight）及 `EncodeRoaring`；本地嵌入模式另需 `-tags tidegraph_cgo` 与 `libtidegraph_ffi` |
| C / C++ | `cmake -S sdks/cpp -B build/cpp && cmake --build build/cpp` | GitHub Releases 提供预编译 `tidegraphd` + `libtidegraph_ffi` + CMake 归档包，也可直接从源码构建 |
| Docker（`tidegraphd`） | `docker pull xy200303/tidegraph:latest` | 多架构（`linux/amd64`、`linux/arm64`）独立计算服务镜像，单端口同时提供 `TideGraphService` gRPC、Apache Arrow Flight 与 `/readyz` 探针（同步发布于 `ghcr.io/xy200303/tidegraph:latest`，编排示例见 [`deploy/docker-compose.yml`](deploy/docker-compose.yml)） |

Python 轮子内置 CPU SIMD、`wgpu` 与动态 CUDA PTX；不显式请求 GPU 时不会碰任何驱动。

## 快速开始

> CSV 示例使用 0.6 开发接口。请用同一份源码构建 SDK 和动态库。已发布的安装包请参照对应版本标签下的说明。详见[接口迁移](docs/architecture/图数据加载内存预检.md#s3-已接入的入口)。

### Python

```python
import tidegraph as tg

g = tg.import_csv(
    "edges.csv",
    src_col="from_id",
    dst_col="to_id",
    directed=False,
)
print(g.num_nodes, g.num_edges)

pr = g.pagerank()                   # engine="auto"
labels, q = g.leiden(resolution=1.0)
tris = g.triangles()

huge = tg.import_csv("100gb_edges.csv", mode="lazy", cache_dir="./cache")
sub = huge.subgraph(seeds=[42, 99], hops=2)
```

### Rust

```rust
use tidegraph::{self as tg, Engine};

let g = tg::import_csv(std::path::Path::new("edges.csv"), true, b',', false)?;
let pr = g.pagerank(0.85, 50, 1e-6)?;
let tris = g.triangles_on(Engine::Cpu)?;

let huge = tg::import_graphar(std::path::Path::new("./edges.graphar"), tg::LoadMode::Lazy)?;
let sub = huge.subgraph(&[42, 99], 2)?;
```

### Go

```go
ctx := context.Background()
g, err := tidegraph.ImportCSVWithOptions(ctx, "edges.csv", tidegraph.CSVEdgeOptions{
    HasHeader: true,
    SrcCol:    "from_id",
    DstCol:    "to_id",
})
if err != nil {
    log.Fatal(err)
}
defer g.Close()

scores, err := g.PageRank(ctx, 0.85, 50, 1e-6, tidegraph.EngineAuto)
labels, modularity, err := g.Leiden(ctx, 1.0, tidegraph.EngineAuto)
```

### C++20

```cpp
#include <tidegraph/tidegraph.hpp>

tidegraph::CsvEdgeOpts opts{};
opts.src_col = "from_id";
opts.dst_col = "to_id";

auto g = tidegraph::import_csv("edges.csv", opts);
auto pr = g.pagerank(0.85f);
auto [labels, q] = g.leiden(1.0f);
auto tris = g.triangles(TG_ENGINE_CPU);

std::span<const int64_t> indptr = g.as_indptr();
```

## 能力清单

### 摄取与持久化

| 函数族 | 函数 | 行为 |
| --- | --- | --- |
| `import_csv` / `import_graphar` / `import_ipc` | `preflight_import`、`import_csv`、Rust `import_csv_with` | 默认 `auto` 检查主存和暂存盘。指定 `full` 强制全量，`lazy` 按需读取图块。升级需同步更换 SDK 和动态库 |
| `import_*` | `import_pg`、`import_edges`、`import_temporal_edges`、`import_arrow`、`import_csr` | 直接构建内存 CSR；支持显式 CSV 列名、PostgreSQL 只读二进制 `COPY` 流（`--features postgres`）、Arrow 零拷贝表（`pyarrow`/`polars`/`duckdb`）与独立节点表 |
| `export_*` | `export_csv`、`export_pg`、`export_node_scores_pg`、`export_node_labels_pg`、`export_graphar`、`export_ipc`、`export_html` | 纯序列化回写 CSV、PostgreSQL 二进制 `COPY FROM STDIN` 结果表（边、节点分数或社区编号）、分块 Parquet、Arrow IPC，或导出 `@cosmos.gl/graph` WebGL2 星云图谱交互式 HTML |
| `load_*` / `encode_*` | `load_features_csv(mode="auto")`、`load_features_parquet(mode="auto")`、`encode_features_slice`、`load_vectors`、`load_vectors_pg` | 稀疏特征集（IDF 加权）与稠密向量（含直拉 `pgvector` `vector`/`halfvec` 与 `float4[]` 数组） |
| `build_*` | `build_jaccard`、`build_minhash`、`build_cosine_knn`（`f32` / `f16`）、`build_edges`（`@edge_kernel`） | 原地小顶堆裁剪的 Top-K 相似度图与自定义节点规则连边（CPU、物理 GPU 与 `tg-distributed` 全支持） |
| 动态与时序掩码 | `add_edges`、`add_temporal_edges`、`remove_edges`、`compact`、`compact_to_ipc`、`filter_time_window`、`*_roaring` | $O(1)$ 增量 `DeltaOverlay` 增删改、零底图复制局部 `subgraph`、流式快照落盘 `compact_to_ipc`、毫秒级时间窗切片与 `RoaringBitmap` 位图掩码过滤 |

### 算子与六档精度分类契约（`OpPrecision`）

37 个原生 CSR 算子（四种 SDK 全部暴露），每个算子与构图核均通过 `AnalyticsOp::precision()` / `KernelOp::precision()` 明确声明数学精度等级：

- **中心度**：`degree_centrality`、`eigenvector_centrality`、`katz_centrality`、`pagerank`、`ppr`、
  `implicit_ppr`、`hits`、`betweenness_centrality`、`closeness_centrality`、`harmonic_centrality`。
- **遍历与路径**：`bfs`、`sssp`、`bellman_ford`（负权最短路与可达负权环检测，支持内存与核外流）、`astar`、`k_shortest_paths`（反向 Dijkstra 下界加速 Yen 精确无环前 K 短路）。
- **连通、环路与结构**：`wcc`、`scc`、`toposort`、`find_cycle`（显式栈安全有向/无向环路提取）、`mst`、`steiner_tree`（KMB `2(1 - 1/|L|)` 有界近似）、`articulation_points`、`bridges`、`k_core`、`k_truss`、
  `triangles`、`clustering_coefficient`。
- **网络流、匹配、着色与链路预测**：`max_flow`（Dinic 阻塞流与最小割划分）、`max_weight_matching`（一般非二分图 Edmonds Blossom 最大权匹配）、`greedy_coloring`（Welsh-Powell 贪心上界着色）、`link_prediction`（`CommonNeighbors`、`Jaccard`、`AdamicAdar`、`ResourceAllocation` 并行双指针评分）。
- **社区发现**：`leiden`（Modularity 或 CPM）、`louvain`、`lpa`。
- **指数随机图统计建模（ERGM）**：`ergm_fit`（支持全点对 `exact_mple`、Raftery Horvitz-Thompson 逆概率加权负采样 `sampled_mple` 与多线程 Tie-No-Tie `mcmc_mle`，内置 15 种结构与协变量项）与 `ergm_simulate`。
- **拓扑查询**：`degree`、`degrees`、`neighbors`、`has_edge`、`edge_weight`、`subgraph`、`context_subgraph`、`causal_subgraph`、`transpose`、
  `induced_subgraph`、`filter_edges`、`degree_histogram`。

| 精度等级（`OpPrecision`） | 对应算子与构图核 | 数学精度保证 |
| --- | --- | --- |
| **`Exact`（精确解）** | `build_jaccard`（PPJoin）、`degree_centrality`、`bfs`、`sssp`、`bellman_ford`、`astar`、`k_shortest_paths`、`wcc`、`scc`、`toposort`、`find_cycle`、`mst`、`articulation_points`、`bridges`、`k_core`、`k_truss`、`triangles`、`clustering_coefficient`、`max_flow`、`max_weight_matching`、`link_prediction`、`causal_subgraph` | 100% 组合精确最优解或闭式数值精确解 |
| **`IterativeConvergent`（数值迭代收敛）** | `pagerank`、`ppr`、`implicit_ppr`、`hits`、`eigenvector_centrality`、`katz_centrality`、`propagate` | 幂迭代或不动点超步收敛至残差 $\le$ `tol`（返回 `iterations` 与 `residual_l1`） |
| **`ExactOrSampled`（默认精确 / 可选近似）** | `betweenness_centrality`、`closeness_centrality`、`harmonic_centrality`（`k_samples`）、`build_cosine_knn`（`f32` vs `f16`）、`build_edges`（`block_all_pairs` vs 分桶剪枝） | 默认参数（`k_samples=None`、`f32`）为精确解；显式开启 $K$ 枢轴采样（误差 $O(1/\sqrt{K})$）或 `f16` 半精度为近似解 |
| **`ApproximationBound`（有界比近似解）** | `steiner_tree` | 一般图 Steiner 树为 NP-hard；Kou-Markowsky-Berman 度量闭包保证总边权 $\le 2(1 - 1/|L|) \cdot \text{OPT}$ |
| **`Heuristic`（启发式 / 指纹近似）** | `leiden`、`louvain`、`lpa`、`greedy_coloring`（合法色数上界 $\ge \chi(G)$）、`build_minhash`（64B DOPH 指纹）、`context_subgraph`（`eps`-截断推流 + 贪心桥接） | 针对 NP-hard 组合目标的多项式局部优化启发式、随机指纹近似或有预算 GraphRAG 抽取 |
| **`StatisticalEstimator`（统计推断估计）** | `ergm_fit`、`ergm_simulate` | 复合伪似然（`exact_mple`）、Horvitz-Thompson 分层负采样伪似然（`sampled_mple`）或 TNT 马尔可夫链蒙特卡洛（`mcmc_mle`） |

度数、ego 网络和边查询在排序 CSR 上是 `O(1)` 或 `O(log d)`；对磁盘分块图做 `subgraph` 时只读种子
前沿碰到的分块。

### 后端与显式失败契约

| 引擎 | 轨道 |
| --- | --- |
| `auto`（默认） | 单机按成本路由：小图走 CPU，大图走物理 GPU，无 GPU 核的算子走 CPU（绝不自动发起跨机网络调用） |
| `cpu`、`cpu_simd`、`cpu_roaring` | 纯 CPU（`tg-kernels-cpu` / `tg-analytics-cpu`），不触碰任何显卡驱动 |
| `gpu`、`cuda`、`wgpu` | 物理 GPU（`tg-kernels-gpu` / `tg-analytics-gpu`），含幂律超节点 64 线程协作 Workgroup 着色器与 `DiskScanned` 核外流式显存计算 |
| `distributed`（或自定义名） | 进程内或 Flight 对等 Worker 网格（`connect_cluster` / `register_inproc_cluster`） |
| `graphscope`（或自定义名） | 通过 `tg.backends.register_graphscope(session)` 接入的外部 GraphScope 集群 |

只有 `auto` 允许挑 CPU。显式指定 `gpu` / `cuda` / `wgpu` / `distributed` / `graphscope` 时，如果未编译
对应特性、集群未连接、没有真实物理显卡（软件光栅器 `WARP`、`llvmpipe` 一律剔除），或该后端未实现当前
算子，立即返回 `BackendNotAvailable` / `BackendUnsupported`，绝不静默降级。

优先级共四级：单次调用 > `use_engine` 作用域 > `set_engine` 全局 > `TIDEGRAPH_ENGINE` 环境变量。

### 核外流式与可插拔分布式

加载模式决定初始驻留方式。CPU 的 PageRank 逐块扫边，BFS 按前沿读块，Leiden、SCC、ERGM 需要完整 CSR。隐式加载按共享预算和实时主存余量准入，额度不足返回 `BudgetExceeded`。`TIDEGRAPH_MAX_MATERIALIZE_BYTES` 可额外限制每次转换的 CSR 字节数，默认不设固定上限。设为 `0` 禁止隐式转换，触及禁令或超限返回 `BackendUnsupported`。算子工作区和显存仍需单独评估。CSV、GraphAr 与 IPC 默认按 `mode="auto"` 选择。要求全量载入可用 `mode="full"`，按需读块用 `mode="lazy"`。使用 IPC 快照时，请在挂载期间保持文件不变。

- 分布式提供双轨可插拔实现，不做单向环，也不在应用层做令牌桶人为网速限制：
  1. **TG Worker 网格**。每个 `tidegraphd` 进程在同一端口提供 `TideGraphService`、Arrow Flight、`/readyz` 和 `/metrics`。
     业务接口与 Worker 通信分别使用业务令牌和 `TIDEGRAPH_JOIN_TOKEN`。跨进程运行 PageRank、PPR、Katz、特征向量中心度或 HITS 时，
     每个 Worker 用 `TIDEGRAPH_WORKER_PEERS` 列出可信且互通的 IP 与端口，多个地址以逗号分隔。未配置时，直连拉取仅限同进程的回环监听器。
     同步升级协调器和所有 Worker。分数协议 v3 将边界值、PPR 初始化、断点和结果按最多 65,536 个分数分页。
     旧版断点保留在原目录，升级后重新计算。Worker 仍需容纳本地分数，协调器仍需容纳最终结果。HITS 不支持断点恢复。
     默认逐个发送磁盘图分片。直读共享图需要协调器指定 `shared_root`，并在每台 Worker 设置
     `TIDEGRAPH_WORKER_SHARED_ROOT`。目录可以不同，图的相对路径和快照必须一致。权限或身份校验失败时终止作业。
     对象存储 GraphAr 的 URI 需逐项列入 `TIDEGRAPH_WORKER_GRAPHAR_URIS`。服务端 `--max-flight-bytes` 或
     `TIDEGRAPH_MAX_FLIGHT_BYTES` 限制跨流在途应用数据，默认 512 MiB。套接字和编解码临时空间另计。
     `--max-host-bytes` 限制 TG 管理的主存，默认按 80% 水位准入，进程工作集另行监控。
     `--max-scratch-bytes` 限制临时盘预留。内存紧张时，Worker 把空闲候选换出到
     数据根目录内的 `TIDEGRAPH_WORKER_SCRATCH_DIR`，按需校验后读取。
     共享 Top-K 输出需在各 Worker 独立设置 `TIDEGRAPH_WORKER_OUTPUT_ROOT`，目标为协调器
     `shared_root` 下的新建一级目录。各 Worker 写入 GraphAr 分区并回传凭据。
     详见[分片安装与快照校验](docs/architecture/统一存储与分布式数据交换.md#共享挂载与分片下发)。
  2. **GraphScope 集群直连（`tidegraph.backends.graphscope`）**：在 Python 中将现有 `graphscope.Session`
     注册进 `BackendRegistry`，直接传递内存 DataFrame 或读取 `GraphAr` Parquet 分块，零临时 CSV 开销。

## 分轨性能（CPU / GPU / 分布式）

[0.6.0 正式版技术报告](docs/benchmarks/0.6.0/report.pdf)收录 70 项实验。实测环境为 Windows、AMD Ryzen 7 H 255 和 Radeon 780M，使用[引擎提交 2f1a6d4](https://github.com/xy200303/TideGraph/tree/2f1a6d41a78cc5bb2bdab9ef9c5838aad4d170ee)。
[原始数据与复现方法](docs/benchmarks/0.6.0/README.md) · [English report](docs/benchmarks/0.6.0/report.en.pdf)

### 何时能抵消加载成本？

在一亿条有向边的合成图上，从加载到完成第一次最少跳数查询，TideGraph 用时 **15.10 秒**，SciPy 用时 **7.56 秒**。复用同一张图后，TideGraph 每次查询比 SciPy 少用约 4.54 秒。固定起点重复查询，预计到第三次时 TideGraph 的累计耗时更短。

| 含加载的累计耗时 | 1 次查询 | 3 次查询 | 10 次查询 |
| --- | ---: | ---: | ---: |
| TideGraph | 15.10 秒 | **17.00 秒** | **23.62 秒** |
| SciPy | **7.56 秒** | 18.53 秒 | 56.92 秒 |

累计耗时按实测加载时间、首次查询时间和后续每次查询的预热后中位数估算。下图比较三种规模下的预热后耗时，纵轴为对数刻度。

![100 万、1,000 万和 1 亿条有向边上，五个库计算最少跳数、加权最短路、弱连通分量和强连通分量的单线程耗时](docs/benchmarks/0.6.0/figures/resources_scale.svg)

### Facebook 真实网络上的八个算子

这张无向图有 4,039 个节点、88,234 条边。每个算子预热一次后计时五轮，每轮随机调整库的执行顺序。表中取中位数，横线表示未测。

| 任务（毫秒） | TideGraph | igraph | NetworKit | rustworkx | SciPy | NetworkX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 度中心性 | **0.121** | 0.341 | — | 1.455 | — | 1.453 |
| 核心数 | **1.708** | 2.335 | 2.596 | 22.304 | — | 134.234 |
| 逐点三角形计数 | **30.618** | 1013.943 | — | — | — | 487.354 |
| 局部聚类系数 | 33.423 | **24.145** | 134.968 | — | — | 3027.553 |
| 割点 | **1.393** | 3.822 | — | 4.417 | — | 88.970 |
| 桥 | **1.701** | 5.613 | — | 4.276 | — | 700.656 |
| 最小生成森林 | 26.306 | **9.008** | — | 9.548 | 17.170 | 394.996 |
| PageRank | **23.987** | 25.049 | 37.002 | — | — | 323.062 |

同一张图上，计算核心数时 TideGraph 用时 1.71 毫秒，rustworkx 用时 22.30 毫秒。换成最小生成森林，rustworkx 用时 9.55 毫秒，TideGraph 用时 26.31 毫秒。三角形计数一行包含 igraph 列出三元组再逐点计数的时间，TideGraph 直接返回各节点的计数。

[五张公开网络的距离查询对比](docs/benchmarks/0.6.0/figures/resources_paths.svg) · [逐轮耗时与结果校验](docs/benchmarks/0.6.0/resources.json)

### CPU、GPU 与本机 Flight Worker

| 任务 | 较快路径 | 对照路径 |
| --- | ---: | ---: |
| 10 万节点、999,945 条有向边，常驻图单源最短路 | GPU **30.93 毫秒** | CPU 44.58 毫秒 |
| 同一张常驻图，PageRank | CPU **17.69 毫秒** | GPU 24.94 毫秒 |
| 单机三个 Flight Worker，PageRank | 共享目录直读 GraphAr **245.43 毫秒** | 协调端发送分片 610.73 毫秒 |

## 分轨精度（CPU / GPU / 分布式）

- 五张公开网络上，五个库给出的距离和连通分量划分一致。
- 验证图的 3,200 个节点上，CPU 和 GPU 的 BFS 距离都与参考解逐点一致。
- 两种 Flight 数据路径的 PageRank 相对常驻 CPU 结果的最大绝对误差均为 5.82 × 10⁻¹¹。两台独立主机的中断恢复[尚未验收](https://github.com/xy200303/TideGraph/issues/19)。

## 多语言 SDK

| | Rust | Python | C ABI | C++ | Go |
| --- | --- | --- | --- | --- | --- |
| 算子 | 37 | 37 | 37 | 37 | 37 |
| 错误 | `tidegraph::Error` | `TideGraphError` + 5 个子类 | `TgStatus` | `tidegraph::Error`（带 `TgStatus`） | `*StatusError` |
| 批量传输 | 零拷贝 `&[f32]` | 零拷贝 `BufferView`（`__dlpack__`、`__array_interface__`、`__arrow_c_array__`）、`import_arrow`、`to_scipy_csr`、`to_pyg_data` | Arrow C Data Interface、`Tg*Buffer` | `std::span` 视图 | 拷进 Go 切片 |
| 长耗时调用 | 原生 | 释放 GIL | 原生 | 原生 | 原生 |
| 句柄释放 | `Drop` | `Drop` | `tg_*_free` | 只可移动的 RAII | `Close()` + finalizer |

每次失败都带类型化状态码，只有错误文本是字符串。C ABI 共 143 个函数，`scripts/check_abi.py` 保证头
文件、Rust 导出和 Go 里的头文件副本三者一致。

## 仓库结构

```text
TideGraph/
├── Cargo.toml                  # workspace、严格 clippy 门禁与纯 CPU 默认构建成员
├── include/tidegraph.h         # C99 ABI，143 个函数，与 tg-ffi 逐符号对齐
├── crates/
│   ├── tidegraph/              # 对外 Rust 门面（use tidegraph as tg）
│   ├── model/                  # GraphView、Fragment、BackingKind、类型擦除 BackendCache
│   ├── backend/                # AnalyticsPlugin、KernelPlugin、BackendRegistry、开放 Engine
│   ├── core/                   # 64B CSR、SnapshotSpace MVCC、Context/CausalSubgraph、PG/GraphAr/IPC
│   ├── kernels-cpu/            # PPJoin Jaccard、DOPH MinHash、pulp 分块余弦 GEMM
│   ├── kernels-gpu/            # 独立 GPU 构图核（cudarc PTX + wgpu WGSL）
│   ├── analytics-cpu/          # 37 个原生 CSR 算子、中心度、Blossom、Dinic、ERGM、Leiden/Louvain/LPA
│   ├── analytics-gpu/          # 独立 GPU 分析核（超节点协作 Workgroup WGSL + 核外流式）
│   ├── runtime/                # 双态 Graph 句柄、四级 Engine 路由、原子断点
│   ├── distributed/            # Arrow Flight DoExchange 对等网格、两阶段 Shuffle、多级分布式 Leiden
│   ├── server/                 # tidegraphd 单端口 TideGraphService gRPC + Arrow Flight + /readyz
│   └── ffi/                    # extern "C" 层，产出 libtidegraph_ffi
├── sdks/
│   ├── python/                 # PyO3 + maturin，PEP 517 src 布局，内置 GraphScope 后端桥
│   ├── go/                     # cgo 绑定 + 纯 Go 集群客户端（CGO_ENABLED=0）
│   └── cpp/                    # C++20 头文件封装 + CMake 包
├── scripts/                    # 版本与 ABI 一致性检查
├── tests/                      # 跨后端一致性、C ABI 冒烟测试
├── docs/benchmarks/            # LaTeX 报告与矢量图
└── website/                    # Fumapress 中英双语文档站与全文搜索
```

依赖方向严格单向：`tidegraph / tg-server / tg-ffi` → `tg-distributed` → `tg-runtime` →
`tg-analytics-{cpu,gpu}` → `tg-kernels-{cpu,gpu}` → `tg-backend` → `tg-model` → `tg-core`。

## 开发

提交信息、PR、Issue、评论和评审意见统一使用英文。提交标题（含合并和压缩合并）遵循[提交规范](AGENTS.md#4-quality-gates-and-documentation-standards)，例如 `docs(readme): add cross-library benchmarks`。

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked            # 8 个一致性测试 + 2 个 C ABI 冒烟测试

python scripts/check_versions.py           # 所有版本串与 Cargo.toml 一致
python scripts/check_abi.py                # 头文件、ffi 导出、Go 副本三者一致

(cd sdks/go && go test -race ./...)        # 远程客户端模式
(cd sdks/python && maturin build --locked && pytest)
cmake -S sdks/cpp -B build/cpp && cmake --build build/cpp && ctest --test-dir build/cpp
```

两个 `Cargo.lock` 都入库，所有构建都带 `--locked`，所以每次产出的轮子和二进制用的是同一套依赖。

## 许可证

Apache-2.0 或 MIT 双许可，任选其一：[LICENSE-APACHE](LICENSE-APACHE)、[LICENSE-MIT](LICENSE-MIT)。
