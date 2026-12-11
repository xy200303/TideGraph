<div align="center">
  <img src="assets/logo.svg" width="76" height="76" alt="TideGraph Logo" />
  <h1>TideGraph（汐图）</h1>
  <p><strong>大小图通吃、零样板代码的通用全尺度高性能图计算与信息挖掘引擎。</strong></p>
  <p>
    无需创建 <code>Context</code> 或手动搬运显存：<code>import_*</code> 一行读取 <code>.csv</code> 边表并自动缓存 GPU 显存，<code>scan_*</code> 以 <code>&lt; 1 MB</code> 内存<br />
    按需流式扫描百亿边大图，内置稀疏共现/稠密向量构图、7 大中心度、20+ 图挖掘算子与限速分布式单向环。
  </p>

  <p>
    <a href="https://tg.xyun.dev/zh-cn/"><img src="https://img.shields.io/badge/Website-tg.xyun.dev-0a0a0a?style=flat-square" alt="Website tg.xyun.dev" /></a>
    <a href="https://github.com/xy200303/TideGraph/releases"><img src="https://img.shields.io/badge/release-v0.3.0-18181b?style=flat-square" alt="Release v0.3.0" /></a>
    <a href="include/tidegraph.h"><img src="https://img.shields.io/badge/Core-Rust_%2B_C99_ABI-18181b?style=flat-square" alt="Rust + C99 ABI" /></a>
    <a href="#异构-gpu-双轨加速与显式零静默降级契约"><img src="https://img.shields.io/badge/GPU-CUDA_PTX_%7C_Vulkan_%7C_DX12_%7C_Metal-27272a?style=flat-square" alt="CUDA PTX | Vulkan | DX12 | Metal" /></a>
    <a href="#多语言-sdk-示例"><img src="https://img.shields.io/badge/SDK-Rust_%7C_Python_%7C_Go_%7C_C%2B%2B20-0a0a0a?style=flat-square" alt="Rust | Python | Go | C++20 SDK" /></a>
    <img src="https://img.shields.io/badge/Platform-Win_%7C_macOS_%7C_Linux-3f3f46?style=flat-square" alt="Windows | macOS | Linux" />
    <img src="https://img.shields.io/badge/License-Apache--2.0_%2F_MIT-52525b?style=flat-square" alt="Apache-2.0 / MIT" />
  </p>

  <p>
    <a href="https://tg.xyun.dev/zh-cn/">在线文档</a> ·
    <a href="https://tg.xyun.dev/zh-cn/guide/quickstart/">快速上手</a> ·
    <a href="https://tg.xyun.dev/zh-cn/guide/loading-graphs/">图加载与建图</a> ·
    <a href="https://tg.xyun.dev/zh-cn/guide/algorithms/">算法矩阵</a> ·
    <a href="https://tg.xyun.dev/zh-cn/architecture/benchmarks/">性能基准</a> ·
    <a href="docs/benchmarks/tidegraph_benchmark_report.pdf">性能与精度技术报告 (PDF)</a> ·
    <a href="https://tg.xyun.dev/zh-cn/sdk/rust/">多语言 SDK</a> ·
    <a href="https://tg.xyun.dev/llms.txt">llms.txt</a> ·
    <a href="https://tg.xyun.dev/SKILL.md">SKILL.md</a> ·
    <a href="CHANGELOG.md">更新日志</a>
  </p>

  <p>
    <a href="README.md">English</a> · <strong>简体中文</strong>
  </p>
</div>

---

## 亚秒级实测基准（2 亿幂律候选对空间）

<div align="center">
  <img src="assets/benchmark-banner.svg" width="100%" alt="TideGraph 幂律构图与图挖掘基准" />
</div>

> 本机复现命令：`cargo run --release --bin graph_mining_bench`（采集环境：Windows x64，`rustc 1.98 --release`；20,000 个稀疏特征节点，两两候选空间 199,990,000 对，注入 5 个覆盖 80% 节点的超级大户特征与 200 个真实社群簇，`top_k = 32`，`threshold_tau = 0.35` —— 较 `SciPy 1.17` C 稀疏矩阵乘流水线**提速 176.5 倍、峰值中间内存缩小 2,485 倍**；完整六库横评数据见下文）。

---

## 核心特性

1. **零 `Context`、零手动 `.to_gpu()`、常驻与核外双态统一 `Graph`**
   - `import_*` 将中小规模图载入内存 CSR，并在对象内部通过 `OnceLock` 惰性缓存显存句柄：连续执行 `pagerank` $\rightarrow$ `bfs` $\rightarrow$ `wcc` **0 字节重复 PCIe 传输**；遇到 CPU 专属精算算子（如 `leiden`、`scc`）直接读取主机内存，无需手动搬运。
   - `scan_*` 以 **`< 1 MB` 初始内存**挂载百亿边 **Apache GraphAr** 或 **Arrow IPC** 分块目录，全图算法走双缓冲滑动窗口防 OOM，局部查询（`g.subgraph(seeds, hops)`）按分块号 $O(1)$ 定位，**只从硬盘读取命中的少数分块**。
2. **三大算子级构图内核（`build_*`）**
   支持从无边特征表或稠密 Embedding 直接计算生成 Top-$K$ 关联图：无损稀有度前缀剪枝 `build_jaccard`、64B DOPH 4-bit 位签名 `build_minhash`、以及基于 `pulp` AVX-512/NEON 与 GPU 分块矩阵乘的 `build_cosine_knn`。
3. **常规图统计、7 大中心度与 20+ 图论算法全覆盖**
   内置 $O(1)$ 全局拓扑统计与 $O(\log d_u)$ 行内二分查边；覆盖度中心度、特征向量中心度、Katz 中心度、PageRank/PPR/免物化二部图 `implicit_ppr`、HITS、精确 Brandes（零拷贝桥接 `rustworkx-core`）与 $K$-枢轴采样介数中心度、非连通安全接近/调和中心度；以及方向优化 `bfs`、`Delta-Stepping` + `Dijkstra` `sssp`、`astar`、`wcc`、非递归防爆栈 `scc`、`toposort`、`mst`、割点与桥边、`leiden`（支持模块度与 `CPM`）、`louvain`、`lpa`、`k_core`、度定向 DAG `triangles`。
4. **不打垮共享网络的分布式单向环（`tidegraphd`）**
   跨机计算严禁全网 Shuffle，工作节点仅沿 **Arrow Flight 单向环**传递压缩分片，发送端串入 **`governor` 令牌桶限速器（`max_net_bw_bps`）** 锁死网卡带宽上限。

---

## 三类图接入与构建入口

| 路径 | 统一动词前缀 | 内存与 I/O 行为 |
| --- | --- | --- |
| **1. 全量导入内存常驻图** | `import_csv`, `import_csv_with`, `import_edges`, `import_csr`, `import_graphar`, `import_ipc_mmap` | `csv::ByteRecord` 零逐行分配解析（支持显式指定 `src_col`/`dst_col`/`weight_col` 与独立节点表 `nodes_csv`/`node_col`），64B 对齐 CSR 常驻内存 + 惰性显存缓存复用。 |
| **2. 懒加载核外按需大图** | `scan_csv`, `scan_graphar`, `scan_ipc`, `scan_features_csv` | 初始内存 `< 1 MB`；超大 CSV 自动走两趟 `< 16 MiB` 有界外部归并分桶落盘并复用指纹缓存，全图算法走双缓冲流，局部 `subgraph` 按块按需读取。 |
| **3. 原始特征/向量计算建图** | `load_features_*` / `load_vectors` $\rightarrow$ `build_jaccard`, `build_minhash`, `build_cosine_knn` | 算子核内融合相似度计算与原地 Top-$K$ 小顶堆更新，严禁物化 $O(N^2)$ 稠密矩阵。 |

---

## 60 秒快速上手

```bash
# 直接安装预编译二进制 Python 包（Python 3.10+，无需安装 Rust 编译器，内置 CPU SIMD + wgpu + 动态 CUDA PTX）
pip install tidegraph

# 或从源码运行完整一致性测试（幂律精确 Jaccard、Cosine KNN、scan_graphar 核外流、7 大中心度、3 节点 Flight 环与 C-ABI）
cargo test --workspace

# 运行 20,000 节点幂律共现构图、Leiden 聚类与度定向 DAG 三角形计数基准
cargo run --release --bin graph_mining_bench
```

---

## 多语言 SDK 示例

### Python SDK（`pip install tidegraph` · `sdks/python`）

```python
import tidegraph as tg

# 1. 中小规模图：零 Context、零手动 to_gpu，支持显式指定列名与独立节点表 nodes.csv
g = tg.import_csv(
    "edges.csv",
    src_col="from_id",
    dst_col="to_id",
    weight_col="weight",
    nodes_csv="nodes.csv",
    node_col="node_id",
    directed=False,
)
print(g.num_nodes, g.num_edges, g.density)
pr = g.pagerank(alpha=0.85)                     # 默认 engine="auto"：自动择优并缓存显存 CSR
betw = g.betweenness_centrality(k_samples=256)  # None 跑精确 Brandes；整数跑 K-枢轴并行近似
tris = g.triangles()                            # 输出总三角形数、每点计数与聚类系数
labels, q = g.leiden(resolution=1.0)            # CPU 专属精算算子 -> 自动直读内存副本，零报错

# 强制锁死 100% 纯 CPU（支持单次 engine="cpu"、with 作用域、tg.set_engine("cpu") 或环境变量）
with tg.use_engine("cpu"):
    wcc = g.wcc()

# 2. 百亿边超大核外图（初始内存 < 1 MB，直接支持百 GB 级超大 CSV 与 GraphAr！）
huge = tg.scan_csv("100gb_edges.csv", src_col="src", dst_col="dst", cache_dir="./edge_cache")
pr_huge = huge.pagerank()                       # 磁盘分块 -> Ping-Pong 双缓冲滑动窗口流式计算
sub = huge.subgraph(seeds=[42, 99], hops=2)     # O(1) 定位块号，仅从磁盘读取前沿命中的分块！

# 3. 从稀疏特征（全内存或核外分片 CSV/Parquet）或稠密向量计算生成新图
feats = tg.scan_features_csv("docs.csv", node_col="doc_id", features_col="entities")
sim_g = feats.build_jaccard(top_k=32, threshold_tau=0.30, out_dir="./sim.graphar", return_disk_scanned=True)

vecs = tg.load_vectors(embeddings_f32, dim=768)
knn_g = vecs.build_cosine_knn(top_k=32, threshold_tau=0.45)
```

### Rust 原生接口（`crates/tidegraph`）

```rust
use std::path::Path;
use tidegraph::{self as tg, BuildOpts, Engine};

let g = tg::import_csv(Path::new("edges.csv"), true, b',', false)?;
let pr = g.pagerank(0.85, 50, 1e-6)?;
let cores = g.k_core()?;
let tris = g.triangles_on(Engine::Cpu)?;
let leiden = g.leiden(1.0)?;

// 核外 < 1 MB 按需挂载大图
let huge = tg::scan_graphar(Path::new("./10b_edges.graphar"))?;
let sub = huge.subgraph(&[42], 2)?;
let scc = sub.scc()?;

// 稀疏特征计算建图
let feats = tg::load_features_csv(Path::new("features.csv"), true, b',', '|', true)?;
let sim = feats.build_jaccard(&BuildOpts::new(32, 0.30))?;
```

### Go SDK（`sdks/go`：`CGO_ENABLED=0` 纯 Go 远程直连 + `cgo` 本地嵌入）

```sh
go get github.com/xy200303/TideGraph/sdks/go@latest   # 版本标签格式：sdks/go/vX.Y.Z
```

```go
package main

import (
	"context"
	"log"

	tidegraph "github.com/xy200303/TideGraph/sdks/go"
)

func main() {
	ring, err := tidegraph.DialRing(tidegraph.RingConfig{
		Peers:       []string{"flight://192.168.1.10:9000", "flight://192.168.1.11:9000"},
		LocalRank:   0,
		MaxNetBwBps: 150 * 1024 * 1024,
	})
	if err != nil {
		log.Fatal(err)
	}
	defer ring.Close()

	if err := ring.PingPeers(context.Background(), 2000); err != nil {
		log.Fatal(err)
	}
}
```

### C++20 SDK（`sdks/cpp`，CMake 包）

```cmake
find_package(tidegraph 0.2 REQUIRED)
target_link_libraries(my_app PRIVATE tidegraph::tidegraph)
```

```cpp
#include <tidegraph/tidegraph.hpp>

auto g = tidegraph::import_csv("edges.csv", /*has_header=*/true, ',', /*directed=*/false);
auto pr = g.pagerank(0.85f);
auto [labels, modularity] = g.leiden(1.0f);
auto tris = g.triangles(TG_ENGINE_CPU);

// O(1) 零拷贝获取底层 64B 对齐 CSR 连续内存视图
std::span<const int64_t> indptr = g.as_indptr();
std::span<const uint32_t> indices = g.as_indices();
```

---

## 异构 GPU 双轨加速与显式零静默降级契约

- **四级 `Engine` 控制优先级**：`单次调用参数 > use_engine 局部作用域 > set_engine 全局设置 > TIDEGRAPH_ENGINE 环境变量 > 默认 Auto`。
- **双轨原生 GPU（`--features gpu`）**：
  1. **`CUDA PTX / cudarc`**：运行时动态加载系统 `nvcuda.dll` / `libcuda.so`（编译期零 `nvcc` 依赖），在 NVIDIA 显卡上释放原生 PTX 吞吐。
  2. **`wgpu`（`Vulkan / DirectX 12 / Apple Metal`）**：通过无锁 Pull SpMV 与寄存器原地小顶堆着色器覆盖 AMD、Intel 与 Apple M 系显卡。
- **严禁静默降级欺骗用户**：仅在 `Engine::Auto` 下允许回退 CPU。一旦显式指定 `Engine::Gpu`（或 `"cuda"` / `"wgpu"`），遇到未开启 `gpu` Feature、仅探测到 `WARP / llvmpipe` 软件模拟设备、或调用无 GPU 实现的精确算法（如 `build_jaccard`、`leiden`、`scc`），**立即抛出显式错误（`BackendNotAvailable` / `BackendUnsupported`）**。

---

## 跨库性能与数值精度技术报告实测摘要（`v0.2.0`）

所有性能与双精度真值精度数据均在同一台工作站（**AMD Ryzen 7 H 255** 8 核 16 线程 Zen 4 AVX-512、**AMD Radeon 780M** RDNA 3 物理显卡 `wgpu 23.0` DX12/Vulkan、**48 GB DDR5**、Windows x64 默认 `1 MiB` 线程栈、`rustc 1.98 --release`、CPython `3.11.0`）与同一批确定性落盘数据集上顺序采集。

- **19 页完整《跨库性能与数值精度技术报告》（PDF）**：[`docs/benchmarks/tidegraph_benchmark_report.pdf`](docs/benchmarks/tidegraph_benchmark_report.pdf)（[LaTeX `.tex` 源码](docs/benchmarks/tidegraph_benchmark_report.tex)）
- **原始结构化性能与精度实测数据**：[`benchmarks/results/latest_benchmark_results.json`](benchmarks/results/latest_benchmark_results.json) · [`benchmarks/results/latest_accuracy_results.json`](benchmarks/results/latest_accuracy_results.json)
- **复现压测与 13 组彩色矢量绘图源码**：[`benchmarks/competitor_bench.{rs,py}`](benchmarks/competitor_bench.rs) · [`benchmarks/accuracy_eval.{rs,py}`](benchmarks/accuracy_eval.rs) · [`benchmarks/make_figs_report.py`](benchmarks/make_figs_report.py) · [`benchmarks/make_figs_accuracy.py`](benchmarks/make_figs_accuracy.py)

<div align="center">
  <img src="docs/benchmarks/figures/fig1_headline_speedup.svg" width="96%" alt="TideGraph v0.2.0 核心算子相对主流 C/Rust/BLAS 最优基线的实测加速比" />
</div>

### 1. 图数据导入吞吐与常驻拓扑内存（`Suite W1`：100,000 节点 / 999,945 条有向边）

| 引擎与加载入口 | 中位数耗时 | 最小 / 最大 | 常驻拓扑内存 | 加载机制与实测对比 |
| --- | ---: | ---: | ---: | --- |
| **TideGraph** `scan_graphar`（核外挂载） | **0.47 ms** | 0.35 / 1.03 ms | **0.02 MB** (`~20 KB`) | **启动提速 94 倍**；仅读取 Parquet 分块偏移目录，百亿边零 OOM |
| **TideGraph** `import_edges`（内存元组） | **21.80 ms** | 20.17 / 23.84 ms | **8.77 MB** | 两趟计数排序 + 行内邻居升序（64B 对齐平坦 CSR） |
| **TideGraph** `import_ipc_mmap` | **22.74 ms** | 19.79 / 23.88 ms | **8.77 MB** | 64B 对齐 Arrow IPC 操作系统页缓存直映 |
| **TideGraph** `import_graphar`（Parquet） | **44.28 ms** | 42.25 / 45.57 ms | **8.77 MB** | Snappy 列式分块解压装载（磁盘体积较文本 CSV 省约 85%） |
| **TideGraph** `import_csv`（17.33 MB 文本） | **553.18 ms** | 519.68 / 578.66 ms | **8.77 MB** | 单缓冲区 `csv::ByteRecord` 复用 + `fast-float2` 零逐行堆分配 |
| `petgraph 0.8.3` `DiGraph`（原生 Rust） | 11.03 ms | 8.54 / 13.53 ms | 23.65 MB | 双向邻接链表（**TideGraph 平坦 CSR 节省 62.9% 拓扑内存**） |
| `rustworkx 0.18.1`（CSV $\to$ `PyDiGraph`） | 1,290.64 ms | 1,254.6 / 1,292.6 ms | ~24.0 MB | TideGraph `import_csv` **快 2.33 倍**，内存省 **2.7 倍** |
| `igraph 1.0.0`（C `TupleList` CSV） | 2,664.35 ms | 2,632.0 / 3,032.8 ms | ~31.5 MB | TideGraph `import_csv` **快 4.82 倍**，内存省 **3.6 倍** |
| `NetworkX 3.6.1`（CSV $\to$ `DiGraph`） | 5,069.28 ms | 5,029.4 / 5,109.1 ms | >320 MB | TideGraph `import_csv` **快 9.16 倍**，内存省 **>36 倍** |

### 2. 幂律超级大户共现构图与高维余弦近邻（`Suites W2 & W3`：`Top-32`，`τ = 0.35`）

<div align="center">
  <img src="docs/benchmarks/figures/fig3_powerlaw_jaccard_scaling.svg" width="96%" alt="80% 超级大户偏斜下构图延迟扩展曲线与峰值中间内存对比" />
</div>

| 数据集与构图任务 | TideGraph v0.2.0 | `SciPy 1.17` / `OpenBLAS` / `sklearn` | 峰值中间内存（TG vs 基线） | 实测加速比与精确性核对 |
| --- | ---: | ---: | ---: | --- |
| **5K 幂律 Jaccard**（`1,250 万`对，80% 大户） | **8.86 ms** (IDF) / 41.26 ms (无权) | 1,048.06 ms（裸 `B@B.T` 394.10 ms） | **1.22 MB** vs 189.53 MB | **提速 118.3×**（无权同口径 `25.4×`）；保留 **159,684** 边与 SciPy 100% 一致 |
| **10K 幂律 Jaccard**（`5,000 万`对，80% 大户） | **27.61 ms** (IDF) / 126.64 ms (无权) | 3,691.92 ms（裸 `B@B.T` 1,614.97 ms） | **1.22 MB** vs 758.23 MB | **提速 133.7×**（无权同口径 `29.2×`）；保留 **319,502** 边与 SciPy 100% 一致 |
| **20K 幂律 Jaccard**（`2 亿`对，80% 大户） | **95.31 ms** (IDF) / 469.25 ms (无权) | 16,821.39 ms（裸 `B@B.T` 6,808.37 ms） | **1.22 MB** vs **3,033.97 MB** | **提速 176.5×**（无权 `35.8×`），**内存缩小 2,485 倍**；保留 **638,940** 边 |
| **40K 幂律 Jaccard 与 MinHash**（`8 亿`对） | **366.08 ms** (IDF) / **1,411.90 ms** (`wgpu` MinHash) | >65,000 ms（外推；`1.59×10^9` 非零元） | **1.22 MB** vs >12.1 GB | Radeon 780M `wgpu` 较 16 线程 CPU MinHash（`4,468.84 ms`）**加速 3.17 倍** |
| **20,000 × 256 稠密向量余弦 Top-32 KNN** | **2,435.56 ms**（`pulp` L2 分块 AVX-512） | 8,526.95 ms (OpenBLAS) / 8,808.36 ms (`sklearn`) | **1.24 MB** vs **1,525.88 MB** | **较 OpenBLAS 快 3.50× / 较 sklearn 快 3.62×**，**内存缩小 1,234 倍** |

### 3. 大规模无标度网络图挖掘算子与 `<1 MB` 核外流式执行（`Suites W4 & W5`）

<div align="center">
  <img src="docs/benchmarks/figures/fig5_analytics_100k_grouped.svg" width="96%" alt="100,000 节点无标度网络核心图挖掘算子跨库耗时对比" />
</div>

| 图计算算子（未标注规模均为 `100K` 节点 / `1M` 有向边） | TideGraph (CPU) | TideGraph (`wgpu` / `<1MB` 核外) | `igraph 1.0` (C) | `rustworkx 0.18` | `petgraph 0.8` / `SciPy 1.17` | `NetworkX 3.6` | 核心实测优势 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **PageRank**（`α = 0.85, tol = 1e-6`） | **23.30 ms** | 69.52 ms (`wgpu`) / 575.76 ms (核外) | 215.72 ms | 248.59 ms | — | 4,228.91 ms | **较 C igraph 快 9.26× / 较 rx 快 10.7× / 较 NX 快 181.5×** |
| **BFS**（单源跳数距离） | **5.97 ms** | 9.65 ms (`wgpu`) | 54.02 ms | — | 13.50 ms (`SciPy`) | 504.37 ms | **较 C igraph 快 9.05× / 较 SciPy 快 2.26×** |
| **SSSP**（带权单源最短路） | 48.67 ms | **41.59 ms** (`wgpu`) | 246.31 ms | 225.27 ms | 109.03 ms (`pg`) / 71.18 ms (`SciPy`) | 1,794.11 ms | **较 C igraph 快 5.92× / 较 petgraph 快 2.62×** |
| **WCC**（弱连通分量） | 8.18 ms（最优 `2.12 ms`） | 7.44 ms (`wgpu`) / 66.20 ms (核外) | 6.20 ms | 177.02 ms | **3.91 ms** (`pg`) / 46.59 ms (`SciPy`) | 536.62 ms | **较 rustworkx 快 23.8× / 较 SciPy 快 6.26×** |
| **SCC**（1 MiB 栈安全非递归强连通） | **47.08 ms** | — | 149.37 ms | 175.54 ms | 73.59 ms（`pg`，1 MiB 栈溢出崩溃） | 1,720.78 ms | **较 igraph 快 3.17×**（避免原生 `petgraph` 递归爆栈） |
| **K-Core**（核数分解） | **49.98 ms** | — | 56.45 ms | 818.50 ms | — | — | **较 rustworkx 快 16.4×**（10K 下较 NX 快 `118.8×`） |
| **Triangles**（`200 万`无向边检出 `22,833` 个） | 55.16 ms | **48.10 ms** (`wgpu`) | 180.69 ms | 842.48 ms | — | — | **较 C igraph 快 3.76× / 较 rustworkx 快 17.5×** |
| **Leiden 社区聚类**（`Modularity`） | **1,075.31 ms** | — | 6,718.35 ms | — | — | — | **较 C igraph 快 6.25×**（10K 下较 NX 快 `176.9×`） |
| **MST**（最小生成森林） | **48.81 ms** | — | — | — | 373.63 ms (`petgraph`) | — | **较原生 Rust petgraph 快 7.66 倍** |
| **2 跳局部子图**（`subgraph([0,1024], 2)`） | **3.87 ms** | **35.94 ms**（`<1MB` 按块按需读取） | — | — | — | — | 仅读命中分块（抽出 `6,438` 点 / `25,956` 边，100% 一致） |
| **2K 节点 Brandes 介数中心度**（精确 / `k=64` 采样） | **94.40 ms** (`4.16 ms`) | — | 421.70 ms | 98.15 ms | — | 24,679.55 ms | **较 igraph 快 4.47× / 零拷贝略快于 rx 且省 62.9% 内存 / 采样再快 22.7×** |

### 4. 数值精度、IEEE-754 `float64` 闭式真值对标与五轨等价性（`Suites A1–A4`）

<div align="center">
  <img src="docs/benchmarks/figures/acc_fig1_cross_library_numerical.svg" width="96%" alt="TideGraph 连续谱与中心度算子相对 IEEE-754 float64 解析解误差与排序命中率" />
</div>

| 核验维度与评测套件 | 双精度独立真值预言机（`float64` / 精确解） | TideGraph 实测误差与拓扑精确度 | 五轨执行后端等价性（`CPU` · `wgpu` · `<1MB` 核外 · `Ring`） |
| --- | --- | --- | --- |
| **12 项连续谱与中心度算子**（`PageRank`、`PPR`、零物化 `implicit_ppr`、`Eigenvector`、`Katz`、`HITS`、`Brandes`、`Closeness`、`Harmonic`） | `numpy.linalg.solve` $(I-\alpha M)^{-1}$ 闭式直接解 + `NetworkX` + `C igraph` | **$L_\infty \in [1.87\times 10^{-9},\, 8.66\times 10^{-8}] < \epsilon_{\text{f32}}$**；**Top-100 核心节点召回率 100.0%**；Spearman $\rho \ge 0.999997$ | `Eigenvector` 与 `HITS` 内存 vs 核外流 **`Δ = 0.0`**；`PageRank` CPU vs `wgpu` **$L_\infty = 1.00\times 10^{-9}$** |
| **无损前缀剪枝 `build_jaccard`**（`N = 2,400`，80% 大户偏斜，`Top-20`） | `SciPy float64` 暴力全交集矩阵 $B_{\text{idf}} B_1^T$ | **11,832 / 11,832 条边 100% 命中（0 漏边、0 误报，F1 = 100.00%）**，边权 $L_\infty = 1.42\times 10^{-7}$ | `CpuSimd == CpuRoaring`；NVMe 核外双缓冲与 3 节点限速 Flight 环 **`Δ = 0.0`** |
| **L2 分块与显卡 `build_cosine_knn`**（`2,000 × 128`，`Top-16`） | `NumPy float64` 精确余弦矩阵 $V V^T$ | **32,000 / 32,000 条边 100% 命中（0 漏边、0 误报，F1 = 100.00%）**，CPU 边权 $L_\infty = 1.68\times 10^{-7}$ | 素数跨界分块（`tile = 397`）**`Δ = 0.0`**；Radeon 780M `wgpu` 命中 `32,000/32,000` |
| **12 项离散组合拓扑算子**（`BFS`、`Delta-SSSP`、`A*`、`WCC`、`SCC`、`Toposort`、`MST`、割点、桥边、`K-Core`、`Triangles`、2 跳子图） | `NetworkX`、`C igraph`、`SciPy csgraph`（$N = 3,200$ 多连通分量 + 桥接 + 环） | **100% 零误差一致**（`BFS 3200/3200`、`SCC 487/487 ARI=1.0`、`Triangles 727/727`、`MST 误差=0.0`、`DAG 0 违例`） | `Delta-SSSP` 在桶宽 $\Delta \in [0.05, 2.00]$ 恒为 $L_\infty = 3.40\times 10^{-7}$；核外按块 2 跳子图 `10,400/10,400` |
| **植入分区 SBM 社区恢复**（$N = 1,000$，8 非均匀簇，$\mu \in [0.05, 0.45]$） | 先验植入真值标签 + `C igraph` Leiden & `NetworkX` Louvain | 全区间模块度 $Q$ 与 `C igraph` **精确到小数点后 5 位重合**；强混杂 $\mu=0.45$ **`ARI = 0.98816`**（优于 `NX 0.98360`） | 可选近似 `build_minhash` CPU vs `wgpu` **`F1 = 1.000`**；`betweenness(k=256)` **92% Top-50 召回率、提速 7.38×** |

---

## 仓库目录结构

```text
├── Cargo.toml                  # Rust Workspace 根配置与 Clippy 安全门禁
├── AGENTS.md                   # 架构五条红线与跨语言命名契约
├── CHANGELOG.md                # Rust crates 与三种 SDK 的版本更新日志
├── include/tidegraph.h         # 纯 C99 ABI 与 Arrow C Data Interface 零拷贝头文件
├── docs/benchmarks/            # LaTeX 跨库性能基准评测报告 (.tex 源码与编译后 .pdf)
├── crates/
│   ├── tidegraph/              # [pkg: tidegraph] 唯一对外 Rust 顶层门面
│   ├── core/                   # [pkg: tg-core] 64B CSR、petgraph 零拷贝 Trait、DiskGraphCatalog、极速 CSV/GraphAr/mmap
│   ├── kernels/                # [pkg: tg-kernels] PPJoin Jaccard、64B DOPH MinHash、pulp 分块 Cosine GEMM、CUDA PTX & wgpu
│   ├── analytics/              # [pkg: tg-analytics] 7 大中心度、BFS/SSSP/A*、WCC/SCC/MST、Leiden/LPA/K-Core/三角形
│   ├── runtime/                # [pkg: tg-runtime] 双态 Graph、四级 Engine 路由、Ping-Pong 核外流与限速 Flight 单向环
│   ├── server/                 # [pkg: tg-server] 轻量分布式工作节点守护程序 `tidegraphd`
│   └── ffi/                    # [pkg: tg-ffi] 带 catch_unwind 保护的 `extern "C"` 导出层 (`libtidegraph_ffi`)
├── sdks/                       # Python (PyO3)、Go (cgo + 纯 Go Flight)、C++20 RAII 极薄绑定层
├── website/                    # Astro + Starlight 双语文档站与 4 层 LLM/RAG 检索端点 (tg.xyun.dev)
├── tests/                      # 跨后端幂律一致性套件与 C99 FFI 零拷贝测试
└── benchmarks/                 # 跨库端到端对比压测程序 (Rust + Python) 与实测 JSON 数据
```

---

## 开源许可

本项目采用 [Apache License, Version 2.0](LICENSE-APACHE) 或 [MIT License](LICENSE-MIT) 双许可授权。
