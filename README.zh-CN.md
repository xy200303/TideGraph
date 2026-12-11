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
    <a href="https://github.com/xy200303/TideGraph/releases"><img src="https://img.shields.io/badge/release-v0.2.0-18181b?style=flat-square" alt="Release v0.2.0" /></a>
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
    <a href="https://tg.xyun.dev/zh-cn/sdk/rust/">多语言 SDK</a> ·
    <a href="https://tg.xyun.dev/llms.txt">llms.txt</a> ·
    <a href="https://tg.xyun.dev/SKILL.md">SKILL.md</a>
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

> 本机复现命令：`cargo run --release --bin graph_mining_bench`（采集环境：Windows x64，`rustc 1.98.1 --release`；20,000 个稀疏特征节点，两两候选空间 199,990,000 对，注入 5 个覆盖 80% 节点的超级大户特征与 200 个真实社群簇，`top_k = 32`，`threshold_tau = 0.35`）。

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
| **1. 全量导入内存常驻图** | `import_csv`, `import_edges`, `import_csr`, `import_graphar`, `import_ipc_mmap` | `csv::ByteRecord` 零逐行分配极速解析，64B 对齐 CSR 常驻内存 + 惰性显存缓存复用。 |
| **2. 懒加载核外按需大图** | `scan_graphar`, `scan_ipc` | 初始内存 `< 1 MB`；标量统计 $O(1)$ 直读块头，全图算法走双缓冲流，局部 `subgraph` 按块按需读取。 |
| **3. 原始特征/向量计算建图** | `load_features_*` / `load_vectors` $\rightarrow$ `build_jaccard`, `build_minhash`, `build_cosine_knn` | 算子核内融合相似度计算与原地 Top-$K$ 小顶堆更新，严禁物化 $O(N^2)$ 稠密矩阵。 |

---

## 60 秒快速上手

```bash
# 运行完整一致性测试（幂律精确 Jaccard、Cosine KNN、scan_graphar 核外流、7 大中心度、3 节点 Flight 环与 C-ABI）
cargo test --workspace

# 运行 20,000 节点幂律共现构图、Leiden 聚类与度定向 DAG 三角形计数基准
cargo run --release --bin graph_mining_bench

# 可选：开启双轨 GPU 加速核（cudarc 动态加载 CUDA PTX + wgpu 跨厂商 Vulkan/DX12/Metal）
cargo test -p tidegraph --features gpu --test powerlaw_parity
```

---

## 多语言 SDK 示例

### Python SDK（`sdks/python`，`PyO3 + maturin`）

```python
import tidegraph as tg

# 1. 中小规模图：零 Context、零手动 to_gpu，自动复用显存 CSR 缓存
g = tg.import_csv("edges.csv", has_header=True, directed=False)
print(g.num_nodes, g.num_edges, g.density)
pr = g.pagerank(alpha=0.85)                     # 默认 engine="auto"：自动择优并缓存显存 CSR
betw = g.betweenness_centrality(k_samples=256)  # None 跑精确 Brandes；整数跑 K-枢轴并行近似
tris = g.triangles()                            # 输出总三角形数、每点计数与聚类系数
labels, q = g.leiden(resolution=1.0)            # CPU 专属精算算子 -> 自动直读内存副本，零报错

# 强制锁死 100% 纯 CPU（支持单次 engine="cpu"、with 作用域、tg.set_engine("cpu") 或环境变量）
with tg.use_engine("cpu"):
    wcc = g.wcc()

# 2. 百亿边超大核外图（初始内存 < 1 MB，永不 OOM）
huge = tg.scan_graphar("./10b_edges.graphar")
pr_huge = huge.pagerank()                       # 磁盘分块 -> Ping-Pong 双缓冲滑动窗口流式计算
sub = huge.subgraph(seeds=[42, 99], hops=2)     # O(1) 定位块号，仅从磁盘读取前沿命中的分块！

# 3. 从稀疏特征或稠密向量计算生成新图
feats = tg.load_features_parquet("docs.parquet", "doc_id", "entities")
sim_g = feats.build_jaccard(top_k=32, threshold_tau=0.30, out_dir="./sim.graphar")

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

### C++20 单头文件 RAII SDK（`sdks/cpp/include/tidegraph.hpp`）

```cpp
#include "tidegraph.hpp"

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

## 跨库实测性能对比与 LaTeX 评测报告

测试平台：**AMD Ryzen 7 H 255**（8 核 16 线程 Zen 4 AVX-512）、**AMD Radeon 780M**（RDNA 3 `wgpu` 物理显卡）、48 GB DDR5、Windows x64（`rustc --release`，Python `3.11`）。完整学术级 LaTeX 性能测试报告与原始 JSON 数据见 [`docs/benchmarks/tidegraph_benchmark_report.pdf`](docs/benchmarks/tidegraph_benchmark_report.pdf)（[`.tex` 源码](docs/benchmarks/tidegraph_benchmark_report.tex)、[`latest_benchmark_results.json`](benchmarks/results/latest_benchmark_results.json)）。

| 测试负载 / 图算子 | TideGraph v0.2.0 | `igraph 1.0` (C) | `rustworkx 0.18` | `SciPy 1.17` / `sklearn` | `NetworkX 3.6` | 核心实测收益 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **2 万节点幂律 Top-32 Jaccard 构图**（2 亿候选对，80% 大户偏斜） | **95.31 ms** (`1.22 MB`) | — | — | 16,821.39 ms (`3,034 MB`) | — | **快 176.5 倍，省 2,485 倍内存** |
| **20K x 256 稠密向量 Top-32 余弦近邻** | **2,435.56 ms** (`1.24 MB`) | — | — | 8,808.36 ms (`1,526 MB`) | — | **快 3.62 倍，省 1,234 倍内存** |
| **10 万节点 / 100 万边 CSV 导入**（`import_csv` / `<1 MB` `scan_graphar`） | **553.18 ms** (`0.47 ms` 挂载) | 2,664.35 ms | 1,290.64 ms | — | 5,069.28 ms | **CSV 解析快 2.33x–9.16x** |
| **10 万节点 PageRank**（`alpha=0.85, tol=1e-6`） | **23.30 ms** | 215.72 ms | 248.59 ms | — | 4,228.91 ms | **较 C igraph 快 9.26 倍** |
| **10 万节点带权最短路 SSSP** | **41.59 ms** (`wgpu`) | 246.31 ms | 225.27 ms | 71.18 ms | 1,794.11 ms | **较 igraph 快 5.92x / 较 petgraph 快 2.62x** |
| **10 万节点三角形计数**（200 万无向 CSR 边） | **48.10 ms** (`wgpu`) | 180.69 ms | 842.48 ms | — | — | **较 igraph 快 3.76x / 较 rx 快 17.5x** |
| **10 万节点 Leiden 社区聚类**（`Modularity`） | **1,075.31 ms** | 6,718.35 ms | — | — | — | **较 C igraph 快 6.25 倍** |
| **2 千节点精确 Brandes 介数中心度**（及 `k=64` 采样） | **94.40 ms** (`4.16 ms`) | 421.70 ms | 98.15 ms | — | 24,679.55 ms | **较 igraph 快 4.47x / 采样快 22.7x** |

---

## 仓库目录结构

```text
├── Cargo.toml                  # Rust Workspace 根配置与 Clippy 安全门禁
├── AGENTS.md                   # 架构五条红线与跨语言命名契约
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
