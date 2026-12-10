<div align="center">
  <img src="assets/logo.svg" width="76" height="76" alt="TideGraph Logo" />
  <h1>TideGraph（汐图）</h1>
  <p><strong>大小图通吃、多源接入的通用高性能图计算与复杂信息挖掘引擎。</strong></p>
  <p>
    既支持从 <code>.csv</code> 边表或内存元组一行代码加载中小规模图开箱即算，也内置防团爆炸的杰卡德（Jaccard）共现流式构图、<br />
    双缓冲核外 <code>mmap</code>、多厂商 GPU 加速与带网卡限速保护的 Arrow Flight 分布式环形运行时。
  </p>

  <p>
    <a href="https://xy200303.github.io/TideGraph/zh-cn/"><img src="https://img.shields.io/badge/Website-在线文档与_LLMs-0a0a0a?style=flat-square" alt="在线文档网站" /></a>
    <a href="https://github.com/xy200303/TideGraph/releases"><img src="https://img.shields.io/badge/release-v0.1.0-18181b?style=flat-square" alt="Release v0.1.0" /></a>
    <a href="include/tidegraph.h"><img src="https://img.shields.io/badge/Core-Rust_%2B_C99_ABI-18181b?style=flat-square" alt="Rust + C99 ABI" /></a>
    <a href="#多后端-gpu-与纯-cpu-兜底执行"><img src="https://img.shields.io/badge/GPU-Vulkan_%7C_DX12_%7C_Metal_%7C_CUDA-27272a?style=flat-square" alt="Multi-Vendor GPU" /></a>
    <a href="#多语言-sdk-示例"><img src="https://img.shields.io/badge/SDK-Rust_%7C_Python_%7C_Go_%7C_C%2B%2B20-0a0a0a?style=flat-square" alt="Rust | Python | Go | C++20 SDK" /></a>
    <img src="https://img.shields.io/badge/Platform-Win_%7C_macOS_%7C_Linux-3f3f46?style=flat-square" alt="Windows | macOS | Linux" />
    <img src="https://img.shields.io/badge/License-Apache--2.0_%2F_MIT-52525b?style=flat-square" alt="Apache-2.0 / MIT" />
  </p>

  <p>
    <a href="https://xy200303.github.io/TideGraph/zh-cn/">在线文档</a> ·
    <a href="https://xy200303.github.io/TideGraph/zh-cn/guide/quickstart/">快速上手</a> ·
    <a href="https://xy200303.github.io/TideGraph/zh-cn/guide/loading-graphs/">图加载方式</a> ·
    <a href="https://xy200303.github.io/TideGraph/zh-cn/sdk/rust/">多语言 SDK</a> ·
    <a href="https://xy200303.github.io/TideGraph/llms.txt">llms.txt</a> ·
    <a href="https://xy200303.github.io/TideGraph/SKILL.md">SKILL.md</a>
  </p>

  <p>
    <a href="README.md">English</a> · <strong>简体中文</strong>
  </p>
</div>

---

## 272 毫秒实测基准（2 亿幂律候选对空间）

<div align="center">
  <img src="assets/benchmark-banner.svg" width="100%" alt="TideGraph 幂律构图与图挖掘基准" />
</div>

> 本机一键复现：`cargo run --release --bin graph_mining_bench`（采集环境：Windows x64，`rustc 1.98.1 --release`；测试集：20,000 个带稀疏特征集合的节点，两两比较空间 199,990,000 对，含 5 个出现在 80% 节点中的超级大户特征与 200 个真实社群簇，参数 `top_k = 32`、`threshold_tau = 0.35`）。

---

## 为什么开发 TideGraph？

传统图工具往往首尾难顾：单机轻量图库（如 `NetworkX`、`petgraph`）读小规模 CSV 很顺手，但边数一上亿就内存溢出；分布式大数据框架（如 `Spark GraphX`）则背负沉重的 JVM 开销，遇到幂律大户特征做全网 Shuffle 时极易打满机房共享交换机。

TideGraph（*TIled Distributed Engine for Complex Graphs*）用一套轻量原生内核同时覆盖日常小图脚本与百亿边级大规模信息挖掘：

1. **小图零门槛直读，大图核外流式扩展**
   日常分析可直接读取 `edges.csv` 或传入内存边数组 `[(u, v, w)]` 秒算 PageRank、Leiden 社区聚类与连通分量；当图规模超出物理内存时，无缝切换至本地 NVMe `Arrow IPC mmap` 双缓冲核外流与 **Apache GraphAr** 分块列式存储。
2. **内置防团爆炸的集合共现 / 杰卡德（Jaccard）构图**
   支持从原始“节点-特征集合”表（文档-实体标签、用户-商品交互、RAG 知识块、科研文献实体集）直接挖掘构建 Top-$K$ 相似度关系网。通过无损稀有度前缀过滤（`PPJoin`）与 64 字节 DOPH 4-bit 位签名合法跳过高频超级大户节点，算子内原地维护小顶堆，零废边落盘。
3. **免物化二部图信息挖掘（`Implicit PPR`）**
   针对个性化 PageRank（PPR）与重启随机游走（RWR）关联打分，支持不生成庞大的单模投影边表，直接在稀疏“节点-特征”二部图上通过两步矩阵向量乘（$z = A_w^T D_U^{-1} x$，$y = A D_V^{-1} z$）完成多跳相关性传播。
4. **不打垮共享网络的分布式单向环（`tidegraphd`）**
   多机扩展时，各工作节点仅沿 **Arrow Flight 单向环**流式传递压缩分块，并在发送端强制接入 **`governor` 令牌桶带宽限速器（`max_net_bw_bps`）**，从根源消除 All-to-All Shuffle 网络风暴。

---

## 四种灵活的图接入与构建方式

| 接入路径 | 核心接口 | 适用场景 |
| --- | --- | --- |
| **1. CSV 边表直读** | `load_edges_csv("edges.csv", ...)` | 中小规模已有关系图（支持 `src,dst` 无权表与 `src,dst,weight` 带权表，自动完成字符串或整数节点 ID 映射，支持有向/无向加载）。 |
| **2. 内存边列表 / CSR 数组** | `build_graph_from_edges(...)` / `CsrSimGraph::new(...)` | 在 Rust、Python、Go、C++ 代码中直接传入边元组快速建图分析，零磁盘开销。 |
| **3. Apache GraphAr 与 Arrow `mmap`** | `load_graphar("./graph.graphar")` | 百亿边级大规模图的高速分块列式归档读写（较巨型文本 CSV 节省约 85% 空间）与 0 毫秒内存映射热加载。 |
| **4. 特征共现 / Jaccard 自动构图** | `load_entity_sets_csv(...)` / `load_entity_sets(...)` $\rightarrow$ `build_jaccard_graph(...)` | 从 `节点 -> 特征集合`（CSV 或 Parquet）自动计算加权/非加权杰卡德相似度并融合裁剪出 Top-$K$ 关联图。 |

---

## 60 秒快速上手

### 1. 编译与验证核心引擎（默认纯 CPU，零显卡驱动依赖）

```bash
# 运行全部单元测试、CSV/内存边表测试、幂律暴力基准一致性测试、3 节点限速 Flight 环及 C-ABI 测试
cargo test --workspace

# 运行 20,000 节点幂律共现构图与 Leiden 社区发现基准
cargo run --release --bin graph_mining_bench

# 可选：开启跨平台 GPU (Vulkan / DirectX 12 / Metal) 计算核测试
cargo test -p tidegraph-runtime --features gpu --test powerlaw_parity
```

### 2. 启动带网卡带宽限速的分布式节点（`tidegraphd`）

```bash
# 将单节点最大网卡发送速率限制在 150 MiB/s (157,286,400 B/s)
cargo run --release -p tidegraph-server -- \
  --listen 0.0.0.0:9000 \
  --max-net-bw-bps 157286400 \
  --shard 0=./nvme_cache/shard_0
```

---

## 多语言 SDK 示例

所有多语言 SDK 均基于带 `catch_unwind` 异常保护的纯 C99 边界（[`include/tidegraph.h`](include/tidegraph.h)）与 **Apache Arrow C Data Interface** 零拷贝移交数组，或通过 Arrow Flight 直连远程 `tidegraphd` 节点。

### Rust 原生调用（既可直读 CSV 边表，也可做大规模共现构图）

```rust
use std::path::Path;
use tidegraph_kernels::{ComputeDevice, SimilarityMode};
use tidegraph_runtime::{Context, ContextConfig, JaccardBuildOptions};

let ctx = Context::new(ContextConfig {
    device: ComputeDevice::Auto,
    ..ContextConfig::default()
})?;

// 方式一：直接加载现有 CSV 边表（或调用 build_graph_from_edges 传内存边列表）
let g = ctx.load_edges_csv(Path::new("edges.csv"), /*has_header=*/true, b',', /*directed=*/false)?;
let pr = ctx.compute_pagerank(&g, 0.85, 50, 1e-6)?;
let communities = ctx.compute_leiden(&g, 1.0)?;

// 方式二：从稀疏特征集（CSV 或 Parquet）执行免物化挖掘与 Top-K Jaccard 流式构图
let bi = ctx.load_entity_sets_csv(Path::new("item_features.csv"), true, b',', '|', true)?;
let ppr = ctx.compute_implicit_ppr(&bi, &[0], 0.85, 30, 1e-6)?;
let sim_graph = ctx.build_jaccard_graph(&bi, &JaccardBuildOptions {
    top_k: 50,
    threshold_tau: 0.30,
    mode: SimilarityMode::Exact,
    save_graphar_dir: Some("./sim_network.graphar".into()),
    ..JaccardBuildOptions::default()
})?;
```

### Python SDK（`sdks/python`，`PyO3 + maturin`）

```python
import tidegraph as tg

with tg.Context(device="auto", work_dir="./nvme_cache") as ctx:
    # A. 中小图直接读 CSV 边表或传内存边列表算聚类
    g = ctx.load_edges_csv("edges.csv", has_header=True, directed=False)
    labels, modularity = g.compute_leiden(resolution=1.0)

    # B. 大规模稀疏特征集共现挖掘与流式 Jaccard 构图
    bipartite = ctx.load_entity_sets("node_features.parquet", "node_id", "features", weighted_idf=True)
    node_scores, feature_scores = bipartite.compute_implicit_ppr(seed_nodes=[0], alpha=0.85)

    sim_graph = bipartite.build_jaccard_graph(
        top_k=50,
        threshold_tau=0.30,
        mode="exact",
        save_path="./sim_network.graphar",
    )
    sim_graph.to_csv("./top_1000_links.csv", max_edges=1000)
```

### Go SDK（`sdks/go`：支持 `CGO_ENABLED=0` 纯 Go 远程直连与 `cgo` 本地嵌入）

```go
package main

import (
	"context"
	"log"

	tidegraph "github.com/xy200303/TideGraph/sdks/go"
)

func main() {
	// 远程集群模式传 "flight://..." 支持 CGO_ENABLED=0 纯静态编译部署；
	// 本地嵌入模式编译添加 `-tags tidegraph_cgo` 并传 Cluster: "local"。
	tg, err := tidegraph.NewContext(tidegraph.Config{
		Cluster:     "flight://192.168.1.10:9000",
		Device:      tidegraph.DeviceAuto,
		MaxNetBwBps: 150 * 1024 * 1024,
	})
	if err != nil {
		log.Fatal(err)
	}
	defer tg.Close()

	if err := tg.PingRemote(context.Background(), 2000); err != nil {
		log.Fatal(err)
	}
}
```

### C++20 单头文件 RAII SDK（`sdks/cpp/include/tidegraph.hpp`）

```cpp
#include "tidegraph.hpp"

tidegraph::Context ctx(TG_DEVICE_AUTO);

// 直接加载 CSV 边表或通过特征集合构建 Jaccard 关联图
auto graph = ctx.load_edges_csv("edges.csv", /*has_header=*/true, ',', /*directed=*/false);
auto clusters = ctx.compute_leiden(graph, /*resolution=*/1.0f);

// O(1) 零拷贝获取底层 CSR 连续内存 std::span 视图
std::span<const int64_t> indptr = graph.as_indptr();
std::span<const uint32_t> indices = graph.as_indices();
std::span<const float> weights = graph.as_weights();
```

---

## 核心能力一览

| 领域 | 能力摘要 |
| --- | --- |
| **全尺度图数据接入 (`tidegraph-core`)** | 支持 `CSV` 边表与特征集合表直读（自动字符串节点字典映射）、内存边元组计数排序建图、**Apache GraphAr** 分块 Snappy Parquet 持久化及 64 字节对齐 **Arrow IPC `mmap`** 热缓存。 |
| **共现与相似度构图核 (`tidegraph-kernels`)** | 精确模式支持加权/非加权 PPJoin 稀有度前缀过滤与位置上界剪枝（`*_cpu_simd` 与 `*_cpu_roaring`）；近似模式支持 64 字节 DOPH 4-bit 位签名及 `wgpu` 跨平台 GPU 计算着色器。 |
| **图计算与信息挖掘 (`tidegraph-analytics`)** | 内置免物化二部图 `compute_implicit_ppr`、无锁 Pull-CSC 并行 `compute_pagerank`、Afforest 并行弱连通分量 `compute_wcc`、多级连通精炼 `compute_leiden`，并支持 `libloading` 动态探测 `libcugraph_c`、`libhipgraph_c` 与 `libgraphblas`。 |
| **核外与限流分布式 (`tidegraph-runtime`)** | 双槽有界通道实现 `Ping-Pong` 计算与磁盘/网络预取重叠；原子 `manifest.json` 分块断点续算；Arrow Flight 单向环配合 `governor` 令牌桶锁死网卡发送上限。 |
| **典型适用场景** | 知识图谱与大模型 RAG 文档关联挖掘、推荐系统用户-物品共现召回、社交与引文网络社群发现、风控反欺诈团伙识别、科研文献与生物信息实体挖掘。 |

---

## 多后端 GPU 与纯 CPU 兜底执行

- **零驱动默认构建（`cargo build`）**：基于 `rayon` 多核工作窃取线程池、`roaring` 压缩位图与硬件 `POPCNT` 指令，任何无显卡电脑或服务器均可开箱满核运行。
- **跨厂商 GPU 加速（`--features gpu`）**：基于 `wgpu` 对接 **Vulkan、DirectX 12 与 Apple Metal**，在显存内融合完成 4-bit 位签名比对与每线程 Top-$K$ 小顶堆筛选，覆盖 NVIDIA、AMD、Intel 及 Apple Silicon 显卡。
- **动态 C-ABI 插件槽（`libloading`）**：运行时按需探测宿主环境中的 `libcugraph_c`、`libhipgraph_c` 与 `libgraphblas`，无编译期驱动强耦合。

---

## 开发检查与目录结构

```bash
cargo fmt --check                                                           # 代码格式检查
cargo clippy --workspace --all-targets -- -D warnings                       # 严格静态检查（禁止非测试 unwrap/expect）
cargo clippy --workspace --all-targets --features tidegraph-runtime/gpu -- -D warnings
cargo test --workspace                                                      # 全量一致性测试、CSV 测试与 FFI 冒烟测试
cd sdks/go && go test -race ./...                                           # Go SDK 并发竞态测试
```

```text
├── Cargo.toml                  # Rust Workspace 配置与统一依赖/Clippy 门禁
├── AGENTS.md                   # 架构红线与跨语言编码规范
├── cbindgen.toml               # C99 头文件生成配置
├── include/tidegraph.h         # 纯 C99 ABI 与 Arrow C Data Interface 零拷贝契约
├── crates/
│   ├── tidegraph-core/         # CSR/二部图结构、CSV/Parquet/GraphAr/mmap 读写与 IDF 稀有度编码
│   ├── tidegraph-kernels/      # 精确稀有度前缀过滤核、64B DOPH 位签名核与 wgpu GPU 着色器
│   ├── tidegraph-analytics/    # 免物化二部图 PPR、并行 Leiden/PageRank/WCC 与动态 C 插件加载
│   ├── tidegraph-runtime/      # Ping-Pong 双缓冲核外调度、Arrow Flight 环形流与令牌桶限速器
│   ├── tidegraph-server/       # 轻量分布式工作节点守护程序 `tidegraphd`
│   └── tidegraph-ffi/          # 带异常拦截的 `extern "C"` 导出层 (`libtidegraph`)
├── sdks/
│   ├── go/                     # Go SDK：`CGO_ENABLED=0` Flight 远程客户端 + `cgo` 本地嵌入绑定
│   ├── python/                 # Python SDK (`PyO3 + maturin`)：`import tidegraph as tg`
│   └── cpp/                    # C++20 单头文件 RAII 包装 (`tidegraph.hpp`)
├── tests/
│   ├── parity/                 # CSV/内存边表测试 & 幂律大户跨后端一致性套件
│   └── ffi_smoke/              # C-ABI 内存生命周期与 Arrow C Data 零拷贝验证
└── benchmarks/                 # 通用幂律共现构图与社群挖掘可复现基准
```

---

## 开源许可

本项目采用 [Apache License, Version 2.0](LICENSE-APACHE) 或 [MIT License](LICENSE-MIT) 双许可授权。
