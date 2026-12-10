<div align="center">
  <img src="assets/logo.svg" width="76" height="76" alt="TideGraph Logo" />
  <h1>TideGraph（汐图）</h1>
  <p><strong>面向超大规模稀疏集合构图与复杂网络挖掘的分块流式、网络友好型高性能图计算引擎。</strong></p>
  <p>
    用无损稀有度前缀过滤与 64 字节 DOPH 位签名消除幂律大户节点的“团爆炸”；<br />
    通过双缓冲核外 <code>Arrow IPC mmap</code> 与带令牌桶限速的 Arrow Flight 单向环，在纯 CPU 或多厂商 GPU 上高速执行。
  </p>

  <p>
    <a href="https://github.com/xy200303/TideGraph/releases"><img src="https://img.shields.io/badge/release-v0.1.0-0f172a?style=flat-square" alt="Release v0.1.0" /></a>
    <a href="include/tidegraph.h"><img src="https://img.shields.io/badge/Core-Rust_%2B_C99_ABI-2563eb?style=flat-square" alt="Rust + C99 ABI" /></a>
    <a href="#多后端-gpu-与纯-cpu-兜底执行"><img src="https://img.shields.io/badge/GPU-Vulkan_%7C_DX12_%7C_Metal_%7C_CUDA-2563eb?style=flat-square" alt="Multi-Vendor GPU" /></a>
    <a href="#多语言-sdk-示例"><img src="https://img.shields.io/badge/SDK-Rust_%7C_Python_%7C_Go_%7C_C%2B%2B20-0f172a?style=flat-square" alt="Rust | Python | Go | C++20 SDK" /></a>
    <img src="https://img.shields.io/badge/Platform-Win_%7C_macOS_%7C_Linux-475569?style=flat-square" alt="Windows | macOS | Linux" />
    <img src="https://img.shields.io/badge/License-Apache--2.0_%2F_MIT-475569?style=flat-square" alt="Apache-2.0 / MIT" />
  </p>

  <p>
    <a href="#60-秒快速上手">快速上手</a> ·
    <a href="#为什么开发-tidegraph">设计初衷</a> ·
    <a href="#多语言-sdk-示例">多语言 SDK</a> ·
    <a href="#三层图存储规范">三层图存储</a> ·
    <a href="docs/技术调研与架构设计.md">架构设计文档</a> ·
    <a href="AGENTS.md">AGENTS.md</a>
  </p>

  <p>
    <a href="README.md">English</a> · <strong>简体中文</strong>
  </p>
</div>

---

## 272 毫秒实测基准（2 亿幂律候选对空间）

<div align="center">
  <img src="assets/benchmark-banner.svg" width="100%" alt="TideGraph 幂律医药专利基因-靶点构图基准" />
</div>

> 本机可一键复现：`cargo run --release --bin pharma_patent_bench`（采集环境：Windows x64，`rustc 1.98.1 --release`；测试集：20,000 篇合成医药专利，两两比较空间 199,990,000 对，含 `TP53`、`EGFR` 等 5 个出现在 80% 专利中的超级大户基因与 200 个罕见靶点簇，参数 `top_k = 32`、`threshold_tau = 0.35`）。

---

## 为什么开发 TideGraph？

在医药专利基因-靶点共现挖掘、知识图谱实体对齐等场景中，节点特征是典型的**幂律分布稀疏集合**：单个高频基因（如 `TP53`）若出现在 $10^6$ 篇专利中，朴素倒排展开会产生 $\binom{10^6}{2} \approx 5 \times 10^{11}$（5000 亿对）中间共现关系。使用传统 Spark 做全网交叉 Shuffle 会瞬间打满机房共享交换机导致丢包断网，落盘为文本 `边.csv` 更会膨胀至数 TB。

TideGraph（*TIled Distributed Engine for Complex Graphs*）从算法剪枝与系统流控两层解决上述问题：

1. **无损稀有度前缀过滤与 64 字节 DOPH 位签名**
   全局按实体文档频率升序重编码并赋予平滑 IDF 权重。精确模式采用加权前缀过滤与后缀上界提前终止，在零误差前提下合法跳过末尾的高频超级大户基因；近似模式将每个节点压缩为 64 字节（`8 x u64`）DOPH 4-bit 位签名，通过无分支 SWAR `POPCNT` 指令或 GPU 着色器高速扫描。
2. **算子内融合 Top-$K$ 小顶堆（零废边落地）**
   不构造 `Tile x Tile` 稠密相似度矩阵。集合求交、阈值 $\tau$ 过滤与预分配定长二叉小顶堆更新在算子内部一步完成，热循环零动态堆分配，输出总边数严格受限于 $\le K \cdot N$。
3. **免物化二部图传播（`Implicit PPR`）**
   跑个性化 PageRank（PPR）、重启随机游走（RWR）及潜在靶点关联打分时，无需显式构建“专利-专利”投影边，直接在稀疏的“专利-基因靶点”二部图上执行两步矩阵向量乘（$z = A_w^T D_U^{-1} x$，$y = A D_V^{-1} z$），内存与跨机同步量降低三个数量级以上。
4. **`Ping-Pong` 双缓冲核外流与限速 Arrow Flight 单向环**
   同一套双槽有界通道调度器同时驱动单机 NVMe `Arrow IPC mmap` 核外计算（带原子 `manifest.json` 分块断点续算）与多机分布式计算。工作节点 `tidegraphd` 仅沿 **Arrow Flight 单向环**传递压缩集合分块，发送端串入 **`governor` 令牌桶带宽限速器（`max_net_bw_bps`）**，杜绝交换机突发拥塞。

---

## 60 秒快速上手

### 1. 编译与运行核心引擎（默认纯 CPU，零显卡驱动依赖）

```bash
# 运行全部单元测试、幂律大户暴力基准一致性测试、3 节点限速 Flight 环测试及 C-ABI 冒烟测试
cargo test --workspace

# 运行 20,000 专利节点幂律构图与 Leiden 聚类基准
cargo run --release --bin pharma_patent_bench

# 开启跨平台 GPU (Vulkan / DirectX 12 / Metal) 构图核测试
cargo test -p tidegraph-runtime --features gpu --test powerlaw_parity
```

### 2. 启动带网卡限速保护的分布式环形节点（`tidegraphd`）

```bash
# 将单节点最大网卡发送带宽严格限制在 150 MiB/s (157,286,400 B/s)，保护共享局域网
cargo run --release -p tidegraph-server -- \
  --listen 0.0.0.0:9000 \
  --max-net-bw-bps 157286400 \
  --shard 0=./nvme_cache/shard_0
```

---

## 多语言 SDK 示例

所有多语言 SDK 均通过带 `catch_unwind` 异常拦截的纯 C99 头文件（[`include/tidegraph.h`](include/tidegraph.h)）与 **Apache Arrow C Data Interface** 实现零拷贝内存移交，或通过 Arrow Flight 直连远程 `tidegraphd` 节点。

### Rust 原生调用

```rust
use tidegraph_kernels::{ComputeDevice, SimilarityMode};
use tidegraph_runtime::{Context, ContextConfig, JaccardBuildOptions};

let ctx = Context::new(ContextConfig {
    device: ComputeDevice::Auto,
    tile_nodes: 250_000,
    max_net_bw_bps: 150 * 1024 * 1024,
    ..ContextConfig::default()
})?;

let bi = ctx.encode_string_sets(&patent_ids, &gene_target_sets, true)?;

// 路径 A：免物化二部图直接计算靶点与专利关联分
let ppr = ctx.compute_implicit_ppr(&bi, &[0], 0.85, 30, 1e-6)?;

// 路径 B：双缓冲流式构建 Top-K 加权 Jaccard 图并持久化为 Apache GraphAr
let sim_graph = ctx.build_jaccard_graph(&bi, &JaccardBuildOptions {
    top_k: 50,
    threshold_tau: 0.30,
    mode: SimilarityMode::Exact,
    save_graphar_dir: Some("./patent_sim.graphar".into()),
    ..JaccardBuildOptions::default()
})?;

let clusters = ctx.compute_leiden(&sim_graph, 1.0)?;
```

### Python SDK（`sdks/python`，`PyO3 + maturin`）

```python
import tidegraph as tg

with tg.Context(device="auto", tile_nodes=250_000, work_dir="./nvme_cache") as ctx:
    bipartite = ctx.load_entity_sets("patents_genes.parquet", "patent_id", "genes", weighted_idf=True)

    # 免建大图：直接在二部图上计算专利与基因靶点关联度
    patent_scores, target_scores = bipartite.compute_implicit_ppr(seed_nodes=[0], alpha=0.85)

    # 双缓冲核外流式构建 Top-K Jaccard 图 -> 落盘为 Apache GraphAr 分块 Parquet
    sim_graph = bipartite.build_jaccard_graph(
        top_k=50,
        threshold_tau=0.30,
        mode="exact",
        save_path="./patent_sim.graphar",
    )
    labels, modularity = sim_graph.compute_leiden(resolution=1.0)
    sim_graph.to_csv("./top_1000_patent_links.csv", max_edges=1000)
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
	// 远程集群模式传 "flight://192.168.1.10:9000"（支持 CGO_ENABLED=0 纯静态编译部署）；
	// 本地嵌入模式编译时添加 `-tags tidegraph_cgo` 并传 Cluster: "local"。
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

tidegraph::Context ctx(TG_DEVICE_AUTO, 250000);
auto bi = ctx.encode_bipartite_csr(num_nodes, indptr_span, indices_span, /*weighted_idf=*/true);
auto graph = ctx.build_jaccard_graph(bi, /*top_k=*/50, /*threshold_tau=*/0.30f);

// O(1) 零拷贝获取底层 CSR 连续内存 std::span 视图
std::span<const int64_t> indptr = graph.as_indptr();
std::span<const uint32_t> indices = graph.as_indices();
std::span<const float> weights = graph.as_weights();
```

---

## 核心能力一览

| 模块 | 能力摘要 |
| --- | --- |
| **流式相似度构图 (`tidegraph-kernels`)** | 精确模式支持加权/非加权 PPJoin 稀有度前缀过滤与位置上界剪枝（提供 `*_cpu_simd` 扁平 CSR 倒排与 `*_cpu_roaring` 压缩位图双实现）；近似模式支持 64 字节 DOPH 4-bit 加权位签名及 `wgpu` 跨平台 GPU 计算着色器。 |
| **复杂图挖掘引擎 (`tidegraph-analytics`)** | 内置二部图免物化 `compute_implicit_ppr`、无原子锁 Pull-CSC 并行 `compute_pagerank`、Afforest 并行弱连通分量 `compute_wcc`、带连通性精炼的多级 `compute_leiden`；支持通过 `libloading` 运行时动态探测 `libcugraph_c`、`libhipgraph_c` 与 `libgraphblas`。 |
| **三层图存储 (`tidegraph-core`)** | 持久化遵循 **Apache GraphAr** 目录规范（Snappy 压缩分块 Parquet + 1 字节 `weight_q8` 量化权重，较 `边.csv` 节省约 85% 磁盘占用）；热缓存采用 64 字节对齐 **Arrow IPC `mmap`** 免解压映射；支持 Top 结果导出 CSV。 |
| **核外与分布式运行时 (`tidegraph-runtime`)** | 双槽有界通道实现 `Ping-Pong` 计算与磁盘/网络预取重叠；写临时文件原子重命名 `manifest.json` 保障断点续算；Arrow Flight 单向环配合 `governor` 令牌桶锁死网卡带宽上限。 |
| **跨语言安全边界 (`tidegraph-ffi`)** | 全量 `extern "C"` 接口使用 `std::panic::catch_unwind` 拦截异常并转换为 `TgStatus` 错误码，支持线程局部错误详情读取与 Arrow C Data Interface 零拷贝数组移交。 |

---

## 三层图存储规范

| 存储层级 | 采用格式 | 职责边界 |
| --- | --- | --- |
| **1. 外部交付层** | `CSV / MySQL` | 仅用于导出最终高置信度“基因-靶点-核心专利”挖掘结论供人工审阅与业务查询，不承载百亿级全量拓扑。 |
| **2. 持久化归档层** | **Apache GraphAr**（`YAML` + 分块 `Parquet`） | 点边目录分离、按源节点分块有序存储，消除源节点字符串重复书写与十进制文本格式化开销，可直接用 DuckDB、Polars、PyArrow 读取抽检。 |
| **3. 计算态与热缓存层** | **Arrow CSR + Arrow IPC `mmap`** | 64 字节对齐的 `indptr`、`indices`、`weights` 连续内存数组，支持本地 NVMe 0 毫秒内存映射冷启动。 |

---

## 多后端 GPU 与纯 CPU 兜底执行

- **零驱动默认构建（`cargo build`）**：基于 `rayon` 多核工作窃取线程池、`roaring` 压缩位图与硬件 `POPCNT` 位运算，任何无显卡服务器均可直接满核运行。
- **跨厂商 GPU 加速（`--features gpu`）**：基于 `wgpu` 统一对接 **Vulkan、DirectX 12 与 Apple Metal**，在显存内融合完成 4-bit 位签名比对与每线程 Top-$K$ 小顶堆筛选，覆盖 NVIDIA、AMD、Intel 及 Apple Silicon 显卡。
- **动态 C-ABI 插件槽（`libloading`）**：运行时按需探测宿主环境中的 `libcugraph_c`、`libhipgraph_c` 与 `libgraphblas`，无编译期驱动强绑定。

---

## 开发检查与目录结构

```bash
cargo fmt --check                                                           # 代码格式检查
cargo clippy --workspace --all-targets -- -D warnings                       # 严格静态检查（禁止非测试 unwrap/expect）
cargo clippy --workspace --all-targets --features tidegraph-runtime/gpu -- -D warnings
cargo test --workspace                                                      # 全量一致性测试与 FFI 冒烟测试
cd sdks/go && go test -race ./...                                           # Go SDK 并发竞态测试
```

```text
├── Cargo.toml                  # Rust Workspace 配置与统一依赖/Clippy 门禁
├── AGENTS.md                   # 架构红线与跨语言编码规范
├── cbindgen.toml               # C99 头文件生成配置
├── include/tidegraph.h         # 纯 C99 ABI 与 Arrow C Data Interface 零拷贝契约
├── crates/
│   ├── tidegraph-core/         # CSR/二部图结构、并行 IDF 稀有度编码、GraphAr 与 Arrow mmap 读写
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
│   ├── parity/                 # 幂律大户跨后端一致性测试 (暴力基准 vs SIMD/Roaring/mmap/Flight/GPU)
│   └── ffi_smoke/              # C-ABI 内存生命周期与 Arrow C Data 零拷贝验证
└── benchmarks/                 # 幂律医药专利构图与聚类可复现基准
```

---

## 开源许可

本项目采用 [Apache License, Version 2.0](LICENSE-APACHE) 或 [MIT License](LICENSE-MIT) 双许可授权。
