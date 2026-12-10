---
description: TideGraph（汐图）Rust 核心引擎、C-ABI 跨语言边界与 Go/Python/C++ 多语言 SDK 工程规范
---

# TideGraph (汐图) — AGENTS.md

TideGraph 是以 **Rust** 为原生核心（`Cargo Workspace`）、通过纯 C 接口（`include/tidegraph.h` + `Arrow C Data Interface`）向 **Go、Python、C++** 等多语言提供 SDK 的超大规模流式构图与复杂图计算库。所有在此仓库编写代码、重构或撰写文档的 Agent 与开发者必须遵守以下规则。完整设计见 `docs/技术调研与架构设计.md`。

## 1. 架构与安全五条红线（不可违背）

1. **禁止默认核心强绑定 GPU 驱动**
   - 默认构建（`cargo build`）必须仅依赖纯 CPU 组件（`arrow-rs`、`parquet`、`memmap2`、`rayon`、`roaring`、`simsimd`），确保任何无显卡机器零驱动报错运行。
   - 多后端 GPU 构图核（`CubeCL / wgpu` 通用核，以及基于 `cudarc` 加载无 CMake 依赖的独立 `.cu` PTX 核）必须通过 Cargo Feature（`gpu`）隔离；外部 C 图加速库（`libcugraph_c`、`libhipgraph_c`、`libgraphblas`）必须通过 `libloading` 在运行时按需动态加载，缺失时返回类型化错误或回退至内置纯 Rust CPU 轨（如 `single-clustering` / `leiden-rs`）。
2. **禁止 FFI 边界栈展开（Panic Across FFI）与非测试 `.unwrap()`**
   - `crates/tidegraph-ffi` 中每一个 `extern "C"` 函数必须用 `std::panic::catch_unwind` 包裹并转换为 `TgStatus` 错误码；跨语言大数组传递强制走 **Arrow C Data Interface (`ArrowArray` / `ArrowSchema`)** 零拷贝移交。
   - 核心 Crate 非测试代码严禁调用 `.unwrap()` / `.expect()` 导致 Go 或 Python 宿主服务崩溃，所有错误统一用 `thiserror` 封装为 `Result<T, TideGraphError>`。
3. **禁止分布式全网 Shuffle 与无限制发包**
   - `tidegraph-runtime` 与 `tidegraphd` 节点间通信严禁全网交叉并发洗牌。
   - 跨机数据流转只能沿 **Arrow Flight 单向环（Ring Pipeline）** 传递压缩集合分块或实体聚合向量，且发送端必须串入 **`governor` 令牌桶限速器** 严格限制网卡带宽（`max_net_bw_bps`）。
4. **禁止热路径逐节点堆分配与物化稠密相似度矩阵**
   - 在 $O(N)$ 节点级或 $O(|E|)$ 边级热循环内，严禁每次迭代分配堆内存（如 `Vec::new()`、`Box`、`format!`）；工作缓冲区与 Top-$K$ 小顶堆必须在分块循环外预分配复用。
   - 分块比对必须在算子核内融合完成“求交 $\rightarrow$ 阈值 $\tau$ 过滤 $\rightarrow$ 原地 Top-$K$ 堆更新”，严禁物化未裁剪的 `Tile x Tile` 稠密矩阵。中小规模通用图支持直接通过 `CSV` 边表/特征表与内存边列表加载；百亿级超大规模全量图持久化统一采用 `Apache GraphAr`（分块 Parquet）与 `Arrow IPC mmap`。
5. **禁止在多语言 SDK 层重复实现计算或调度逻辑**
   - `sdks/go`、`sdks/python`、`sdks/cpp` 必须保持为极薄的语言习惯封装层（资源生命周期管理、错误转换、Arrow 零拷贝桥接或纯 Go Flight 客户端），核心算法与流控必须 100% 下沉在 Rust `crates/` 中。

## 2. 仓库目录与单向依赖边界

```text
TideGraph/
├── Cargo.toml                  # Rust Workspace 根配置
├── include/tidegraph.h         # cbindgen 自动生成的纯 C99 ABI 头文件（勿手改）
├── crates/
│   ├── tidegraph-core/         # 基础类型、错误枚举、Arrow CSR/二部图、IDF 编码、GraphAr/mmap 读写
│   ├── tidegraph-kernels/      # 纯内存/显存计算核（严禁触碰文件系统、环境变量或网络）
│   ├── tidegraph-analytics/    # 免物化二部图传播 + libloading 动态加载 GraphBLAS/cuGraph_c/hipGRAPH_c
│   ├── tidegraph-runtime/      # Ping-Pong 双缓冲预取、Arrow Flight 环形流、令牌桶限速、断点续算
│   ├── tidegraph-server/       # 轻量分布式工作节点守护程序 `tidegraphd` 及 SSH 组环引导
│   └── tidegraph-ffi/          # `extern "C"` 导出层，编译产出 libtidegraph(.dll/.so/.a)
├── sdks/
│   ├── go/                     # cgo 本地嵌入绑定 + 纯 Go (CGO_ENABLED=0) Flight 远程集群客户端
│   ├── python/                 # PyO3 + maturin 绑定 (`import tidegraph as tg`)
│   └── cpp/                    # C++20 单头文件 RAII 包装 (`tidegraph.hpp`)
├── tests/                      # parity/ (跨后端一致性测试) & ffi_smoke/ (多语言边界测试)
└── benchmarks/                 # 构图吞吐、内存水位与网卡限速压测
```

Crate 依赖方向严格单向：
`tidegraph-server / tidegraph-ffi` $\rightarrow$ `tidegraph-runtime / tidegraph-analytics` $\rightarrow$ `tidegraph-kernels` $\rightarrow$ `tidegraph-core`。

## 3. 跨语言命名规范

### 3.1 各层命名风格
- **Rust (`crates/`)**：模块/函数/变量 `snake_case`；结构体/枚举/`Trait` `PascalCase`；常量 `UPPER_SNAKE_CASE`。
- **C-ABI (`include/tidegraph.h`)**：函数统一前缀 `tg_`（如 `tg_context_new`、`tg_context_free`），类型统一前缀 `Tg`（如 `TgStatus`、`TgContext`）。
- **Go SDK (`sdks/go/`)**：导出符号 `PascalCase`，长耗时方法首参数接收 `ctx context.Context`，资源句柄实现 `Close() error`。
- **Python SDK (`sdks/python/`)**：函数/变量 `snake_case`，类 `PascalCase`，公开符号必须在 `__init__.py` 的 `__all__` 中显式声明。

### 3.2 函数动词前缀与算子后缀契约
- `load_*` / `save_*`：涉及磁盘文件或远程存储 I/O（如 `load_entity_sets`, `save_graphar`）。
- `encode_*` / `decode_*`：词频重编码、位签名生成或压缩变换，分配新内存。
- `as_*`：**零拷贝借用或视图转换**，$O(1)$ 不复制底层大数组（如 `as_arrow_csr`, `as_dlpack_view`）。
- `into_*` *(Rust)*：消费自身所有权的零拷贝转换；`to_*`：**触发深拷贝、跨设备搬运或序列化**（如 `to_device`, `to_csv`）。
- `build_*` / `compute_*`：重计算构图或图挖掘入口（如 `build_jaccard_graph`, `compute_leiden`）。
- `*_inplace`：原地修改预分配缓冲区或小顶堆（如 `update_topk_heap_inplace`）。
- **算子硬件后缀**：内部具体后端函数必须带后缀，如 `*_cpu_simd`、`*_cpu_roaring`、`*_gpu_cubecl`、`*_gpu_cuda_ptx`、`*_plugin_cugraph`、`*_plugin_hipgraph`、`*_plugin_graphblas`。

```rust
// ❌ 错误：非测试代码 unwrap、FFI 未捕获 panic、参数无物理单位、混用偏移数组名
#[no_mangle]
pub extern "C" fn build_graph(row_ptr: *const i64, max_bw: u64) {
    let ctx = Context::new(max_bw).unwrap();
}

// ✅ 正确：tg_ 前缀、catch_unwind 保护、统一稀疏数组命名 (indptr/indices/weights)、明确单位后缀
#[no_mangle]
pub extern "C" fn tg_start_ring_stream(
    ctx: *mut TgContext,
    tile_nodes: u32,
    max_net_bw_bps: u64,
) -> TgStatus {
    ffi_guard(|| { /* 安全转换为 TgStatus 错误码 */ })
}
```

### 3.3 固定领域变量名与物理单位后缀
- **稀疏矩阵/图数组统一命名**：全仓固定使用 `indptr`（行偏移，`i64/u64`，长度 $N+1$）、`indices`（列/邻居 ID，`u32`）、`weights`（权重）、`degrees`（节点度数）。禁止混用 `offsets / row_ptr` 或 `dsts / cols`。
- **物理量纲后缀**：所有速率、字节数、节点数、时长参数必须附带单位后缀，如 `_bps`（字节/秒）、`_bytes`、`_nodes`、`_ms`、`_sec`。

## 4. 质量门禁与注释要求

- **提交前检查**：
  - Rust：`cargo fmt --check`、`cargo clippy --all-targets -- -D warnings`、`cargo test`，并确保 `cbindgen` 生成的 `include/tidegraph.h` 已同步。
  - Go SDK：`go test -race ./...`；Python SDK：`ruff check`、`pyright`、`pytest`。
- **跨后端一致性测试（Parity Test）**：每次新增或修改 `tidegraph-kernels` 与 `tidegraph-analytics` 算子，必须在 `tests/parity/` 下用含超级大户节点的幂律合成数据，断言 CPU 轨与 GPU 轨、单机内存与核外双缓冲/多机环形流输出结果一致。
- **文档与注释文风（说人话）**：只写清楚**设计原因、输入输出与内存所有权约束、边界条件、定量收益（附测试环境条件）**。严禁出现过程稿留痕（如“此前”“已修正”“本次修改”）及空洞套话（如“赋能”“闭环”“抓手”“生态位”“值得注意的是”）。
