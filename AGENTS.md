---
description: TideGraph（汐图）Rust 核心引擎、C-ABI 跨语言边界与 Go/Python/C++ 多语言 SDK 工程规范
---

# TideGraph (汐图) — AGENTS.md

TideGraph 是以 **Rust** 为原生核心（`Cargo Workspace`）、通过纯 C 接口（`include/tidegraph.h` + `Arrow C Data Interface`）向 **Go、Python、C++** 等多语言提供 SDK 的超大规模流式构图与复杂图计算库。所有在此仓库编写代码、重构或撰写文档的 Agent 与开发者必须遵守以下规则。设计入口见 [整体架构](docs/README.md)，新增文件前核对[目录规范和目标树](docs/architecture/项目目录与模块依赖.md#目录组织规范)。

开发和评审遵循[项目与算子开发标准](docs/README.md#项目与算子开发标准)。用户指定计算语义，算子决定所需状态，运行时协调共享资源，统一存储管理数据驻留。

## 1. 架构与安全五条红线（不可违背）

1. **禁止默认核心强绑定 GPU 驱动，且显式指定 GPU 时严禁静默降级至 CPU**
   - 默认构建（`cargo build`）必须仅依赖纯 CPU 组件（`arrow-rs`、`parquet`、`memmap2`、`rayon`、`roaring`、`pulp`、`lru`、`petgraph`、`csv`），确保任何无显卡机器零驱动报错运行。
   - 多后端 GPU 构图与计算核（`cudarc` 动态加载 PTX 核、`wgpu` 通用着色器核）必须通过 Cargo Feature（`gpu`）隔离；外部 C 图加速库（`libcugraph_c`、`libhipgraph_c`、`libgraphblas`）必须通过 `libloading` 在运行时按需动态加载。
   - **仅在 `Engine::Auto` 模式下允许回退至纯 Rust CPU 轨**。一旦用户显式指定 `Engine::Gpu`（或 `"cuda"` / `"wgpu"`，含单次传参、`use_engine`、`set_engine`、`TIDEGRAPH_ENGINE=gpu`），遇到未开启 `gpu` Feature、无真实物理显卡（必须剔除 `WARP / llvmpipe` 等 `DeviceType::Cpu` 软件模拟适配器）、算法无 GPU 实现（如 `leiden`、`louvain`、`scc`、`astar`、`mst`）或超出显存/寄存器限制时，**必须立即返回类型化错误（`Error::BackendNotAvailable` / `Error::BackendUnsupported`），严禁静默回退至 CPU 误导用户**。
2. **禁止 FFI 边界栈展开（Panic Across FFI）与非测试 `.unwrap()`**
   - `crates/ffi`（`tg-ffi`）中每一个 `extern "C"` 函数必须用 `std::panic::catch_unwind` 包裹并转换为 `TgStatus` 错误码；跨语言大数组传递强制走 **Arrow C Data Interface (`ArrowArray` / `ArrowSchema`)** 零拷贝移交。
   - 核心 Crate 非测试代码严禁调用 `.unwrap()` / `.expect()` 导致 Go 或 Python 宿主服务崩溃，所有错误统一用 `thiserror` 封装为 `tidegraph::Result<T>`（`std::result::Result<T, tidegraph::Error>`）。
3. **分布式与计算后端可插拔，跨机通信靠分区裁剪控流、显式声明且可观测（不做单向环与人为网速限制）**
   - CPU、GPU 与分布式执行引擎统一通过 `BackendRegistry` 插件契约挂载；`Engine::Auto` 仅在单机 `LocalCpu` 与 `LocalGpu` 间按代价路由，绝不自动发起跨机调用；显式指定的分布式后端（如 `"graphscope"`、`"distributed"`）不可用或不支持当前算子时必须立即返回 `Error::BackendNotAvailable` / `Error::BackendUnsupported`。
   - 严禁采用 $O(P)$ 串行跳延迟的单向环（Ring）拓扑，不自研通用事务存储引擎或私有二进制 RPC 帧协议，也不在应用层做令牌桶人为网速限制；`tidegraphd` 在单一 `tonic` HTTP/2 端口（`--listen`，默认 `0.0.0.0:7687`，附 `/readyz` HTTP 探针）同源承载强类型 `TideGraphService`（`proto/tidegraph/v1/tidegraph.proto`）与标准 `Apache Arrow Flight`（`FlightService::do_exchange` 超步网格与大表流），跨机拓扑采用对等 Worker 网格（稀疏边界点定向交换 + $O(\log P)$ 集合归约）或委托外部分布式图引擎（如 GraphScope，通过标准 `Apache GraphAr` 零转换交接）。
   - 允许的传输实现：内存交换网格（`inproc`）、`Apache Arrow Flight` / gRPC HTTP/2 网格、PostgreSQL `COPY (FORMAT BINARY)` 直连通道、同机共享内存（`memmap` / Vineyard）、对象存储（`object_store` 直读 S3/OSS/COS 上的 `GraphAr` Parquet 分片）。
   - 新增跨机路径必须在代码注释与 `TrafficModel` 中写明流量模型（每轮消息次数、总字节复杂度、是否与边界顶点数线性相关）并暴露收发字节/消息计数，靠算法分区裁剪消除无意义全网广播。
4. **禁止热路径逐节点堆分配与物化稠密相似度矩阵**
   - 在 $O(N)$ 节点级或 $O(|E|)$ 边级热循环内禁止逐项堆分配、探测系统余量或获取全局预算锁。工作缓冲区与 Top-$K$ 小顶堆按批准备并复用。允许算子在执行中按实际需求扩容，遵循下方[工作区规则](#22-算子与工作区)。
   - 分块比对必须在算子核内融合完成“求交 $\rightarrow$ 阈值 $\tau$ 过滤 $\rightarrow$ 原地 Top-$K$ 堆更新”，严禁物化未裁剪的 `Tile x Tile` 稠密矩阵。中小规模通用图支持直接通过 `CSV` 边表/特征表与内存边列表加载；百亿级超大规模全量图持久化统一采用 `Apache GraphAr`（分块 Parquet）与 `Arrow IPC mmap`。
5. **禁止在多语言 SDK 层重复实现计算或调度逻辑**
   - `sdks/go`、`sdks/python`、`sdks/cpp` 必须保持为极薄的语言习惯封装层（资源生命周期管理、错误转换、Arrow 零拷贝桥接或纯 Go Flight 客户端），核心算法与流控必须 100% 下沉在 Rust `crates/` 中。

## 2. 仓库目录、Crate 命名与单向依赖边界

`crates/` 子目录严禁附加冗余 `tidegraph-` 目录前缀；Cargo 内部子包统一采用短前缀 `tg-*`（避免 `core` 与 Rust 编译器内置 `::core` 标准库冲突），并由顶层门面 `crates/tidegraph`（包名 `tidegraph`）统一对外导出。依赖选型只查看各模块直接声明的第三方依赖许可，优先选用 MIT、Apache-2.0 或 BSD 等宽松许可。许可清单仅供参考，不审核传递依赖许可，不设置许可审批或发布门禁。锁文件和最低 Rust 版本仍按完整解析图检查。详见[一级依赖清单](docs/releases/0.6.0/0.6.0阶段验收记录.md#rust-依赖清单)。

```text
TideGraph/
├── Cargo.toml                  # Rust Workspace 根配置
├── include/tidegraph.h         # 纯 C99 ABI 头文件（与 `crates/ffi` 导出逐符号对齐，由 `scripts/check_abi.py` 校验）
├── crates/
│   ├── tidegraph/              # [pkg: tidegraph] 唯一对外 Rust 顶层门面 (`use tidegraph as tg;`)
│   ├── core/                   # [pkg: tg-core] 基础类型、Arrow CSR (`petgraph::visit` 零拷贝适配)、IDF 编码、CSV/GraphAr/mmap 读写
│   ├── model/                  # [pkg: tg-model] GraphView、Fragment、Schema、后端缓存
│   ├── statistics/            # [pkg: tg-statistics] 统计模型、参数及结果契约
│   ├── statistics-cpu/        # [pkg: tg-statistics-cpu] CPU 统计求解与数值核
│   ├── backend/                # [pkg: tg-backend] 算子契约、能力声明、引擎注册与路由
│   ├── kernels-cpu/            # [pkg: tg-kernels-cpu] CPU 构图核
│   ├── kernels-gpu/            # [pkg: tg-kernels-gpu] 物理 GPU 构图核
│   ├── analytics-cpu/          # [pkg: tg-analytics-cpu] CPU 图分析与核外算子
│   ├── analytics-gpu/          # [pkg: tg-analytics-gpu] GPU 图分析与核外算子
│   ├── distributed/            # [pkg: tg-distributed] 分区、交换、归约、集群插件
│   ├── runtime/                # [pkg: tg-runtime] 图句柄、执行计划、工作区、断点和图学习批次
│   ├── server/                 # [pkg: tg-server] 轻量分布式工作节点守护程序 `tidegraphd`
│   └── ffi/                    # [pkg: tg-ffi] `extern "C"` 导出层，编译产出 libtidegraph(.dll/.so/.a)
├── sdks/
│   ├── go/                     # cgo 本地嵌入绑定 + 纯 Go (CGO_ENABLED=0) 远程集群客户端
│   ├── python/                 # PyO3 + maturin 绑定 (`import tidegraph as tg`) 及外部引擎插件桥 (如 GraphScope)
│   └── cpp/                    # C++20 头文件库 + CMake 包 (`tidegraph/tidegraph.hpp`，目标 `tidegraph::tidegraph`)
├── tests/                      # parity/、ffi_smoke/、learning/ 与 fixtures/
├── benchmarks/                 # 独立 Cargo 工程、样本与复现脚本，生产包不得反向依赖
├── proto/                      # gRPC 契约
├── scripts/                    # 架构、ABI、版本与发布检查
├── docs/                       # 设计、迁移与验收记录
├── website/                    # 独立站点
└── deploy/                     # 部署配置
```

直接依赖以[逐包依赖表](docs/architecture/项目目录与模块依赖.md#生产包依赖)为准。`tg-backend` 引用 `tg-statistics`，`tg-analytics-cpu` 通过 `tg-statistics-cpu` 调用求解器。其余主路径如下。

`tidegraph / tg-server / tg-ffi` → `tg-distributed` → `tg-runtime` → `tg-analytics-{cpu,gpu}`、`tg-kernels-{cpu,gpu}` → `tg-backend` → `tg-model` → `tg-core`。GPU 分析可复用 GPU 构图的设备上下文。两组 kernels 只处理内存或显存数据，禁止访问文件、环境变量或网络。

算子分派与磁盘内存边界见 [ADR 0002](docs/adr/0002-operator-dispatch-and-memory.md)。分块核禁止调用整图导入。需要全量 CSR 的磁盘路径须声明限制、执行预算检查，并测试零预算下的执行行为。

### 2.1 目录与模块组织

- 同一功能的实现、私有类型、单元测试和专用资源放在同一模块边界内。跨包只暴露必要契约，禁止为整理目录增加包、反向依赖或空转发层。
- **Rust 多文件模块统一采用 `foo/mod.rs`，禁止 `foo.rs` 与同级 `foo/` 并存。** 新增子模块时在同一变更内迁移父入口。单文件叶子保留 `foo.rs`，不为单个文件新建一层目录。规则递归覆盖生产包、测试、示例、Python 的 Rust 绑定和独立评测工程。
- `lib.rs` 只声明模块、装配并导出公共接口。`main.rs` 只负责进程入口。`mod.rs` 负责声明、受控导出和必要的共享类型。算法、IO、协议编解码、工作区策略和大段测试放到具名文件。默认私有，按需使用 `pub(super)` 或 `pub(crate)`。
- Cargo 独立测试或示例扩成多文件时用 `tests/foo/main.rs` 或 `examples/foo/main.rs`，普通辅助模块仍用 `mod.rs`。显式挂载的目标同步修改清单。资源目录和 Go、Python、C++ 源码按各自语言组织，禁止用 `#[path]`、`include!` 或重复入口规避规则。
- 纯搬迁与行为变更分开。同步调整相对资源路径、测试发现、脚本和文档链接，验证导出、特性、测试列表和依赖方向。达到 1,000 物理行的手写源码进入[职责复核清单](docs/releases/0.6.0/大型文件拆分与验收.md#剩余大文件清单)，禁止靠挪入 `mod.rs` 或机械分段销项。
- 迁移期间只允许[基线](docs/releases/0.6.0/0.6.0阶段验收记录.md#目录与大文件基线)内尚未迁移的旧路径，新代码立即遵守。按 [D0 至 D5](docs/releases/0.6.0/分阶段重构计划.md#目录迁移与自动检查)逐批清零，不得扩大例外范围。

### 2.2 算子与工作区

- **先定语义，再选实现。** 固定算法、精度、采样量、图版本、加载模式和用户指定的设备及执行范围。相同语义的新核只添加实现、注册和测试。算子、算法和计算核不单独维护版本号。用类型签名、算法和布局匹配核，按后端注册代次管理实例。评测记录实际核名和被测提交。只在访问契约或计算行为确有差异时拆核，禁止按文件格式、驻留位置和设备机械复制实现。
- **算子自主决定申请时机和数量。** 优先借用切片。按算法需要在执行中通过任务 `Workspace` 申请、扩容、复用和归还前沿、队列、哈希表、批次和结果。可选优化允许分组申请同阶段的列。禁止要求每个算子预留最坏峰值或实现溢写。
- **估算只指导调度。** 可用估算选择实现、初始批量和并发度，禁止把计划峰值当成整次执行的硬额度。分配和容量登记走同一个工作区入口。不要按结果行数预留一份额度，再单独收集结果。迭代时复用当前列和下一列，结果连同实际容量转交。外部插件交回自有列时，用 `adopt_column` 校验行数并接管容量。显式限额、设备上限、输入完整性和所有权检查仍须执行。
- **生产算子统一通过工作区分配。** 禁止自行使用 `Vec::new`、`Vec::with_capacity`、`vec!`、`to_vec()`、直接 `collect()` 或原生队列、堆、哈希表等分配计算状态。使用 [工作区接口](docs/architecture/算子并发与内存管理.md#算子的分配接口)。标量、栈上定长数组和固定注册句柄可直接使用。按节点、边、线程、分区或在途批次累积的容量合并管理。传输与输出适配已有明确所有者时才允许固定列工厂，禁止用别名、复制或占位数组绕过管理。
- **容量内直接计算。** 已批准容量内不逐项更新共享预算。新增大块容量由运行时统一批准，必要时协调回收。计算核不查询全局余量、不改限额、不驱逐其他任务的数据。存储层保护活动借用，脏页写回成功后才释放。
- **一次分配，一个所有者。** 核算新旧缓冲同时存活的峰值。扩容失败保留有效数据，撤销未使用的新增额度。`clear()` 和回池保留的容量仍占额度。通过所有权移交结果与额度，禁止路由层、后端和 FFI 对同一缓冲重复申请。等待设备、在途传输和外借引用使用完毕后再归还。
- **压力下保持语义。** 可选预取失败即可跳过。必要申请失败时，在算法允许的位置缩窗、降低并发或使用已支持的等价溢写路径。重试必须有界，不能推进半轮状态、重复回调或发布部分结果。仍无法满足最小需求时返回类型化错误。详见[常态与压力下的执行规则](docs/architecture/算子并发与内存管理.md#常态与压力下的执行规则)。

### 2.3 避免过度设计

- 先写出当前调用方和删掉这层会发生的具体错误。可用一个函数、借用、枚举或成熟库解决的需求，直接采用最简单的做法。只有真实的可替换实现或必须隔离的安全、设备、进程边界才引入通用接口。
- 同一事实只维护一处。用类型化入口推导能力，从绑定计划读取算法和核名。禁止重复登记布局、试跑算子探测支持、为每个算子加版本号。图快照、注册代次、文件和网络协议只在各自需要的边界校验。
- 算子选择算法状态和申请时机，工作区管理容量与归还，存储层管理借用和换页。结果连同额度一起移交。运行时不得复制核内部的临时数组清单。默认路径不为可选诊断增加逐项计数、额外计算或全量传输。
- 删除没有调用方的占位实现、空转发、无效锁和兼容分支。简化时保留错误可诊断性、显式后端约束、数据完整性和资源释放测试。性能判断用可复现的对照，区分耗时、内存和传输量。见[架构精简决策](docs/releases/0.6.0/架构精简决策.md#避免过度设计)。

## 3. 跨语言命名规范

### 3.1 各层命名风格
- **Rust (`crates/`)**：模块/函数/变量 `snake_case`；结构体/枚举/`Trait` `PascalCase` 且**禁止堆叠 `TideGraph` 前缀**（直接使用 `Error`、`Result<T>`、`Graph`、`CsrGraph`、`FeatureSet`、`VectorSet`、`Engine`、`BuildOpts`）；常量 `UPPER_SNAKE_CASE`。
- **C-ABI (`include/tidegraph.h`)**：因 C99 无命名空间，函数统一前缀 `tg_`（如 `tg_import_csv`、`tg_graph_free`），类型统一前缀 `Tg`（如 `TgStatus`、`TgGraph`、`TgEngine`）。
- **Go SDK (`sdks/go/`)**：导出符号 `PascalCase`，长耗时方法首参数接收 `ctx context.Context`，资源句柄实现 `Close() error`。
- **Python SDK (`sdks/python/`)**：函数/变量 `snake_case`，类 `PascalCase`，公开符号必须在 `__init__.py` 的 `__all__` 中显式声明。

### 3.2 函数动词前缀与调度契约
- **零强制 `ctx` 与零手动 `to_gpu`**：单机模式禁止强制用户先创建 `Context` 或手动调用 `.to_gpu()` / `.to_cpu()`；`Graph` 内部维护类型擦除后端缓存并统一封装 `InMemory`（全内存）与 `DiskScanned`（磁盘分块按需换入）双形态，执行后端通过四级 `Engine`（单次调用参数 > `use_engine` 作用域 > `set_engine` 全局设置 > `TIDEGRAPH_ENGINE` 环境变量 > 默认 `Auto`）路由至已注册的 CPU、GPU 或分布式插件。
- `import_*` 读取已有图拓扑，文件和数据库入口统一使用 `mode=auto|full|lazy`。`auto` 根据资源和输入选择，`full` 要求全量常驻，`lazy` 按需读块。CSV 支持列名和独立节点表。内存边表与 CSR 直接构建常驻图。
- `export_*`：导出持久化图拓扑（`export_graphar`、`export_ipc`、`export_csv`）。
- `load_features_csv` 和 `load_features_parquet` 使用 `FeatureLoadOpts` 指定 `node_col`、`features_col`、`mode` 和资源上限。`lazy` 保留全局 IDF，按需读 Arrow IPC 特征块。`encode_features_slice` 和 `load_vectors` 接收内存数据。
- `build_*`：基于特征或稠密向量**通过算子计算生成新 `Graph`**（`build_jaccard`、`build_minhash`、`build_cosine_knn`）。
- 常规拓扑指标、点边查询与图挖掘算法直接作为 `Graph` / `FeatureSet` 对象方法暴露：
  - **常规属性与邻域子图**：`num_nodes`、`num_edges`、`is_directed`、`density`、`average_degree`、`max_degree`、`degree` / `in_degree` / `out_degree` / `weighted_degree`、`degrees`、`degree_histogram`、`neighbors`、`has_edge`、`edge_weight`、`subgraph`、`context_subgraph`、`causal_subgraph`、`induced_subgraph`、`filter_edges`、`transpose`；
  - **中心度与图挖掘算法**：`degree_centrality`、`eigenvector_centrality`、`katz_centrality`、`pagerank`、`ppr`、`implicit_ppr`、`hits`、`betweenness_centrality`、`closeness_centrality`、`harmonic_centrality`、`bfs`、`sssp`、`astar`、`wcc`、`scc`、`toposort`、`mst`、`articulation_points`、`bridges`、`leiden`、`louvain`、`lpa`、`k_core`、`triangles`、`clustering_coefficient`；单步指定引擎统一用 `engine=`（Python）或 `*_on(Engine)`（Rust）。
- `as_*`：**零拷贝借用或视图转换**，$O(1)$ 不复制底层大数组（如 `as_arrow_csr`、`as_indptr`）；`*_inplace`：原地修改预分配缓冲区或小顶堆。
- **算子内部硬件后缀**：内部具体后端函数必须带后缀，如 `*_cpu_simd`、`*_cpu_roaring`、`*_cpu_rayon`、`*_ooc_stream`、`*_gpu_cuda_ptx`、`*_gpu_wgpu`、`*_plugin_cugraph`、`*_plugin_hipgraph`、`*_plugin_graphblas`。

```rust
// ❌ 错误：非测试代码 unwrap、FFI 未捕获 panic、参数无物理单位、混用偏移数组名
#[no_mangle]
pub extern "C" fn build_graph(row_ptr: *const i64, chunk: u32) {
    let g = import_csr(row_ptr, chunk).unwrap();
}

// ✅ 正确：Rust 2024 #[unsafe(no_mangle)]、tg_ 前缀、catch_unwind 保护、统一稀疏数组命名、明确单位后缀
#[unsafe(no_mangle)]
pub extern "C" fn tg_scan_ipc(
    ipc_path: *const c_char,
    chunk_nodes: usize,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| { /* 安全转换为 TgStatus 错误码 */ })
}
```

### 3.3 固定领域变量名与物理单位后缀
- **稀疏矩阵/图数组统一命名**：全仓固定使用 `indptr`（行偏移，`i64/u64`，长度 $N+1$）、`indices`（列/邻居 ID，`u32`）、`weights`（权重）、`degrees`（节点度数）。禁止混用 `offsets / row_ptr` 或 `dsts / cols`。
- **物理量纲后缀**：所有速率、字节数、节点数、时长参数必须附带单位后缀，如 `_bps`（字节/秒）、`_bytes`、`_nodes`、`_ms`、`_sec`。

## 4. 质量门禁与注释要求

- **协作语言统一为英文。** 所有新 Git 提交的标题和正文、GitHub PR 与 Issue 的标题、正文和讨论均使用英文，包括评审意见、合并提交和压缩合并提交。使用自动生成的文案时，提交前检查语言。中英文文档和本地化内容按目标读者的语言编写。

- **提交前检查**：
  - 目录与依赖运行 `python scripts/test_check_architecture.py` 和 `python scripts/check_architecture.py`。目录规则接入前按[规范](docs/architecture/项目目录与模块依赖.md#目录组织规范)人工核对，接入后 CI 禁止新增违规，发布前必须全量通过。
  - Rust：`cargo fmt --check`、`cargo clippy --all-targets -- -D warnings`、`cargo test`，并确保 `include/tidegraph.h`、`sdks/go/internal/ffi/include/tidegraph.h` 与 `crates/ffi` 的导出逐符号同步（`python scripts/check_abi.py`）。
  - 契约与版本：全仓唯一版本源为根目录 `versions.toml`（统一管理 `core` 与 `sdks.python` / `sdks.go` / `sdks.cpp`，支持统一升版或单 SDK 独立升版），变更版本号通过 `python scripts/release.py bump ...` 或编辑后执行 `python scripts/release.py sync` 自动同步全仓配置、C 头文件与锁文件；提交前运行 `python scripts/check_versions.py` 与 `python scripts/check_abi.py`（头文件、`tg-ffi` 导出、Go 模块内的头文件副本三者一致），打标签走 `python scripts/release.py tag --apply --push`。
  - 依赖锁定：根 `Cargo.lock`、`sdks/python/Cargo.lock` 与 `benchmarks/Cargo.lock` 均需提交，CI 与发布构建一律带 `--locked`；改动依赖后先更新 lock 再提交，否则构建会直接失败。发布版本号变更后同样要刷新 `sdks/python/Cargo.lock`（其中的 path 依赖版本会跟着变）。
  - Go SDK：`go test -race ./...`；Python SDK：`ruff check`、`pyright`、`pytest`。
- **跨后端一致性测试（Parity Test）**：每次新增或修改计算核与图分析算子，必须在 `tests/parity/` 下用含超级大户节点的幂律合成数据，断言 CPU 轨、GPU 轨、单机内存、核外双缓冲与分布式后端输出结果一致。
- **工作区验收。** `python scripts/check_architecture.py` 检查生产算子的原始容器申请，新增入口同步添加正反例。 改动资源路径时按[算子开发者评测指南](docs/benchmarks/算子开发者评测指南.md#pr-验收清单)验证常驻快路径、并发竞争、受限执行、失败回滚与结果释放。分别报告 TG 持有量、实际进程峰值和端到端耗时。未测后端明确列出，微基准不能代替算子验收。
- **文档与注释文风（说人话）**：只写清楚**设计原因、输入输出与内存所有权约束、边界条件、定量收益（附测试环境条件）**。严禁出现过程稿留痕（如“此前”“已修正”“本次修改”）及空洞套话（如“赋能”“闭环”“抓手”“生态位”“值得注意的是”）。
