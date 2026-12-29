# ADR 0001：可插拔计算后端与分布式执行框架

- 历史设计，仅用于离线对照。0.6.0 执行[架构精简决策](../releases/0.6.0/架构精简决策.md)。
- 目标版本：0.4.0
- 涉及目录：`crates/`、`include/tidegraph.h`、`sdks/`、`AGENTS.md`

## 1. 为什么要重做

当前代码的后端分派与分布式通信存在三处结构硬伤：

1. **单向环（`Ring`）机制不适合通用分布式图计算**：现有 `flight_ring.rs` 与 `RingCluster` 把所有节点串成单向环，每轮传输串行绕 $P$ 跳（延迟 $O(P)$），单点变慢或断连即阻塞全环；它只能搬运特征分块做两两比对，无法表达迭代图算子（PageRank、WCC、BFS、SSSP、社区发现）所需的稀疏边界点定向同步与 $O(\log P)$ 全局收敛归约，且即使做特征构图也把所有分块绕全网传一遍，未能利用稀疏倒排分桶裁剪流量。
2. **单机硬件与分布式拓扑混在封闭枚举里**：`crates/runtime/src/engine.rs` 把 `Cpu`、`Gpu`、`GpuCuda`、`GpuWgpu` 和 `Ring(RingCluster)` 塞进同一个 `Engine` 枚举（Python SDK 还为此专门维护了 `str | RingCluster` 双轨拆分逻辑）。每加一种后端，都要同步改动 `Engine`、`graph_handle.rs` 和各语言 SDK。
3. **缺少统一能力声明与物理隔离**：`crates/runtime/src/graph_handle.rs`（2027 行）包含 16 处 `should_use_gpu` 分支和 29 处 `#[cfg(feature = "gpu")]`；`crates/analytics/src/plugins.rs` 里的外部 C 库加载在校验库文件存在后直接回落到 `compute_pagerank_cpu_rayon`，没有插件契约在编译期和路由层拦截未实现算子。

这套结构无法支撑后续两条核心路线：

- **CPU 与 GPU 物理拆离**：默认编译不拉入任何 GPU 依赖，开启 `gpu` 时作为独立插件挂载；
- **废弃单向环，改为可插拔分布式架构**：现阶段直接与 GraphScope 交互执行分布式图计算，后续在此插槽上接入自研的对等网格（Peer-to-Peer Mesh）分布式框架，且每台分布式 Worker 内部可自由调用本机的 CPU 或 GPU 计算插件。

## 2. 设计目标与边界

设计目标：

1. **CPU 与 GPU 代码和依赖彻底分离**：拆分为独立的 `*-cpu` 与 `*-gpu` crate。不启用 `gpu` feature 时，`wgpu` 与 `cudarc` 完全不进入 Cargo 依赖图，`crates/runtime` 中 `#[cfg(feature = "gpu")]` 归零。
2. **统一插件注册表（`BackendRegistry`）**：单机 CPU、单机 GPU、外部 C 动态库、GraphScope 桥接器、自研分布式引擎全部通过统一插件 trait 注册与查找，`Graph` 句柄不再写死任何具体后端分支。
3. **彻底移除 `Ring` 单向环与软件网速限制，分布式分两轨可插拔**：
   - 下线 `Engine::Ring`、`RingCluster`、`connect_ring`、`flight_ring.rs`、`rate_limiter.rs`（`TokenBucketLimiter` / `governor` / `max_net_bw_bps`）及各 SDK 中的 `RingCluster` 专用类型（零 C99 ABI 破坏）；
   - `tg-runtime` 借此一并卸掉 `arrow-flight`、`tonic`、`tokio`、`tokio-stream`、`futures`、`governor` 六个异步与限速依赖，回归纯同步 + Rayon 多核轻量化内核；
   - 外部集群插件轨：直接把图算子委托给外部分布式引擎（首期内置 GraphScope 插件，共享标准 `GraphAr` 存储与 `Fragment` 视图）；
   - 自研分布式框架底座（`tg-distributed`）：采用 **Coordinator + 对等 Worker 网格（Peer-to-Peer Mesh）**，靠分区裁剪（稀疏边界点交换、倒排词表分桶）在算法层面控制数据量，不再在应用层做令牌桶休眠限速；固化分区器（`Partitioner`）、点对点与集合通信层（`Transport`，保留字节与消息计数可观测指标）和分布式执行引擎（`DistributedEngine`）三套接口。
4. **保持算子 API 与 C99 ABI 稳定**：`g.pagerank()` / `g.pagerank_on(engine)` 调用方式不变，现有 72 个 C ABI 符号全部保留，仅增量追加按名称选后端与查询后端列表的函数。

不纳入0.4.0首轮范围的事项：

- 不重写现有 CPU 算子与 GPU 着色器的内部数值逻辑；
- 不改变单机默认 `"auto"` 无强制 `Context`、无手动 `.to_gpu()` 的用户体验。

## 3. Workspace 分层与单向依赖

```text
crates/
├── core/            # [tg-core] 错误类型、64B 对齐 Arrow CSR、CSV/GraphAr/IPC 底层读写、IDF 编码
├── model/           # [tg-model] GraphSchema (对齐 GraphAr)、Fragment、GraphView、BackendCache
├── backend/         # [tg-backend] KernelPlugin / AnalyticsPlugin 契约、BackendRegistry、四级路由与代价模型
├── kernels-cpu/     # [tg-kernels-cpu] 纯 CPU 构图核 (SIMD Jaccard、Roaring、MinHash、Cosine KNN、小顶堆)
├── analytics-cpu/   # [tg-analytics-cpu] 纯 CPU 25 个图分析算子，导出 LocalCpuPlugin
├── kernels-gpu/     # [tg-kernels-gpu] 纯 GPU 构图核 (wgpu WGSL + cudarc PTX；feature = "gpu")
├── analytics-gpu/   # [tg-analytics-gpu] 纯 GPU 分析算子 (仅含真实物理核的 7 个算子；feature = "gpu")
├── distributed/     # [tg-distributed] 对等网格分布式底座：Partitioner / Transport (P2P + AllReduce) / DistributedEngine 抽象 + InProc 实现
├── runtime/         # [tg-runtime] Graph / FeatureSet / VectorSet 句柄、核外双缓冲流编排、默认插件组装
├── server/          # [tg-server] tidegraphd 守护进程（挂载 tg-distributed 与本机已注册的 CPU/GPU 插件）
├── ffi/             # [tg-ffi] C99 ABI 导出
└── tidegraph/       # [tidegraph] Rust 顶层门面
```

单向依赖约束（由 `cargo tree` 在 CI 中校验）：

```text
tidegraph / tg-ffi / tg-server
  └─> tg-runtime
        ├─> tg-backend ──> tg-model ──> tg-core
        ├─> tg-kernels-cpu / tg-analytics-cpu ──> tg-backend
        ├─> tg-kernels-gpu / tg-analytics-gpu ──> tg-backend   (仅 feature = "gpu" 时连入)
        └─> tg-distributed ──> tg-backend
```

`tg-runtime` 只通过 `tg-backend` 的 trait 调用算子，仅在启动初始化函数 `ensure_builtin_backends()` 中按编译开关把内置插件注册进全局表。

## 4. 数据模型与类型擦除缓存（`tg-model`）

### 4.1 对齐 GraphScope / GraphAr 的 `GraphSchema` 与 `Fragment`

为了让同一份图数据既能喂给本地 CPU/GPU，又能零转换交给 GraphScope 或后续自研分布式框架，`tg-model` 引入两个结构：

- **`GraphSchema`**：记录 `vertex_label`、`edge_label`、有向性、节点 ID 类型与属性列描述。`export_graphar` 同步写出标准 GraphAr `.vertex.yml` 与 `.edge.yml` 描述文件，使 `graphscope.load_from()` 可直接读取分块 Parquet 目录。CSV 导入新增 `vertex_label` / `edge_label` 可选字段，保留 `src_col` / `dst_col` / `weight_col` / `node_col` 原名兼容。
- **`Fragment`**：统一表达单机整图与分布式图分区：
  - `fragment_id: u32`、`num_fragments: u32`
  - `inner_nodes: Range<u32>`（本分区主节点本地编号区间）
  - `outer_gids: Arc<[u64]>`（边界镜像节点对应的全局 ID；单机图 `num_fragments == 1` 且该切片为空，零额外开销）
  - `csr: Arc<CsrGraph>`（出边 CSR，按需惰性构建入边逆 CSR）

### 4.2 类型擦除的 `BackendCache`

现代码在 `Graph` 上硬编码了 `#[cfg(feature = "gpu")]` 显存缓存槽。新模型在 `Graph` 内部改为持有一个按 `std::any::TypeId` 索引的线程安全 `BackendCache`：

```rust
pub struct BackendCache(RwLock<HashMap<TypeId, Arc<dyn Any + Send + Sync>>>);

impl BackendCache {
    pub fn get_or_try_init<T, F>(&self, init: F) -> Result<Arc<T>>
    where
        T: Send + Sync + 'static,
        F: FnOnce() -> Result<T>;
    pub fn clear(&self);
}
```

收益有三点：

1. `tg-runtime` 不再感知任何 GPU 结构体；
2. `wgpu` 插件缓存 `WgpuCsrBuffers`、`cuda` 插件缓存 `CudaCsrBuffers`、Python `GraphScope` 插件缓存远端 Vineyard 中已投影的图句柄，连续跑多个算子均零重复传输；
3. `Graph` 析构或调用 `g.clear_cache()` 时，所有后端的设备缓存与远端会话引用同步释放。

## 5. 可插拔计算后端契约（`tg-backend`）

### 5.1 能力声明与插件 Trait

算子拆为**构图核（`KernelPlugin`）**与**图分析（`AnalyticsPlugin`）**两套正交 trait，后端按自身能力实现其中之一或全部：

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendTier {
    LocalCpu,
    LocalGpu,
    ExternalPlugin,
    Distributed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackingKind {
    InMemory,
    DiskScanned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    Full,
    Partial(&'static str),
    None(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnalyticsOp {
    DegreeCentrality, EigenvectorCentrality, KatzCentrality,
    PageRank, Ppr, ImplicitPpr, Hits,
    BetweennessCentrality, ClosenessCentrality, HarmonicCentrality,
    Bfs, Sssp, Astar, Wcc, Scc, Toposort, Mst,
    ArticulationPoints, Bridges, Leiden, Louvain, Lpa,
    KCore, Triangles, ClusteringCoefficient,
}

pub trait AnalyticsPlugin: Send + Sync + 'static {
    fn name(&self) -> &str;
    fn tier(&self) -> BackendTier;
    /// 运行时探测硬件、驱动或集群会话是否就绪；不可用时返回具体原因。
    fn check_available(&self) -> std::result::Result<(), String>;
    /// 唯一能力事实表：声明在指定存储形态下是否支持该算子。
    fn supports(&self, op: AnalyticsOp, backing: BackingKind) -> Support;

    fn pagerank(&self, g: &GraphView<'_>, req: &PageRankReq) -> Result<PageRankResult> {
        let _ = (g, req);
        Err(unsupported_op(self.name(), AnalyticsOp::PageRank))
    }
    // 其余 24 个算子同样提供默认实现，统一返回 Error::BackendUnsupported
}

pub trait KernelPlugin: Send + Sync + 'static {
    fn name(&self) -> &str;
    fn tier(&self) -> BackendTier;
    fn check_available(&self) -> std::result::Result<(), String>;
    fn supports_kernel(&self, op: KernelOp) -> Support;

    fn jaccard_tile(&self, req: &JaccardTileReq<'_>, heaps: &mut TopKHeapBatch) -> Result<()> {
        let _ = (req, heaps);
        Err(unsupported_kernel(self.name(), KernelOp::Jaccard))
    }
    fn minhash_tile(&self, req: &MinHashTileReq<'_>, heaps: &mut TopKHeapBatch) -> Result<()> { /* 默认报错 */ }
    fn cosine_knn_tile(&self, req: &CosineTileReq<'_>, heaps: &mut TopKHeapBatch) -> Result<()> { /* 默认报错 */ }
}
```

这条设计在代码层面锁死两条红线：

- 后端没实现的算子自动继承默认方法并返回 `Error::BackendUnsupported`，不可能再写出“函数名叫 GPU、函数体调 CPU”的假实现；
- 删除现 `crates/analytics/src/plugins.rs` 中的 `cugraph / hipgraph / graphblas` CPU 回落桩代码，外部 C 库后续通过真实绑定或外部动态插件库 `register_analytics_plugin` 独立接入。

### 5.2 开放式 `Engine` 选择器与注册表路由

`Engine` 从封闭硬件列表改为开放式选择器（保留旧枚举构造器与字符串解析兼容）：

```rust
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Engine {
    #[default]
    Auto,
    Cpu,
    CpuSimd,
    CpuRoaring,
    Gpu,                        // 虚拟组：按 cuda -> wgpu 顺序挑选物理可用 GPU 插件
    GpuCuda,
    GpuWgpu,
    Named(Arc<str>),            // 任意已注册插件名，如 "graphscope"、"distributed"、"cugraph"
}
```

四级优先级保持不变：`单次传参 > use_engine > set_engine > TIDEGRAPH_ENGINE > Auto`。

`BackendRegistry::resolve_analytics(engine, op, view)` 的路由规则：

| 请求的 `Engine` | 路由行为 |
| --- | --- |
| `Auto` | **仅在单机后端（`LocalCpu` / `LocalGpu`）之间按代价模型选择**，绝不自动把本地数据发往远程分布式集群；只有 `Auto` 允许在 GPU 不支持或规模过小时回落 `LocalCpu` |
| `Cpu` / `CpuSimd` / `CpuRoaring` | 锁定 `LocalCpuPlugin`，全程不触发任何 GPU 探测或分布式连接 |
| `Gpu` / `GpuCuda` / `GpuWgpu` | 锁定物理 GPU 插件（剔除 `WARP` / `llvmpipe` 等 `DeviceType::Cpu` 软光栅）；未编译、无物理卡报 `BackendNotAvailable`，`supports() == None` 报 `BackendUnsupported` |
| `Named(name)`（如 `"graphscope"`、`"distributed"`） | 在注册表中按名查找插件；未注册或会话未就绪报 `BackendNotAvailable`，算子不支持报 `BackendUnsupported`，**严禁回落单机 CPU** |

## 6. 分布式双轨插件设计

分布式层同时服务两个阶段：现在直接连通 GraphScope，后面接入自研分布式引擎。两者在 `BackendRegistry` 中地位平等，都是 `BackendTier::Distributed` 插件。

```mermaid
flowchart LR
    Graph["统一 Graph 句柄<br/>(InMemory Fragment / DiskScanned GraphAr)"] --> Router["tg-backend<br/>BackendRegistry 路由"]
    Router -->|"engine = cpu"| Cpu["tg-analytics-cpu / tg-kernels-cpu"]
    Router -->|"engine = gpu / cuda / wgpu"| Gpu["tg-analytics-gpu / tg-kernels-gpu"]
    Router -->|"engine = graphscope"| GS["GraphScope 插件<br/>(Python AnalyticsPlugin 桥 + GraphAr 直读)"]
    Router -->|"engine = distributed"| Dist["tg-distributed 自研分布式框架<br/>(Partitioner + P2P Transport + Worker 本地 CPU/GPU)"]
```

### 6.1 轨道一：直接与 GraphScope 交互（Python 插件桥）

GraphScope 的稳定控制面是 Python `graphscope.Session`，底层引擎运行在 Vineyard 共享内存与容器/K8s 进程中，不提供跨平台 C/Rust 原生客户端 ABI。强行在 Rust 里直连其内部私有 gRPC 协议既脆弱又无法在无 Docker 环境单测。

采用 **“Rust 注册表宿主桥 + Python 原生插件”** 接入：

1. **宿主语言插件桥**：[Python 插件桥](../../sdks/python/rust/plugin_bridge.rs)将宿主对象适配到 `tg_backend::AnalyticsPlugin`。0.6.0 使用 `owner = tg.register_backend(name, handler)` 和 `tg.unregister_backend(owner)`。Python 插件注册后直接进入 Rust 全局 `BackendRegistry`，与内置后端共享同一套 `use_engine` / `set_engine` / `TIDEGRAPH_ENGINE` 和 `supports()` 校验。
2. **数据零脚本交接**：
   - `DiskScanned` 图：直接把标准化的 GraphAr 目录路径或对象存储 URI 传给 GraphScope `sess.load_from()`，由 GraphScope 各 Worker 并行读取 Parquet 分块，不经 Python 主进程搬运边数组；
   - `InMemory` 图：通过 `Graph.csr_buffers()` / Arrow 导出喂给 `sess.g()`，并将投影后的 GraphScope 简图句柄存入 `Graph` 的 `BackendCache`，同一张图跑多个算子只加载投影一次。
3. **节点编号对齐**：GraphScope 计算完成后，插件按 TideGraph 的 `0..N` 内部字典顺序重排结果向量返回，保证与 `engine="cpu"` 的输出索引逐点对齐。
4. **跨语言边界提示**：在未挂载 Python 桥的纯 Rust / Go / C++ 进程中请求 `Engine::named("graphscope")` 时，注册表返回明确的 `BackendNotAvailable("backend 'graphscope' requires the Python GraphScope bridge (tidegraph.backends.register_graphscope)")`。

Python 侧调用方式：

```python
import graphscope
import tidegraph as tg
from tidegraph.backends.graphscope import register_graphscope

sess = graphscope.session(num_workers=4)          # 或 addr="gs-cluster:50051"
register_graphscope(sess, name="graphscope")      # 注册进 Rust BackendRegistry

# 此例使用当前 SDK。采用带 mode 的目标接口时，要求全量载入可显式指定 mode="full"。
g = tg.import_csv("edges.csv", src_col="src", dst_col="dst", directed=False)
pr = g.pagerank(engine="graphscope")
comp = g.wcc(engine="graphscope")
```

### 6.2 轨道二：超轻量单进程自研分布式底座（`tg-distributed`）

GraphScope 适合已有容器集群的场景，但依赖 Linux、Docker 与 Vineyard 守护进程。`tg-distributed` 走完全互补的**单文件、单进程直启、零外部组件**路线（类似 DuckDB / NATS 的交付形态）：

1. **一台机器只起一个无状态对等进程（零 Master / 零 ZooKeeper / 零 Docker）**：
   - 每台机器只需运行一条命令启动单个对等 Worker 进程（同一套逻辑同时提供独立二进制 `tidegraphd --listen 0.0.0.0:7687` 与 Python 内置入口 `python -m tidegraph worker --listen 0.0.0.0:7687`）；
   - **单进程吃满整机硬件**：不在单机拆一堆子进程，进程内直接交由 `rayon` 线程池跑满多核 CPU 或调用本机 `LocalGpuPlugin`，共享同一份进程内 `CsrGraph` 内存，消除同机进程间拷贝；
   - **按作业临时组网**：客户端调用 `tg.connect_cluster(["10.0.0.1:7687", "10.0.0.2:7687"])` 提交任务时，把节点列表随作业头下发，列表首节点（Rank 0）自动兼任该次作业的轻量协调者，各 Worker 建立点对点网格连接，算完即释放该次作业内存。
2. **统一标准网络协议（单端口同源 `TideGraphService` gRPC + `Apache Arrow Flight` `DoExchange`）**：
   - 默认构建（`cargo build -p tidegraph`）保持 100% 纯同步 CPU 零网络依赖；开启分布式与远程服务（`tidegraphd` / `--features flight`）后，不再维护私有定长 TCP 二进制协议，统一基于同一套 `tonic` HTTP/2 运行时在单一端口同时承载强类型 `TideGraphService`（`tidegraph.proto`）与标准 `Apache Arrow Flight`（`FlightService::do_exchange` 持久双向二进制流）；
   - Worker 间通过 `PeerConnectionPool` 保持打开的 `DoExchange` 长连接双向流直接交换连续数值数组与 Arrow 列缓冲，零每轮超步建连开销、零 JSON 序列化。
3. **双路径数据加载（小图免共享盘、大图免主节点中转）**：
   - **主节点直推分片（Scatter）**：几千万至上亿边的中小图无需配置 NFS 或对象存储，客户端切好 `Fragment` 后通过并行 TCP 流直接推入各 Worker 内存开算；
   - **各节点并行直读（Shared / Local GraphAr）**：百亿边大图由协调者只下发几百字节的分块区间指令，各 Worker 按自身 `rank` 直接从本地盘或共享存储并行读取对应的 `GraphAr` Parquet 分块。
4. **三层核心接口（`Partitioner` + `Transport` + `DistributedEngine`）**：
   - **`Partitioner`**：将图或特征集切分为 $P$ 个 `Fragment` 并生成稀疏边界路由表（无跨界边的两个 Worker 之间 0 消息）；首期内置 `RangePartitioner`，预留 `HashPartitioner` 与面向幂律超级大户的 `VertexCut2DPartitioner`。
   - **`Transport`（不限速、强可观测）**：点对点定向交换 + $O(\log P)$ 树形归约，显式声明流量模型并暴露真实收发字节计数：
   ```rust
   pub struct TrafficModel {
       pub topology: &'static str,           // 例："p2p-sparse-boundary"、"tree-allreduce"、"term-bucket-shuffle"
       pub messages_per_round: &'static str, // 例："<= deg_partition(P) (仅活跃邻接分区对)"、"2*log2(P)"
       pub bytes_complexity: &'static str,   // 例："O(|V_outer|)"，标明与节点数/边界数的量级关系
   }

   #[derive(Debug, Default, Clone, Copy)]
   pub struct TransportStats {
       pub tx_bytes: u64,
       pub rx_bytes: u64,
       pub messages_sent: u64,
   }

   pub trait Transport: Send + Sync + 'static {
       fn scheme(&self) -> &'static str;     // "inproc" | "flight" | "shm"
       fn rank(&self) -> usize;
       fn world_size(&self) -> usize;
       fn traffic_model(&self) -> TrafficModel;
       fn stats(&self) -> TransportStats;

       /// 定向点对点交换稀疏边界消息（仅发往有跨界边的目标 Worker，不绕环、不限速）
       fn exchange_batches(
           &self,
           step_tag: u32,
           outbound: &[(usize, RecordBatch)],
       ) -> Result<Vec<(usize, RecordBatch)>>;

       /// O(log P) 全局标量/向量归约（用于误差收敛判定、全图归一化项与度数统计）
       fn all_reduce_f64(&self, local: &[f64], op: ReduceOp) -> Result<Vec<f64>>;
       fn barrier(&self) -> Result<()>;
   }
   ```
   - **`DistributedEngine`**：覆盖迭代图分析（`peval` 局部初算 + `inc_eval` 稀疏边界增量同步 + `CheckpointManifest` 轮次快照）与高维相似构图（特征词表 ID 分桶路由 / 向量分块对等拉取），每个 Worker 节点内部直接复用本机注册的 `LocalCpuPlugin` 或 `LocalGpuPlugin`。

## 7. C99 ABI 与多语言 SDK 兼容策略

现有 `include/tidegraph.h` 的 72 个函数签名与 `TgEngine` 枚举值原样保留。增量补充 3 个管理函数（总符号数变为 75，`scripts/check_abi.py` 同步校验）：

```c
/* 按已注册插件名称设置全局默认引擎（支持 "auto"、"cpu"、"cuda"、"wgpu"、"distributed" 及自定义插件名） */
TgStatus tg_set_engine_name(const char* engine_name);

/* 返回当前线程生效的引擎名称（只读静态或线程局部缓冲） */
const char* tg_current_engine_name(void);

/* 以 JSON 返回当前已注册后端列表、硬件就绪状态与支持的算子集合（由 tg_string_free 释放） */
TgStatus tg_list_backends_json(char** out_json);
```

C、C++ 与 Go 调用者在调用 `tg_set_engine_name("distributed")` 后，对现有全部算子传入 `TG_ENGINE_DEFAULT`（`-1`）即可路由到新注册的插件后端，无需为每个新后端复制一套 C 函数。

## 8. 分阶段落地计划

每个阶段均可独立编译、测试、合并与回滚；任一阶段门禁未过不进入下一阶段。

### 阶段 0：模型与插件注册表骨架（不改现有执行路径）

- 新增 `crates/model`（`GraphSchema`、`Fragment`、`GraphView`、`BackendCache`）与 `crates/backend`（`AnalyticsPlugin`、`KernelPlugin`、`BackendRegistry`、开放式 `Engine`、`CostModel`）。
- 验收：`cargo test --workspace --locked` 全绿；`cargo tree` 确认未引入新第三方依赖。

### 阶段 1：拆分 CPU / GPU Crate、移除 `Ring` 与限速器并切流至 `BackendRegistry`

- 拆出 `tg-kernels-cpu`、`tg-analytics-cpu`（实现 `LocalCpuPlugin`），启动时默认注册；
- 拆出 `tg-kernels-gpu`、`tg-analytics-gpu`（实现 `LocalGpuPlugin`，仅包含 7 个真实物理 GPU 分析算子与 GPU 构图核，受 `feature = "gpu"` 门控）；
- 移除 `Engine::Ring`、`RingCluster`、`connect_ring`、`flight_ring.rs`、`rate_limiter.rs`（`TokenBucketLimiter` / `governor`）以及 Python / Go SDK 里的 `RingCluster` 特判代码；从 `tg-runtime` 移除 `arrow-flight`、`tonic`、`tokio`、`tokio-stream`、`futures`、`governor` 依赖；
- 删除 `crates/analytics/src/plugins.rs` 中的 CPU 回落假桩；
- `crates/runtime/src/graph_handle.rs` 全部算子改为经 `BackendRegistry` 路由，移除 `runtime` 内所有 `#[cfg(feature = "gpu")]`；
- C ABI（保留全部 72 个既有符号不变）与三套 SDK 补齐 `set_engine_name` / `list_backends`。
- 验收：
  - 默认 `cargo tree -p tidegraph` 不含 `wgpu`、`cudarc`、`tokio`、`tonic`、`arrow-flight`、`governor`；
  - `crates/runtime` 中 `#[cfg(feature = "gpu")]` 数量为 `0`；
  - 全部 25 个算子在无 GPU 或不支持时的显式 `Engine::Gpu` fail-fast 测试全绿；
  - 幂律图 parity 测试全绿，CPU 基准耗时波动 `< 3%`。

### 阶段 2：GraphAr 标准对齐与 Python `GraphScope` 可插拔后端

- `export_graphar` / `import_graphar` 读写标准 GraphAr `.vertex.yml` / `.edge.yml` 元数据；
- `sdks/python` 实现 `PyAnalyticsPluginBridge`（`tg.register_backend`）与 `tidegraph.backends.graphscope`；
- 在 WSL2 / Linux 环境下用 `benchmarks/head_to_head` 数据集跑通 `TideGraph <-> GraphScope` 互操作与精度比对（PageRank `L∞ < 1e-5`，WCC / BFS / Triangles 一致）。

### 阶段 3：`tg-distributed` 对等网格底座与自研分布式原型

- 新增 `crates/distributed`，落地 `Partitioner`、`Transport`（对等点对点 `exchange_batches` + `all_reduce_f64` + `InProcTransport`）和 `DistributedEngine` trait，`tidegraphd` 切换为挂载 `tg-distributed` 的通用 Worker 守护进程；
- 基于 `InProcTransport` 实现首个自研分布式 PIE/BSP 原型算子（PageRank + WCC），在 CI 单机 4 虚拟 Worker 上断言与单机 CPU 结果 `L∞ < 1e-6`、仅存在跨界邻接分区间的稀疏点对点消息且支持 `CheckpointManifest` 断点恢复。

## 9. 永久不变量（门禁）

1. 默认 `cargo build` 零 GPU 依赖，无显卡机器零驱动报错。
2. 任何显式指定的后端（含 `"gpu"`、`"cuda"`、`"wgpu"`、`"graphscope"`、`"distributed"`）不可用或不支持当前算子时，立即返回 `BackendNotAvailable` / `BackendUnsupported`，严禁静默降级至单机 CPU。
3. `Engine::Auto` 只在单机 `LocalCpu` 与 `LocalGpu` 间按代价模型路由，永不自动触发跨机传输。
4. 所有跨机 `Transport` 不做应用层人为网速限制，必须通过算法分区裁剪（稀疏边界交换 / 词表分桶）避免冗余全网广播，并在 `TrafficModel` 与 `TransportStats` 中公开流量复杂度和实际收发字节计数。
5. `python scripts/check_versions.py` 与 `python scripts/check_abi.py` 在每个阶段均须通过，根 `Cargo.lock` 与 `sdks/python/Cargo.lock` 保持锁定同步。
