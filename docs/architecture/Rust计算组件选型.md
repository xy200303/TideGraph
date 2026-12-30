# Rust 计算组件选型与 TG 实现边界

[整体架构](../README.md) · [图存储与计算执行工作区](图存储与计算执行工作区.md) · [实测与复测方法](../benchmarks/Rust计算组件实测.md) · [0.6.0 实施和验收](../releases/0.6.0/分阶段重构计划.md#rust-计算组件的实施与验收)

**优先使用标准库和仓库已有依赖。TG 负责图语义、算法专属状态和跨阶段资源约束。** 例如，Rust 的数组负责保存节点编号，TG 决定哪些编号属于本层、何时允许读取下一层、哪些更新需要发给其他分区。计算核直接借用具体类型或切片，后端与布局选择留在准备阶段。

| 决策 | 适用范围 | 进入生产的条件 |
| --- | --- | --- |
| 直接复用 | 标准库、Rayon、Roaring、pulp、Arrow 系列、Bytes、Tokio、tonic、ArcSwap、lru | 沿用适用场景和可选特性，核对数据布局、错误与释放责任。通用组件不在 TG 另写一份 |
| 先做等价替换对照 | `FixedBitSet` 与自写的 `BitVisitMap`，`petgraph` 的 `UnionFind<u32>` 与 MST 并查集 | 独立参考、错误边界、峰值、代表性负载和依赖检查均通过。性能相近时优先保留维护成本更低的一份实现 |
| TG 实现 | 图快照与增量发布、算法状态、预算账本、任务编排、分区消息组合及恢复 | 通过 W、U 专项。自研底层实现必须说明现有库缺失的能力或提供可复现的性能收益 |
| 暂缓 | 新增通用位向量库、全局对象池、整套 SQL 执行引擎 | 先证明已有方案无法满足明确需求，再比较新增依赖、运行成本及维护成本 |

## 1. 组件分工

| 组件 | 首选复用 | TG 保留的职责 |
| --- | --- | --- |
| Flight 构图候选 | Rust 的 `Arc` 保持借用，`VecDeque` 维护可回收块，`bytemuck` 批量读写数值列 | [作业块目录](../../crates/core/src/workspace/blocks/mod.rs)保证唯一副本成功写出后才释放，校验后再借出。无内存压力时无需额外的磁盘缓存。见[进程峰值与代价](../releases/0.6.0/0.6.0阶段验收记录.md#flight-候选换盘与进程峰值) |
| 已解码只读图块 | [lru](https://docs.rs/lru/0.19.2/lru/struct.LruCache.html) 提供键查找与淘汰顺序，`Arc` 保护借用中的只读块 | [ChunkWindow](../../crates/core/src/catalog/window.rs) 按任务和图隔离键，读取并校验 IPC 或 GraphAr，空闲容量不足时只保留当前解码窗口 |
| 可修改的顶点距离 | 标准库切片、文件与定位读写 | [VertexPages](../../crates/core/src/workspace/mod.rs) 管理唯一副本，写回失败保留原页。输出借用到回调返回，按任务清理 |
| 稀疏 Frontier | 工作区内部使用 [Rust Vec](https://doc.rust-lang.org/std/vec/struct.Vec.html) 存当前层和下一层的 u32 ID。清空后容量保留，交换两个缓冲即可。真正的 FIFO 才需要 VecDeque | 节点 ID 域、去重时机、层边界、磁盘行分组、前驱并列与输出顺序。稀疏 Push 可直接遍历队列 |
| 密集 Frontier 和 visited | [FixedBitSet](https://docs.rs/fixedbitset/latest/fixedbitset/struct.FixedBitSet.html) 作为固定域的紧凑掩码候选。[petgraph VisitMap](https://docs.rs/petgraph/latest/petgraph/visit/trait.VisitMap.html) 已为它实现访问标记接口 | 已访问、当前层、下一层语义分开。检查局部 ID 和尾位，准备阶段预留容量。固定域插入越界会 panic。并行写需按字分区或局部归并 |
| 压缩集合 | [roaring](https://github.com/RoaringBitmap/roaring-rs) 用于跨请求复用的过滤集合、增量触及点和已有可移植序列化 | 保留 TG 已有的格式契约。频繁重建、随机查询、批量交并是不同负载，单独评测 |
| VertexState | `WorkspaceBuffer<T>`、切片与双缓冲。只读列和交付可用 [Arrow ScalarBuffer](https://docs.rs/arrow-buffer/latest/arrow_buffer/buffer/struct.ScalarBuffer.html)。[petgraph UnionFind](https://docs.rs/petgraph/0.8.3/petgraph/unionfind/struct.UnionFind.html) 用作稠密 ID 并查集候选 | BFS 距离和不可达值、SSSP 松弛、WCC 标签、PageRank 同步与精度、MST 确定性并列和分区边界。不可把共享的只读列直接改成可写状态 |
| ScratchBuffer | 复用工作区提供的连续数组、定长切片和 [Rayon 任务初始化](https://docs.rs/rayon/1.12.0/rayon/iter/trait.ParallelIterator.html#method.for_each_init)。沿用 TG 的 TopKHeapWorkspace、SnapshotRowScratch 和 BrandesThreadWorkspace | 在已预留的独占槽上执行，按行重置逻辑长度。按字节限制并发槽数。逐边循环禁止新建容器。保留融合求交、阈值筛选和 Top-K 语义 |
| EdgeBatch、MessageBatch | [Arrow RecordBatch](https://docs.rs/arrow-array/latest/arrow_array/struct.RecordBatch.html)、[Flight 编码](https://docs.rs/arrow-flight/latest/arrow_flight/encode/struct.FlightDataEncoderBuilder.html)、[Flight 解码](https://docs.rs/arrow-flight/latest/arrow_flight/decode/struct.FlightRecordBatchStream.html)、[Bytes](https://docs.rs/bytes/latest/bytes/struct.Bytes.html) | 把逻辑字段和传输分开。入口保留节点域、孤立点和边身份。按目的分区定义槽位、批号、超步、重试和归约。CPU 核只处理类型化切片，输出边界再适配 Arrow |
| 资源管理 | 同步本机复用现有有界通道。异步服务复用 [Tokio 有界队列](https://docs.rs/tokio/latest/tokio/sync/mpsc/fn.channel.html)和[信号量](https://docs.rs/tokio/latest/tokio/sync/struct.Semaphore.html)。借鉴 [DataFusion MemoryReservation](https://docs.rs/datafusion-execution/latest/datafusion_execution/memory_pool/struct.MemoryReservation.html) 按字节申请并随持有者释放的设计 | TG 自行维护主存、每块 GPU、临时盘、在途和外借结果账本。共享物理分配计一次，池内空闲容量仍计费。多资源申请统一核准或全部回滚，避免持有部分额度等待其余资源 |
| 快照发布 | 已用 [ArcSwap](https://docs.rs/arc-swap/latest/arc_swap/) 发布不可变引用。只读索引绑定版本 | 发布时校验父版本、重边、映射和完整性，处理压实冲突、持久化及旧读者生命周期。算法状态永不写入图缓存 |
| CPU 并行与 SIMD | 复用 Rayon 的任务调度和 [pulp](https://docs.rs/pulp/latest/pulp/) 的向量化能力。参照[余弦计算核](../../crates/kernels-cpu/src/cosine_knn.rs) | TG 按边量拆任务，在核内融合阈值、求交和 Top-K，处理尾段、归约次序与数值精度。GPU 仍按特性和设备单独注册 |

**复用现成算法的边界。** 对常驻小图可直接验证 [petgraph BFS](https://docs.rs/petgraph/0.8.3/petgraph/visit/struct.Bfs.html) 和 [rustworkx-core](https://docs.rs/rustworkx-core/latest/rustworkx_core/) 等泛型算法。TG 有 CSR 适配器，可避免再建一张指针图。rustworkx-core 仅用于[独立评测工程](../../benchmarks/Cargo.toml)的开发对照。只有方向、自环、重边、精度、确定性、预算和实际执行方式都符合契约才注册为产品实现。遍历 API 不能直接提供 TG 的磁盘按行读块、GPU 设备约束和分布式收敛协议。

### 为什么选择同步 LRU

IPC 和 GraphAr 保留只读图块的原件。TG 通过 `lru` 管理块号，按 CSR 容器和数组容量累计字节。缓存先申请额度，再淘汰旧块和插入新块。缩容直接在调用线程上完成。已借用行由必要窗口持有，其他任务回收缓存不会使行失效。参阅[两轮策略对照](../releases/0.6.0/0.6.0阶段验收记录.md#同步块缓存的选型)。命中可避免重读和解码，未命中可重新访问原件。再加一个磁盘缓存层会引入另一份副本及其写入和清理成本。只读缓存的淘汰无需等待写盘。BFS 距离、PageRank 累加页等可写状态需由作业持有，换出时必须先完成写入并校验，失败则不能丢弃唯一副本。

[实测对照](../releases/0.6.0/0.6.0阶段验收记录.md#只读缓存实测)包含循环读取和单次顺序读取。已知会回读时可以从首块开始缓存，例如[磁盘子图投影](../../crates/core/src/catalog/induced.rs)按将访问的块数估计两遍读取能否复用。只扫描一次时保留活动窗口，避免维护没有命中的缓存。缓存容量按需增长，可供其他作业回收。默认 80% 水位作用于共享额度，加载和计算没有固定比例。

## 2. 从现有实现迁移

| 位置 | 发现与建议 | 通过条件 |
| --- | --- | --- |
| [访问位图](../../crates/core/src/petgraph_adapter.rs#L19) · W3 | TG 已有 `BitVisitMap`，底层是 `Vec<u64>`，写入可自动扩容。固定快照的局部节点域已知，可将内部实现改成 FixedBitSet，或在性能不合适时复用现有一份位图 | 验证 0、1、63、64、65 节点、重置、反复访问、撤销和非法 ID。旧自动扩容与固定容量语义有差别。不要把累计 visited 当作某一层的 frontier |
| [常驻](../../crates/analytics-cpu/src/bfs/direction.rs)与[磁盘 BFS](../../crates/analytics-cpu/src/bfs/mod.rs) · W3 | 常驻图用可复用队列。稠密层借用稳定距离，Rayon 按 64 个节点一组生成命中位图，完成整层后再写下一层。队列超预算时复用有序前沿。磁盘窗口按需复用只读块 | 无向 Pull 直接使用 CSR。有向 Pull 仅在共享 CSC 与掩码同时放得下时启用。检查尾字、孤立节点、窄预算与宽层的全部距离 |
| [MST 并查集](../../crates/analytics-cpu/src/combinatorial/mst.rs) · S4、W4 | TG 的并查集和 petgraph 的 `UnionFind<u32>` 都用父节点列与 u8 秩。候选替换时选带路径压缩的可变查询，先检查端点范围 | 常驻 Kruskal 与磁盘 Borůvka 分别核对同权边、重边、非连通图、总权和规范化边集。内部代表元可不同，禁止依赖其特定编号。并查集性能待测 |
| [Brandes](../../crates/analytics-cpu/src/centrality/mod.rs#L120) 与[多源遍历](../../crates/analytics-cpu/src/centrality/mod.rs#L273) · W1、W4 | `fold` 初始化 Brandes 状态，另有 `for_each_init` 创建距离数组和队列。大工作区应预建固定数量的独占槽，每槽顺序处理一批源点或获取下一个任务，临时数组不跨槽共享 | 固定并发槽数后持续增加源点，重型缓冲的新增分配次数不随任务数增长。测量同时存活字节峰值，禁止把累计初始化次数当成并发数 |
| [命令与出站队列](../../crates/distributed/src/protocol/flight/client/mod.rs)、[服务端接收](../../crates/distributed/src/protocol/flight/exchange.rs)、[远程 Pull](../../crates/distributed/src/ops/rank/worker/mod.rs) 与[分布式 BFS](../../crates/distributed/src/cluster/mod.rs) · W5、U4 至 U6 | 客户端每条流使用两个容量各为 1 的[有界队列](https://docs.rs/tokio/latest/tokio/sync/mpsc/fn.channel.html)，请求与返回值移交 `Bytes`。PageRank 等四项迭代在 Worker 复用两代分数，镜像列通过 Arrow IPC 按需读取。HITS 使用两套槽位表，额外保存一列用于比较同类分数。BFS 每轮分组。[多流共享在途预算](../../crates/distributed/src/protocol/payload.rs)，分片与分数在编码前申请，取消也要等待借用结束。复用分区状态，减少往返 | 暂停接收、断开、重试时队列有界且无泄漏。核对各轮消息、有效字节、编码与重试。Pull PageRank 保留本地分数，仅交换约定的镜像分数与归约标量。BFS 按层去重，SSSP 按适用规则取最短候选 |

[Flight DoExchange](https://arrow.apache.org/docs/format/Flight.html) 提供双向传输。发送较大的数组要拆批，RecordBatch 同批列长度相同，CSR 的 indptr 与 indices 可以分流。Bytes 切片仍可能持有整份分配。队列容量仅限制条数，字节预留还要覆盖原始列、编码输出和发送中的借用。按作业、分区和阶段绑定本地工作区，通信缓冲只由分布式执行器按需组合。单机计算无需为此启用 Flight 或新建 Tokio 运行时。

### 算法专属状态如何组合

`ExecutionWorkspace` 表示作业拥有的资源和生命周期。各算法按需定义状态。`BfsWorkspace` 保存距离、当前层与下一层，`PageRankWorkspace` 保存当前和下一轮分数，`MstWorkspace` 保存并查集和候选，ERGM 按链隔离状态。只读拓扑按快照共享。分布式执行器另行组合通信缓冲与轮次，单机核签名不含网络对象。可变状态不进入图缓存。

重型临时空间按需求由工作区批准。设剩余预算为 `B` 字节，单个独占工作区上界为 `S` 字节且大于零，并发上限为 `P`。同规格工作区最多同时使用 `min(P, floor(B/S))` 份。上限为零时应改用获准的有界实现或提前拒绝。每个任务仅持有分配给自己的可写区域，队列和归约缓冲另外计费。实现可按份分派源点，避免所有任务拿着部分资源再等下一份。

### 依赖准入与撤回

- 以[根锁文件](../../Cargo.lock)、[Python 锁文件](../../sdks/python/Cargo.lock)和各生产 crate 的普通依赖树为准。实验工程有独立的锁文件，不能据此认定生产已启用候选。
- [核心清单](../../crates/core/Cargo.toml)已经直接使用 petgraph 和 roaring，[门面](../../crates/tidegraph/Cargo.toml)用 petgraph 做开发对照。[分布式清单](../../crates/distributed/Cargo.toml)通过 `flight` 启用网络栈。新增直接引用要声明在实际使用方，查看一级依赖许可，并校验两个生产锁文件、最低 Rust 版本和默认 CPU 特性。
- 对照组保持算法、精度、输入、硬件和输出语义一致。先验证结果与硬约束，再比较准备、转换、执行与交付总成本。出现稳定回退时停用该候选，保留独立对照证据。通过替换后删除重复生产实现，测试基线放在评测侧。只有能力或负载边界不同且有证据时，才并存两条路径。

## 3. 版本与依赖取舍

| 库 | 锁定与许可 | 取舍 |
| --- | --- | --- |
| [lru 0.19.2](https://docs.rs/lru/0.19.2/lru/struct.LruCache.html) | tg-core 直接依赖，MIT，声明最低 Rust 1.85。根工程、Python 和独立评测工程均锁定 | 禁用默认特性，使用标准库哈希表。`pop_lru` 移除最久未访问的条目。单次作业按容量裁剪，Foyer 仅保留于[对照程序](../../benchmarks/rust_components/block_cache/) |
| fixedbitset 0.5.9 | 两份锁均已由 petgraph 引入，MIT 或 Apache-2.0 | 固定域位图优先试用。若源码直接引用，给实际使用的 crate 声明直接依赖并复核两份锁。传递依赖不等于已声明直接依赖 |
| roaring 0.10.12、rayon 1.12.0、petgraph 0.8.3、arc-swap 1.9.5 | 仓库已有直接使用方，MIT 或 Apache-2.0 | 继续复用。`tg-analytics-cpu` 当前没有直接声明 petgraph。替换并查集要补依赖或通过已有适配层接入 |
| Arrow 系列 54.3.1、bytes 1.12.2、tonic 0.12.3、Tokio | Arrow 为 Apache-2.0，后三者为 MIT。根锁 Tokio 1.54.1，Python 锁 1.54.2 | 保持现有可选特性隔离。对照两份构建结果。这些实验未要求升级生产依赖 |
| [bitvec](https://docs.rs/bitvec/latest/bitvec/)、[SmallVec](https://docs.rs/smallvec/latest/smallvec/)、[bumpalo](https://docs.rs/bumpalo/latest/bumpalo/) | bitvec 未出现在两份锁，后两者已间接出现 | 有位序或位切片需求再引入 bitvec。SmallVec 适合常见短列表，不用作每个节点的动态邻接容器。bumpalo 适合整批释放的短命对象，普通 arena 重置不逐项调用析构函数，不能直接托管额度、设备或网络资源 |
| 完整 DataFusion 执行引擎、全局通用对象池 | 无需为本专项增加 | 只借鉴资源归属规则。先复用本次作业内的容量。有跨请求分配瓶颈的实测后，再评估按类型、设备、容量和安全域隔离的有限池 |

项目声明 Rust 1.89。清单中 fixedbitset、roaring、Rayon 与 petgraph 声明的最低版本依次为 1.56、1.65.0、1.80 和 1.64。[组件实验](../benchmarks/Rust计算组件实测.md)使用 rustc 1.98.1。最低版本构建和跨平台特性需独立验证。许可清单只展示产品各模块的直接依赖。
