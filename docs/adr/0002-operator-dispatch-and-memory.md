# ADR 0002　图算子分派与磁盘图的内存边界

完整调用链、目标架构图和迁移顺序见[算子路由与异构执行架构](../architecture/算子路由与异构执行架构.md)。导入峰值与设备预算的计算规则见[图数据加载内存预检](../architecture/图数据加载内存预检.md)。

## 问题

同一张磁盘图上，PageRank 顺序扫描全部边，BFS 只读当前前沿所在的块，Leiden 的本地实现需要完整 CSR。三者都能接收 `import_*(mode="lazy")` 的结果，工作集和读盘次数却不同。只在入口区分 `InMemory` 和 `DiskScanned`，无法说明一个算子能否在内存预算内运行。

## 工业实践与取舍

| 系统 | 可复用的设计 | 在汐图中的边界 |
| --- | --- | --- |
| [PyTorch Dispatcher](https://docs.pytorch.org/tutorials/advanced/dispatcher.html) | 算子定义和按分派键注册的计算核分离 | 保留强类型 `AnalyticsPlugin` 方法。调度一次，避免在节点循环中动态派发 |
| [NetworkX 后端](https://networkx.org/documentation/stable/reference/backends.html) | 区分 `can_run` 的可行性与 `should_run` 的代价判断 | 显式请求只校验能力和资源。只有 Auto 进行本机代价选择，绝不自动跨机 |
| [cuGraph BFS](https://docs.rapids.ai/api/cugraph/legacy/api_docs/cugraph_cpp/algorithms/traversal_cpp/) 与[实现](https://github.com/rapidsai/cugraph/blob/main/cpp/src/traversal/bfs_impl.cuh) | 用图视图和类型参数区分单卡、多卡执行，可共享遍历逻辑 | 分布式负责分区、边界交换和归约。工作节点优先复用本地核，不为每种组合复制整套数学逻辑 |
| [DuckDB 内存管理](https://duckdb.org/2024/07/09/memory-management) | 输入分块、算子中间状态和溢写分别管理 | 核外路径也要核算顶点状态、临时结果和输出。逐块扫描不能保证固定内存 |
| [DataFusion ExecutionPlan](https://docs.rs/datafusion/latest/datafusion/physical_plan/trait.ExecutionPlan.html) 与 [MemoryPool](https://docs.rs/datafusion/latest/datafusion/execution/memory_pool/trait.MemoryPool.html) | 物理计划声明属性，大额分配前申请额度，失败后释放、溢写或返回错误 | 先约束隐式 CSR 加载。并发共享预算、工作区预留和溢写属于独立能力 |

## 决策

1. `Graph::*_on` 准备视图和参数。按[算法约束与联合执行计划](../architecture/算法约束与联合执行计划.md)固定求解算法和参数。`BackendRegistry` 只为该算法匹配物理候选。`Engine::Auto` 无权替换求解算法。
2. 后端在准备阶段选择常驻或分块访问。内存和磁盘 CSR 通过统一存储交付[相同的只读块视图](../architecture/统一存储与分布式数据交换.md#内存与磁盘-csr)。只为不同计算行为拆核，核内不读取目录或探测设备。
3. 需要完整 CSR 的算子由 `GraphView::with_csr` 在内存图上直接借用，在磁盘图上走 `DiskGraphCatalog::materialize_for`。只有 `mode="full"` 表示调用方明确要求完整导入。底层 `read_chunk` 禁止调用整图导入。
4. `Support::Partial` 表示受参数或资源限制。本地后端从注册的函数签名推导输入布局和能力。新增实现要声明允许的磁盘访问方式。相同的数学逻辑单独提取，例如最小生成森林的边排序和 Brandes 的依赖归约。
5. 不为每个算法强制生成所有后端组合。缺少实现时返回类型化错误，避免重复实现或借用未请求的 CPU 轨。
6. 已有图拓扑统一使用 `import_*`。省略 `mode` 等价于 `"auto"`，显式指定 `"full"` 要求全部载入，`"lazy"` 要求按需读取。Rust 对应 `LoadMode::{Auto, Full, Lazy}`。0.6.0 由 `lazy` 取代图拓扑 `scan_*` 的公开入口，按[统一存储方案](../architecture/统一存储与分布式数据交换.md)借用数据块。`ExecutionPlanner` 统一选择加载器并绑定算子。加载、构图与计算按需组合为联合计划，加载选择不得更换算法或显式引擎。见[精简决策](../releases/0.6.0/架构精简决策.md)。
7. [自定义规则和原生算子](../architecture/自定义规则编译与原生算子注册.md)共用定义与实现注册。规则作为调用参数经 Rust 校验，注册表只保存算子定义和受控部署的实现。绑定阶段按需编译规则，原生算子可以直接绑定已有核。

## 为已有算法增加平台实现

先看现有接口要求返回一列结果、分批产出结果，还是更新一个分区。相同的语义与输入契约只需增加平台核、注册项和测试。新增算法、输入布局或新的返回语义需要先定义契约。

| 计算任务 | 注册位置 | 绑定时检查 |
| --- | --- | --- |
| 分批 BFS、PageRank、MST、统计求解等 | `AnalyticsPlugin::implementations` 对应的原生 `Implementation` 变体 | 匹配算法、访问布局及输出方式。整列实现不能接管有序游标 |
| 返回完整结果的图分析 | `Implementation::Graph(GraphKernel::…)` | `Resident` 只借用常驻分片及缓存，`Chunks` 只收到磁盘目录，`Csr` 允许有预算的整图转换。磁盘图优先匹配 `Chunks` |
| 隐式 PPR | `Implementation::ImplicitPpr` | 按特征驻留方式选择入口，保留取消令牌和归约回调 |
| 分块构图与自定义规则 | `KernelPlugin` 的类型化入口 | 按函数推导能力，检查 Top-K 限制。余弦入口明确给出两种精度的实现 |
| 分布式 Worker | `ShardComputePlugin::kernels` | `ShardOp` 检查该任务的上传和计算函数。BFS 需要紧凑分片上传和位图扩展，SSSP 需要紧凑分片上传和距离松弛 |

`register` 默认仅供点名调用。`register_local` 让本地后端参与自动选择。常驻图满足工作量或缓存条件时先检查 CUDA、wgpu，再按名称检查自愿参与的本地 GPU。之后按名称检查参与的 CPU，最后使用内置 CPU。显式 `Gpu` 只检查 GPU，点名后端时只检查指定实例。远程执行必须由用户选择。设备可用性检查位于能力匹配之后。

同一后端的同一算子不能同时登记原生和完整结果两套入口。`Csr` 与 `Resident` 会竞争相同的常驻输入，注册时拒绝。精度、回调和结果所有权遵守原有签名。新增平台无需修改 SDK 或为算法增加平台分支。

[独立 BFS 后端示例](../../tests/parity/disk_parity/registration.rs)通过公开接口注册两个布局。验收同时核对结果与各入口调用次数，确认缺失算子会报错。[注册表测试](../../crates/backend/src/registry/tests.rs)覆盖自动选择、重复登记、实例替换、构图和部分 Worker 能力。

## 内存模型

开发版的隐式整图转换按共享主存预算和实时余量准入，默认水位为 80%。计划的 `limit_bytes = null` 表示没有额外的单次上限，执行仍须为 CSR 和转换窗口申请容量，额度不足返回 `BudgetExceeded`。显式指定 `TIDEGRAPH_MAX_MATERIALIZE_BYTES` 可收紧单次转换，设为 0 可禁止隐式转换。基础数组需要 `8 × (N + 1) + 4 × N + 8 × E` 字节，E 按 CSR 存储的有向条目计数。超限返回 `BackendUnsupported`，包含后端、算法、所需字节和阈值。非法值返回 `InvalidArgument`。

单次上限还计入节点名称和已知可选属性。它不覆盖算法工作区、GPU 显存、输出和其他并发任务。顺序扫描同时持有处理块和预读块。IPC 前缀指向的文件在挂载期间必须保持不变，索引和边列通过只读映射访问。大度数顶点可以单独撑大一个分块。

| CPU 路径 | 常驻工作集与 I/O |
| --- | --- |
| 普通度、加权度 | 普通度只读行索引，加权度单趟扫描权重。均返回 O(N) 向量 |
| BFS、介数中心性 | 按层对前沿分组。介数中心性逆序重读命中分块，省去 O(E) 前驱表 |
| 接近与调和中心性 | 精确模式从各源点搜索。采样模式从目标点反向搜索，有向图每层顺序扫边，省去完整转置 |
| 最小生成森林 | 先固定算法。Kruskal 核算排序空间，Borůvka 在常驻或磁盘块中查找候选，保留 O(N) 状态。默认值对所有布局一致 |
| K-core、LPA | 一个出边块、节点状态和行缓冲。有向输入需要入边目录和可换出的入边页。wgpu 分批接收邻居状态 |
| 三角形与聚类系数 | 按简单度和节点 ID 定向，按目的分块对前向边分组。保留节点度与计数、一个物理块、有限的前向行和候选对。有向输入共享入边页机制。跨块边密集时可能重读目的块 |
| [上下文与因果子图](../releases/0.6.0/0.6.0阶段验收记录.md#s4-上下文与因果子图) | 保留一个必要源块和请求所需节点列。反向查询可以扫边，按余量缓存入边位置。搜索状态、邻接缓冲和紧凑输出还会额外占用内存 |
| [固定分组 SBM](../releases/0.6.0/0.6.0阶段验收记录.md#t6-固定分组-sbm) | 解析极大似然可单遍读块。还需节点分组、校验工作区和组对输出，组数过大时须检查二次增长的组对空间 |
| Leiden、Louvain 等 | 完整 CSR 加上各自的工作区。大图应先取子图，或在容量允许时显式全量导入 |
| [ERGM](../architecture/统计网络分析与ERGM迁移.md) | 完整 CSR、简单图索引和方法所需的节点对、矩阵或链状态。取子图会改变观测范围，禁止因预算不足自动裁剪或改用抽样估计 |

## 验收

同一幂律图对比常驻、GraphAr 和 IPC。将隐式预算设为零后，分块核仍须返回一致结果，依赖完整 CSR 的路径须在读边之前报错。回归覆盖冷启动、跨批次 IPC、方向、孤立点、负权和并列权重、损坏的元数据及消费者提前停止。
