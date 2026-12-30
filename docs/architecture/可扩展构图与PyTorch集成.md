# 可扩展构图与 PyTorch 集成

**TG 的图学习接口以交付图数据为终点。** 最简用法是把整图交给训练程序，后续传播、训练和推理全部由 PyTorch 与 PyTorch Geometric（PyG）执行。图太大时，TG 可按训练应用给出的种子、方向和扇出提供数据批次。训练应用也可选择自己的采样器。

[整体架构图](../README.md) · [八项优化实施与验收](../releases/0.6.0/八项优化实施与验收.md) · [算子路由与异构执行架构](算子路由与异构执行架构.md)

第 1 节说明仓库现状。`ExecutionPlan` 的构图阶段、`BuildOutput`、`preflight_build` 和分布式训练数据接口属于目标设计。默认构建和普通图分析不加载 PyTorch。Python 适配器按需引入训练库，Rust 核心不依赖其运行时。

### 静态图的分区采样

Rust 用 `cluster.neighbor_sampler(&graph, options)?` 显式选择集群。[Flight 读取器](../../crates/distributed/src/jobs/sampling.rs)按所有者分批读取，单次至多 128 个根和 4,096 条邻边。超长行分多页提交给本地的计数与抽样逻辑。方向、随机种子、跳数和全局节点映射由同一份采样请求确定。最后一个采样器释放后由作业守卫请求释放分片。Worker 丢失后需要基于同一快照重新建立采样器。

远程入口限静态数据。时间约束、跨机训练表租约和故障恢复分别验收。TG 只交付图、映射及批次，前向传播、损失、自动求导、优化器和 DDP 由 PyTorch 管理。

## 1. 现有能力和限制

| 路径 | 可复用的实现 | 要解决的问题 |
| --- | --- | --- |
| 稀疏特征 | [`FeatureSet::build_jaccard`、`build_minhash`](../../crates/runtime/src/graph_handle/build/mod.rs) 在块对循环前绑定计算核。本地和进程内分区可按源行写 GraphAr | 需要按设备、快照和种子核对跨任务签名与索引的复用 |
| 稠密向量 | `VectorSet::build_cosine_knn_on` 支持分块计算与精度选择。[向量读取回调](../../crates/runtime/src/graph_handle/build/stream/mod.rs)允许按块重放原始行 | 输入必须固定在同一快照。常驻向量、读者私有内存、设备缓冲须单独计入峰值 |
| 可编程规则 | [`EdgeKernelSpec`](../../crates/backend/src/programmable/mod.rs) 已有候选筛选、条件表达式、权重、附加属性和方向，入口为 `build_from_kernel` | 可表达的规则优先复用该入口。特有索引、迭代算法和多阶段归约需要独立计划 |
| 分布式构图 | [集群插件](../../crates/distributed/src/cluster/mod.rs)为 Jaccard、MinHash、余弦 KNN 提供进程内源行分区。常驻写入 CSR 区间，磁盘写入 GraphAr 分区 | Flight 仍将所有候选发给每个活跃 Worker，并收回 CSR 块。跨机分区提交和自定义核分区写出另行验收 |
| Python 互操作 | [`Graph.to_pyg_data(node_features=...)`](../../sdks/python/src/tidegraph/graph/handle.py) 已能交给 PyG，含 `edge_index`、`edge_weight`、节点数和可选时间戳 | [`shared_csr`](../../crates/runtime/src/graph_handle/mod.rs) 要求内存图。当前 [DLPack 导出](../../sdks/python/rust/zero_copy.rs) 提供 CPU 视图，转换 COO 需要单独分配。磁盘图用 [Rust 采样器](../../crates/runtime/src/learning/mod.rs)按批读取，训练侧只持有批次所需的结果列 |

## 2. 从输入到训练的执行边界

```mermaid
flowchart TB
    subgraph TG["TideGraph 图引擎"]
        Existing["已有拓扑<br/>import_*"]
        Spec["特征或嵌入<br/>build_*"]
        Build["ExecutionPlanner<br/>按需绑定加载或构图阶段"]
        Snapshot["Graph 快照<br/>方向、拓扑与节点映射"]
        Analytics["传统图分析<br/>PageRank、MST 等"]
        Full["小图<br/>完整拓扑与属性"]
        Batch["大图<br/>采样子图与批量特征"]
        Version["训练凭据<br/>图与 ID、分区清单、时间截点、模型版本"]
        Version --> Batch
        Version -->|冻结向量| Build
        Spec --> Build --> Snapshot
        Existing --> Build
        Snapshot --> Analytics
        Snapshot --> Full & Batch
    end
    Bridge["数据适配器<br/>ID 与版本校验<br/>DLPack / Arrow"]
    Full & Batch --> Bridge
    Analytics -. 可选节点特征 .-> Bridge
    subgraph ML["外部 PyTorch / PyG 应用"]
        Model["GNN 消息传播<br/>模型前向与推理"]
        Train["训练循环<br/>损失、自动求导、优化器"]
        DDP["可选 DDP<br/>跨进程同步梯度"]
        Model --> Train
        Train <--> DDP
    end
    Bridge --> ML
    Train -. 保存凭据或导出冻结嵌入 .-> Version
    classDef source fill:#EFF5FF,stroke:#4F77AD,color:#173763
    classDef plan fill:#143763,stroke:#143763,color:#FFFFFF
    classDef data fill:#EAF7F4,stroke:#318579,color:#11534A
    classDef model fill:#F1E9FB,stroke:#8553A9,color:#4E2877
    class Existing,Spec,Analytics source
    class Build,Snapshot plan
    class Full,Batch,Bridge,Version data
    class Model,Train,DDP model
    style TG fill:#F6FBFA,stroke:#8BBAB3
    style ML fill:#FAF7FF,stroke:#AA8BC7
```

**区分两类传播。** PageRank、个性化 PageRank、LPA 以及不带可训练参数的图扩散可独立使用 TG。GNN 的消息函数、邻居表示聚合、注意力、激活、梯度和参数更新由训练项目调用现有 PyG 层或 PyTorch 运算完成。即使模型处于推理或冻结状态，模型前向仍归模型运行时。`BackendRegistry` 只选择图侧实现。

**共享执行计划。** `ExecutionPlanner` 在 `ExecutionPlan` 中绑定来源读取、候选、评分、筛选、合并和写出等必要步骤。只有显式提交的图侧任务才能联合比较，预算按同时存活的缓冲核算。训练过程、设备调度和进程组由 PyTorch 应用管理。

| 决策 | 控制项 | 例子 |
| --- | --- | --- |
| 输入怎么读 | 特征、向量或表的实际布局及版本 | 稀疏特征分块读取，嵌入按行块读取 |
| 边怎么产生 | 类型化的 `BuildSpec` | 精确 Jaccard、MinHash、余弦 KNN、规则构图 |
| 在哪里计算 | 既有 `Engine` 与各阶段能力 | 单机 CPU、GPU 或显式分布式，Worker 独立选设备 |
| 结果如何保存 | `BuildOutput` 和目标目录 | 内存 CSR、按块写 GraphAr 后挂载 |
| 模型在哪里训练 | 训练程序的 PyTorch 配置 | 单卡、多卡或多机。和构图引擎可分别选择 |

例如 CPU 构图、分块保存、双机 GPU 训练可以组成同一工作流。仅调用 `build_*` 不创建 PyTorch 进程组。启动 DDP 也不会自动发起 TideGraph 的分布式构图。

## 3. 新增算法时改哪里

**保留类型化入口。** 方法已指定算法时，`engine="auto"` 只能选择对应实现。例如不得以 MinHash 替换精确 Jaccard。 `build_jaccard`、`build_minhash`、`build_cosine_knn`、`build_from_kernel` 各自校验参数，产生对应的构图契约。算法描述包含输入布局、数学定义、方向、自环、重复边、并列分数、精度、随机种子和输出上界。公共资源选项独立于算法参数。半径图不必填写 K，规则构图也不必接受向量精度参数。

要自定义连边和传播规则，可参照[从 `build_edges` 到 `propagate` 的完整示例](算子路由与异构执行架构.md#61-自定义规则与原生算子怎样接入)。Python 入口 `tg.build_edges` 对应 Rust 的 `build_from_kernel` 系列。[统一注册与编译方案](自定义规则编译与原生算子注册.md)说明如何为同一个评分阶段注册通用表达式执行器和等价专用核，以及各语言怎样提交相同的规则。

### 3.1 计划的执行阶段

1. **准备输入。** 固定输入快照、节点 ID 映射和特征版本。计算归一化、签名或索引。可复用的准备结果按版本和参数缓存。
2. **生成候选。** 依据算法选择全量分块、倒排、时间窗口、分桶或近似索引。精确请求只能使用不会漏解的候选策略。对分桶要核对列编码、比较语义和跨分区映射，代价按实际组大小估算。参见[均匀与倾斜输入实测](算子性能与可维护性.md#1-先判断哪些工作可以省略)。近似检索必须显式声明并报告质量指标。
3. **评分和筛选。** 计划器提前选择具体核和工作区。需要 Top-K 的路径在核内融合评分、阈值过滤和堆更新。逻辑阶段可以融合执行，禁止生成未裁剪的稠密相似度矩阵或逐边回调 Python。
4. **合并并确定拓扑。** 在同一来源节点的全部候选之间进行最终选择，明确去重和方向。分布式局部 Top-K 的合并要求同一比较顺序、候选覆盖和一致的去重规则。需要全局约束的算法增加专用阶段。
5. **提交结果。** 内存路径构造 CSR，磁盘路径按最终行块写出。分区文件校验通过再发布清单，失败只回收本任务的临时资源。保留孤立点、节点映射、必要的边属性和构图参数。

这些阶段可按算法省略或重复。增量构图和迭代近邻搜索可以声明迭代状态及终止条件，无需强制套用两两分块比对。

### 3.2 用三个扩展示例检验接口

| 新需求 | 最小扩展 | 正确性检查 |
| --- | --- | --- |
| 同类节点在时间窗口内按特征评分 | 优先组合已有 `CandidateBlocking` 和 `EdgeKernelSpec`，复用表达式执行器 | 时间边界、方向和分区边界上的候选一致 |
| 互为近邻的 KNN 图 | 通过 [`neighbors="mutual"`](图存储与计算执行工作区.md#top-k-的方向与合并) 复用有向 KNN，保留双方均入选的边。冻结嵌入保留训练快照凭据 | 两端先分别完成全局 Top-K。跨分片互选边不能遗漏，约定并列分数和权重合并规则 |
| 半径图 | 新增半径与距离定义，复用合规索引或专用块核，按阈值连续写边 | 半径内邻居全部保留，不能截断为固定 K。稠密输入按输出上限和临时盘预算检查 |

仅增加某个现有算法的 GPU 实现时，在 [`KernelPlugin`](../../crates/backend/src/plugin/mod.rs) 注册对应的具体核、输入限制、工作区估算和测试。新增数学语义时再扩展逻辑契约。只组合已有阶段的算法可复用现有 `KernelOp`，无需预先生成每种设备和加载方式的组合。

### 3.3 构图前的容量判断

拟议 `preflight_build` 复用[加载预检](图数据加载内存预检.md)的预算快照和三态判定，独立计算特征、索引、活动块、Top-K 工作区、合并缓冲、输出与写盘峰值。各项按同时存活的阶段计算。设备显存、主存、临时盘及协调器分别判定。

- N 个节点的单向、去自环、按不同目标保留 K 个邻居的图，存储条目上界为 `N × min(K, N−1)`，空图单独处理。对称化可能追加反向条目。时间戳、附加属性和节点名称另计。
- 半径图或允许无限输出的规则在稠密输入上可能产生 O(N²) 条边。禁止套用 KNN 上界或为控制内存静默修改算法。
- `BuildOutput::Memory` 要求完整结果常驻。`BuildOutput::Scan` 要求可用的输出位置并能直接分块提交。`Auto` 只有在输出目录或受管缓存可用时才考虑落盘。强制分块输出时，先拼完整 CSR 再导出的实现不得入选。
- 使用 `BuildOutput` 表达结果交付。移除 `BuildOpts.out_dir` 与 `return_disk_scanned` 的旧组合分支。报告输入、计算、工作区和写出是否分块，以及是否发生整图拼接。

## 4. PyTorch 和 PyG 如何接入

### 数据交接契约

本表约束目标适配接口。当前整图接口的字段见第 1 节，不能把拟议的批次元数据当作已有的 Python 属性。

| 交接项 | TG 输出或检查 | 训练程序负责 |
| --- | --- | --- |
| 拓扑 | 明确节点总数、方向、端点范围、孤立点、边顺序与映射。PyG 的 `edge_index` 按 `[2, E]` 排列，第一行为源，第二行为目标 | 确定消息方向、是否添加自环、归一化方式和模型需要的边属性，避免重复补边 |
| 特征与标签 | 按节点 ID 和版本取数。缺失项按约定拒绝或附掩码。可选提供静态边权和时间戳 | 定义数据划分、目标、特征处理、可学习嵌入和损失掩码。当前传入 `node_features` 时，调用方必须保证行顺序正确 |
| 批量取数 | 请求带快照、种子、逐跳扇出、方向、时间截点和随机种子。响应含局部端点、局部到全局映射、种子位置和版本 | 按训练进程划分种子，决定对哪些目标求损失，验证和测试阶段遵守相同的可见性约束 |
| 内存与设备 | 明确哪个缓冲区共享、哪个发生复制、何时可释放。报告 TG 控制的字节和转换峰值 | 管理模型、训练张量、激活和梯度的设备与生命周期。要原地改写共享数据时先复制 |
| 运行与恢复 | 发布并保留指定版本的图和映射。请求版本失效时明确拒绝 | 创建训练进程组，保存模型、优化器、随机状态和样本进度，恢复时指定确切的图与特征版本 |

图计算引擎与训练设备分别配置。例如，TG 在 CPU 构图后，训练程序可以将选定批次交给 GPU 模型。单机训练不必启动 `tidegraphd`，分布式图服务也可独立于模型训练部署。

### 4.1 小图复用现有桥接

```python
# 已有 Python 接口。vectors 是 VectorSet，x 按相同节点 ID 排列
g = vectors.build_cosine_knn(top_k=16, threshold_tau=0.5, engine="cpu")
data = g.to_pyg_data(node_features=x)
```

安装 PyTorch 和 PyG 的训练应用可以把 `data` 交给现成的 [PyG GraphSAGE](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.models.GraphSAGE.html) 等模型。训练侧按模型能力选择是否使用权重和时间字段。SDK 只做格式与所有权转换，普通安装不强制依赖训练框架。

**单机验证范围。** Windows、Python 3.11、TideGraph 0.5.7 本地构建、PyTorch 2.13.0+cpu、PyG 2.8.1。输入 5 个二维向量，余弦 KNN 产生 4 个有向条目并保留 1 个孤立点。验证了端点集合、64 字节的 COO 索引和边权缓冲共享。两层 GraphSAGE 使用节点特征和边索引完成一次前向、反向和参数更新，节点特征得到有限梯度。此用例未测试边权参与训练、GPU、核外采样或多机 DDP。

**方向和边数。** 整图 `edge_index` 每列对应一个主表条目，列数等于 `g.num_edges`。有向图保留源到目标的顺序。无向图已有双向条目，适配器不再补边，自环出现几次就交付几列。采样时声明入邻居或出邻居并保留原边方向，批次用实际输出列数对齐权重、时间戳和边类型。详见[图方向与边数统计](图方向与边数统计.md)。

**容量与所有权。** 对 E 个存储条目，[`CsrGraph::edge_index_i64`](../../crates/core/src/graph/csr.rs) 向图所在工作节点申请容量，生成形状为 `[2, E]` 的 int64 COO，单独需要 `16E` 字节。1 亿条目约需 1.49 GiB，另计原 CSR、特征、模型和设备副本。DLPack 可以共享已准备好的 CPU 缓冲，[PyTorch 对共享张量的原地修改会影响原始数据](https://docs.pytorch.org/docs/stable/generated/torch.from_dlpack.html)。共享图列应只读使用，训练要写入的列应使用独立副本。适配层须确保底层所有者存活，不能把共享内存交接描述为全程零拷贝。

### 4.2 大图按训练批次读取

[Rust 采样器](../../crates/runtime/src/learning/mod.rs)绑定当前进程中的不可变 CSR 或磁盘挂载。挂载期必须保证源文件不可变。对存在待合并增量的图，先显式 `compact()`。采样器继续读取原快照，批次只保留弱身份和自己的输出列。`matches_graph` 用于本地校验，不能作为跨进程恢复凭据。

```python
import tidegraph as tg

g = tg.import_temporal_edges(
    [(0, 1, 1.0, 10), (2, 1, 3.0, 30), (1, 3, 2.0, 10)],
    directed=True, num_nodes=5,
)
reader = g.neighbor_sampler([None], direction="in", cutoff_ms=20, random_seed=31)
for batch in reader.batches([1, 4, 1], batch_size=3):
    data = batch.to_pyg_data()  # 可选，只有这一步需要安装 PyTorch 与 PyG
    assert data.n_id[data.seed_positions].tolist() == [1, 4, 1]
    assert data.edge_index.tolist() == [[0], [1]]
    assert data.edge_time.tolist() == [10]
```

| 约定 | 本地实现 |
| --- | --- |
| 方向与时间 | `in` 按目标取入边，`out` 按源取出边，输出均保留原方向。按 `timestamp_ms <= cutoff_ms` 筛选后抽样。无时间列时指定截点会失败 |
| 扇出与顺序 | 每跳对去重的当前节点分别抽样。`None` 枚举全部合格条目一次。正整数限制扇出，无放回时最多取实际条目数，放回时非空行取足指定次数。平行边分别参与抽样，输出按跳、根节点和 CSR 条目顺序排列 |
| 复现 | 随机序列由 `random_seed`、跳号和全局节点 ID 派生。固定每行条目顺序时，读取分块和种子排序不改变同一根节点的抽样。重复监督种子共享邻域，但 `seed_positions` 逐项保留 |
| 输出 | `node_ids` 为升序全局 ID。`edge_index` 用局部 ID，`hop_indptr` 划分各跳的列区间。权重和可选时间戳逐列对齐。`to_pyg_data` 将 `node_ids` 交给 `n_id`，传入的局部特征必须按该排列给出 |
| 容量 | `sample` 要求全部种子一次成功。`batches` 由 Rust 在额度不足时缩小种子前缀，单个种子仍超限就失败。`max_bytes` 是单批工作区上限，工作节点另按统一水位控制并发和调用方留存的结果。`peak_bytes` 记录 TG 管理的缓冲容量，`chunk_reads` 记录该次成功取数读取的块数 |
| 访问成本 | [读取路径](../../crates/runtime/src/learning/access.rs)先统计符合条件的度数，再精确分配并采样。有输出时每跳读两遍。出边请求按块合并，入边可借用已构建的 CSC。没有可用反向索引时每遍顺序扫描源行，不创建转置。磁盘入边扫描仍可能受 I/O 限制 |
| 生命周期 | 默认同步拉取，停取不启动下一批。显式预取由一个 Rust 线程顺序读块。`CancellationToken` 可取消同一请求的全部读取器。每个交付的视图或 DLPack 消费者保留所用列的额度，最后一个引用释放后归还 |
| 可观测性 | `Graph.host_memory_usage()` 返回共享工作节点的当前预留、其中已驻留的容量和历史预留峰值。训练张量、分配器、文件页缓存、线程栈及解码器内部开销另测。见[进程测量](../releases/0.6.0/0.6.0阶段验收记录.md#s8-静态端点与本地采样) |

**链路预测。** 训练应用划分验证集和测试集，传入原图方向的全局端点对。TG 在每一跳统计度数和抽样时使用同一组排除条件。命中端点对的平行边全部排除，不区分权重或事件时间。训练应用若允许较早的同端点事件参与传播，应使用符合任务语义的训练快照。排除规则只约束邻居采样，整图导出和调用方提供的特征不受影响。

```python
# 验证边 0→1 及反向均不可见。测试边 1→3 的反向可保留。
train = reader.excluding_edges([(0, 1)])
train = train.excluding_edges([(1, 3)], exclude_reverse=False)
assert len(train.sample([1]).weights) == 0
```

Python 默认同时排除反向。Rust `sampler.excluding_edges(&[(0, 1)], true)?` 显式选择。每次调用返回新读取器，累积规则并保留原读取器的行为。筛选在抽签前完成，避免抽到排除项后少返回邻居。索引按端点对排序并去重，按分配容量从工作节点主存预留。每个输入对占 8 字节，展开反向时为 16 字节。追加规则时新旧索引短暂共存，预取线程共享已绑定索引。Python 参数转换另占内存。训练应用还需在训练图上生成衍生特征，确保测试关系未参与特征计算。

**需要并行读取与训练时**，同时指定预取批次数和字节上限。保留迭代器引用时用 `closing`，即使循环提前退出也会等待后台线程结束。

```python
from contextlib import closing

with closing(reader.batches(
    [1, 4, 1, 4, 1, 4], batch_size=2,
    prefetch_batches=2, max_inflight_bytes=8 << 20,
)) as batches:
    first = next(batches)
assert len(first.seed_positions) == 2
```

[读取器](../../crates/runtime/src/learning/prefetch.rs)的字节上限包含 Rust 持有的种子数组容量、尚未交付的批次列、一个正在解码的块和采样工作区。Python 每次只交出至多 `(prefetch_batches + 1) × batch_size` 个种子，跨窗口按输入顺序读取。队列占用额度时先等待交付，仍然不足才拆分种子，单个种子放不下会返回错误。读取线程不持有 Python 对象。关闭时取消当前读取，在检查点退出并等待线程结束，已交付的批次仍然有效。阻塞中的文件读取需等系统调用返回。

Rust 调用 `NeighborSampler::prefetch` 后按顺序迭代，`close()` 返回 `PrefetchStats`，含产出数、交付数、在途峰值、读块次数及读取线程上的整图操作计数。队列深度包含正在准备的批次。峰值按读取线程收到交付确认的时点计算，可能保守地包含刚交付的列。`Drop` 同样取消并等待线程。预取仅用于邻接和边属性，借用特征表的 `training_prefix` 由调用方同步执行。

**进程内分区。** `RangePartitioner.neighbor_sampler(&graph, partitions, options)?` 在同一快照上[建立常驻分区](../../crates/distributed/src/partitioner/sampling.rs)，按图的主存额度申请分区数组。构建期间源图与分区共存。各批按全局 ID 排序，按根节点所属分区合并访问。出边直接读分区 CSR，入边从分区 CSC 还原本地和镜像节点的全局 ID，按原顺序使用未归一化的权重。分区内复用[同一抽样实现](../../crates/runtime/src/learning/sampler.rs)。当前分区不带时间列，仅支持不带时间戳的常驻图。磁盘或时序图使用默认本地入口。此路径不执行跨机通信。

**Flight 静态采样与恢复。** [ClusterHandle::neighbor_sampler](../../crates/distributed/src/jobs/sampling.rs) 每页请求至多 128 个根、4,096 条邻边，跨页保留行内顺序。最后一个采样器释放时清理远端作业。在途批次遇到断连会返回错误。调用方在替换集群上执行 `resume_neighbor_sampler(&graph, &previous)`，成功后释放旧采样器，重交尚未确认的种子。恢复会校验原图快照和磁盘源版本，保留采样方向、随机种子、每跳数量和排除边。即使节点数相同，另一张图也会在安装分片前被拒绝。这里的身份仅在协调进程内有效。训练端自己保存数据游标、模型和优化器状态，TG 不重放已完成的训练步骤。时间采样、跨主机训练表租约和协调进程崩溃恢复尚无该接口的支持。

**Rust 节点表。** [`bind_node_table`](../../crates/runtime/src/learning/manifest.rs) 按全局 ID 校验一一对应关系，常驻图也支持按外部名称连接。原始表由调用方只读持有，每张表单独保留每节点 4 字节的行置换。`training_prefix` 在读边前核对图身份、特征、标签和划分的精确版本。时间请求要求每张表的输入时间上界均已声明且不晚于截点。输出按局部节点排列，含多维 f32 特征、i64 标签和 u8 划分，三张表的输出均参与本批预算。调用方负责声明真实的版本与时间上界。Python 直接传张量时仅检查行数，不能据此验证 ID。需要跨进程恢复时使用下述凭据。持久表要求每个全局 ID 恰有一行，暂不提供缺失值填充。

以下约束适用于跨分区扩展。

- **方向**　按 [PyG 消息方向](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.MessagePassing.html) 和模型要求选择入邻居或出邻居。目标聚合入边时，优先使用已建的反向索引或分块入边索引，禁止无预算地构建整图转置。
- **取数**　先提供独立的批次输出，再按兼容版本选择适配 [PyG 的 `FeatureStore`、`GraphStore` 和 `BaseSampler`](https://pytorch-geometric.readthedocs.io/en/latest/advanced/remote.html)。默认采样器可能拉取完整边索引，核外路径要验证采样实际发生在图数据所在位置。
- **预算**　限制批次节点数、边数、特征字节和预取深度。热点节点超过约定限制时拆分种子批次或报告失败，不能丢弃邻居来伪装成等价采样。时间任务在构图、取特征和采样阶段统一防止未来数据泄漏。

#### 训练版本与冻结嵌入

[Rust](../../crates/runtime/src/learning/revisions/mod.rs) 与 [Python](../../sdks/python/src/tidegraph/training.py) 使用同一份 JSON 凭据。`dataset` 与 `revision` 组成只能发布一次的键。训练应用声明模型检查点编号、拓扑、节点映射、分区、三张表的版本及各自的输入时间上界。TG 绑定这些声明、挂载布局、图的拓扑与权重、时序、类型、全局 ID 顺序和每个 Arrow IPC 文件的校验值。训练参数及其校验由训练应用管理。凭据应随受信任的模型检查点保存。

以下例子使用一个新的临时目录。基础 SDK 不需要训练库。示例写入需要 PyArrow，调用 `to_pyg_data()` 才需要 PyTorch 和 PyG。

```python
from tempfile import TemporaryDirectory
import pyarrow as pa
import tidegraph as tg

g = tg.import_temporal_edges([(0, 1, 1.0, 10), (2, 1, 2.0, 11)],
                             directed=True, num_nodes=3)
v = tg.TrainingRevision(
    dataset=3, revision=1, topology=7, id_mapping=2, partitioning=4,
    model_checkpoint=35, partition_nodes=2, width=1, cutoff_ms=10,
    features=tg.TableVersion(51, 10), labels=tg.TableVersion(52, 10),
    split=tg.TableVersion(53, 10),
)
with TemporaryDirectory() as root:
    with g.training_writer(root, v) as writer:
        for ids in ([1, 0], [2]):
            writer.write_partition(v, pa.record_batch({
                "node_id": pa.array(ids, type=pa.uint32()),
                "values": pa.array([[i + 1] for i in ids], type=pa.list_(pa.float32(), 1)),
                "label": pa.array(ids, type=pa.int64()),
                "split": pa.array([1] * len(ids), type=pa.uint8()),
            }))
        receipt = writer.finish()
    tables = g.restore_training(root, receipt, model_checkpoint=35)
    sampler = g.neighbor_sampler([None], cutoff_ms=10)
    batch = tables.training_prefix(sampler, [1])
    data = batch.to_pyg_data()
    assert data.n_id.tolist() == [0, 1]
    assert data.x.tolist() == [[1.0], [2.0]]
    assert data.training_checkpoint == receipt
    del data, batch, tables
    tg.retire_training(root, receipt)
```

| 时机 | TG 的行为与调用方责任 |
| --- | --- |
| 写入 | 用全局 ID 按连续区间顺序提交，每页可乱序，末页可短。单次只交一份 `RecordBatch`。拒绝错版、重复、越界、空值、非有限值和形状错误。写入与解码各按单页申请工作区，清单随分区数增长。退出写入器而未执行 `finish()` 时清理本任务暂存数据 |
| 恢复 | 校验凭据和模型编号，顺序核验所有分区和源图，耗时随数据量增长。重新分块、改变存储布局或改变映射需发布新版本。挂载期间保持源图不可变，不允许手工覆盖分区。缺页、换页或回收后的版本报 `VersionUnavailable`，Python 对应 `LookupError` |
| 采样 | 仅解码本批全局 ID 涉及的页面，逐页校验。单批太大时缩短种子前缀，调用方按 `len(batch.seed_positions)` 推进。`x`、`y`、`split` 共享本批输出，任一列仍被 Python 或张量引用时保留三列和版本锁。只读共享，修改前先复制。`chunk_reads` 只统计拓扑块。`batch.payload_bytes` 返回保留的图与训练列字节数，`peak_bytes` 表示采样工作区统计，两者不相加 |
| 回收 | 同机读者持有共享文件锁，回收需独占锁。确认清单与目录内容后，写入退役标记，仅删除对应清单和分区。示例显式回收临时数据。生产环境应保留仍需要恢复的版本，避免清理模型引用的凭据 |
| 限制 | 要求支持文件锁和同一文件系统内目录重命名。没有跨机租约或自动升级。特征生成必须遵守训练边集和时间约束，TG 无法从数值还原输入来源。冻结嵌入和持久训练表目前走本地读取，训练表未接入异步预取 |

**用冻结嵌入重构图。** 训练应用先固定模型，把节点表示移出求导图，使用新的 `revision` 和 `embeddings=tg.TableVersion(...)`。`width` 为嵌入维度，仅写入 `node_id`、`values`。恢复得到的 `TrainingSnapshot` 调用 `build_cosine_knn(out_dir, top_k=..., tile_nodes=..., work_dir=...)`。Rust 入口为 `TopKSource::FrozenEmbeddings`，复用余弦核。训练页和构图块可有不同边界。断点绑定精确凭据，发布前复核所有分区。新 GraphAr 目录保留节点名称和 `tg_training.json`，训练应用决定何时切换。见[完整示例和故障测试](../../sdks/python/tests/test_training.py)及[同机验收](../releases/0.6.0/0.6.0阶段验收记录.md#训练版本与冻结嵌入)。

### 4.3 哪些操作参与反向传播

| 使用方式 | TideGraph | PyTorch 与 PyG |
| --- | --- | --- |
| 固定图训练 | 生成并提供拓扑和静态边属性 | 执行 GNN 前向、损失、反向传播和优化 |
| 学习边权 | 提供候选边的两个端点以及稳定 ID | 使用仍连接训练计算图的节点表示，在候选边上重新计算可微分数，选用支持边权的模型 |
| 训练中更新拓扑 | 用带版本的嵌入快照重建候选，校验后发布新图 | 在约定的训练轮次边界切换快照。前向与对应反向使用同一版本 |

[PyTorch autograd](https://docs.pytorch.org/docs/stable/notes/autograd.html) 追踪训练过程中记录的张量运算。Rust 侧的离散选边、Top-K 索引和磁盘读写处在这条求导路径之外。DLPack 共享存储不会自动补出这些操作的梯度。若研究任务要求对选边本身求导，由训练项目选择可微建模方式，TideGraph 保持候选检索接口。

## 5. 分布式构图与分布式训练

PyTorch 支持[多机训练](https://docs.pytorch.org/tutorials/intermediate/ddp_series_multinode.html)。[DistributedDataParallel（DDP）](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) 同步模型副本的梯度，训练输入的划分要另外安排。图分区数量与训练进程数可以不同。

以两个训练进程读取四个图分区为例。训练应用先按确定性规则把监督种子分给两个进程。每个进程按当前种子查询所需分区，取回局部子图和特征，独立完成前向和反向。DDP 同步梯度。两组种子互斥，所需的邻居允许重叠。训练应用处理尾批和步数对齐，避免重复计算填充样本的损失。

| 责任 | TideGraph 图服务 | PyTorch 训练应用 |
| --- | --- | --- |
| 分区与并行 | 图分区、邻居查询、批量采样、特征裁剪 | 训练进程、种子分配、模型副本和梯度同步 |
| 通信 | 显式连接图服务，复用单端口 gRPC 和 Arrow Flight，按所需分区取数 | 训练进程组由训练应用管理。图服务不转发梯度 |
| 恢复 | 提供不可变快照、分区清单和节点映射版本 | 保存模型、优化器、随机状态、样本进度和对应图版本。恢复时校验版本 |

[同机双进程用例](../../tests/learning/ddp_cpu.py)由训练进程各自挂载只读 IPC。两个 Gloo 进程消费不同的监督行，按掩码计算损失，共同更新参数。重启后读取各自的断点，与连续执行逐项核对。该路径使用本地文件取图，只有训练进程组交换梯度。它不验证 Flight 远程取图和跨机容错。

**三种字节数分别记录。** Rust `NeighborBatch::payload_bytes()` 与 Python `batch.payload_bytes` 统计交给调用方的有效列。DLPack 共享缓冲时也有载荷，不能据此认定发生了复制。[图服务流量](统一存储与分布式数据交换.md#自定义传播的状态与流量)按 TG 应用层消息计数。训练应用可在 [DDP 通信钩子](https://github.com/pytorch/pytorch/blob/main/docs/source/distributed/ddp_comm_hooks.md)中逐桶累计元素个数乘以元素宽度，再交回 PyTorch 的默认归约函数。这个数表示各进程的集合通信输入，不包括传输分帧、重传、控制消息或其他进程转发。[双进程验证](../releases/0.6.0/0.6.0阶段验收记录.md#同机双进程训练与恢复)在训练程序内核对三种口径。TG 不依赖训练钩子。

**拟议批量取数的流量模型。** 每个训练进程每跳对实际命中的 Q 个远端分区各发一个合并请求并接收一批结果，逻辑消息约 `2Q`，超出分帧限制另计。若发送 S 个种子 ID，接收 M 条采样边和 U 个去重节点的 d 维 f32 特征，使用 u64 全局 ID、每条边两个 u32 局部端点，基础载荷约为 `8S + 8M + 8U + 4Ud` 字节，另计属性、元数据和重试。该流量取决于实际远端样本及特征宽度。按跳和分区在 `TrafficModel` 中记录消息、收发字节、缓存命中率和等待时间。DDP 通信单独计量。

## 6. 落地与验收

先满足[优化清单](../releases/0.6.0/八项优化实施与验收.md)中的断点身份、缓存隔离、目录安全、资源预留和版本绑定要求。框架集成用例属于独立测试任务，训练代码不进入 TG 计算核或多语言 SDK。

| 顺序 | 交付范围 | 验收重点 |
| --- | --- | --- |
| 1 | 统一构图计划和输出能力，先迁移余弦 KNN | 验证磁盘直写过程中无整图拼接。对比常驻、分块、GPU 和显式集群的结果、峰值和流量 |
| 2 | 将已有 PyG 导出纳入可选集成测试 | 无 PyTorch 时普通 SDK 仍能导入。安装训练依赖时验证节点对齐、方向、孤立点、时间戳、共享列生命周期，并用现成模型跑通一次参数更新 |
| 3 | 增加分块采样和按批特征读取 | 禁止隐式物化时仍可训练。幂律图验证高阶节点、入边方向、采样可复现性和时间隔离 |
| 4 | 接入两个 DDP 进程和多分区数据源 | 检查每轮有效种子覆盖、尾批对齐、快照一致性、恢复后映射及梯度同步。再验证多机带宽与训练吞吐 |

新增物理核继续走 [跨后端一致性测试](../../tests/parity/)。精确构图比较规范化边和权重，近似构图另报召回率与随机种子。性能分开记录构图、格式转换、采样、特征读取、主机到设备复制、训练计算及同步耗时。
