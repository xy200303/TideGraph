# 统计网络分析与 ERGM 迁移

[整体架构](../README.md) · [联合执行计划](算法约束与联合执行计划.md) · [重构进度与依赖](../releases/0.6.0/分阶段重构计划.md#统计网络分析) · [新模型开发与验收](../benchmarks/统计模型开发与验收规范.md)

**统计网络分析是 TG 的一级能力。** 传统图分析回答「这张图有哪些结构」，统计网络分析回答「给定假设，哪些结构更容易出现，估计有多大不确定性，模拟网络能否重现观测特征」。两者从同一份 `Graph` 快照出发，可独立返回结果。生成的模拟图可以再做传统图分析。GNN 前向传播、反向传播和训练仍归外部 PyTorch / PyG 应用。

TG 0.5.7 已有指数随机图模型（ERGM）的 CPU 拟合、模拟与拟合优度检验（GOF）。本页把它作为第一个迁移对象。工作区已将 ERGM 类型与 CPU 求解拆为两个包，要求显式指定估计方法。版本化身份、统一计划和新模型仍按[阶段记录](../releases/0.6.0/0.6.0阶段验收记录.md)验收。统计任务复用 TG 的图存储、运行时、后端注册表、错误和评测体系。

## 1. 从一个科研问题到一次调用

假设想知道同类型节点之间是否更容易连边，同时控制边密度和三角闭合。用户用 `edges`、`gwesp:0.5`、`nodematch` 定义模型，用 `ergm_fit` 请求参数估计。指定 MPLE 后，TG 在这一估计方法允许的范围内准备数据和计算。得到参数后，用户可以单独生成图，或在多张模拟图上检查拟合。模型关联不能直接解释为因果效应。

下面的例子使用 0.5.7 公开接口。6 个节点有 15 个可能的无向节点对，观测到 7 条边，其中 6 条连接同类型节点。32 次模拟仅用于核对接口。正式推断还需评估链混合、有效样本量和蒙特卡洛误差。

```python
import tidegraph as tg

# 两个三角形，中间有一条桥。节点类型分别为 0 和 1
g = tg.import_typed_edges(
    [(0, 1, 1.0, 1, 1), (1, 2, 1.0, 1, 2), (0, 2, 1.0, 1, 3),
     (2, 3, 1.0, 1, 4), (3, 4, 1.0, 1, 5), (4, 5, 1.0, 1, 6),
     (3, 5, 1.0, 1, 7)],
    num_nodes=6, directed=False, node_types=[0, 0, 0, 1, 1, 1],
)
fit = g.ergm_fit(
    ["edges", "gwesp:0.5", "nodematch"],
    method="mple", neg_sample_ratio=0, l2_penalty=1e-3, engine="cpu",
)
assert fit.method_used == "exact_mple" and fit.is_approximate
assert fit.evaluated_dyads == 15 and fit.num_edges == 7
assert fit.estimates[2].observed_stat == 6
if fit.converged and not fit.degeneracy_warning:
    simulated = g.ergm_simulate(fit, burn_in=600, seed=77, engine="cpu")
    gof = g.ergm_gof(fit, nsim=32, burn_in=600, interval=32,
                     mcmc_chains=4, seed=123, engine="cpu")
    print(simulated.num_nodes, gof.nsim)
```

`fit` 保存参数和诊断。`ergm_simulate` 生成独立的 `Graph`，输入图保持不变。`ergm_gof` 比较观测与模拟网络的模型统计量、度、边共享伙伴数和最短路距离分布。未收敛、有退化警告或有效样本不足时，应先检查模型、数据和采样过程。收敛本身不能证明模型合适。

## 2. 模型、算子、求解算法与计算核

| 层次 | 负责决定什么 | ERGM 示例 | 不能改变什么 |
| --- | --- | --- | --- |
| 统计模型 | 定义随机对象、样本空间、参数、约束、统计量及其顺序、协变量和缺失值语义 | 在给定节点集合和均匀参考测度下，网络概率与 `exp(θᵀg(y))` 成正比。`g(y)` 包括边数、同类边数等 | 不决定执行设备、分块大小或计算线程 |
| 逻辑算子 | 定义一次请求的输入、输出、前置条件、失败与诊断契约 | `ergm_fit` 返回参数与不确定性，`ergm_simulate` 返回模拟图，`ergm_gof` 返回比较分布与诊断 | 不替用户增删统计项或换估计目标 |
| 求解算法 | 定义估计目标、更新步骤、抽样分布、停止条件与精度解释 | MPLE 用条件伪似然，MCMC-MLE 用模拟估计似然相关量。模拟和 GOF 可复用 TNT 提议与 Metropolis–Hastings 接受规则 | 内存不足不能把全节点对变成抽样，不能把 MCMC-MLE 换成 MPLE |
| 计算核 | 对指定布局的视图执行可单测的操作。固定形状借用切片，动态状态按需申请[工作区](算子并发与内存管理.md#常态与压力下的执行规则) | 计算边翻转的共享邻居数、归约一次 IRLS 的梯度和信息矩阵、累加一个 GOF 直方图 | 核内不读文件、不选模型和设备、不调用宿主语言、不自行改变收敛规则 |

**物理实现把算法串成一次执行。** 它位于算法与核之间，负责准备所需视图、复用缓冲区、调度链与组织归约。比如 CPU 可以缓存 MPLE 的设计矩阵，也可以在每轮迭代分批重算同样的行。两者须使用相同节点对、权重和停止条件。对应到[通用分层](算法约束与联合执行计划.md)，仍是「算子 → 求解算法 → 物理实现 → 计算核」，统计模型为这条链提供语义约束。

**统计项可以单独扩展。** 对节点对 `(i,j)`，MPLE 的变化统计量为 `g(y⁺ᵢⱼ) − g(y⁻ᵢⱼ)`，即强制有边与强制无边之差。模拟链实际删边时使用相反符号。加入三角形项只需定义全量计数和适用的增量计算，单独验证两者一致。无需复制拟合、模拟和 GOF 入口。对没有这种增量表示的模型，注册其所需的充分统计量、目标函数或采样原语，避免把所有模型限定为边翻转过程。

## 3. 参数与路由契约

| 由谁指定 | 何时解析 | 0.6.0 约束 |
| --- | --- | --- |
| 用户指定模型、`terms`、协变量、方向和观测范围 | 生成逻辑计划前 | 固定样本空间、统计项顺序和参数解释。禁用的组合给出具体字段与原因 |
| 用户指定 `ergm_fit(method=...)` | 解析算子时 | `mple` 或 `mcmc_mle` 明确求解目标，拒绝旧的 `method="auto"`。抽样要显式授权，不能通过调设备或改预算启用 |
| 用户指定负样本比例、惩罚、链数、预热、间隔、种子和容差 | 形成已解析的算法配置时 | 逐算子校验。仅在方法支持时启用，记录有效参数。禁止成本模型擅改样本量、估计方法或精度 |
| 用户指定 `engine`、执行范围与预算 | 匹配物理实现时 | `auto` 只比较本机合规实现。显式 GPU、集群或其他后端不满足约束时返回类型化错误，禁止改跑本机 CPU |

### 0.6.0 工作区的拟合规则

- Rust 调用 `ErgmFitOpts::new(terms, ErgmMethod::Mple)` 或指定 `ErgmMethod::McmcMle`。JSON 要求 `method` 字段。Python 将 `method` 设为必填关键字参数。硬件仍可传 `engine="auto"`。
- `neg_sample_ratio=0` 是默认值。正值 `r` 授权无放回抽取至多 `r × max(m,16)` 个非边，`m` 为简单图投影边数。覆盖全部非边时直接枚举。规则同样适用于 MCMC-MLE 的 MPLE 初值。
- 超出缓存阈值时，全量 MPLE 通过有序 CSR 行游标逐对计算，省去完整的节点对表和设计矩阵。总评估对数不变。样本、自助重复数和估计方法不随缓存策略改变。实现与对照结果见[统计验收](../releases/0.6.0/0.6.0阶段验收记录.md#统计契约与-cpu-求解)。

### 0.5.7 的拟合规则

**下表仅用于离线复现。** 生产调用遵循后面的目标契约，不依据旧阈值解释新请求。

令 `n` 为节点数，`m` 为投影后的简单图边数，`D` 为不含自环的可能节点对数。有向图 `D=n(n−1)`，无向图 `D=n(n−1)/2`。下面三行是请求参数，`method_used` 是结果字段，两类名称不可混用。

| 请求 | 实际求解过程 | `method_used` |
| --- | --- | --- |
| `method="auto"` | `D ≤ 500000` 全量 MPLE。更大时按 `r=max(10, neg_sample_ratio)` 计算负样本目标，依下述覆盖规则决定是否全量 | `exact_mple` 或 `sampled_mple` |
| `method="mple"` | `r=neg_sample_ratio`，默认 10。要求全节点对时显式设置 `neg_sample_ratio=0` | `exact_mple` 或 `sampled_mple` |
| `method="mcmc_mle"` | 用 MPLE 初始化，再执行多链采样与参数更新。初始化结果不得在迭代失败时冒充最终估计 | `mcmc_mle` |

负样本目标为 `r × max(m,16)`，乘法按实现饱和处理。`r=0` 或目标覆盖全部 `D−m` 个非边时枚举所有节点对。否则保留观测边，按现有抽样及校正规则选负例。`auto` 在大图上会给比例设下限，因此强制全量需要同时指定 `method="mple"` 和比例 0。新模型各自声明默认方法和近似许可，不继承 ERGM 的阈值。

**全量 MPLE 仍是伪似然估计。** `exact_mple` 中的全量仅指枚举节点对，`is_approximate` 仍为真。保留 `precision_note`、`evaluated_dyads`、标准误、收敛和退化标记。解释 `log_likelihood` 时区分对数伪似然与 MCMC-MLE 的桥接估计。禁止把不同目标、样本空间或抽样口径的 AIC / BIC 放在同一排名中。

### 目标执行链

0.6.0 要求明确指定拟合方法。MPLE 及其作为初始化的步骤默认枚举全部节点对，显式正数 `neg_sample_ratio` 才允许抽样。比例为 0 或负例目标覆盖全部非边时枚举全部节点对，其余情况使用请求比例和已声明的校正规则。负数直接拒绝。超出预算时报告所需资源，不得自动缩减样本。方法和近似许可属于统计契约，`engine="auto"` 只处理执行设备。

```text
Graph.ergm_fit / ergm_simulate / ergm_gof
  → 固定图、ID 映射、观测掩码和协变量版本
  → 校验模型与算子请求，解析 method、近似许可、种子
  → ExecutionPlanner 查询 BackendRegistry，检查布局、设备、预算
  → 绑定物理实现与各阶段核，预留工作区
  → 计算并返回估计、模拟图或 GOF，附诊断与实际执行记录
```

**只解析一次。** 统计任务把已验证的模型说明附在通用逻辑计划上。注册表沿用算子、算法、阶段与版本键，增加模型标识和语义版本作为约束。候选声明支持的方向、图投影、统计项、数据布局、设备、执行范围、确定性与工作区上界。运行时按能力匹配并裁去不可行路径。数据指纹、种子和模型参数进入计划与结果身份，避免为每个参数值重复注册核。`explain` 展示估算、解析后的方法和候选淘汰原因，运行记录另写实际迭代、采样与资源峰值。

**先处理数据未知的情况。** 仅凭 CSR 条目数无法知道去重后的 `m`。若目录缺少精确的简单图统计，`explain` 应显示有条件的全量与抽样分支，禁止用估算值决定抽样。先按预算准备观测和索引，计算精确的 `n`、`m`，再锁定有效抽样规则、核算求解预算和绑定求解实现。准备图视图也必须遵守禁止物化的约束。已解析的方法在执行和恢复期间保持不变。

以下目标记录使用 1,001 个节点、20 条非重复边的无向图。调用者显式指定比例 10，因此保留 20 条观测边并取 200 个负样本。

```text
request  model=ergm  op=ergm_fit  method=mple  neg_sample_ratio=10  engine=auto  scope=local
logical  terms=[edges]  possible_dyads=500500  observed_edges=20
resolve  algorithm=mple  sampling=case_control  effective_ratio=10  negative_dyads=200
execute  backend=cpu  layout=csr  entry=compute_ergm_fit_cpu
result   method_used=sampled_mple  evaluated_dyads=220  is_approximate=true
```

部署新求解器时区分三类错误。无效模型或协变量返回 `InvalidArgument`。显式后端未安装或设备不可用返回 `BackendNotAvailable`。已安装后端不支持请求组合或无法在预算内执行时返回 `BackendUnsupported`。正常执行到迭代上限后仍未收敛属于统计诊断，结果须带 `converged=false`，不得据此重新选择估计方法。

## 4. 图语义、资源与结果复用

- **简单图投影。** 现有拟合和 GOF 按二值简单图解释观测，忽略自环、合并重边，边权和时间不直接进入模型。无向边只计一次，孤立节点留在风险集中。模型边数独立于 CSR 的 `num_edges`。迁移保留既有行为并报告被投影的字段和边数。新模型必须声明支持的边类型和投影策略。需要权重或时间的模型在缺字段时拒绝执行。
- **协变量与缺失。** `mutual` 要求有向图，`two_star` 用无向图。校验节点属性长度、有限值、映射和顺序。明确区分未观测、禁止出现和观测为无边的节点对。对不支持的掩码直接拒绝。取子图会改变样本空间，只有用户明确选择观测子图时才裁剪，并同步重排协变量。
- **预算。** 当前 CPU 入口通过 `GraphView::with_csr` 访问完整 CSR。磁盘图物化受 `TIDEGRAPH_MAX_MATERIALIZE_BYTES` 限制，其估算不能覆盖后续求解峰值。目标按阶段累计同时存活的 CSR、简单图索引、节点对、设计矩阵、每链可变图、统计量、输出和临时缓冲。若评估 `q` 个节点对和 `p` 项统计量，仅 f64 设计矩阵就需要约 `8qp` 字节。分批重算可将该项降到约 `8bp` 字节，`b` 为批大小，仍需计算索引、节点对和 `p×p` 矩阵的内存。预算不足且无等价实现时，在大分配前拒绝。
- **可复现性。** 固定模型版本、参数顺序、输入快照、随机数生成器版本、主种子、链编号与归约顺序。每链独立维护状态，拒绝的提议不得污染下一步。断点包含当前图状态、迭代位置、随机流位置和累积量。恢复前核对全部身份。并行度改变时按声明的逐位、数值或统计等价等级验收。
- **结果交接。** 目标拟合结果附模型与算法版本、观察范围、映射与协变量指纹、有效配置和诊断。模拟与 GOF 复用拟合时核对身份和参数顺序。跨数据集应用参数需显式创建新的模拟请求并验证兼容性。缺少身份的旧结果只能用于离线对照，禁止作为有效缓存或续算输入。

## 5. ERGM 现有入口与迁移落点

| 现有源码与职责 | 目标位置和保留项 |
| --- | --- |
| [公共类型](../../crates/statistics/src/ergm/mod.rs)与[插件契约](../../crates/backend/src/plugin/mod.rs) | `crates/statistics`（`tg-statistics`）定义模型、统计项、选项、结果和验证规则。`tg-backend` 保留 `AnalyticsOp::ErgmFit / ErgmSimulate / ErgmGof` 及 `OpPrecision::StatisticalEstimator`，类型仅通过统一 Rust 门面对外公开 |
| [Graph 方法](../../crates/runtime/src/graph_handle/analytics.rs)与[Rust 门面](../../crates/tidegraph/src/lib.rs) | 使用类型化的 Graph 方法和 `*_on` 入口，序列化集中在语言和服务边界。运行时负责图视图、身份、预算和计划。统计模块复用 `BackendRegistry` |
| [CPU 插件](../../crates/analytics-cpu/src/lib.rs)与[ERGM 实现](../../crates/statistics-cpu/src/ergm/mod.rs) | `crates/statistics-cpu`（`tg-statistics-cpu`）承载模型投影、求解器和 CPU 核。CPU 插件只注册目标实现，移除旧模块的重复导出 |
| [C ABI](../../include/tidegraph.h)、[FFI](../../crates/ffi/src/lib.rs)、[Python](../../sdks/python/src/tidegraph/graph/statistics.py)、[Go](../../sdks/go/tidegraph/graph.go)、[C++](../../sdks/cpp/include/tidegraph/tidegraph.hpp) | 按新契约重新生成并核对 `tg_graph_ergm_{fit,simulate,gof}_json`、Python `ergm_*`、Go `ERGMFit / ERGMSimulate / ERGMGof` 和 C++ JSON 封装。沿用 `ffi_guard` 处理错误，字符串与图句柄分别用 `tg_string_free`、`tg_graph_free` 释放。新增大列经 Arrow C Data Interface 传递 |
| [Flight 服务](../../crates/server/src/flight/statistics.rs)和[Go 客户端](../../sdks/go/tidegraph/flight_statistics.go) | 统一使用 `ergm_fit` 和 `ergm_gof`，移除 `ergm` 别名，核对掩码与协变量顺序。远程提交与分布式求解分别登记。当前不承诺远程模拟或跨机求解 |
| [正确性测试](../../tests/parity/ergm_parity/main.rs)与[评测](../../benchmarks/examples/ergm_eval.rs) | 正确性留在 `tests/parity`。评测经[独立工程迁移](../benchmarks/评测工程边界与迁移.md)对外调用门面，保留历史指标、配置与图表的对应关系 |

**独立统计包。** `tg-runtime → tg-analytics-cpu → tg-statistics-cpu → tg-statistics`，另有 `tg-backend → tg-statistics`。模型包只依赖基础类型，负责模型、统计项和结果验证。CPU 求解包借用视图，不依赖运行时和注册表。CPU 插件只适配类型并登记能力。每个模型在两包内各有对应模块，禁止每个模型再建一组包。更新工作区、锁文件、发布顺序和架构检查，按[直接依赖表](项目目录与模块依赖.md#生产包依赖)逐边检查。ERGM 与 SBM 分别验证模型类型与求解实现，二者均复用统一存储、计划器和执行器。

### Flight 拟合与拟合优度检验

Flight 票据明确指定操作、统计协议版本和协变量顺序。下面的例子针对四个节点的图空间。省略掩码会使用全部节点。

```json
{
  "graph": "network",
  "op": "ergm_fit",
  "engine": "cpu",
  "min_required_seq": 21,
  "spec": {
    "version": 1,
    "covariate_order": "graph_node_id",
    "options": {
      "terms": ["edges", {"term": "nodeoutcov", "values": [1, 2, 40, 8]}],
      "method": "mple",
      "l2_penalty": 0.1
    }
  }
}
```

- **调用。** `ergm_gof` 用同一包装，`options` 传入相同顺序的 `terms`、等长的 `theta` 和模拟选项。旧的 `op="ergm"`、未包版本的 `spec`、未知版本或协变量顺序均返回参数错误。Rust 本地类型和本地 C ABI 的选项 JSON 无需 Flight 包装。
- **选择样本。** 使用顶层 `roaring_mask_hex` 或 `roaring_mask` 二选一，分别传入可移植 Roaring 位图的十六进制串或字节数组。空集合、越界 ID 和多余尾字节均报错。用 Go 的 `EncodeRoaring([]uint32{3, 0, 1})` 选择三个节点时，仍传原图长度为 4 的列。[运行时](../../crates/runtime/src/graph_handle/statistics.rs)按原图 ID 升序提取出 `[1, 2, 8]`。若仅保留边 0→1 和 1→3，发送者统计量为 3，接收者统计量为 10。只传三个值会报错。长度检查无法识别等长列中的错误映射，调用方需校验 ID 字典与协变量来源。
- **读取成本。** 覆盖所有节点的掩码沿用原图的整图转换限制。对于磁盘图的真子集，[子图投影](../../crates/core/src/catalog/induced.rs)只访问选中行所在的块，两遍分别确定边数和填充输出。只在请求使用隐式 `nodematch` 时读取节点类型列。当前需要读取整列类型，完整的选中子图和后续求解状态仍需驻留主存。
- **结果。** 拟合返回每个统计项的估计、标准误、检验值、观测值、可空的三项 MCMC 诊断和一行协方差。若有 p 个统计项，`covariance` 是宽度为 p 的非空定长 Float64 列表，按行拼接得到与统计项同序的 p×p 矩阵。GOF 逐行返回类别、标签、分箱编号、观测值、模拟摘要和检验值。结果行数读取 `result_rows`，获取 Flight 信息时使用未知行数 `-1`。
- **快照。** 响应元数据包含 `statistics_version`、`covariate_order`、`applied_seq`、`graph_num_nodes`、`num_nodes` 和 `masked`。序号是本次读到的快照水位，`min_required_seq` 只约束下限。拟合与 GOF 是两个请求，复用前需核对图空间、快照、掩码内容、统计项顺序和协变量版本。服务端尚未替调用方绑定这两次请求。

### 模块与接口的最小边界

完整目录与依赖见[计算与求解](项目目录与模块依赖.md#计算与求解)和[生产包依赖](项目目录与模块依赖.md#生产包依赖)。[F3 统计模型与求解](../releases/0.6.0/大型文件拆分与验收.md#f3-统计模型与求解)列出原文件的迁移顺序。SDK 只引用公开契约。

```text
crates/statistics/src/
  ergm/          模型、统计项、参数与验证规则
  sbm.rs         固定分组约束、组对结果和不可估计原因
  result.rs      公共诊断和结果身份，各算子保留专有字段
crates/statistics-cpu/src/sbm.rs  按逻辑边计数的常驻核与分块核
crates/statistics-cpu/src/ergm/
  observation.rs 只读观测与简单图投影
  state.rs       每链可变状态、提议与撤销
  mple.rs        节点对选择、校正与 IRLS 迭代
  mcmle.rs       初始化、模拟与参数更新
  simulation.rs  多链采样与模拟图生成
  gof.rs         观测与模拟分布比较
  kernels/       统计量增量、数值归约与分箱
```

原生插件只在准备时把类型化请求与借用视图交给上述模块。求解器显式接收已分配的工作区、随机流和取消信号。核读取切片和只读配置，写入调用方提供的输出区，状态更新由链的持有者提交。统计项参数与方法选项保留各自的 Rust 类型，JSON 仅用于已有的语言或服务边界。新增模型只实现自己支持的算子，共用诊断字段，不强制实现 ERGM 专有字段。

### 固定分组 SBM 的调用与成本

[模型](../../crates/statistics/src/sbm.rs)假设所有节点对都可观测，调用方按内部节点 ID 提供每个节点的组号。下例使用[六节点样例](../benchmarks/统计模型开发与验收规范.md#示例用例--固定分组-sbm)。按下三角顺序返回组对，组内概率分别为 2/3 和 1/3，组间概率为 1/3。

```python
import tidegraph as tg

edges = [(0, 1), (1, 2), (0, 3), (1, 4), (2, 5), (3, 4)]
g = tg.import_edges([(u, v, 1.0) for u, v in edges], directed=False)
fit = g.sbm_fit([0, 0, 0, 1, 1, 1], group_count=2, method="analytic_mle", engine="cpu")
print(fit.pairs, fit.execution["plan"]["kernel"])
```

Rust 调用方先执行 `g.sbm_groups(&labels, group_count)?`，再把借用的分组与 `SbmFitOptions::new(SbmMethod::AnalyticMle)` 交给 `explain_sbm_fit` 或 `sbm_fit`。分组持有弱引用，可用于共享同一底层快照的克隆。重载数据、合并变更或切换到其他图后必须重新绑定。未合并增量会被拒绝。绑定时只能验证长度与取值，调用方需核对外部标签的顺序。弱引用不能代替跨进程的数据版本。

[计划器](../../crates/runtime/src/planner/sbm/mod.rs)按方法、图方向、后端和存储能力绑定[注册项](../../crates/analytics-cpu/src/statistics.rs)，拒绝版本错配和重复实现。内存选 `sbm_analytic_cpu`，IPC 与 GraphAr 选 `sbm_analytic_ooc_stream`。两个[入口](../../crates/statistics-cpu/src/sbm.rs)共用逐行计数逻辑。单遍扫描没有二次命中，不保留额外的只读块副本。当前没有 GPU 核和分布式求解器。

组数为 K，最大度为 D。新增主存申请包含 K 个组大小、K(K+1)/2 个组对、4D 字节的乱序行暂存和磁盘路径的一块解码窗口。组数很大时输出表本身就可能超预算。分组输入由调用方持有，Python 绑定另需一份 u32 输入与结果转换空间。Rust 返回值持有输出配额，释放结果时归还。计划峰值不含外部语言对象、文件系统缓存和解码器内部的额外分配。取消在块边界与计数批次检查，不能打断正在进行的单块解码或单行排序。

### 固定分组 SBM 的本地 SDK

[公共头文件](../../include/tidegraph.h)中的 `tg_graph_sbm_fit`、[C++](../../sdks/cpp/include/tidegraph/sbm.hpp) 的 `graph.sbm_fit(labels, group_count, "analytic_mle", TG_ENGINE_CPU)` 和 [Go](../../sdks/go/tidegraph/graph_sbm.go) 的 `graph.SBMFit(ctx, labels, groupCount, "analytic_mle", tidegraph.EngineCPU)` 都调用同一套 Rust 求解器。三者只支持本机图。Go 需本地原生绑定。显式 GPU 请求在缺少实现时失败。调用方保证组号对应当前图的内部节点顺序，禁止在调用中修改组号。

| 数据 | 约定 |
| --- | --- |
| 组号输入 | 长度等于节点数，类型为 Arrow UInt32，偏移和缺失值数均为 0。组号小于组数。C 必填指针齐全后，Rust 接管数组并在返回前释放，失败也遵守这一规则。输入 schema 由调用方持有。C++ 和 Go 只在同步调用期间借用数组 |
| 组大小 | UInt64，保留空组。返回长度等于声明的组数 |
| 组对 | 先按 `right`、再按 `left` 递增，`left ≤ right`。结构列依次为两个 UInt32 组号、两个 UInt64 计数 `possible_dyads` 和 `observed_edges`、可空 Float64 概率 |
| 不可估计 | 没有可观测点对时概率为空，对应 Rust 的 `no_dyads`、C 的 Arrow 有效位 0、C++ 的空 `std::optional`、Go 的 `HasProbability == false`。有点对但没有边时，概率为有效的 0 |
| 合计和观测 | 全图可能点对与已观察边数为两个 UInt64 标量。执行 JSON 仅含计划、求解耗时和实际访问块数，不传分组大数组 |

[C 边界](../../crates/ffi/src/api/sbm/mod.rs)把求解器的结构数组投影成列。设 `P = K(K+1)/2`，求解结果尚未释放时另需 `8K + 32P + ceil(P/8)` 字节数据缓冲。按列申请预算，任何列申请失败都不交出部分输出。投影成本独立于求解计划的 `peak_bytes`，还需另计 Arrow 元数据、执行 JSON 和宿主语言对象。C 调用方独立释放两个顶层数组及两个 schema，执行字符串交给 `tg_string_free`。不要再释放子列。C++ 和 Go 在原生列有效期内复制到语言自有对象，可在图销毁后使用。Go 的 `ctx` 在进入原生调用前检查，正在运行的本机求解目前无法由 Go 中断。

### 固定分组 SBM 的 Flight 协议

图已在 `tidegraphd` 挂载时，[Python RemoteClient](../../sdks/python/src/tidegraph/remote.py) 和 [Go Client](../../sdks/go/tidegraph/flight_sbm.go) 可以把已知分组发给同一台服务器。两次请求均使用有目标空间读权限的业务凭证。Worker 加入令牌只用于计算集群。求解仍由该快照的 Rust 计划器执行，支持常驻与分块 CPU 核。显式指定不支持的后端会报错。

1. 客户端通过 Flight `DoGet` 发送 `{"op":"sbm_snapshot","version":1,"graph":"demo","min_required_seq":0}`。服务端返回一行 `num_nodes: UInt64`、`applied_seq: Int64`、`snapshot_id: Utf8`。节点名顺序、方向、拓扑及关联列、存储布局、空间名和水位共同决定身份。未压实的增量、过低水位或缺失空间会使请求失败。
2. 调用者按服务端节点 ID 顺序准备组号。快照 ID 只能发现查询与求解之间的变化，无法证明外部标签表一开始就与图对齐。调用者应保存建表时的节点映射，发生冲突时重新核对，禁止自动换成最新 ID 重试。
3. 客户端在 `DoExchange` 设置 `x-tidegraph-operation: sbm_fit`，发送不超过 16 KiB 的命令。命令包含 `op="sbm_fit"`、`version=1`、`graph`、`num_nodes`、`applied_seq`、`snapshot_id`、`group_count`、`method="analytic_mle"` 及可选的 `engine`。允许命令和 schema 同帧，也允许先发独立命令。后一种情况下，紧邻的 schema 帧可原样重复命令一次。其他重复和改写均失败。
4. 上传表仅有 `node_id` 和 `group_id` 两列，均为无空值的 `UInt32`，每批 1 至 65,536 行。跨批的节点 ID 必须从 0 到 N−1 连续递增，组号小于 K。空图仅传 schema。服务器取得并校验快照后一直持有同一个图句柄。上传期间同名空间被替换，不影响已绑定的任务。
5. 返回 `left, right, possible_dyads, observed_edges, probability, right_size`。前两列为 `UInt32`，概率为可空的 `Float64`，其余列为 `UInt64`。依次枚举 `right=0..K−1` 和 `left=0..right`。每个 `right` 的组大小从对角行取一次。没有可观测节点对时概率为空。schema 元数据包含 `statistics_version=1`、请求身份、组数、总可能点对数、总观测边数和 `execution` 报告。客户端核对页序、空值、计数与身份，收到流结束后才返回完整结果。

**通信量。** [`TRAFFIC_MODEL_SBM`](../../crates/server/src/flight/sbm.rs)声明一次快照查询和一次双向流。N 个节点上传两列，共 8N 字节。令 R=K(K+1)/2，返回组对的定宽列共 40R 字节，另有有效位、对齐、命令和 IPC 元数据。消息数随输入和输出页数增长，与跨分区边界点数无关。服务端 `/metrics` 公开 `tidegraph_sbm_rx_bytes_total`、`tidegraph_sbm_tx_bytes_total`、`tidegraph_sbm_messages_received_total` 和 `tidegraph_sbm_messages_sent_total`。计数器按服务实例累加接收或交给传输层的 Ticket 与 FlightData 的 Protobuf 长度和条数。计数包含已处理的失败流，不含 HTTP/2 封装、鉴权头和重传。已交给传输层的消息不代表客户端已经消费。Worker 超步另计。

**成本与边界。** [快照指纹](../../crates/runtime/src/identity/content.rs)在获取和绑定时各读一次图，磁盘图一次只打开一个读窗口。这两次校验没有计入求解报告的 `chunks_read`。服务端为标签申请 4N 字节，求解器借用这列，另持有 K(K+1)/2 个组对。每次最多投影 P=16,384 行，Arrow 数据列额外申请 `40P + ceil(P/8)` 字节。Flight 可继续拆小传输批次。上述字节不含解码、传输、元数据和客户端对象。Go 与 Python 的 `SBMFit` 和 `sbm_fit` 会收集全部组对。`SBMFitBatches` 和 `sbm_fit_batches` 将检查过的 Arrow 批次交给回调，只保留组大小和计数，避免客户端保留全部组对。Python 可保留批次引用，Go 跨回调保留时必须调用 `Retain`，用毕 `Release`。回调失败会取消流，末尾的总数核验仍可能失败，外部写入应等整个调用成功再提交。服务端仍持有全量组对。计时应分开记录指纹、上传、求解和回传。[跨进程验收](../releases/0.6.0/0.6.0阶段验收记录.md#t6-远程分组与快照校验)给出复现入口。

### 迁移顺序与回退

| 任务 | 具体改动 | 切换证据与回退方式 |
| --- | --- | --- |
| T0 冻结行为 | 留存三种拟合请求、模拟与 GOF 的输入、默认值、输出字段、失败类型和固定种子。加入阈值两侧、全负样本覆盖与重复边用例 | 以 0.5.7 的公开入口和独立枚举为双重参照。基线有歧义时冻结切换并记录待裁决差异 |
| T1 提取契约 | 迁出 `ErgmTerm`、`ErgmMethod`、选项和结果。定义新契约的序列化名称、字段、默认值和可选项 | 仓库内调用方迁至新门面，新请求往返一致。旧样例用于独立结果对照 |
| T2 提取模型 | 拆出 `prepare_terms`、`SimpleErgmGraph`、`DynamicErgmGraph`，分离不可变观测、邻接索引和每链状态 | 15 项统计量与独立重算一致。加入、删除、拒绝与回滚后状态正确。新求解器仅消费已校验的输入 |
| T3 拆分求解与核 | 独立迁移 `enumerate_or_sample_dyads`、`fit_mple_internal` 和缓存 / 分批 IRLS，再迁 `fit_mcmc_mle_internal`、`sample_tnt_multi_chain`、链诊断与 GOF 汇总 | 逐个求解器用测试夹具对照新旧结果，保留采样校正和诊断。失败时仅撤销该方法的新注册，不跨方法回退 |
| T4 接入统一计划 | 插件按已解析的方法匹配能力，增加阶段预算、取消、链状态回收、结果身份与执行记录 | 同方法两条实现对照，显式设备约束、零物化预算及错误路径可复现。撤销新注册时仍执行原有安全检查 |
| T5 迁移调用方 | 逐一核验本地 SDK、C ABI、Flight、旧报文拒绝和离线评测报告。删除重复实现前确认所有入口使用新路径 | 在测试环境对照，生产只执行一个版本。保留上一版发布包供整版回退，删除生产兼容分支。回退时隔离新缓存及断点，拒绝未知格式 |
| T6 验证扩展 | 以固定分组 SBM 验证第二个模型。将新模型、新求解算法和加速核分别注册与评测 | 独立通过[统计验收](../benchmarks/统计模型开发与验收规范.md)后纳入 0.6.0 整版检查。可单独撤销相应注册，不影响 ERGM |

## 6. 后续扩展边界

| 需求 | 应增加的能力 | 首要验证条件 |
| --- | --- | --- |
| 新 ERGM 结构效应 | 模型统计项、全量参考值、需要时增加变化统计量核 | 方向、边翻转、参数顺序和协变量一致 |
| 已知或未知分组的随机块模型（SBM） | 声明分组已知与否和参数可识别性，分别注册估计或推断方法 | 已知分组用解析解。未知分组按标签置换等价验收 |
| 时序 ERGM、分离形成与消失的 STERGM | 有序图快照、风险集、形成与解除条件、时间对齐 | 严禁越过观测时间边界，核对各时间段有效节点对 |
| QAP / MRQAP 等置换检验 | 注册检验算子，声明零假设、置换分布和统计量 | 验证行列同步置换、协变量对齐与零假设下的校准，不强设拟合和模拟接口 |

R 的 [statnet ergm 手册](https://statnet.r-universe.dev/ergm/doc/manual.html)可以作为术语与外部结果对照。比较前固定版本、模型定义、统计项参数化、惩罚、估计和误差口径。外部对照仅用于独立验证，生产构建无 R 依赖。TG 不承诺兼容任意 R 公式或所有统计项。
