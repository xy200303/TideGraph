# Rust 计算组件实测

[Rust 组件选型](../architecture/Rust计算组件选型.md) · [工作区与 BFS](../architecture/图存储与计算执行工作区.md) · [0.6.0 任务与验收](../releases/0.6.0/分阶段重构计划.md#rust-计算组件的实施与验收) · [复测工程](../../benchmarks/rust_components/)

**选择前沿表示时要把建立索引的时间也算进去。** 在 8,388,608 个节点、12.5% 活跃的合成测试中，紧凑位图的总耗时比复用布尔数组低。活跃比例增加到 50% 后，直接读取已存在的距离数组在两批实验中都更快。这些数字用于挑选 W3 的实验组。完整 BFS 的路由仍需独立验收。

| 数据 | 单层成员查询 | Rayon 初始化 |
| --- | --- | --- |
| 第一批 | [汇总](samples/rust_components/summary.csv) · [进程 1](samples/rust_components/samples-1.csv) · [进程 2](samples/rust_components/samples-2.csv) · [进程 3](samples/rust_components/samples-3.csv) | [20 次原始计数](samples/rust_components/jobs.csv) |
| 同机复测 | [汇总](samples/rust_components/repeat/summary.csv) · [进程 1](samples/rust_components/repeat/samples-1.csv) · [进程 2](samples/rust_components/repeat/samples-2.csv) · [进程 3](samples/rust_components/repeat/samples-3.csv) | [20 次原始计数](samples/rust_components/repeat/jobs.csv) |

## CPU Pull 单层成员查询

[测试源码](../../benchmarks/rust_components/frontier/src/main.rs)与[锁定版本](../../benchmarks/rust_components/frontier/Cargo.lock)独立于 TG 核心。下表保留第一批数据，同机复测单列。每批的测试条件相同。

Windows x64，AMD Ryzen 7 H 255，8 核 16 线程，Rust 1.98.1，独立 Cargo Release 进程，单线程。每个场景生成固定种子的有序、去重活跃 ID 和 131,072 行随机前驱，每行最多 8 次成员查询，命中即停。用有序列表二分查询作为独立参考，逐行核对。每进程每场景预热 3 次、计时 15 次，轮换六个候选的执行次序。3 个进程合计 1,620 条有效计时，每个单元格汇总 45 条样本。下表是准备加查询的耗时中位数，单位为 ms。

| 节点域 | 活跃比例 | 查距离 | 新建 bool | 复用 bool | 复用 u64 位图 | FixedBitSet | Roaring |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 262,144 | 0.09766% | 1.672 | 1.051 | 1.025 | 0.930 | 1.051 | 20.468 |
| 262,144 | 12.5% | 2.204 | 1.623 | 1.661 | 1.682 | 1.897 | 6.454 |
| 262,144 | 50% | 2.341 | 1.954 | 1.916 | 2.091 | 2.094 | 5.445 |
| 8,388,608 | 0.09766% | 8.182 | 7.185 | 4.845 | 1.642 | 1.678 | 43.064 |
| 8,388,608 | 12.5% | 8.165 | 8.744 | 5.684 | 4.191 | 4.381 | 55.077 |
| 8,388,608 | 50% | 5.242 | 11.401 | 7.522 | 11.474 | 11.230 | 106.535 |

- `dist` 复用已有距离，额外掩码为零。`bool_new` 包括申请和释放。`bool_reuse`、`u64_reuse`、`fixed` 在计时前分配，计时包含清空与重建。u64 组模拟 TG 位布局，使用已验证的局部 ID，省略可增长检查，未直接调用 TG。`roaring` 测清空后逐个插入及随机查询，未评估批量构造和集合运算。
- 节点域 8,388,608 时，[Rust bool](https://doc.rust-lang.org/reference/types/boolean.html) 掩码的元素占 8 MiB，紧凑位图有效载荷为 1 MiB。活跃 12.5% 时 FixedBitSet 的 p50 为 4.381 ms，复用 bool 为 5.684 ms。活跃 50% 时 FixedBitSet 单独的准备阶段 p50 为 8.524 ms，直接查距离总计 5.242 ms。不同阶段的中位数不可直接相加。
- 262,144 个节点时，复用 bool 在两个较密场景的 p50 更低。部分差异随进程改变。没有足够证据说明手写位图稳定胜过 FixedBitSet。优先选择能消除重复代码的实现，并保留性能复核。
- 测量只覆盖已经选定 Pull 之后的成员检查。未计入活跃 ID 生成、图读入、BFS 其他步骤、Push、真实图的局部性、并行竞争、磁盘、GPU 或网络。低活跃度时可能直接走 Push。不能把表中比例当作自动调度阈值，也不能推论 Roaring 在压缩存储或批量求交上慢。
- `summary.csv` 给出每场景的 p50、p95、准备和扫描分项、各进程 p50。p95 使用最近秩。首轮、受限内存、实际图和端到端性能仍需通过正式评测工程确认。

### 同机复测

下表只列出两个适合交叉检查的负载，节点域均为 8,388,608，每格为总耗时 p50 / p95，单位 ms。

| 活跃比例 | 方法 | 第一批 | 同机复测 |
| ---: | --- | ---: | ---: |
| 12.5% | `dist` | 8.165 / 10.796 | 8.018 / 12.982 |
| 12.5% | `bool_reuse` | 5.684 / 8.398 | 6.624 / 10.402 |
| 12.5% | `u64_reuse` | 4.191 / 6.224 | 4.128 / 5.543 |
| 12.5% | `fixed` | 4.381 / 7.627 | 4.280 / 5.843 |
| 50% | `dist` | 5.242 / 7.290 | 4.797 / 6.340 |
| 50% | `bool_reuse` | 7.522 / 10.351 | 6.984 / 8.382 |
| 50% | `u64_reuse` | 11.474 / 14.133 | 11.147 / 13.599 |
| 50% | `fixed` | 11.230 / 12.596 | 11.169 / 15.824 |

按相同种子和循环次序复测，各场景的命中行数相同。两批分别统计，不能将同机结果当成跨平台证据。高活跃率下读取距离省去生成掩码的开销，前提是本轮距离只读且确实编码当前层。`u64_reuse` 与 `fixed` 在部分负载接近。保留 TG 位图或改用库，要在真实访问接口和相同越界契约下测量。

## Rayon 初始化次数

[实验源码](../../benchmarks/rust_components/rayon_jobs/src/main.rs)与[独立锁文件](../../benchmarks/rust_components/rayon_jobs/Cargo.lock)固定 Rayon 版本。每批都用单独的进程，设置 `RAYON_NUM_THREADS=8`，对 262,144 个位置执行 `for_each_init`。初始值仅为任务序号，初始化时计数器加一。

| 批次 | 执行次数 | 最小值 | 中位数 | 最大值 |
| --- | ---: | ---: | ---: | ---: |
| 第一批 | 20 | 64 | 473.5 | 1,355 |
| 同机复测 | 20 | 419 | 1,208.5 | 1,860 |

[Rayon 的初始化语义](https://docs.rs/rayon/1.12.0/rayon/iter/trait.ParallelIterator.html#method.for_each_init)允许初始化次数随任务划分改变。累计次数无法推出同时存活的缓冲数，也无法推算 Brandes 的真实分配量。W1 和 W4 验收应测大数组的实际分配次数、独占槽上限和峰值字节。初始值很小时仍可直接用任务初始化。

## 复测方法

在仓库根目录执行。只核对归档需要 Python 3.9 或更新版本。重新采集需要 Rust 工具链和两份独立锁文件对应的依赖。第一条命令校验两批归档，第二条在指定的新目录运行两项实验。

```shell
python benchmarks/rust_components/check.py
python benchmarks/rust_components/check.py --run benchmarks/rust_components/runs/local-01
```

[校验脚本](../../benchmarks/rust_components/check.py)检查场景、重复编号、命中数、准备与扫描时间之和、分位数及 Rayon 计数。`--run` 拒绝覆盖已有目录。复测时另记处理器、系统、编译参数、线程和背景负载。计时变化与任务划分变化均允许。首批和复测的绝对耗时、初始化次数都不作为通用 CI 阈值。

评测向 TG 迁移时，在独立工程经公开入口对照完整算子。记录分配峰值、物化与跨机流量，按[统一回归规则](算子开发者评测指南.md#4-建议的统一入口与回归规则)决定是否启用候选。并查集替换、GPU 成功路径和多机吞吐未在这两个实验中测量。
