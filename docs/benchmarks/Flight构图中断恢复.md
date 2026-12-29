# Flight 分区构图中断恢复

[验收项 P1-02](../releases/0.6.0/八项优化实施与验收.md)要求分区直接向共享目录交付图，进程退出后不重复提交源行。这里用同一套进程测试覆盖两处中断。Windows x64 已验证回环通信与本地磁盘。真实跨主机部署、网络分区、共享卷故障和掉电持久性仍待验证。

## 输入和判定

[测试入口](../../crates/distributed/src/jobs/topk/recovery/mod.rs)只编入开启 Flight 的 Rust 测试二进制。每轮新建一个协调器和两个 CPU Worker 进程。它们只访问测试目录，使用新作业号和输出授权。测试不接管已有服务。退出点仅存在于测试代码中。

输入为 129 个一维向量。节点 0 的值是 0，其余均为 1。用归一化余弦相似度，阈值 0.5，每行取 4 个邻居，每块 16 行。分区 0 写块 0 至 4，分区 1 写块 5 至 8，末块只有一行。参考解直接按 ID 递增取前四个非零且不同于源点的节点。第 0 行为空，其余行的权重均为 1，量化值为 255。最终有向图应有 512 条边，无自环。

| 轮次 | 中断位置和可见性 | 重启后应有的行为 |
| --- | --- | --- |
| `tile` | Worker 1 算完最后一块，等另一分区提交后，在自身最后一块提交前以 41 退出。构图必须报错，最终目标不可见 | 保留 8 份提交，未确认的清理请求计数为 1 |
| `manifest` | 新协调器通过注册的构图实现写分区。写入器验收两份凭据后，在发布清单前以 42 退出。目标仍不可见 | 命中 8 块，只算 1 块。已有提交记录的字节不变 |
| `finish` | 通过公开计划器重新构图并发布 | 命中 9 块，计算 0 块。两个分区完整覆盖 129 行，每块仅有一份第 0 代提交 |

第 1、3 轮都用 `ExecutionPlanner::build_top_k_stream`。第 2 轮由测试持有写入器，以便精确控制凭据验收与发布之间的退出点。[进程控制](../../crates/distributed/src/jobs/topk/recovery/processes.rs)检查子进程状态、每轮结束时的提交内容和目标可见性。两个非零退出码符合预期时，外层测试命令应成功。若出现 `failed` 标记、超时或退出码不符，保留现场并改用全新目录重测。

## 本机复现

在仓库根目录执行。Rust 测试默认使用私有临时目录。留存原始证据时给出绝对路径，父目录必须存在，末级目录由测试独占创建。Cargo 启动单元测试时工作目录为所属 crate。复核完整目录需 Python 3.10 以上及 PyArrow，本机用 PyArrow 23.0.1。检查归档 JSON 只需要 Python 标准库。

```powershell
$env:TG_TEST_RECOVERY_LOCAL_DIR = Join-Path (Get-Location) ("flight-recovery-" + [guid]::NewGuid())
$env:RAYON_NUM_THREADS = "1"
$env:TIDEGRAPH_MAX_MATERIALIZE_BYTES = "0"
cargo test --locked -p tg-distributed --features flight --lib -- jobs::topk::recovery::flight_partition_restart --exact --test-threads=1 --nocapture
python -X utf8 benchmarks/verify/verify_flight_recovery.py "$env:TG_TEST_RECOVERY_LOCAL_DIR"
python -X utf8 benchmarks/tests/test_verify_flight_recovery.py -v
python -X utf8 benchmarks/verify/verify_flight_recovery.py benchmarks/results/flight-recovery-windows.json
```

[独立脚本](../../benchmarks/verify/verify_flight_recovery.py)不导入 TG。它按分区检查块归属，重新计算作业身份、代次、源行、边数及两个 Arrow 文件共同构成的校验值。再用 PyArrow 读取已发布的 Parquet，逐行核对偏移、邻居顺序和两种权重。它还检查监听地址类别、退出标记及两端流量。完整目录检查通过也不能替代进程运行期间对中间状态的断言。

[反例测试](../../benchmarks/tests/test_verify_flight_recovery.py)在临时副本中翻转末块的 Arrow 字节、修改末行最后一个同分邻居、篡改计数和网络类别。每个反例都必须失败。未指定本机目录时只运行归档用例。[CI](../../.github/workflows/ci.yml) 在单线程 Flight 测试中保留完整输出，使用独立 Python 环境校验目录和反例。测试结束后请在新终端运行其他 Rust 测试，避免复用已存在的目录。

## Windows 回环实测

调试构建，单个 Rayon 线程，整图物化上限为 0。数据取自[归档计数](../../benchmarks/results/flight-recovery-windows.json)。传输列为协调器发送和接收的 Flight 应用层字节，含交换元数据，排除 HTTP/2、TCP 及共享盘读写。作业标识长度可改变控制报文大小，验收时以当次两端计数为准。

| 轮次 | 已提交块 | 已确认计算块 | 命中块 | 分区凭据 | 结果页字节 | 发送帧 | 发送字节 | 接收字节 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tile | 8 | 5 | 0 | 1 | 0 | 7 | 5812 | 919 |
| manifest | 9 | 1 | 8 | 2 | 0 | 8 | 5830 | 1531 |
| finish | 9 | 0 | 9 | 2 | 0 | 8 | 5826 | 1531 |

首轮只有分区 0 返回凭据，所以 `anchor_tasks` 为 5。退出的 Worker 另有 3 块已提交，末块还未提交。首轮只能对照存活方流量的下界。后两轮协调器的收、发与两个 Worker 的发、收总量分别相等。每轮依然安装 2 页候选，合计 4624 字节。命中全部断点可以省去评分，候选下发和分区写出仍有开销。

## 跨机验收

需要两台独立 Worker 主机和一个协调器角色。预先在各机同一源码版本上运行 `cargo test --locked -p tg-distributed --features flight --lib --no-run`，避免把编译等待计入同步。使用隔离可信网络，测试使用明文 HTTP/2。每个角色只持有其所需的专用临时权限。禁止复用生产令牌、输出目录和监听端口。

| 环境变量 | 各机取值 |
| --- | --- |
| `TG_TEST_RECOVERY_ROLE` | 分别为 `worker-0`、`worker-1`、`controller` |
| `TG_TEST_RECOVERY_ROOT` | 预先建好的同一个私有空共享目录的本机绝对路径，可用不同挂载点。卷须支持跨机锁、独占创建、原子重命名和文件可见性 |
| `TG_TEST_RECOVERY_PEERS` | 相同顺序的两个不同非回环 IP 和固定端口，以逗号分隔。支持 `IPv4:port` 或 `[IPv6]:port`。不得使用通配、组播或主机名 |
| `TIDEGRAPH_JOIN_TOKEN` | 通过受保护的环境变量注入同一个非空测试令牌，禁止写入命令行、报告和归档 |

在各机的新终端中设置上述四项，勿设置本机留存路径和内部子进程变量。三个角色在同一时间窗口内各执行一次下列命令。进程控制器对每次等待和子进程运行分别设 120 秒上限。末块注入点等待另一分区提交的上限为 60 秒。

```sh
cargo test --locked -p tg-distributed --features flight --lib -- jobs::topk::recovery::flight_partition_restart --exact --test-threads=1 --nocapture
```

三方命令均成功后，在协调器上执行 `python -X utf8 benchmarks/verify/verify_flight_recovery.py "$TG_TEST_RECOVERY_ROOT" --require-external`（POSIX shell）。该选项拒绝单独的 JSON、回环记录和与 Worker 实际监听地址类别不符的汇总。两个不同的 IP 仍可能属于同一主机。验收人必须另核对主机清单、部署版本、共享卷和进程日志。

保留 `evidence.json`、各轮的 `controller.json`、`worker-*.json`、启动和退出标记、`output` 中的断点与最终图。首轮的 Worker 1 在写流量报告前退出，应缺少该报告。不要把可能含内部信息的整份目录提交到公开仓库。以三方日志、独立文件复核和实际主机核验共同判定进程中断项，网络故障与掉电实验分别记录。
