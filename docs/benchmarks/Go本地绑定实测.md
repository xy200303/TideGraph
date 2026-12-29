# Go 本地绑定评估与实测

[整体评估](../architecture/架构评估与依赖选型.md) · [独立基准源码](../../benchmarks/go_ffi/) · [C 头文件](../../include/tidegraph.h) · [现有 Go SDK](../../sdks/go/README.md)

**建议增加可选的 purego 本地绑定，优先覆盖整图和批量调用。** 对只接入远程服务的用户，保持默认的纯 Go 客户端。对已经部署本地 cgo 的用户，保留现有接口和编译方式。实验模块独立于 SDK，生产包尚未提供 `tidegraph_purego` 标签。

## 三种部署方式

| 需求 | 选择 | 编译和部署成本 | 应用边界 |
| --- | --- | --- | --- |
| 进程外服务、集群访问、客户端无需原生库 | 默认 Go gRPC / Arrow Flight | 可关闭 cgo。服务端单独部署 | 网络有固定延迟和故障边界，使用批量流、超时、取消和背压 |
| 本地计算、Go 构建机不装 C 编译器 | 提议 `CGO_ENABLED=0` 与 `-tags tidegraph_purego` | 在目标平台发布匹配的 Rust 动态库。Go 的交叉编译不能替代本地库的构建和运行验证 | 适合离线导入、构图、分析、批次读取。使用前确认平台与所需能力 |
| 已有本地应用、频繁标量查询、依赖 Arrow Go 的 C Data 包 | 现有 `CGO_ENABLED=1` 与 `-tags tidegraph_cgo` | 需要兼容的 C 工具链、头文件和原生库 | 保留编译期类型检查、现有覆盖和性能基线 |

purego 省去 Go 构建阶段的 cgo 桥接。Rust 库仍在同一进程中使用 CPU、内存和线程。两种本地绑定都需要管理句柄、原生错误和 ABI 兼容性。原生库崩溃仍可能终止宿主。需要故障隔离时使用远程模式。

## Windows x64 实测

环境为 Windows amd64，AMD Ryzen 7 H 255，Go 1.26.0，测试进程 `GOMAXPROCS=16`，GCC 10.3.0（TDM64），Rust 1.98.1 MSVC，TG 0.5.7 默认 CPU Release，同一份 `tidegraph_ffi.dll`。实验模块锁定 [purego v0.11.3](https://github.com/ebitengine/purego/tree/v0.11.3)，许可证为 [Apache-2.0](https://github.com/ebitengine/purego/blob/v0.11.3/LICENSE)。Go 测试二进制统一使用 `-ldflags '-s -w'`。该机的 cgo 测试程序带调试信息时无法启动，去掉调试信息后通过。

两组都通过 C ABI 调同一个 Rust 实现。输入为 4,096 个节点、4,096 条边的有向环。构造图和解析符号均在计时外。标量查询重复读取节点 0 的度，输出位置复用。BFS 从 0 出发，每次将 4,096 个 `u32` 复制到 Go 并调用原生释放函数。这个测试测量绑定与算子总耗时，未经过 SDK 的锁和上下文检查。

| 工作负载 | 绑定 | 每次耗时中位数 | 7 轮最小到最大值 | Go 分配中位数 |
| --- | --- | ---: | ---: | ---: |
| 单点度查询 | cgo | 90.07 ns | 88.03–96.16 ns | 0 B，0 次 |
| 单点度查询 | purego | 635.8 ns | 590.3–707.0 ns | 96 B，3 次 |
| BFS 含复制和释放 | cgo | 377.098 μs | 335.091–408.518 μs | 16,408 B，2 次 |
| BFS 含复制和释放 | purego | 356.820 μs | 313.491–408.187 μs | 16,615 B，10 次 |

两种模式顺序执行，各项每轮目标 1 秒。单点查询耗时比约 7.06，逐节点跨语言调用会放大差距。BFS 的测量范围重叠，无法据此判定哪种更快。分配数只统计 Go 堆，未计 Rust 分配或进程峰值。样本不涉及 GPU、生产图、其他架构、加载冷启动和并发长尾。

<details>
<summary>各轮原始耗时，按执行顺序，单位 ns/op</summary>

| 绑定及操作 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| purego 度查询 | 707.0 | 635.8 | 590.3 | 615.9 | 663.0 | 634.8 | 684.5 |
| purego BFS | 408187 | 341819 | 313491 | 353357 | 393448 | 356820 | 388766 |
| cgo 度查询 | 92.41 | 96.16 | 88.46 | 88.03 | 90.07 | 89.89 | 90.42 |
| cgo BFS | 383652 | 384197 | 408518 | 377098 | 342125 | 343958 | 335091 |

</details>

### 实际覆盖

- [公共测试](../../benchmarks/go_ffi/ffi_windows_test.go)核对两条路径的导图结果、度数和每个节点的 BFS 距离。两组均使用原生句柄。ABI 2 的 BFS 返回 Arrow UInt32，Go 在释放数组和模式前复制切片。上表的旧缓冲区计时仅用于对照，不能代表 ABI 2 的调用成本。
- [purego 测试](../../benchmarks/go_ffi/pure_windows_test.go)在 0.6.0 开发分支绑定 9 个命名符号。分数由 `tg_graph_pagerank` 返回，图和模式释放后才读取，最后调用数组的释放回调。在 `0→1、1→2、2→1` 上检查阻尼 0.5 的 PageRank 结果 `[1/6, 4/9, 7/18]`，误差小于 `1e-6`。在同一系统线程核对空指针调用返回的状态码和错误消息。
- Arrow CSR 导出验证三列数组长度，调用三对原生数组和模式的释放回调，确认六个 `release` 指针均已清空。[cgo 基线](../../benchmarks/go_ffi/cgo_windows.go)在编译期检查关键大小和回调偏移。CSR 测试仅验证这一方向的描述符和释放，未覆盖 Arrow 导入、CSR 列值解码、跨进程共享或 Go 回调。
- 0.5.7 对照版头文件和 Rust 导出的 144 个符号通过 `scripts/check_abi.py` 检查。按 [cgo 源文件](../../sdks/go/internal/ffi/cgo.go)中的 `C.tg_*` 静态引用计，覆盖 143 个不同符号。`tg_load_features_csv` 使用扩展入口 `tg_load_features_csv_ex` 代替。符号存在、布局匹配和行为一致要分别验证。

### 复现

在仓库根目录新开 PowerShell 会话，使用 Windows amd64、Go 1.26 和 Rust MSVC。先执行无 cgo 组。运行 cgo 对照组时才需要支持 `-l:文件名` 的 MinGW 链接器。该参数指定 DLL，避免选中同名 MSVC 静态库。若只运行 purego，循环中仅保留 `'0'`。

```powershell
cargo build --locked -p tg-ffi --release
if ($LASTEXITCODE) { throw 'Rust build failed' }
$lib = (Resolve-Path 'target/release').Path
$env:TG_PROBE_DLL = Join-Path $lib 'tidegraph_ffi.dll'
$env:PATH = "$lib;$env:PATH"
$env:CGO_LDFLAGS = "`"-L$lib`" -l:tidegraph_ffi.dll"
Push-Location 'benchmarks/go_ffi'
try {
    go mod verify
    if ($LASTEXITCODE) { throw 'Module verification failed' }
    foreach ($mode in '0', '1') {
        $env:CGO_ENABLED = $mode
        go vet ./...
        if ($LASTEXITCODE) { throw 'Go vet failed' }
        go test -ldflags '-s -w' -count=3 -v .
        if ($LASTEXITCODE) { throw 'ABI check failed' }
        go test -ldflags '-s -w' -run '^$' -bench . -benchmem -benchtime 1s -count 7 .
        if ($LASTEXITCODE) { throw 'Benchmark failed' }
    }
} finally {
    Pop-Location
}
```

## SDK 迁移契约

### 1. 共用一套 Go API

保持 [Graph 的读写锁与幂等 Close](../../sdks/go/tidegraph/graph.go)。在 [internal/ffi](../../sdks/go/internal/ffi/) 隔离装载和调用。Go 负责 `context.Context`、错误、生命周期和远程流，Rust 负责解析、调度、采样、算法、并行与取消检查。新增批量度查询走一次原生调用，避免在 Go 中循环调用单点 API。

| 编译条件（目标） | 行为 |
| --- | --- |
| 无本地标签 | 默认远程客户端、本地桩函数，不搜索动态库 |
| 仅 `tidegraph_cgo` 且启用 cgo | 使用现有绑定 |
| 仅 `tidegraph_purego` 且平台通过验证 | 选择 purego 实现。可另用启用 cgo 的工具链运行该实现的竞态测试 |
| 双标签、cgo 标签配禁用 cgo、未支持平台 | 明确给出构建错误。未实现的可选能力在调用前返回类型化错误，禁止自动切到另一绑定或远程服务 |

同步调整 `stub.go`、`stub_test.go`、`cgo_test.go`、本地能力错误和示例的构建条件。按实际本地后端返回能力错误。远程客户端不依赖本地 DLL 存在。

### 2. 先验证 ABI，再暴露函数

- 延迟到首次本地调用或显式装载。限定可信绝对路径，Windows 使用平台装载器，Unix 使用动态链接器。校验所需符号后一次性发布函数表，装载失败要能诊断。实验中的直接注册仅适用于已知测试库。生产装载需将缺符号和注册失败转为初始化错误。[purego 注册契约](https://github.com/ebitengine/purego/blob/v0.11.3/func.go)
- `tg_version_string` 是产品版本。`tg_abi_version()` 独立报告调用约定，当前要求 2。能力位和布局信息仍需补充，版本或布局不匹配时拒绝加载。由 C 头文件生成或校验签名清单，覆盖 `size_t`、布尔、枚举有符号性、负值 `TG_ENGINE_DEFAULT`、浮点混合参数、结构体填充和调用约定。按平台编译 C 探针，与 Go 及 Rust 逐字段对照。
- 目标 ABI 统一约定所有权、释放签名与释放后的句柄状态，按平台验证。禁用未验证的接口。所有句柄、Arrow 回调及后台任务结束前不得卸载 DLL。首版建议进程内只加载一个版本。
- 当前 [Rust 错误保存](../../crates/ffi/src/lib.rs)有线程局部缓冲区和全局备份。两个 goroutine 交错失败时，全局最后一次错误无法证明属于当前调用。两种绑定都应将调用与错误复制固定在同一 OS 线程，长期采用随调用返回的错误对象。以两个不同错误并发交错测试，检查状态码和消息始终配对。[Go 线程绑定](https://pkg.go.dev/runtime#LockOSThread)
- Go 的取消信号只能直接阻止未开始的同步 FFI。需要中断长任务时，让 Rust 在块或超步边界检查原生取消句柄。调用返回前禁止提前释放输入、结果和图。并发关闭需等待读者退出。

### 3. 大数组与所有权

关闭 cgo 后，项目锁定的 [Arrow Go v18.0.0 的 cdata 包](https://github.com/apache/arrow-go/tree/v18.0.0/arrow/cdata)在本机执行 `go list github.com/apache/arrow-go/v18/arrow/cdata` 得到 `build constraints exclude all Go files`。默认远程客户端仍可使用 Go 的 IPC 与 Flight。两者不依赖本地 C Data 的同一套绑定。

| 数据 | 所有权和边界 |
| --- | --- |
| 同步切片和字符串 | 空切片传空指针。拒绝内嵌 NUL 的路径。借用只持续到返回，禁止原生端留存 Go 指针。`KeepAlive` 只保证存活，不提供固定地址或跨调用所有权。[Go 指针规则](https://pkg.go.dev/cmd/cgo#hdr-Passing_pointers) |
| 序列化字节串 | Roaring 编码仍用 `TgByteBuffer`，复制后由同一 DLL 释放。数值列统一使用 Arrow |
| 新增大数组 | 沿用 [Arrow C Data](https://arrow.apache.org/docs/format/CDataInterface.html)。由 Rust 持有数据并提供释放回调，Go 提供有生命周期的只读借用。根数组和模式逐个释放一次，子对象由生产者回收。借用到期后禁止访问 |
| Arrow 导入 | 当前 `tg_import_arrow_batch` 会移走数组并借用模式，后续步骤仍可能失败。按移交后的 `release` 状态决定清理责任。首版只接受所有权可证明的原生来源，禁止把普通 Go 堆切片伪装成长寿命 Arrow 数据 |
| 训练和远程传输 | DLPack 用于同进程张量交换。跨进程使用 IPC / Flight 并计入序列化、接收与解码成本 |

如果用户依赖 Arrow Go 高级导入导出且无法证明回调安全，保留 cgo 路径或由用户显式选择 Flight。不能把 raw 指针测试通过当作完整 Arrow 接入。

## 切换默认绑定的条件

1. **一致性**。对所有 SDK 已公开的本地方法列出实现、替代入口或明确的不支持原因。相同数据、方向、引擎和版本分别跑两种绑定，核对 ID、时戳、空值、错误与结果。显式 GPU 和集群失败不能退回 CPU。
2. **生命周期**。在真实目标机重复并发导入、查询、取消、关闭和 Arrow 移交，注入缺失 DLL、符号、错误版本和失败路径。检查释放次数、原生存活字节和悬挂引用。[Go 竞态检测器](https://go.dev/doc/articles/race_detector)要求启用 cgo。单独跑关闭 cgo 的真实程序和启用 cgo 的竞态检查，另测 Rust 原生侧。
3. **平台**。先做 Windows amd64 和 Linux amd64，再做 macOS arm64 与 Linux arm64。逐平台运行 ABI 探针和行为测试。交叉编译成功只证明能构建。
4. **性能**。在固定 CPU、线程和图数据上交错运行两条路径，先测绑定，再测 SDK。记录冷加载、吞吐、p50/p95、分配、峰值和复制量。建议将关键批量任务的 p95 回退不超过 5% 作为候选门槛，经业务基线确认。逐点密集型业务保留 cgo 或改用批量接口。
5. **回滚**。在平台、行为、生命周期和性能条件均满足后才考虑调整本地推荐方式。保留 cgo 构建和默认远程模式，版本发布不改变现有用户的执行位置。
