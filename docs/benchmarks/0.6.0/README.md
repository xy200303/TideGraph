# TideGraph 0.6.0 正式版技术报告与评测数据

[中文技术报告](report.pdf) · [English report](report.en.pdf) · [实验索引](index.json) · [六库逐次计时](cross_library.json) · [真实网络、规模与内存实验](resources.json)

[中文排版源码](report.tex) · [English TeX source](report.en.tex) · [共用版式](report-layout.tex) · [双语摘要与目录](frontmatter.tex)

本报告随 [0.6.0 正式版](https://github.com/xy200303/TideGraph/releases/tag/v0.6.0) 发布。实测引擎为发布前的提交 [2f1a6d41a7](https://github.com/xy200303/TideGraph/tree/2f1a6d41a78cc5bb2bdab9ef9c5838aad4d170ee)。当时的包清单标记为 0.5.7。复现实验请检出该提交，并使用报告配套的评测驱动。补充实验使用该提交的独立工作树。主报告使用相同的引擎和本目录配套的评测代码，在新目录生成输入并采样。未引用历史报告的数据。原始记录保留可执行文件、输入及提交摘要。编译器、驱动与构建路径可能导致不同的二进制摘要。

## 主报告与原始证据

主报告按十章组织。第 1、2 章说明数据路径和测量方法，第 3 至 5 章按任务比较性能与精度，第 6 至 9 章讨论同类库、设备、分区和输入分布，第 10 章汇总执行建议与复现入口。目录的标题和页码都可点击。

主报告展示测量方法、图表和结论。查阅原始数据时，先按下表找到章节对应的实验编号，再查 [index.json](index.json) 的 `experiments` 字段。例如，S22 对应 Brandes 采样，S28 对应社区恢复。不同图规模的性能与精度分开标注。

| 要查的问题 | 主报告 | 数据索引 |
| --- | --- | --- |
| 打开图、相似图构建与候选误报 | 第 3 章 | S1–S7 |
| 路径、连通性、生成森林和排名 | 第 4 章 | S8–S24、S58 |
| 社区恢复、SBM 和 ERGM | 第 5 章 | S25–S33、S59 |
| Rust 原生与 Python 端到端对照 | 第 6 章 | S34–S35、S44–S46、S55、S61–S70 |
| 设备、缓存和状态分页 | 第 7 章 | S42、S47–S48、S56–S57、S63–S70 |
| 同机 Flight、进程内分区和共享直读 | 第 8 章 | S49–S54 |
| 子图、异常输入、分桶与边权 | 第 9 章 | S36–S43、S58、S60 |

| 实验 | 内容与对照 | 原始记录 |
| --- | --- | --- |
| W1，W5 | 带权边表、IPC、GraphAr、全量和按需访问、两跳子图。CSR 和 petgraph 切片大小、挂载额度、磁盘文件大小分别列出 | [性能](study/performance.json)、[精度](study/accuracy.json) |
| W2，W3 | 5K 到 40K 幂律 Jaccard、MinHash、20K × 256 余弦近邻。与 SciPy 稀疏乘积、NumPy、scikit-learn 比较。计数、近似与精确输出分别说明 | [性能](study/performance.json)、[构图核验](study/accuracy.json) |
| W4 | 100K、10K 和 2K 图分析，Rust 与 Python 分列。TG、petgraph、python-igraph、rustworkx、SciPy、NetworkX。GPU 列单列常驻、首次上传和按需时间 | [耗时及样本](study/performance.json) |
| W6 | 同机 2、3、4 个 Flight 服务和进程内 2、4、8 分区。分别记录耗时、逻辑流量、模型估值 | [分区测量](study/performance.json) |
| 数值与结构 | 双精度解、最短路步长、离散结构、SBM 恢复、抽样 Brandes、构图边集、三 Worker 和断点恢复 | [参考值与偏差](study/accuracy.json) |
| Rust 原生 | 同进程调用 19 个 TG 项目。17 项另测对照实现，K 条简单路径与第 K 条游走不列倍数。K-truss 和链接预测仅列 TG | [原生对照](study/native.json)、[独立核验](study/parity.json) |
| 统计推断 | ERGM 精确与抽样 MPLE、配分函数、TNT、MCMLE、桥采样、规模与负采样比例。未测 R 的性能 | [ERGM](study/ergm.json) |
| 稳健性 | 异常输入、退化图、8 种拓扑、A*、上下文与因果子图、快照并发、压实和位图选择率 | [压力测试](study/robustness.json) |

[运行清单](study/manifest.json)保存各套件执行时间、退出状态、二进制或脚本摘要、输入摘要和证据摘要。[图表索引](index.json)列出主报告的图表标识和原始文件。基础实验记录了 119 组 Rust 和 91 组 Python 计时，另有 36 组同进程原生计时。三者合计保留 996 个单次样本。部分精度和压力实验只提供单次观测或汇总统计，未计入这 996 个样本。

- 比较同一接口时仍需核实返回值、迭代容差和权重。100K 图并非强连通，igraph 对特征向量中心度发出警告。对排名靠后的节点，可按强连通分量复核分数。
- W6 的主机未配置共享目录。字段名带有 `graphar_direct` 的数据使用按需 GraphAr 输入，由协调端分片发送。独立的[共享目录对照](study/mount.json)在同一台机器的同一组 Worker 上交替测量分片发送和共享目录直读，每种路径每档预热一次、计时五次，共 30 个额外样本。每次核对 Worker 的解码字节增量和排名全列误差。逻辑流量不等于网卡吞吐。`worker_shard_ram_mb` 是均分模型，`topk_workspace_mb` 是容量估计。W6 未采集进程峰值 RSS，S63–S70 另测单进程峰值。
- 同机 Flight 的服务共享 CPU、文件缓存和内存带宽。它只验证本地分区与通信路径。跨机性能留待双机验收。
- 热图数字保持原始单位。横向耗时矩阵的色深按同行最短耗时归一化后取以 2 为底的对数。不同面板的色阶各自独立。空白或横线表示未测。散点图使用原始观测值，区间端点依图注标明。

## 真实网络、规模与资源实验

[完整记录](resources.json)覆盖 S63–S70。实验使用同一份本地 TG 扩展，二进制摘要与 `python.json` 相同。驱动在 `benchmarks/suites/resource_study/`。每个进程只承载一种实现和一张图，按次序运行，Rayon、OpenMP、MKL 和 OpenBLAS 上限均为 1。

| 编号 | 数据源 | 节点 | 邻接项 | 输入处理 |
| --- | --- | ---: | ---: | --- |
| S63 | [SNAP ca-GrQc](https://snap.stanford.edu/data/ca-GrQc.html) | 5,242 | 28,968 | 删除 12 个自环，保留 14,484 条无向边 |
| S64 | [SNAP ego-Facebook](https://snap.stanford.edu/data/ego-Facebook.html) | 4,039 | 176,468 | 合并版友谊网络，双向展开 |
| S65 | [SuiteSparse DIMACS10 citationCiteseer](https://sparse.tamu.edu/DIMACS10/citationCiteseer) | 268,495 | 2,313,294 | Matrix Market 对称邻接输入 |
| S66 | [SNAP web-Google](https://snap.stanford.edu/data/web-Google.html) | 875,713 | 5,105,039 | 保留超链接方向 |
| S67 | [SNAP roadNet-CA](https://snap.stanford.edu/data/roadNet-CA.html) | 1,965,206 | 5,533,214 | 无向道路双向展开 |
| S68、S69、S70 | 生成种子 621137 | 5 万、50 万、500 万 | 100 万、1,000 万、1 亿 | 每行 20 个不同目标，四组分别含有向环，每隔 128 行从前三组向下一组连一条边 |

原始压缩包从数据提供方下载。归档保留下载地址、压缩包与规范化 CSR 的 SHA-256，不再分发数据集。按 SNAP 原 ID 升序重编号，Matrix Market 保留矩阵顺序。去重、去环、按目标排序。所有实现读取相同的两个小端 i32 文件，在计时内生成权重 `1 + ((src XOR dst) mod 8)`。图加载包括原生结构转换。SciPy 借用 CSR 数组，TG 通过 Python CSR 入口导入，NetworKit 从 COO 构造，igraph 在亿边档分十次追加，其余档一次性导入。rustworkx 0.18.1 为 `PyDiGraph` 预留节点和边容量，每批最多追加 25 万条带权边。输入已去重。

- 从出度最大、编号最小的点出发。BFS 行比较完整跳数，SciPy 使用无权 Dijkstra。SSSP 使用上述合成边权。距离向量将不可达统一写成 -1，分量标签替换成该组最小节点编号。归一化 i32 全列取摘要，核验不计入算子耗时。按 BFS、SSSP、WCC、SCC 顺序，各保留首次调用以及后续三次调用。跨库比较按同图同任务核验全部输出。
- rustworkx 的 BFS 计入从 `digraph_bfs_layers` 逐层写入完整跳数向量的耗时。SSSP 使用 `digraph_dijkstra_shortest_path_lengths` 和 `float` 权重回调，计时至距离映射返回。WCC、SCC 计时至返回分量集合。对齐距离映射与分量编号仅用于计时后的结果校验。五库同图比较使用各自三次调用的中位数。rustworkx 在其他四库之后独立测量，时间比取两组中位数之比。
- S63、S64 额外比较八个无向图任务。保留一次预热后的五轮样本与库调用顺序。除生成森林使用合成权重外均使用无权拓扑。森林要求无环、原图包含所选边，边数和代价与 NetworkX 一致。PageRank 阻尼 0.85，参考值用双精度迭代至 L1 差小于 1e-13。度中心度、聚类和 PageRank 的最大绝对误差上限 1e-6。核数、逐点三角形、割点和桥精确比较。igraph 逐点三角形包括列举后计数。第 6.11 节在同一轮内用 rustworkx 和 TG 的计时相减或相除，再报告五轮的中位数与范围。
- `base` 是库导入和扩展摘要验证后的进程样本。`ready` 是图准备并清理输入后的样本。`end.peak_rss` 使用 Windows 峰值工作集，覆盖启动、导入、转换、查询、结果返回与核验，也包括库自身的缓存。读取峰值用系统累计计数，不用间隔采样替代。进程私有字节、提交峰值另列。常驻增量取 `ready.rss - base.rss`。
- `io` 依次记录进程读、进程写、整机物理读和整机物理写的字节增量。保留文件缓存，未清空系统页。内存映射缺页可能绕过进程读取计数，整机流量还含其他程序。文件长度、I/O 请求量与物理读盘量分开解释。
- S68、S69 比较 TG 常驻、TG IPC 按需、SciPy 常驻、SciPy 映射 CSR 和显式 wgpu。IPC 与映射列预先生成。统一比较首次跳数和重复跳数、WCC。GPU 另测 SSSP。Windows GPU Process Memory 按 PID 汇总专用与共享字节，按约 50 ms 间隔采样。硬件为 AMD 集成显卡，共享显存可能和进程工作集重叠。

### 复现资源实验

先按下方复现步骤准备对应的 TG 扩展并将其父目录放进 `PYTHONPATH`。使用 Windows 11、Python 3.11，在仓库根目录运行。默认按固定随机种子打乱五库的调用顺序，每个输入可用 `图名:rustworkx` 单独指定库。输出目录用新路径。若驱动或依赖变化，另建目录重测。

```powershell
python -m pip install numpy==2.3.5 scipy==1.17.1 networkit==11.3 igraph==1.0.0 networkx==3.6.1 rustworkx==0.18.1 psutil==7.2.2 pywin32==311
$env:RAYON_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$raw = Join-Path $env:TEMP ("tg-resources-" + [guid]::NewGuid())
$tools = 'benchmarks/suites/resource_study'
python "$tools/inputs.py" $raw
python "$tools/run.py" $raw 1M ca-GrQc 10M facebook_combined citationCiteseer web-Google roadNet-CA 100M
python "$tools/extended.py" $raw
python "$tools/run.py" $raw 1M:TG-GPU,SciPy-map,TG-lazy 10M:TG-GPU,SciPy-map,TG-lazy
python "$tools/archive.py" $raw "$raw/resources.json"
```

原始记录确认无误后才能整体替换归档。替换测量批次时一并检查双语报告数字、图注和建议。


## 六库算子计时与复核

[逐次计时、运行顺序与结果摘要](cross_library.json)对应第 6.4、6.5 节。Python 扩展的 SHA-256 与 `python.json` 相同。此组独立于八线程横评，Rayon、OpenMP、OpenBLAS 和 MKL 的线程上限均为 1。NetworKit 11.3 也在运行前检查线程上限。其余依赖版本见下方安装命令。

- S61 按优先连接生成主体，S62 用重连概率 0.08 的八邻居环格。每个主体 9,400 个节点、37,600 条边，再接 500 个叶节点和一个独立百点环。种子 643，每条边随机定向，赋 1 到 20 的整数权重。按原始顺序把三元组转成小端无符号 32 位数组计算输入摘要。两种输入各 38,200 条边，转成对称 CSR 后各 76,400 个邻接项。
- BFS、SSSP 从 17 号节点出发，分别逐点核对出向跳数与带权距离。WCC、SCC 按成员集合比较。无向图上比较逐点核数、三角形参与数、割点集合、桥集合与最小生成森林。允许同权边替换，要求选中原图边，无环，含 9,998 条边且总权重与 NetworkX 相同。
- 建图完成后，每个任务独立预热两轮，随后 11 轮按随机顺序调用所有参测库。计入 Python 返回、生成器求值与 igraph 三角形转逐点计数，计时外做核对。MSF 保留各库原生输出，igraph 边编号、SciPy 稀疏矩阵、其他库边记录，未统一转对象。TG 同时返回的聚类统计也计入三角形时间。只列已测接口。
- 每张图 43 个库与任务组合，共 946 次正式调用。先按各库中位耗时选最快对照库，左图为中位耗时比，右图始终用同一对照库计算 11 个逐轮耗时比的中位数和四分位区间。重复运行刻画同图波动。两种拓扑各只有一个固定实例。

安装下方横评依赖并设置同一 `PYTHONPATH` 后，在仓库根目录运行。使用单独的 PowerShell 会话，避免影响其余套件的线程配置。

```powershell
python -m pip install networkit==11.3
$env:OMP_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$cross = Join-Path $env:TEMP ("tg-cross-" + [guid]::NewGuid() + ".json")
python benchmarks/suites/cross_library.py --out $cross
```

## 主报告复现

主报告使用本目录配套的评测驱动。生产代码及 Python 扩展需与文首提交一致。使用下方补充实验命令构建本地扩展并设置 `PYTHONPATH` 后，回到本仓库根目录运行。命令以 Windows PowerShell 为例，需要 Python 3.11、真实 GPU 和可用的本地回环端口。基准脚本会创建独立目录，拒绝覆盖成功批次。

```powershell
python -m pip install igraph==1.0.0 numpy==2.3.5 scipy==1.17.1 scikit-learn==1.9.0rc1 networkx==3.6.1 rustworkx==0.18.1
$env:CARGO_TARGET_DIR = Join-Path (Get-Location) 'target'
$env:RAYON_NUM_THREADS = '8'
$study = Join-Path $env:TEMP ("tg-study-" + [guid]::NewGuid())
cargo build --manifest-path benchmarks/Cargo.toml --release --locked --features gpu,flight,redb,object-store,postgres --example competitor_bench --example accuracy_eval --example robustness_eval --example ergm_eval --example rustworkx_head_to_head --example mount_transfer
if ($LASTEXITCODE) { throw "suite build failed" }
cargo test --locked -p tidegraph --test ergm_parity --test rustworkx_parity -- --test-threads=1 *> "$study-parity.log"
if ($LASTEXITCODE) { throw "parity failed" }
python benchmarks/suites/full_study.py --bin target/release/examples --out $study
if ($LASTEXITCODE) { throw "suite failed" }
python benchmarks/suites/archive_study.py --run $study --parity "$study-parity.log" --dest "$study/archive"
```

如单项失败，检查对应日志，修复后使用原命令附加 `--only` 和失败的套件名重跑。仅当生产代码、输入、扩展、锁文件与生成依赖均未变化时才能续跑。归档默认写入本目录的 `study/`，上方示例另存到临时目录供复核。核验清单后按整批替换，避免拼接旧样本。

## 补充实验数据索引

| 记录 | 计时用例 | 每例样本 | 核验 |
| --- | ---: | ---: | --- |
| [Python 端到端](python.json) | 12 | 15 | IPC 打开后校验图和 BFS。常驻 CPU、按需 IPC、显式 wgpu、进程内两个 CPU 分区和 python-igraph 比较完整距离与排名向量 |
| [BFS](bfs_cache.json) | 12 | 31 | 顺序和回访路径，窗口、1 MiB LRU、自动缓存，IPC 和 GraphAr |
| [PageRank](pagerank.json) | 6 | 31 | 拓扑固定按需访问，改变分数和累加器的驻留，验证 4 轮结果和临时目录清理 |
| [MST](mst.json) | 12 | 31 | 已知生成树、相同拓扑的随机权和低权链，核对常驻及 IPC 输入 |
| [SBM](sbm.json) | 6 | 31 | 已知组别，和独立边表计数核对 |
| [构图](operator_cost.json) | 6 | 31 | 同组中按时间选后续四个事件，核验邻居与权重 |
| [边界检查](checks.json) | 不计时 | — | 6 种非法输入，1 种显式设备错误，4 种拓扑的 BFS 距离和 SCC 数量 |

每例先预热 3 次。P50 和 P95 用升序样本的第 `ceil(p × n)` 项，从 1 开始计数。Python 的 P95 是最大样本，Rust 的 P95 是第 30 项。每种 Python 操作组内用种子 60811 打乱每轮路径顺序。调用包含返回结果，核验在计时外。图上每行 8 个不同出邻居，无悬挂点。排名真值使用双精度迭代至 L1 变化量不超过 1e-13，验收上限 1e-5。igraph 使用 PRPACK，TG 使用阻尼 0.85、最多 100 轮、容差 1e-7。

单台 Windows x64，Ryzen 7 H 255、Radeon 780M，AMD 驱动 32.0.21032.4002，系统可见内存约 47.3 GiB。Rust 1.98.1，Python 3.11.0。文件系统保留热页。进程内分区不能验证真实网络和多主机扩展。这些实验未测 CUDA、训练和冷启动。双机验收仍待完成。

## 补充实验复现

在包含本目录的工作树根目录，用 PowerShell 和独立的 Python 虚拟环境运行。示例按 Windows MSVC 的 Python 扩展文件名编写。需要真实 wgpu 设备。结果写到新的临时目录。编译与计时分开执行。

```powershell
$ErrorActionPreference = 'Stop'
$repo = (Get-Location).Path
$run = Join-Path $env:TEMP ("tg-060-" + [guid]::NewGuid())
$src = Join-Path $run 'source'
git worktree add --detach $src 2f1a6d41a78cc5bb2bdab9ef9c5838aad4d170ee
if ($LASTEXITCODE) { throw "checkout failed" }
python -m pip install igraph==1.0.0 numpy==2.3.5 scipy==1.17.1
$env:CARGO_TARGET_DIR = Join-Path $run 'target'
$env:RAYON_NUM_THREADS = '8'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
Push-Location $src
try {
    cargo build --manifest-path benchmarks/Cargo.toml --locked --release --bin tg-bench
    if ($LASTEXITCODE) { throw "tg-bench build failed" }
    foreach ($op in 'pagerank','bfs_cache','mst','sbm','operator_cost') {
        & "$run/target/release/tg-bench.exe" bench $op --out "$run/$op"
        if ($LASTEXITCODE) { throw $op }
        Copy-Item "$run/$op/samples.json" "$run/$op.json"
    }
    cargo build --manifest-path sdks/python/Cargo.toml --release --locked --features extension-module,gpu
    if ($LASTEXITCODE) { throw "extension build failed" }
    Copy-Item -Recurse sdks/python/src/tidegraph "$run/tidegraph"
    Copy-Item "$run/target/release/_native.dll" "$run/tidegraph/_native.pyd"
    $env:PYTHONPATH = $run
    python "$repo/benchmarks/suites/preview_060.py" --out "$run/python.json"
    if ($LASTEXITCODE) { throw "timing failed" }
    python "$repo/benchmarks/suites/preview_checks.py" --out "$run/checks.json"
    if ($LASTEXITCODE) { throw "checks failed" }
} finally {
    Pop-Location
}
git worktree remove $src
Write-Output $run
```

## 用本目录的样本重建报告与网站

在仓库根目录运行。需要 Python、Matplotlib、NumPy、XeLaTeX、ctexart 和 listings。两种语言共用自动生成的 `resource-tables.tex` 和本目录的 `report-layout.tex`，需要 Times New Roman、Cascadia Mono 与中文字体。网站需要 Node.js 和 npm。重绘不启动计时。首页 BFS 示意图的 47 个节点独立于计时数据，重建它需要上面的 Python 扩展。

```powershell
python -m benchmarks.figures.preview_060
python website/scripts/neighborhood.py
Set-Location website
npm ci
npm run build
```

生成器校验提交、输入一致性、分位数、样本数量与误差，重绘主报告插图，生成数据索引和官网评测页，并用 XeLaTeX 编译两遍更新目录。主报告正文与选摘表保存在两份 `report*.tex` 中，逐项说明由 `benchmarks/figures/study_findings.py` 提供。更换测量批次时，需对照新记录复核正文、表格与派生结论。网站从版本目录复制成稿和证据，并检查首页数值与跨库计时文件一致。
