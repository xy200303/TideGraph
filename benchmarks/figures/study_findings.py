"""Explain decisions using measured contrasts from the pinned graph study."""


def findings(t):
    return {
        "ingestion": t(
            "反复分析同一张图时，预先保存 IPC 能省去每次重新解析文本的成本。数据本来就在内存中时，直接从边表构图更省事，写出 CSV 再读回会给每次导入增加约一秒。",
            "Repeated queries benefit from preparing IPC once. When edges already reside in memory, build from them directly. Parsing CSV again would add roughly a second to each import on this input.",
        ),
        "graphar": t(
            "打开图后只算一次 WCC，按需读取多花的约 49 ms 仍小于打开阶段节省的 74 ms。换成两跳查询，额外读取约 102 ms 就耗尽了这笔节省。选择加载方式前先看第一次实际要做的查询。",
            "For one WCC call, the roughly 49 ms overhead was smaller than the 74 ms saved at open. The extra 102 ms for a two-hop request consumed those savings. The first query changes the choice.",
        ),
        "jaccard": t(
            "从一万到两万节点，时间和保留边数都接近三倍。常见特征会让大量节点共享相似标签。IDF 降低这些特征的影响，适合按稀有特征找邻居。若业务把每次命中看得同样重要，改用 IDF 会换掉一部分邻居，即便计时更短也不应替换原评分。",
            "From 10K to 20K, time and retained edges both nearly tripled. IDF downweights common features, useful when rare matches distinguish neighbors. If every shared feature should count equally, changing to IDF changes which edges survive, even when it saves time.",
        ),
        "cosine": t(
            "每个节点只取 32 个邻居，2 万个向量最终只需 64 万条边。TG CPU 在这组输入上比 NumPy 和 scikit-learn 更早交付结果。需要每一对向量的完整分数时，截断后的邻居表会丢掉其余信息。",
            "Keeping 32 neighbors per vertex left only 640,000 edges. TG CPU delivered these sooner than NumPy or scikit-learn. A truncated list cannot answer a later request for an arbitrary pair's score.",
        ),
        "similarity": t(
            "十组实验选中的邻居完全相同，差异只出现在边权小数位。若下游只读取邻居编号，这些偏差没有改变输入。若还要按权重二次筛选，应先检查最接近阈值或第 32 名的边。",
            "All ten comparisons selected the same neighbors. Small weight differences leave ID-only consumers unaffected. A second filter should check edges near its threshold or the last retained rank first.",
        ),
        "build_gpu": t(
            "若必须复用 MinHash 签名，4 万节点上 GPU 可省约 3 秒。若只想拿到精确邻居，直接使用 IDF 路径反而比 GPU MinHash 早约 0.83 秒完成，还省去候选复核。",
            "At 40K vertices, running MinHash on the GPU saved about three seconds over CPU MinHash. When the goal is the exact IDF neighbor set, direct evaluation finished about 0.83 s before GPU MinHash and avoided candidate verification.",
        ),
        "minhash": t(
            "阈值 0.45 时，每返回约 50 条候选边才有一条属于精确邻居。若漏检代价高，可以用这档召回候选再复核。若每条边都要进入昂贵的计算，精确构图在这组输入上反而更快。",
            "At 0.45, roughly one candidate in 50 belonged to the exact set. This setting can retrieve candidates when misses are costly and verification is cheap. Exact construction finished sooner here and avoids sending false positives downstream.",
        ),
        "op_bfs": t(
            "所有边都按一步计算时，常驻 CPU 给出了最短的跳数查询时间。若只是偶尔查询，CPU 也省去准备设备数据的步骤。道路长度或通行时间不同的图应改用带权最短路，跳数最少的路线可能更慢。",
            "Resident CPU was the fastest route to hop counts here and avoids preparing GPU data for occasional queries. With varying travel costs, use weighted paths instead. The route with the fewest hops may take longer.",
        ),
        "op_sssp": t(
            "图已在显存中且要反复更换起点时，每次查询可比 CPU 节省约 14 ms。若每次都从 GraphAr 按需取图，仅一次调用就需约 577 ms。能否复用设备上的图，决定这项加速是否值得。",
            "Repeated sources on a resident GPU saved about 14 ms per call over CPU. An on-demand GraphAr call on the GPU took about 577 ms. Reusing the device graph matters more than the small saving per resident call.",
        ),
        "paths": t(
            "六档步长返回相同的可达集合和相同量级的距离误差，给并行调度留出了调节空间。若只查一个网格终点，曼哈顿启发 A* 较零启发少用约 28% 的时间，代价是需要可靠的位置和边权下界。",
            "All six step sizes preserved reachability and the observed error scale. For one grid target, Manhattan A* cut about 28% from the zero-heuristic time, at the cost of requiring coordinates and a valid lower bound.",
        ),
        "op_wcc": t(
            "按需读图的 WCC 比常驻多花约 49 ms，划分完全一致。若只想把互不相连的数据拆开处理，WCC 能以很低的成本给出分组。它会忽略方向，单向链也会被归到一组。要判断两个节点能否往返，需进一步求强连通分量。",
            "On-demand WCC took about 49 ms longer for the same partition. WCC cheaply separates disconnected pieces for independent processing. It treats a one-way chain as one piece. Use strong components when two vertices must be mutually reachable.",
        ),
        "op_scc": t(
            "在 Rust 对照中，TG 比 petgraph 少用约 40 ms。同一张校验图只有 5 个弱连通分量，却分成 487 个强连通分量。单向连接使大量节点只能去、不能回。检查循环依赖或资金回流时，这些边界值得额外的计算时间。",
            "TG saved around 40 ms over petgraph in Rust. Five weak components split into 487 strong components on the validation graph. Many one-way links connect regions without a path back. Cycle and return-flow analysis benefits from the additional work of finding those boundaries.",
        ),
        "op_k_core": t(
            "同一 Python 入口下，TG 比 igraph 少用约 43 ms。核数衡量节点在反复删除低度邻居后还能留下几层连接。星形中心度数很高，但叶子移除后只属于 1 核。用它筛选相互支撑的群体很合适，用它找辐射范围最大的枢纽则容易漏选。",
            "TG saved about 43 ms over igraph in Python. Core numbers identify membership that survives repeated low-degree pruning. A star center has high degree but core number one. This helps find mutually supported regions and can miss hubs with broad reach.",
        ),
        "op_triangles": t(
            "常驻 CPU 比最快的三实例配置节省约 519 ms。全图 727 个三角形只能说明闭合关系的总量。逐点计数还可以定位闭合集中在哪些节点。若要比较度数差异很大的节点，可再除以邻居之间可能形成的边数，得到局部聚类系数。",
            "Resident CPU saved about 519 ms over the fastest three-worker setup. The 727 triangles measure total closure. Per-vertex counts locate it. To compare vertices with very different degrees, normalize by the number of possible neighbor pairs to obtain local clustering where defined.",
        ),
        "op_mst": t(
            "TG 的 Rust 耗时约为 petgraph 的一半。森林用 3,195 条边连通了 5 个分量内部的全部节点，适合保留总成本最低的连接骨架。删掉环也删掉了备用路线。若目标是两点间的最小代价，树上路径可能更长，应在原图求最短路。",
            "TG took about half the petgraph time in Rust. The forest connected all vertices within five components using 3,195 edges at minimum total weight. Dropping cycles removes alternative routes. For minimum cost between two points, solve a path problem on the original graph.",
        ),
        "discrete": t(
            "分量可以重新编号，等权边可以互换。比较时按划分和森林目标值判断。三角形则要看逐点误差，两个节点的计数一增一减会让总数看起来仍然正确。",
            "Component IDs can change and equal-weight edges can be interchangeable. Compare partitions and forest cost. For triangles, opposite count errors at two vertices could cancel in the total.",
        ),
        "op_pagerank": t(
            "本机从两实例增至四实例，常驻 PageRank 耗时减半，仍约为单机 CPU 的 14 倍。同一张图要给所有用户一份公共排名时，PageRank 可以只算一次并复用。常驻 CPU 在这组输入上比 GPU 早约 7 ms 完成。若想让结果随用户兴趣改变，全局排名缺少这种区分。",
            "Four workers roughly halved the two-worker time, yet still took about 14 times the local CPU time. A global PageRank can serve many readers from a single computation. Resident CPU finished about 7 ms before the GPU here. A shared vector cannot distinguish readers with different interests.",
        ),
        "op_ppr": t(
            "常驻 CPU 每次比 wgpu 少用约 16 ms。四个种子的重启权重把排名集中到指定起点附近。适合查找与一组已知节点相关的候选。换一组种子通常就要重新计算，服务大量不同查询时，应把每组种子的耗时算进容量规划。",
            "Resident CPU saved about 16 ms per call over wgpu. Restart weights on four seeds favor related candidates. This is useful for a specific query, but changing the seeds usually requires another solve. Budget time per distinct seed set.",
        ),
        "op_eigenvector": t(
            "CPU 和 GPU 的实测范围重叠。与重要节点相连的节点也会获得高分，这能区分同度数但邻居质量不同的节点。图中若有彼此无法到达的区域，部分分数会接近零。需要覆盖所有区域时，可分区排名或使用带重启的 PageRank。",
            "The CPU and GPU timing ranges overlap. Influential neighbors can distinguish vertices with equal degree. Disconnected regions may receive scores near zero. Rank within components or use PageRank with restart when every region needs representation.",
        ),
        "op_katz": t(
            "GPU 中位耗时比 CPU 低约 20%。Katz 让长路径的影响逐步减弱，适合把直接关系看得更重的任务。两组计时范围有重叠。先确定衰减系数，再用这组系数比较设备，避免把排名变化误当成加速。",
            "The GPU median was about 20% below CPU. Katz downweights long walks, useful when near connections matter more. Timing ranges overlap. Fix attenuation before timing devices so a change of ranking is not mistaken for a speedup.",
        ),
        "op_hits": t(
            "常驻 CPU 比 wgpu 少用约 97 ms。HITS 分开识别擅长指向优质内容的枢纽和被优质枢纽引用的权威。两类角色都要保留时，这比一份总排名更有用。代价是维护两列分数，按需 GPU 上还需格外检查权威度误差。",
            "Resident CPU saved about 97 ms over wgpu. HITS distinguishes good directories from the authorities they cite. The two roles can be more useful than one global score, but require two vectors. The authority vector had the larger error on the on-demand GPU.",
        ),
        "brandes": t(
            "从 256 个源点加到 512 个，耗时接近翻倍，前 50 名只多找回一个。若目的是先筛一批候选，256 个源点保留了 46 个目标。若漏掉一个关键节点也不可接受，就应保留全源计算。",
            "Doubling the sample from 256 to 512 nearly doubled time and recovered just one more top-50 vertex. A 256-source screen retained 46 candidates. Use all sources when missing even one target is unacceptable.",
        ),
        "spectral1": t(
            "前 100 名全部找回，说明在这张图上按名单筛选不会受点值误差影响。若下游用固定分数线录取节点，应检查阈值附近的差距，此时最大绝对误差比排名相关性更有用。",
            "All reference top-100 vertices were recovered. A shortlist was stable on this graph. For a fixed score cutoff, inspect scores near the threshold and the maximum absolute error instead.",
        ),
        "spectral2": t(
            "接近中心度按距离总和衡量到达效率，调和中心度把不可达节点的贡献记为零。网络分成多个孤岛时，调和中心度可以保留跨分量比较的含义，代价是它更强调近邻。",
            "Closeness summarizes total distance under a reachability convention. Harmonic centrality assigns zero to unreachable vertices. This makes disconnected graphs easier to compare while giving close neighbors more influence.",
        ),
        "op_leiden": t(
            "十万节点上 TG Python 的中位耗时约为 igraph 的九分之一。在混合最强的一档，Leiden 的模块度目标仍恢复了接近预设的分组，CPM 的 ARI 则降至 0.698。若希望复原这类已知社区，目标函数的选择比单看耗时更重要。",
            "At 100K, the TG Python median was about one ninth of the igraph median. At the highest mixing level, the modularity objective recovered nearly the planted groups, whereas CPM reached ARI 0.698. The objective matters more than elapsed time when recovering this structure is the goal.",
        ),
        "op_louvain": t(
            "在九档混合参数下，Louvain 和 Leiden 的 ARI 相同。只关心这项恢复指标时，十万节点的 Python 调用中 Louvain 中位耗时略低。若还关心各社区内部是否连通，应另查每个社区的诱导子图。",
            "Louvain and Leiden had equal ARI at all nine mixing levels. Louvain had a slightly lower Python median at 100K. If internal connectivity matters too, inspect the subgraph induced by each group.",
        ),
        "op_lpa": t(
            "在十万节点上，LPA 的 TG Python 耗时约为 Leiden 的 38%。混合参数为 0.45 时，ARI 却从 Leiden 的 0.988 降到 0.814。探索性分组可以换取速度，精确恢复边界时更适合选 Leiden。",
            "At 100K, TG Python LPA took about 38% of the Leiden time. At mixing 0.45, ARI fell from Leiden's 0.988 to 0.814. This trade suits exploration better than recovering precise group boundaries.",
        ),
        "communities": t(
            "混合参数从 0.40 提到 0.45，LPA 的 ARI 从 1 降至 0.814，Leiden 和 Louvain 仍有 0.988。社区交界处的边增多后，追求恢复率的任务更适合后两者。",
            "Between mixing 0.40 and 0.45, LPA dropped from perfect recovery to ARI 0.814 while Leiden and Louvain retained 0.988. The latter two therefore fit a recovery-first objective better at the high-mixing endpoint.",
        ),
        "modularity": t(
            "混合参数从 0.05 增至 0.15 时，模块度从 0.826 降到 0.747，Leiden 仍找回全部预设分组。图中曲线下滑反映组内连接优势减弱。要确认有没有分错节点，可对照 S28 的 ARI。",
            "From mixing 0.05 to 0.15, modularity fell from 0.826 to 0.747 while Leiden still recovered every group. The falling curve reflects weaker internal concentration. See S28 for label agreement.",
        ),
        "ergm_oracle": t(
            "两组统计量都与枚举结果逐项相同，参数最大差约为 2.3e-14。这里的 MPLE 数值误差远小于 S32 中抽样造成的系数偏差。若要提高抽样拟合的精度，优先检查负样本比例。",
            "Both sets of statistics matched enumeration. The largest MPLE coefficient difference was about 2.3e-14, far below the hundredths observed in the S32 sampling sweep. Check the negative sampling ratio first when a sampled fit differs.",
        ),
        "ergm_scale": t(
            "在两千节点上只拟合约 2.9% 的节点对，耗时降至全量的约 15%，最大系数差为 0.0166。十万节点的候选接近 50 亿对，实际拟合约 294 万对。抽样的主要收益是缩小拟合输入。",
            "At 2K, evaluating 2.9% of dyads took about 15% of full time with a maximum coefficient difference of 0.0166. At 100K, sampling reduced nearly five billion possible dyads to 2.94 million fitted pairs.",
        ),
        "ergm_ratio": t(
            "若最大系数偏差需低于 0.05，五个档位中取 10 个负样本最省时。提高到 20 个后，额外约 34 ms 换来 0.0194 的偏差下降。再提高到 40 个，额外约 82 ms 只再降低 0.0068。",
            "For a maximum deviation below 0.05, ten negatives was the fastest tested choice. Twenty cost about 34 ms more and reduced deviation by 0.0194. Moving to forty cost a further 82 ms for a reduction of only 0.0068.",
        ),
        "precision": t(
            "45 项中有 21 项按精确结果核验，另有 7 项迭代求解和 7 项启发式任务。前者可检查集合或目标值，迭代任务看误差，社区划分等启发式任务则要选好恢复指标。",
            "Of 45 entries, 21 use exact contracts, seven are iterative and seven are heuristic. Check sets or objective values for the first group, numerical errors for the second and recovery metrics for community heuristics.",
        ),
        "native1": t(
            "十万节点上，K-core 比对照少用约 299 ms，单源最短路少用约 22 ms。如果这两项在批处理中调用次数相同，替换核数计算对总时间的影响更大。",
            "At 100K, core decomposition saved about 299 ms per call versus the peer, compared with 22 ms for SSSP. At equal call counts, replacing core decomposition saves more batch time.",
        ),
        "native2": t(
            "TG 在 SCC 上少用约 20 ms，在最大权匹配上却多用约 108 ms。若两类任务各执行一次，匹配的额外时间就会超过 SCC 的节省。可按任务分别选择库。",
            "TG saved about 20 ms on SCC but added roughly 108 ms on maximum-weight matching. With one call to each, the matching penalty outweighs the SCC saving. Choose the library per workload.",
        ),
        "context": t(
            "五档惩罚的桥接召回率和枢纽占比都相同。若只用这两个指标选参数，1.0 档以约 18 ms 给出相同质量，0.25 档却需约 250 ms。",
            "All five settings tied on bridge recall and hub share. If those are the selection criteria, penalty 1.0 delivered the same measured quality in about 18 ms versus 250 ms at 0.25.",
        ),
        "temporal": t(
            "严格递增删掉了 40 条等时连接，可达节点也从 91 减到 51。时间戳只有秒级精度时，同一秒内的事件可能因此断开。需要保留同刻关系时，应选非递减规则。",
            "Strict time removed 40 equal-time links and reduced reachable vertices from 91 to 51. With second-resolution timestamps, events in the same second may become disconnected. Nondecreasing time retains such links.",
        ),
        "mvcc": t(
            "P99 约为中位数的 2.2 倍。若读取预算是 4 ms，P95 仍在预算内，P99 已经超过。按中位数规划延迟会漏掉这部分慢请求。",
            "P99 was about 2.2 times the median. For a 4 ms read budget, P95 passed while P99 exceeded it. Median-based capacity planning would miss these slow requests.",
        ),
        "roaring": t(
            "选中 5% 的节点时，掩码省下约 2.21 ms。选中一半时，先建子图再算反而省下约 29.62 ms。覆盖范围较大或需要多次复用时，优先比较物化子图的总成本。",
            "At 5% selection the mask saved about 2.21 ms. At half the graph, building a subgraph first saved 29.62 ms. Materialization is worth testing for broad or repeated queries.",
        ),
        "dirty": t(
            "12 组输入都按预期处理，异常没有以 panic 或非有限结果传到调用方。导入链路可以分别检查文本容错、非法权重和越界节点，避免将合法的重复边与损坏的数据混为一类。",
            "All twelve inputs followed their expected paths without a panic or leaked nonfinite value. Keep parsing, weight validation and vertex bounds separate so valid duplicate edges are not confused with corrupt data.",
        ),
        "degenerate": t(
            "20 万节点的链在 1 MiB 栈上通过 16 项测试。深链能暴露小图不易触发的递归深度问题。包含长依赖链的应用可把此项作为遍历回归样例。",
            "A 200K chain passed 16 checks on a 1 MiB stack. Its depth makes it a useful traversal regression case for long dependency chains that small inputs would miss.",
        ),
        "topologies": t(
            "二部图上 GPU 比 CPU 省约 89 ms，星形图却多用约 118 ms。两图规模都在数万节点，实际设备选择应覆盖输入中常见的枢纽和度分布。",
            "GPU saved about 89 ms on the bipartite graph but added 118 ms on the star. Both graphs have tens of thousands of vertices. Include representative hubs and degree distributions in a device trial.",
        ),
        "topology_cpu": t(
            "星形图和群岛图同为五万节点，群岛图邻接记录更少，BFS 耗时却约为前者五倍。估算一批查询的耗时时，单看总边数会低估这种差异。",
            "The 50K archipelago has fewer adjacency entries than the 50K star, yet BFS took about five times as long. An edge-count-only estimate would miss that gap.",
        ),
        "overview": t(
            "从 Rust 到 Python 的耗时差随任务改变。与 Python 工程集成时，比较同一行的 Python 列能保留返回结果的成本，避免按原生耗时估计用户等待时间。",
            "The gap between Rust and Python varies by task. For a Python application, compare Python columns within a row to retain the cost of returning results to the caller.",
        ),
        "analytics100": t(
            "与 SciPy 相比，TG Python 的 WCC 少用约 59 ms，SCC 少用约 25 ms。弱连通任务在这个输入上获益更大，要求单向路径可以往返的任务仍须使用 SCC。",
            "Compared with SciPy, TG Python saved about 59 ms on WCC and 25 ms on SCC. WCC gained more here, but mutual reachability still requires SCC.",
        ),
        "analytics10": t(
            "一万节点的 TG Python 三角形计数约需 4.6 ms，Leiden 约需 91 ms。两项各调用一次时，社区发现占两项合计时间的约 95%，更值得优先优化。",
            "At 10K, TG Python triangle counting took about 4.6 ms and Leiden about 91 ms. With one call each, Leiden accounts for about 95% of their combined time, making it the better optimization target.",
        ),
        "gpu": t(
            "常驻图上 SSSP 和 Katz 每次分别节省约 14 和 7 ms。GraphAr 按需输入下，两项 GPU 调用都超过 500 ms。要利用常驻优势，可把重复查询安排在同一份设备图上。",
            "Resident SSSP and Katz saved about 14 and 7 ms per call. With on-demand GraphAr, both GPU calls exceeded 500 ms. Reuse one device graph across queries to capture these resident savings.",
        ),
        "gpu_errors": t(
            "按需 GPU 上，HITS 权威度最大误差约为枢纽度的 3.2 倍。若要求每列绝对误差低于 1e-7，仅核对枢纽度会漏掉权威度的超限。",
            "With on-demand GPU, HITS authority error was about 3.2 times hub error. Checking hubs alone would miss a violation of a 1e-7 absolute tolerance for authorities.",
        ),
        "flight": t(
            "四实例的余弦构图比本地少约 23 ms，常驻 PageRank 却多约 223 ms。若两项连续各运行一次，余弦节省的时间不足以抵消排名开销。",
            "Four workers saved about 23 ms on cosine construction but added roughly 223 ms for resident PageRank. One call to each would erase the construction saving.",
        ),
        "traffic": t(
            "三个 Worker 时，两种 PageRank 输入的单次发送量只差约 2 KiB。要减少转发，关键在于让 Worker 自行读分片。下一页直接改变了读取端。",
            "With three workers the two PageRank inputs differed by only about 2 KiB per call. To reduce forwarding, change who reads the partition, as tested on the next page.",
        ),
        "mount": t(
            "三实例直读把协调端转发量压到约 5.76 KiB，但 Worker 仍解码 50.35 MiB。四实例解码量进一步增加到 67.14 MiB，耗时也回升。部署直读时需要同时看共享存储的并发读取能力。",
            "With three direct readers the coordinator sent about 5.76 KiB while workers decoded 50.35 MiB. At four readers, decoding rose to 67.14 MiB and time increased. Check concurrent read capacity on shared storage.",
        ),
        "inproc": t(
            "分区数从 2 增至 8，均分后的单份 CSR 规模缩至四分之一，耗时却增加约 20 ms。切得更细能缩小每份拓扑，若整图已能常驻，两个分区在这组里更省时。",
            "Moving from two to eight partitions cut the estimated CSR share by four while adding about 20 ms. Finer partitions reduce the per-partition footprint. Two were quicker on this resident input.",
        ),
        "flight_errors": t(
            "HITS 权威度相对双精度解的偏差约为 3.86e-8，与 CPU 的差异为 9e-8。前者回答是否达到数值容差，后者回答替换后端会改变多少输出。",
            "HITS authorities differed from double precision by about 3.86e-8 and from CPU by 9e-8. The first measures numerical tolerance. The second measures change when replacing the backend.",
        ),
        "backend": t(
            "三 Worker 与常驻 CPU 在距离、划分和核数上得到同样的核验结果。若只为处理更大输入而分区，这些离散任务可以沿用原有正确性测试。",
            "Three workers and resident CPU agreed with the same checks for distances, partitions and core numbers. These discrete tasks can retain their correctness tests when partitioned for larger inputs.",
        ),
    }
