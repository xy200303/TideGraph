import type { WakuRouteProps } from 'fumapress'
import { ArrowRight, ArrowUpRight, Cpu, HardDrive, Network } from 'lucide-react'
import type { app } from '../../press.config'
import { Examples } from '../components/Examples'
import { InstallCommand } from '../components/InstallCommand'
import { KarateFigure } from '../components/KarateFigure'
import { pypi, repo, report, version } from '../site'
import '../styles/home.css'

export default function Page({ lang }: WakuRouteProps<typeof app>) {
  const en = lang === 'en'
  const root = en ? '/en' : ''
  const guide = root + '/guide'
  const scale = root + '/scale'
  const sdk = root + '/sdk'
  const arch = root + '/architecture'

  const workflows = [
    {
      icon: HardDrive,
      href: guide + '/loading-graphs',
      title: en ? 'Files, PostgreSQL & disk stream' : '文件、PG 直连与超内存扫描',
      body: en
        ? 'Read CSV, GraphAr Parquet, Arrow IPC or PostgreSQL (binary COPY & pgvector) directly. Tables larger than RAM stream in disk chunks under 1 MB of resident memory.'
        : '直接读取 CSV、Parquet、Arrow 或 PostgreSQL（二进制 COPY 流与 pgvector 向量）；超出内存的大表自动分块流式读取，常驻内存不到 1 MB。',
    },
    {
      icon: Network,
      href: guide + '/algorithms',
      title: en ? 'Build edges & custom rules' : '特征建图与自定义规则',
      body: en
        ? 'Turn tag sets or vectors into Top-K graphs without an N×N matrix, or write your own edge and message-passing rules over node features.'
        : '从标签、向量或自定义节点函数直接算出 Top-K 连边，不生成稠密大矩阵；也支持自定义多轮消息传播算法。',
    },
    {
      icon: Cpu,
      href: scale + '/gpu-acceleration',
      title: en ? 'CPU, GPU & lightweight cluster' : '多后端加速与网页图谱',
      body: en
        ? 'Run the same calls across multi-core CPU, physical GPUs or single-process tidegraphd workers, and export interactive WebGL HTML views.'
        : '同一套代码切换多核 CPU、物理显卡或单进程分布式节点，算完可一键导出浏览器可交互的 Cosmograph 网页图谱。',
    },
  ]

  const speedRows = [
    {
      task: en ? 'Exact Jaccard build (20K power-law nodes)' : '2 万节点幂律精确 Jaccard 建图',
      tg: '85.5 ms',
      base: 'SciPy 1.17 · 16,157 ms',
      ratio: '189×',
      pct: 85.54 / 16157.0,
    },
    {
      task: en ? 'HITS centrality (100K nodes, 1M edges)' : '10 万点 100 万边 HITS 中心度',
      tg: '92.6 ms',
      base: 'C igraph 1.0 · 3,526 ms',
      ratio: '38.1×',
      pct: 92.57 / 3526.03,
    },
    {
      task: en ? 'PageRank (100K nodes, 1M edges)' : '10 万点 100 万边 PageRank',
      tg: '11.9 ms',
      base: 'C igraph 1.0 · 212.2 ms',
      ratio: '17.8×',
      pct: 11.91 / 212.16,
    },
    {
      task: en ? 'Direction-optimizing BFS (same graph)' : '同一张图单源最短跳数 BFS',
      tg: '3.82 ms',
      base: 'C igraph 1.0 · 61.2 ms',
      ratio: '16.0×',
      pct: 3.82 / 61.17,
    },
    {
      task: en ? 'GPU SSSP shortest paths (Radeon 780M)' : '物理 GPU 带权最短路 SSSP',
      tg: '32.8 ms',
      base: 'C igraph 1.0 · 288.2 ms',
      ratio: '8.8×',
      pct: 32.82 / 288.16,
    },
    {
      task: en ? 'Cosine Top-32 KNN (20K × 256 vectors)' : '2 万 × 256 维向量余弦 Top-32 建图',
      tg: '1,786 ms',
      base: 'scikit-learn 1.9 · 9,269 ms',
      ratio: '5.2×',
      pct: 1786.31 / 9269.08,
    },
  ]

  const painPoints = [
    {
      bad: en ? 'Heavy JVM / multi-daemon graph DBs & dual-write drift' : '重型独立图库运维重、双写易脏、大查询直接 OOM',
      peer: en ? 'Neo4j · NebulaGraph · JanusGraph' : 'Neo4j · NebulaGraph · JanusGraph',
      good: en
        ? 'PostgreSQL 18 + pgvector stays your single ACID source of truth (Read-Your-Writes watermarks). Single-binary tidegraphd caps RAM via --max-resident-bytes and hibernates cold spaces to mmap.'
        : 'PostgreSQL 18 + pgvector 就是唯一事实源（水位校验保证刚写就能查到）；单二进制无 JVM，配好 --max-resident-bytes 后冷空间自动休眠为 mmap，绝不撑爆机器内存。',
    },
    {
      bad: en ? 'Open-by-default ports & one static token for everything' : '默认公网裸奔，或全系统共用一把静态万能密钥',
      peer: en ? 'Redis · Chroma · Qdrant · single-key daemons' : 'Redis · Chroma · Qdrant · 单密钥服务',
      good: en
        ? 'Binds 127.0.0.1 by default when unauthenticated, sandboxes file paths, mints/revokes scoped tg_<id>_<secret> keys (read/write/admin + tenant_a:* globs in <50 ns), and isolates cluster TIDEGRAPH_JOIN_TOKEN.'
        : '未设密钥默认只绑本机 127.0.0.1 并隔离文件沙箱；1 个主密钥在线签发/吊销 tg_<ID>_<密钥>（按读写角色与 tenant_a:* 空间隔离），集群内部通信使用独立 TIDEGRAPH_JOIN_TOKEN。',
    },
    {
      bad: en ? '0..N-1 integer-ID boilerplate & supernode prompt floods' : '强迫业务自己映射 0..N-1 整数 ID，大户节点撑爆大模型上下文',
      peer: en ? 'rustworkx · cuGraph · naive 2-hop GraphRAG' : 'rustworkx · cuGraph · 朴素 2 跳 GraphRAG',
      good: en
        ? 'Pass UUID/string keys directly over gRPC and Arrow Flight (backed by embedded redb dictionaries). ContextSubgraph damps 100K-degree hubs while keeping multi-anchor bridges and causal order.'
        : 'gRPC 与 Arrow Flight 直接收发业务字符串 UUID（内置 redb 持久化字典）；ContextSubgraph 自动压制几万度的大户噪声并保留多锚点推理桥与时序因果顺序。',
    },
    {
      bad: en ? 'N×N matrix memory spikes, CUDA lock-in & silent CPU fallback' : '建图先占 N×N 巨型矩阵、强绑 NVIDIA 驱动或静默退回 CPU',
      peer: en ? 'NetworkX · SciPy · cuGraph' : 'NetworkX · SciPy · cuGraph',
      good: en
        ? 'Fuses Top-K pruning in registers (1.22 MB vs 3.03 GB), streams 10B-edge disk graphs in <1 MB RAM, runs on CPU + CUDA PTX + Vulkan/DX12/Metal, and fails fast if an explicit GPU is missing.'
        : '寄存器内边算边筛 Top-K（1.22 MB 对比 3.03 GB），<1 MB 常驻内存流式扫百亿边磁盘图；默认免装显卡驱动，支持 CUDA 与跨厂商 wgpu，显式指定显卡不可用时立刻报错绝不偷偷降级。',
    },
  ]

  return (
    <main className="tg-home">
      <section className="tg-lead">
        <div className="tg-pitch">
          <a className="tg-release" href={repo + '/releases/tag/v' + version}>
            <span>v{version}</span>{en ? 'Release notes' : '查看更新'}<ArrowUpRight size={14} />
          </a>
          <h1>
            {en
              ? <>Streaming graph building<br />and analytics engine</>
              : <>跨语言的流式构图<br />与图计算引擎</>}
          </h1>
          <p>
            {en
              ? 'Read CSV, Parquet, PostgreSQL (binary COPY & pgvector) or arrays, run 35 native CSR graph algorithms, or write custom edge and propagation rules. Graphs larger than RAM stream from disk chunks across Python, Rust, Go and C++.'
              : '直接读取 CSV、Parquet、PostgreSQL（二进制 COPY 与 pgvector）或内存数组，运行 35 种原生 CSR 图算法，或按节点特征自定义连边与消息传播规则。超出内存的大图按磁盘分块流式计算，Python、Rust、Go、C++ 共用同一个 Rust 核心。'}
          </p>
          <div className="tg-actions">
            <a className="tg-primary" href={guide + '/quickstart'}>
              {en ? 'Get started' : '快速开始'}<ArrowRight size={17} />
            </a>
            <a href={guide + '/algorithms'}>{en ? 'Browse algorithms' : '查看算法清单'}</a>
          </div>
          <InstallCommand version={version} en={en} />
        </div>
        <KarateFigure en={en} />
      </section>

      <section className="tg-workflows" aria-label={en ? 'Core workflows' : '核心用法'}>
        {workflows.map(({ icon: Icon, title, body, href }) => (
          <a href={href} key={href}>
            <Icon size={23} strokeWidth={1.75} />
            <h2>{title}<ArrowUpRight size={16} /></h2>
            <p>{body}</p>
          </a>
        ))}
      </section>

      <section className="tg-sample">
        <div>
          <h2>{en ? 'One Graph handle from laptop files to clusters' : '一个 Graph 对象，小图大图写法一致'}</h2>
          <p>
            {en
              ? 'No mandatory Context setup and no manual .to_gpu() data copying. Load an edge table or PostgreSQL query, layer live incremental Delta edits without copying the base graph, or let @edge_kernel build edges directly from node attributes.'
              : '不需要提前初始化 Context，也不用手动把数据搬进显卡。不管是直拉 CSV / PostgreSQL 数据、在千万边底图上做实时增量加减边，还是用自定义函数按节点属性连边，拿到的都是同一个 Graph 对象。'}
          </p>
          <ul className="tg-feature-points">
            <li>
              <strong>{en ? '35 built-in operators: ' : '35 种内置算法：'}</strong>
              {en
                ? 'PageRank, PPR, HITS, Brandes, BFS, SSSP, Bellman-Ford, A*, Yen K-Shortest, Dinic Max-Flow, Edmonds Blossom Matching, Steiner Tree, Leiden, K-Core, K-Truss and Link Prediction.'
                : '涵盖重要度排名、负权与前 K 短路、最大流最小割、一般图 Blossom 最大权匹配、Leiden 社区、K-Truss 与链路预测。'}
            </li>
            <li>
              <strong>{en ? 'PostgreSQL & incremental Delta: ' : 'PG 直连与实时增量：'}</strong>
              {en
                ? 'Stream edges and pgvector columns via binary COPY, query k-hop subgraphs over live Delta edits with zero base copy, and write results back in seconds.'
                : '免装驱动通过二进制流直拉边表与 pgvector 向量、批量回写计算结果；在线增删边后查局部子图无需复制底图。'}
            </li>
            <li>
              <strong>{en ? 'Programmable rules: ' : '支持自定义规则：'}</strong>
              {en
                ? '@edge_kernel, Graph.propagate and zero-edge ImplicitGraph run across CPU, GPU and distributed workers.'
                : '用普通函数定义连边条件、多轮消息传播，或在不建边的情况下直接按特征算排名。'}
            </li>
          </ul>
          <a className="tg-link" href={guide + '/quickstart'}>
            {en ? 'Follow the quickstart guide' : '查看四语言快速上手教程'}<ArrowRight size={16} />
          </a>
        </div>
        <Examples />
      </section>

      <section className="tg-measure">
        <div>
          <h2>{en ? 'Measured speed and numerical accuracy' : '既看跑得多快，也核对算得准不准'}</h2>
          <p>
            {en
              ? 'Measured on an AMD Ryzen 7 H 255 (8C/16T), Radeon 780M GPU and 48 GB DDR5 RAM on Windows x64, taking the median of repeated runs on deterministic power-law datasets.'
              : '实测环境为 AMD Ryzen 7 H 255（8 核 16 线程）、Radeon 780M 核显、48 GB 内存、Windows x64，在同一批无标度网络数据上重复运行取中位数。'}
          </p>
          <p>
            {en
              ? 'All continuous centrality vectors match IEEE-754 float64 linear solvers within 8.66e-8 (100% Top-100 recall), and discrete graph topologies match reference baselines with zero edge discrepancies.'
              : '所有排名类算法与双精度解析解的最大误差不超过 8.66e-8（前 100 名核心节点命中率 100%），路径、连通与精确建图结果与标准答案零偏差。'}
          </p>
          <div className="tg-link-group">
            <a className="tg-link" href={arch + '/benchmarks'}>
              {en ? 'Full benchmark tables & commands' : '查看分轨测试数据与复现命令'}<ArrowRight size={16} />
            </a>
            <a className="tg-link" href={report}>
              {en ? '28-page PDF report' : '下载 28 页 PDF 技术报告'}<ArrowUpRight size={15} />
            </a>
          </div>
          <div className="tg-stats-strip">
            <div>
              <strong>0.02 MB</strong>
              <span>{en ? 'GraphAr mount RAM on the benchmark dataset (0.36 ms)' : '核外挂载磁盘大图后的常驻内存（耗时 0.36 ms）'}</span>
            </div>
            <div>
              <strong>1.22 MB</strong>
              <span>{en ? 'Peak working memory for 20K Jaccard (SciPy uses 3,034 MB)' : '2 万节点建图峰值中间内存（SciPy 需 3,034 MB）'}</span>
            </div>
            <div>
              <strong>≤ 8.66e-8</strong>
              <span>{en ? 'Max L∞ difference against float64 exact solver' : '相对双精度解析真值的最大绝对误差'}</span>
            </div>
          </div>
        </div>

        <div className="tg-bench-table-wrap">
          <table className="tg-bench-table">
            <thead>
              <tr>
                <th scope="col">{en ? 'Workload' : '测试任务'}</th>
                <th scope="col" className="tg-num">TideGraph</th>
                <th scope="col">{en ? 'Baseline' : '对比库耗时'}</th>
                <th scope="col" className="tg-num">{en ? 'Speedup' : '提速'}</th>
                <th scope="col" className="tg-bar-cell" aria-hidden="true"></th>
              </tr>
            </thead>
            <tbody>
              {speedRows.map(row => (
                <tr key={row.task}>
                  <th scope="row">{row.task}</th>
                  <td className="tg-num tg-fast">{row.tg}</td>
                  <td className="tg-base">{row.base}</td>
                  <td className="tg-num tg-ratio">{row.ratio}</td>
                  <td className="tg-bar-cell" aria-hidden="true">
                    <span className="tg-bar">
                      <span style={{ width: `${Math.max(row.pct * 100, 1.5).toFixed(1)}%` }} />
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="tg-why" aria-label={en ? 'Why developers switch to TideGraph' : '解决同类图引擎的常见痛点'}>
        <div className="tg-why-head">
          <h2>
            {en
              ? 'Built around what frustrates engineers in existing graph stacks'
              : '专门解决同类图数据库与图计算库最让人头疼的四个痛点'}
          </h2>
          <p>
            {en
              ? 'Fast benchmarks are useless if a service leaks tenant data, OOM-kills your host at 3 AM, or forces you to maintain a fragile dual-write pipeline alongside PostgreSQL.'
              : '光跑分快远远不够。真正上生产时，最折磨人的往往是双库同步脏数据、半夜突发 OOM 崩服务、一把密钥泄露全库裸奔，以及手搓字符串 ID 映射表。'}
          </p>
        </div>
        <div className="tg-why-grid">
          {painPoints.map(item => (
            <article className="tg-why-card" key={item.bad}>
              <span className="tg-why-peer">{item.peer}</span>
              <h3>{item.bad}</h3>
              <p>{item.good}</p>
            </article>
          ))}
        </div>
      </section>

      <aside className="tg-boundary">
        <strong>{en ? 'Execution boundary' : '硬件与降级边界'}</strong>
        <p>
          {en
            ? 'Default builds depend only on CPU libraries and run on any headless server without GPU drivers. Automatic fallback occurs only in auto mode: explicitly requesting engine="gpu" or a distributed cluster fails immediately with a typed error when unavailable, never silently falling back to CPU.'
            : '默认安装包不绑定任何显卡驱动，无显卡服务器可直接运行。只有 auto 模式会自动挑选本机硬件；一旦你显式指定显卡或分布式集群，遇到无显卡或算子不支持时会立刻报错提醒，绝不偷偷退回 CPU 误导你。'}
        </p>
        <a className="tg-link" href={scale + '/distributed'}>
          {en ? 'Distributed guide' : '多机部署说明'}<ArrowRight size={16} />
        </a>
      </aside>

      <footer className="tg-foot">
        <a className="tg-brand" href={root || '/'}>
          <img alt="" width="32" height="32" src="/assets/logo.svg?v=mono" />
          TideGraph
        </a>
        <a href={guide + '/overview'}>{en ? 'Overview' : '概览'}</a>
        <a href={sdk + '/python'}>Python</a>
        <a href={sdk + '/rust'}>Rust</a>
        <a href={sdk + '/go'}>Go</a>
        <a href={sdk + '/cpp'}>C++20</a>
        <a href={scale + '/distributed'}>{en ? 'Cluster' : '分布式'}</a>
        <a href={repo}>GitHub</a>
        <a href={pypi}>PyPI</a>
        <a href={report}>{en ? 'Benchmark PDF' : 'PDF 报告'}</a>
        <a href="/llms.txt">llms.txt</a>
        <a href={en ? '/' : '/en'} hrefLang={en ? 'zh-CN' : 'en'}>{en ? '简体中文' : 'English'}</a>
      </footer>
    </main>
  )
}
