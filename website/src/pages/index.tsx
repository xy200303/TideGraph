import type { WakuRouteProps } from 'fumapress'
import { ArrowRight, ArrowUpRight, Download, GitBranch, Database, ChartNetwork, Network } from 'lucide-react'
import type { app } from '../../press.config'
import { Examples } from '../components/Examples'
import { Neighborhood } from '../components/Neighborhood'
import { Comparison } from '../components/Comparison'
import { pypi, repo, report, version, measurements } from '../site'
import { home } from '../home'
import demo from '../data/neighborhood.json'
import '../styles/home.css'

export default function Page({ lang }: WakuRouteProps<typeof app>) {
  const en = lang === 'en'
  const root = en ? '/en' : ''
  const t = (zh: string, english: string) => en ? english : zh
  const entry = home[en ? 'en' : 'zh']
  const workflows = [
    [Database,'/storage/loading-graphs',t('从数据到图','Load your data'),t('导入 CSV、SQL 查询或 Arrow 批次，按需读取大图。','Import CSV, SQL results or Arrow batches. Read large graphs in blocks.')],
    [GitBranch,'/operators/construction',t('让特征形成连接','Build from features'),t('用标签、向量或自定义规则，找出相似的商品和用户。','Connect similar items with tags, vectors or a custom rule.')],
    [ChartNetwork,'/operators/algorithms',t('分析网络结构','Explore a network'),t('寻找低成本路径，发现社区，识别网络中的关键节点。','Find low-cost paths, communities and influential nodes.')],
    [Network,'/operators/statistics',t('建模与图学习','Model and sample'),t('拟合 SBM、ERGM，或给 PyTorch 准备邻居批次。','Fit an SBM or ERGM, or sample neighborhoods for PyTorch.')],
  ] as const
  const docs = [
    ['/cookbook/examples',t('示例与公开数据实战','Examples and case studies')],
    ['/guide/migration',t('从其他图库迁移','Migrate from other libraries')],
    ['/operators/learning',t('为 PyTorch 准备数据','Prepare PyTorch data')],
    ['/programmable/programmable',t('编写自定义规则','Write custom edge rules')],
    ['/developers/extend',t('用 Rust 扩展算子','Extend operators in Rust')],
    ['/guide/troubleshooting',t('诊断运行问题','Diagnose a failed run')],
  ] as const
  return <main className="tg-home">
    <section className="tg-lead">
      <div className="tg-pitch">
        <a className="tg-release" href={repo + '/releases/tag/v' + version}>
          <span/> TideGraph {version} {t('正式版', 'Release')} · {t('发布说明', 'Release notes')} <ArrowUpRight size={14}/>
        </a>
        <h1 aria-label={entry.title}>{en ? <>High-performance<br/>distributed graph<br/><em>computing in Rust</em></> : <>基于 Rust、支持分布式的<br/><em>高性能图计算引擎</em></>}</h1>
        <p>{entry.description}</p>
        <div className="tg-actions">
          <a className="tg-primary" href={root + '/overview/quickstart'}>{t('快速开始','Get started')}<ArrowRight size={17}/></a>
          <a href={root + '/cluster/distributed'}><Network size={17}/>{t('运行分布式示例','Try distributed')}</a>
        </div>
        <div className="tg-sdks">
          {['Python','Rust','Go','C++'].map((s,i) => <a key={s} href={root+'/sdk/'+['python','rust','go','cpp'][i]}>{s}</a>)}
          <a href={pypi}>PyPI v{version} ↗</a>
        </div>
      </div>
      <Neighborhood en={en}/>
    </section>
    <section className="tg-workflows" aria-label={t('使用场景','Workflows')}>
      {workflows.map(([Icon,href,title,body]) => <a key={href} href={root+href}>
        <Icon size={23} strokeWidth={1.6}/><h2>{title}<ArrowUpRight size={16}/></h2><p>{body}</p>
      </a>)}
    </section>
    <section className="tg-section" id="example">
      <div>
        <small>01 / API</small>
        <h2>{t('同一张图，四种语言','One graph, four languages')}</h2>
        <p>{t('下面四条边组成了一个环和一条出口。用任一语言计算 PageRank，节点 2 得分最高，约为 0.308。','These four edges form a cycle with an exit. Run PageRank in any of the four languages. Node 2 leads at about 0.308.')}</p>
        <pre className="tg-csv">{'from_id,to_id\n0,1\n1,2\n2,0\n2,3'}</pre>
        <a className="tg-link" href="/assets/edges.csv" download>edges.csv <Download size={15}/></a>
        <a className="tg-link" href={root+'/overview/quickstart'}>{t('从源码运行','Build from source')}<ArrowRight size={16}/></a>
      </div>
      <Examples/>
    </section>
    <section className="tg-section">
      <div>
        <small>02 / DISTRIBUTED</small>
        <h2>{t('分区计算，核对同一份结果','Partition the work, check the result')}</h2>
        <p>{t(`用首页的 ${demo.points.length} 个节点比较单机 CPU 和进程内两分区的 PageRank。用 Arrow Flight 连接 Worker 后，还可以选择发送分片或共享目录直读。`,`Compare PageRank on the ${demo.points.length}-vertex illustration using one CPU and two in-process partitions. With Flight workers you can send partitions or read shared files.`)}</p>
        <p>{t('自动调度只在本机选择。连接集群需要显式指定后端。双机故障恢复仍待验收。','Automatic routing stays local. Select a cluster explicitly. Two-host recovery is pending validation.')}</p>
        <a className="tg-link" href={root+'/cluster/distributed'}>{t('启动两个 Worker','Start two workers')}<ArrowRight size={16}/></a>
      </div>
      <div className="tg-partition">
        <div className="tg-nodes"><span>Graph · {demo.points.length}</span><b>→</b><div><span>Partition 0</span><span>Partition 1</span></div><b>→</b><span>PageRank</span></div>
        <table>
          <thead><tr><th>{t('节点','Vertex')}</th><th>CPU</th><th>{t('进程内两分区','Two partitions')}</th></tr></thead>
          <tbody>{demo.anchors.slice(0,5).map(i => <tr key={i}><td>{i}</td><td>{demo.scores[i]!.toFixed(6)}</td><td>{demo.parallel[i]!.toFixed(6)}</td></tr>)}</tbody>
        </table>
      </div>
    </section>
    <section className="tg-section" id="benchmarks">
      <div>
        <small>03 / BENCHMARKS</small>
        <h2>{t('用数据选择计算方式','Choose with measurements')}</h2>
        <p>{t('五张公开网络，三档合成图。切换输入和任务，比较五个库的耗时与内存。条形越短，用时或占用越少。','Five public networks, three synthetic sizes and five libraries. Change the input and the task. Shorter bars mean less time or memory.')}</p>
        <p>{t('单线程 CPU · Python · Ryzen 7 H 255。BFS 比较跳数，SciPy 使用无权 Dijkstra。','Single-thread CPU · Python · Ryzen 7 H 255. BFS compares hop counts. SciPy uses unweighted Dijkstra.')}</p>
        <a className="tg-link" href={root+'/evaluation/benchmarks'}>{t('方法与精度','Methods and accuracy')}<ArrowRight size={16}/></a>
        <a className="tg-link" href={en ? measurements+'/report.en.pdf' : report}>{t('技术报告','Report')} PDF <Download size={15}/></a>
      </div>
      <Comparison en={en}/>
    </section>
    <section className="tg-section">
      <div><small>04 / GUIDES</small><h2>{t('把图计算用到项目里','Start with your project')}</h2>
        <a className="tg-link" href={root+'/overview/overview'}>{t('浏览全部文档','Explore the guides')}<ArrowRight size={16}/></a></div>
      <div className="tg-index">{docs.map(([url,text]) => <a key={url} href={root+url}>{text}<ArrowUpRight size={16}/></a>)}</div>
    </section>
    <footer className="tg-foot">
      <a className="tg-brand" href={root||'/'}><img alt="" width="32" height="32" src="/assets/logo.svg"/>TideGraph</a>
      <a href={root+'/overview/internals'}>{t('架构','Architecture')}</a>
      <a href={repo}>GitHub</a><a href={pypi}>PyPI</a><a href="/llms.txt">llms.txt</a>
      <a href={en?'/':'/en'} hrefLang={en?'zh-CN':'en'}>{en?'简体中文':'English'}</a>
    </footer>
  </main>
}
