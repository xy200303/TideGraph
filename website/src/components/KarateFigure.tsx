import { ServerCodeBlock } from 'fumadocs-ui/components/codeblock.rsc'
import karate from '../data/karate.json'

const HERO_CODE = `import networkx as nx
import tidegraph as tg

edges = [(u, v, 1.0) for u, v in nx.karate_club_graph().edges()]
g = tg.import_edges(edges)
labels, q = g.leiden(resolution=1.0)
pr = g.pagerank(alpha=0.85)`

const maxPr = Math.max(...karate.nodes.map(n => n.pr))
const nodeById = new Map(karate.nodes.map(n => [n.id, n]))

const figNodes = karate.nodes
  .map(n => ({
    ...n,
    r: +(3.2 + Math.sqrt(n.pr / maxPr) * 9.5).toFixed(2),
  }))
  .sort((a, b) => a.r - b.r)

const figEdges = karate.edges.flatMap(pair => {
  const [u, v] = pair
  if (u === undefined || v === undefined) return []
  const a = nodeById.get(u)
  const b = nodeById.get(v)
  if (!a || !b) return []
  return [{ key: `${u}-${v}`, x1: a.x, y1: a.y, x2: b.x, y2: b.y }]
})

const modularity = karate.modularity.toFixed(2)

export function KarateFigure({ en }: { en: boolean }) {
  return (
    <figure className="tg-hero-fig">
      <div className="tg-hero-card">
        <div className="tg-fig-code">
          <ServerCodeBlock code={HERO_CODE} lang="python" />
        </div>
        <svg
          className="tg-karate-graph"
          viewBox={`0 0 ${karate.width} ${karate.height}`}
          role="img"
          aria-labelledby="tg-karate-cap"
        >
          <g className="tg-karate-edges">
            {figEdges.map(e => (
              <line key={e.key} x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} />
            ))}
          </g>
          <g className="tg-karate-nodes">
            {figNodes.map(n => (
              <circle key={n.id} cx={n.x} cy={n.y} r={n.r} className={`c${n.c % 4}`} />
            ))}
          </g>
        </svg>
      </div>
      <figcaption id="tg-karate-cap" className="tg-karate-cap">
        {en
          ? `Zachary's karate club network, ${karate.num_nodes} nodes and ${karate.num_edges} edges. Colour shows the ${karate.num_communities} communities found by leiden() (modularity ${modularity}); node size scales with pagerank().`
          : `Zachary 空手道俱乐部网络，${karate.num_nodes} 个节点、${karate.num_edges} 条边。颜色是 leiden() 划分出的 ${karate.num_communities} 个社区（模块度 ${modularity}），节点大小与 pagerank() 得分成正比。`}
      </figcaption>
    </figure>
  )
}
