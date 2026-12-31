'use client'

import { useState } from 'react'
import data from '../data/neighborhood.json'

const { points, edges, anchors, distances, scores } = data
const peak = Math.max(...scores)

export function Neighborhood({ en }: { en: boolean }) {
  const [start, setStart] = useState(0)
  const hops = distances[start]!
  const [x,y] = points[start]!
  const caption = en ? 'Explore the graph. Hover or tap a vertex, or use arrow keys to change the start.' :
    '探索图结构。悬停或轻触节点，或使用方向键改变起点。'
  return <figure className="tg-neighborhood">
    <svg viewBox="0 0 620 442" tabIndex={0} role="img" aria-label={caption}
      onPointerLeave={event => { if (event.pointerType === 'mouse') setStart(0) }}
      onBlur={() => setStart(0)}
      onKeyDown={event => {
        const dir = ['ArrowRight','ArrowDown'].includes(event.key) ? 1 : ['ArrowLeft','ArrowUp'].includes(event.key) ? -1 : 0
        if (!dir) return
        event.preventDefault()
        setStart(anchors[(Math.max(0,anchors.indexOf(start))+dir+anchors.length)%anchors.length]!)
      }}>
      <defs>
        <radialGradient id="neighborhood-halo">
          <stop stopColor="var(--tg-blue)" stopOpacity=".13"/><stop offset="1" stopColor="var(--tg-blue)" stopOpacity="0"/>
        </radialGradient>
      </defs>
      <circle cx={x} cy={y} r="128" fill="url(#neighborhood-halo)"/>
      {edges.map(([a,b],i) => {
        const u = a!, v = b!
        const depth = Math.min(hops[u]!,hops[v]!)
        return <line key={i} x1={points[u]![0]} y1={points[u]![1]} x2={points[v]![0]} y2={points[v]![1]}
          stroke={depth < 3 ? 'var(--tg-blue)' : 'var(--tg-link-line)'}
          strokeWidth={depth < 1 ? 1.85 : 1.15} opacity={depth < 1 ? .94 : depth < 3 ? .63 : .58}
          style={{transitionDelay:Math.min(depth,4)*55+'ms'}}/>
      })}
      {points.map(([cx,cy],i) => {
        const active = i === start
        const d = hops[i]!
        const r = 1.8 + 7.8 * scores[i]! / peak
        return <g key={i} transform={'translate('+cx+' '+cy+')'} onPointerEnter={() => setStart(i)} onClick={() => setStart(i)}>
          {active && <circle r={22} className="tg-ripple" stroke="#dc9121" fill="none"/>}
          <circle className="tg-dot" r={active ? 10 : r + (d === 1 ? 2 : 0)}
            stroke="var(--color-fd-background)" strokeWidth={1.5}
            style={{transitionDelay:Math.min(d,4)*55+'ms'}}
            fill={active ? '#f2a524' : d === 1 ? 'var(--tg-blue)' : d <= 3 ? 'var(--tg-c0)' :
              anchors.includes(i) ? 'var(--tg-ink)' : 'var(--tg-node)'}/>
          <circle r="12" fill="transparent"/>
        </g>
      })}
    </svg>
    <figcaption className="sr-only" aria-live="polite">
      {en ? 'Source' : '起点'} {start} · {hops.filter(d => d === 1).length} {en ? 'neighbors' : '个邻居'}
    </figcaption>
  </figure>
}
