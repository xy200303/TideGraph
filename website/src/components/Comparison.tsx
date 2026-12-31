'use client'

import { useState } from 'react'
import cases from '../data/comparisons.json'

export function Comparison({ en }: { en: boolean }) {
  const [dataset, select] = useState('100M')
  const [metric, choose] = useState(0)
  const t = (zh: string, english: string) => en ? english : zh
  const graph = cases.find(v => v.name === dataset)!
  const tasks = [t('BFS · 最少跳数', 'BFS · Hop count'), t('SSSP · 加权距离', 'SSSP · Distance'),
    t('WCC · 弱连通', 'WCC · Weak components'), t('SCC · 强连通', 'SCC · Strong components'),
    t('进程峰值内存', 'Peak working set')]
  const rows = graph.values.map(v => ({name:v.name, value:v.metrics[metric]!})).sort((a,b) => a.value - b.value)
  const max = rows[rows.length-1]!.value
  return <div className="tg-comparison">
    <div className="tg-filters">
      <select aria-label={t('数据集','Dataset')} value={dataset} onChange={e => select(e.target.value)}>
        {cases.map(c => <option key={c.name} value={c.name}>
          {c.name.endsWith('M') ? t('合成图 ','Synthetic ')+c.name : c.name}</option>)}
      </select>
      <select aria-label={t('评测指标','Metric')} value={metric} onChange={e => choose(Number(e.target.value))}>
        {tasks.map((v,i) => <option key={v} value={i}>{v}</option>)}
      </select>
    </div>
    <div aria-live="polite">
      <p>{graph.nodes.toLocaleString('en-US')} {t('节点','nodes')} · {graph.arcs.toLocaleString('en-US')} {t('邻接项','arcs')}</p>
      {rows.map(r => <div key={r.name} data-tg={r.name==='TideGraph'} className="tg-row">
        <span>{r.name}</span><span className="tg-track"><span style={{width:100*r.value/max+'%'}}/></span>
        <span>{r.value.toFixed(metric === 4 ? 1 : 2)} {metric === 4 ? 'MiB' : 'ms'}</span>
      </div>)}
      <p>{metric === 4 ? t('从启动到核验的 Windows 峰值工作集，含建图。','Peak Windows working set through validation, including graph loading.') :
        t('预热一次，取三次调用的中位数。含返回结果，不含建图。','Median of three calls after one warmup. Includes results, excludes loading.')}</p>
    </div>
  </div>
}
