import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { home } from '../src/home.ts'
import { origin, pypi, repo, report, version, measurements, revision } from '../src/site.ts'

const output = new URL('../dist/public/', import.meta.url)
const read = name => readFileSync(new URL(name, output), 'utf8')
const write = (name, lines) => {
  const dest = new URL(name, output)
  mkdirSync(dirname(fileURLToPath(dest)), { recursive: true })
  writeFileSync(dest, (Array.isArray(lines) ? lines.join('\n') : lines) + '\n')
}
const copyWithDir = (srcRel, dstRel) => {
  const src = new URL(srcRel, output)
  const dst = new URL(dstRel, output)
  mkdirSync(dirname(fileURLToPath(dst)), { recursive: true })
  copyFileSync(src, dst)
}

const allEntries = JSON.parse(read('search.json'))
const pages = allEntries.filter(page => !page.href.includes('#'))

const overview = [
  '# TideGraph',
  '',
  '> ' + home.en.title + '. ' + home.en.description,
  '',
  `TideGraph v${version}. Benchmark revision ${revision}.`,
]

const references = [
  '## Sources',
  '',
  `- [Release v${version}](${repo}/releases/tag/v${version})`,
  `- [PyPI package (tidegraph)](${pypi})`,
  `- [Quickstart](${origin}/en/overview/quickstart)`,
  `- [Examples](${origin}/en/cookbook/examples)`,
  `- [Migration](${origin}/en/guide/migration)`,
  `- [Troubleshooting](${origin}/en/guide/troubleshooting)`,
  `- [Python signatures](${origin}/en/sdk/python-reference)`,
  `- [Operator development](${origin}/en/developers/extend)`,
  `- [File & Columnar Formats](${origin}/en/storage/loading-graphs)`,
  `- [PostgreSQL & pgvector](${origin}/en/storage/postgresql)`,
  `- [Similarity Graph Building](${origin}/en/operators/construction)`,
  `- [Centrality & Path Finding](${origin}/en/operators/algorithms)`,
  `- [Connectivity & Communities](${origin}/en/operators/communities)`,
  `- [Custom Edge Kernels](${origin}/en/programmable/programmable)`,
  `- [Message Propagation](${origin}/en/programmable/propagation)`,
  `- [Zero-Edge Implicit Graphs](${origin}/en/programmable/implicit-graphs)`,
  `- [Live Delta & Bitmap Masks](${origin}/en/dynamic/dynamic-and-rag)`,
  `- [GraphRAG & Causal Tracing](${origin}/en/dynamic/subgraph-rag)`,
  `- [Interactive Visualization](${origin}/en/dynamic/visualization)`,
  `- [Out-of-Core Streaming](${origin}/en/storage/out-of-core)`,
  `- [GPU Backends](${origin}/en/cluster/gpu-acceleration)`,
  `- [tidegraphd Server & Remote API](${origin}/en/cluster/server)`,
  `- [Distributed workers and partitions](${origin}/en/cluster/distributed)`,
  `- [System Architecture](${origin}/en/overview/internals)`,
  `- [Technology Stack & Trade-offs](${origin}/en/overview/tech-stack)`,
  `- [Network models](${origin}/en/operators/statistics)`,
  `- [Sampling for PyTorch](${origin}/en/operators/learning)`,
  `- [Benchmark report in English](${origin}${measurements}/report.en.pdf)`,
  `- [中文评测报告](${origin}${report})`,
  `- [Agent Skill Specification](${origin}/SKILL.md)`,
  `- [Compact API Summary](${origin}/llms-small.txt)`,
]

const index = [...overview]
const full = [...overview]

for (const lang of ['zh', 'en']) {
  const en = lang === 'en'
  const href = en ? '/en' : '/'
  const { title, description } = home[lang]
  const file = page => (page.href === '/' ? 'index.md' : page.href.slice(1) + '.md')
  const docs = pages.filter(page => page.href.startsWith('/en/') === en)
  const landing = { title, text: description, href }

  write(file(landing), [
    `# TideGraph — ${title}`,
    '',
    description,
    '',
    en ? `TideGraph v${version}. Benchmark revision ${revision}.`
      : `TideGraph v${version}。评测提交 ${revision}。`,
    '',
    ...docs.map(doc => `- [${doc.title}](${origin}${doc.href})`),
    `- [GitHub](${repo})`,
  ])

  index.push('', en ? '## English' : '## 简体中文', '')
  for (const page of [landing, ...docs]) {
    if (page.href !== '/') {
      const path = page.href.slice(1)
      copyWithDir(path + '/index.html', path + '.html')
      // Keep legacy /zh-cn/* bookmarks and README links resolving cleanly to the default Chinese pages.
      if (!en) {
        copyWithDir(path + '/index.html', 'zh-cn/' + path + '/index.html')
        copyWithDir(path + '/index.html', 'zh-cn/' + path + '.html')
      }
    } else if (!en) {
      copyWithDir('index.html', 'zh-cn/index.html')
    }
    index.push(`- [${page.title}](${origin}${page.href}) ([Markdown](${origin}/${file(page)})) — ${page.text}`)
    full.push('', read(file(page)).trim())
  }
}

write('llms.txt', [...index, '', `- [Full text](${origin}/llms-full.txt)`, '', ...references])
write('llms-full.txt', [...full, '', ...references])

const compact = [
  `# TideGraph v${version}`,
  `Stable package v${version}. Benchmarks were measured at ${repo}/tree/${revision}.`,
  'Use import_csv, import_pg, import_graphar or import_ipc. Choose auto, full (resident) or lazy (read on demand).',
  'Choose the algorithm, precision and device explicitly when required. Only auto may fall back to CPU. Remote execution requires an explicit request.',
  'Use build_jaccard, build_cosine_knn or custom rules for construction. For statistics use sbm_fit or ergm_fit. Prepare PyTorch batches with neighbor_sampler.',
  'Lazy input does not guarantee bounded results. Check the execution plan and account for other allocators.',
  ...references,
]
write('llms-small.txt', compact)
write('SKILL.md', [
  '---',
  'name: tidegraph',
  'description: Build and query graphs, fit statistical models and sample data for PyTorch with TideGraph.',
  '---',
  '# TideGraph Agent Skill',
  ...compact,
])

const chunks = allEntries.map(entry => ({
  title: entry.title,
  url: origin + entry.href,
  lang: entry.href.startsWith('/en') ? 'en' : 'zh-CN',
  text: entry.text,
}))
write('llms-chunks.json', JSON.stringify(chunks, null, 2))
