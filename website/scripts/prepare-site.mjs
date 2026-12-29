import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { home } from '../src/home.ts'
import { origin, pypi, repo, report, version } from '../src/site.ts'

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
  '> ' + home.en.description,
  '',
  `Version ${version}. Dual-state Graph handle (InMemory 64B-aligned CSR + <1 MB DiskScanned out-of-core streaming), zero-libpq PostgreSQL binary COPY & pgvector streaming (import_pg, preflight_pg, load_vectors_pg, export_pg), lock-free MVCC SnapshotSpace & zero-base-copy DeltaOverlay subgraphs, ContextSubgraph & CausalSubgraph, RoaringBitmap masks, 26 built-in operators, programmable @edge_kernel and Graph.propagate rules, zero-edge ImplicitGraph, and standalone Cosmograph WebGL HTML export across Python, Rust, Go, C++20 and 132-symbol C99 ABI.`,
]

const references = [
  '## Sources',
  '',
  `- [Release v${version}](${repo}/releases/tag/v${version})`,
  `- [PyPI package (tidegraph)](${pypi})`,
  `- [Quickstart](${origin}/en/overview/quickstart)`,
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
  `- [Distributed Workers & GraphScope](${origin}/en/cluster/distributed)`,
  `- [System Architecture](${origin}/en/overview/internals)`,
  `- [Technology Stack & Trade-offs](${origin}/en/overview/tech-stack)`,
  `- [Track-by-Track Benchmark Report (PDF, 26 pages)](${origin}${report})`,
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
    '```sh',
    'pip install -U tidegraph',
    '```',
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

// Compact API reference & Agent Skill endpoint
write('llms-small.txt', [
  `# TideGraph v${version} — Compact LLM & Coding Agent Reference (llms-small.txt)`,
  '',
  `> Repository: ${repo}`,
  `> Docs Index: ${origin}/llms.txt`,
  `> Full Corpus: ${origin}/llms-full.txt`,
  `> Benchmark Report (PDF): ${origin}${report}`,
  '',
  '## 1. Unified Dual-State Graph & Verb Prefixes',
  '- `import_csv`, `import_graphar` and `import_ipc` use `mode="auto"` by default. Use `mode="full"` for a resident graph or `mode="lazy"` for on-demand chunks. `preflight_import` reports estimated peak and available memory at the default 80% watermark.',
  '- `import_pg`, `import_edges`, `import_csr`, `import_arrow`: eager in-memory 64B-aligned CSR with lazy VRAM caching and incremental `DeltaOverlay` (`add_edges`, `remove_edges`, zero-base-copy `subgraph`, `compact_to_ipc`).',
  '- `load_features_csv` and `load_features_parquet` support `mode="auto"`, `"full"` and `"lazy"`. Lazy loads keep the IDF vector resident and read Arrow IPC tiles on demand.',
  '- `load_vectors`, `load_vectors_pg`: load dense embeddings from memory or stream `pgvector` (`vector` / `halfvec`) and `float4[]` directly from PostgreSQL via binary `COPY`.',
  '- `build_jaccard`, `build_minhash`, `build_cosine_knn`, `build_edges` (`@tg.edge_kernel`): build Top-K graphs without materializing dense N×N matrices.',
  '- `Graph.propagate` (`@tg.message_kernel` / `@tg.update_kernel`): custom multi-round message passing across `sum`, `mean`, `max`, `min`, `prod`, `noisy_or` on CPU, GPU, out-of-core and distributed clusters.',
  '- `ImplicitGraph`: zero-edge O(N·D) `pagerank`, `ppr`, `hits`, `eigenvector_centrality`, `katz_centrality`, and `materialize_topk`.',
  '- `export_pg`, `export_node_scores_pg`, `export_node_labels_pg`, `export_html`, `to_cosmograph`: binary `COPY FROM STDIN` writeback to PostgreSQL and standalone WebGL HTML graph visualization.',
  '',
  '## 2. Explicit Engine Routing (Strict Fail-Fast)',
  '- Priority: per-call `engine=` > `with tg.use_engine(...)` > `tg.set_engine(...)` > `TIDEGRAPH_ENGINE` > `"auto"`.',
  '- Only `"auto"` falls back to CPU. Explicit `"gpu"`, `"cuda"`, `"wgpu"` or named distributed clusters return `BackendNotAvailableError` / `BackendUnsupportedError` immediately when unavailable.',
])

write('SKILL.md', [
  '---',
  'name: tidegraph',
  'description: Streaming graph construction and analytics engine across Rust, Python, Go, C++20 and C99 ABI. Import eager graphs (import_*), stream <1 MB disk graphs (scan_*), build Top-K similarity or custom @edge_kernel graphs (build_*), run 26 graph algorithms or custom Graph.propagate rules, and export WebGL HTML views.',
  '---',
  '',
  `# TideGraph Agent Skill (v${version})`,
  '',
  `Use this skill when writing code with TideGraph (\`import tidegraph as tg\` in Python, \`tidegraph\` crate in Rust, \`github.com/xy200303/TideGraph/sdks/go\` in Go, \`tidegraph/tidegraph.hpp\` in C++20, or \`tidegraphd\` distributed workers).`,
  '',
  `- Documentation Index: ${origin}/llms.txt`,
  `- Compact Reference: ${origin}/llms-small.txt`,
  `- Full Markdown Corpus: ${origin}/llms-full.txt`,
  `- Benchmark Report (PDF): ${origin}${report}`,
])

const chunks = allEntries.map(entry => ({
  title: entry.title,
  url: origin + entry.href,
  lang: entry.href.startsWith('/en') ? 'en' : 'zh-CN',
  text: entry.text,
}))
write('llms-chunks.json', JSON.stringify(chunks, null, 2))
