import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { origin, report, measurements, revision, archive } from '../src/site.ts'

const output = new URL('../dist/public/', import.meta.url)
const read = file => readFileSync(new URL(file, output), 'utf8')
const urls = new Set(Array.from(read('sitemap-0.xml').matchAll(/<loc>([^<]+)<\/loc>/g), m => m[1]))
const index = read('llms.txt')
const full = read('llms-full.txt')
const small = read('llms-small.txt')
const skill = read('SKILL.md')
const search = JSON.parse(read('api/search.json'))
const entries = JSON.parse(read('search.json'))

assert.equal('https://' + read('CNAME').trim(), origin)
assert(read(archive.slice(1)).startsWith('%PDF-'))
assert(readFileSync(new URL('benchmarks/tidegraph_benchmark_report.pdf', output)).equals(
  readFileSync(new URL(measurements.slice(1) + '/report.en.pdf', output))
))
assert(read('robots.txt').includes('Sitemap: ' + origin + '/sitemap-index.xml'))
assert(read('sitemap-index.xml').includes('<loc>' + origin + '/sitemap-0.xml</loc>'))
assert(search.i18n)
assert(small.includes('TideGraph v'))
assert(skill.includes('TideGraph Agent Skill'))

const ids = new Set(search.internalDocumentIDStore.internalIdToId)

const expectedPaths = [
  '/',
  '/overview/overview',
  '/overview/quickstart',
  '/guide/migration',
  '/guide/troubleshooting',
  '/cookbook/examples',
  '/cookbook/karate',
  '/cookbook/characters',
  '/cookbook/coauthors',
  '/developers/extend',
  '/sdk/python-reference',
  '/storage/loading-graphs',
  '/storage/postgresql',
  '/operators/construction',
  '/operators/algorithms',
  '/operators/communities',
  '/operators/ergm',
  '/operators/statistics',
  '/operators/learning',
  '/programmable/programmable',
  '/programmable/propagation',
  '/programmable/implicit-graphs',
  '/dynamic/dynamic-and-rag',
  '/dynamic/subgraph-rag',
  '/dynamic/visualization',
  '/storage/out-of-core',
  '/cluster/gpu-acceleration',
  '/cluster/server',
  '/cluster/distributed',
  '/sdk/python',
  '/sdk/rust',
  '/sdk/go',
  '/sdk/cpp',
  '/sdk/c-abi',
  '/overview/internals',
  '/overview/tech-stack',
  '/evaluation/benchmarks',
  '/evaluation/llm-retrieval',
]

for (const path of expectedPaths) {
  assert(urls.has(origin + path), 'Missing public page: ' + path)
}

for (const url of urls) {
  const { pathname } = new URL(url)
  const slug = pathname.replace(/^\/en(?=\/|$)/, '').replace(/\/$/, '')
  const zh = origin + (slug || '/')
  const en = origin + '/en' + slug
  const html = read((pathname === '/' ? '' : pathname.slice(1) + '/') + 'index.html')
  if (pathname !== '/') {
    assert(read(pathname.slice(1) + '.html') === html, 'Missing legacy HTML entry: ' + pathname)
  }
  for (const [, target] of html.matchAll(/<(?:a|img)\s[^>]*?\b(?:href|src)="(\/(?!\/)[^"]*)"/g)) {
    const link = new URL(target, origin)
    assert(urls.has(link.origin + link.pathname) || existsSync(new URL(link.pathname.slice(1), output)),
      `Broken local link from ${pathname} to ${target}`)
  }
  const head = html.split('</head>')[0]
  assert(urls.has(zh) && urls.has(en), 'Missing translation for ' + url)
  assert(head.includes(`rel="canonical" href="${url}"`), 'Incorrect canonical URL: ' + url)
  for (const [lang, href] of [['zh-CN', zh], ['en', en], ['x-default', zh]]) {
    assert(head.toLowerCase().includes(`hreflang="${lang.toLowerCase()}" href="${href}"`), 'Missing ' + lang + ' alternate: ' + url)
  }
  assert(!head.includes('noindex') && /name="description" content="[^"]+"/.test(head), url)
  assert(head.includes('property="og:image"') && head.includes('name="twitter:card"'), url)
  assert(/<h1[ >]/.test(html) && /<h2[ >]/.test(html), 'Missing pre-rendered headings: ' + url)
  const json = html.match(/<script type="application\/ld\+json">([^<]+)<\/script>/)?.[1]
  assert(json && JSON.parse(json)['@graph'].some(item => item.url === url), 'Invalid JSON-LD: ' + url)

  const md = pathname === '/' ? '/index.md' : pathname + '.md'
  const text = read(md.slice(1)).trim()
  assert(head.includes(`type="text/markdown" href="${md}"`), 'Missing Markdown alternate: ' + url)
  assert(index.includes(`](${url})`) && index.includes(`](${origin}${md})`), 'Missing from llms.txt: ' + url)
  assert(text.startsWith('# ') && full.includes(text), 'Missing from full text: ' + md)
  assert(!/^<(?:Tabs?|ArchitectureDiagram)\b/m.test(text), 'Unrendered component in ' + md)
  if (slug) {
    assert(ids.has(pathname), 'Missing from full-text search: ' + url)
    assert(entries.some(item => item.href === pathname), 'Missing from search.json: ' + url)
  }
}

assert(index.includes(origin + report))
for (const prefix of ['', 'en/']) {
  const home = read(prefix + 'index.html')
  const figure = home.match(/<figure class="tg-neighborhood">([\s\S]*?)<\/figure>/)?.[1]
  assert(figure && figure.toLowerCase().includes('tabindex="0"') && !/<(?:select|button|input)\b/.test(figure),
    'The network should be keyboard accessible without a separate control panel')
  const page = read(prefix + 'evaluation/benchmarks.md')
  const pdf = prefix ? measurements + '/report.en.pdf' : report
  const study = JSON.parse(read(measurements.slice(1) + '/index.json'))
  assert(study.charts.length >= 23)
  for (const chart of study.charts) {
    const path = measurements + '/figures/' + chart + '.svg'
    assert(page.includes(path) && read(path.slice(1)).includes('<svg'), chart)
  }
  for (const name of study.sources) {
    const path = measurements + '/study/' + name
    assert(page.includes(path) && JSON.parse(read(path.slice(1))), name)
  }
  assert(page.includes(pdf) && page.includes(revision) && page.includes(archive))
  assert(read(prefix + 'index.html').includes(pdf))
  assert(page.includes(measurements + '/checks.json') && page.includes(measurements + '/README.md'))
  assert.equal(JSON.parse(read(measurements.slice(1) + '/checks.json')).revision, revision)
  assert(read(pdf.slice(1)).startsWith('%PDF-'))
  const crossPath = measurements + '/cross_library.json'
  const cross = JSON.parse(read(crossPath.slice(1)))
  assert(page.includes(crossPath) && cross.revision === revision && cross.rounds === 11)
  assert.equal(Object.keys(study.experiments).length, 70)
  const path = measurements + '/resources.json'
  const resources = JSON.parse(read(path.slice(1)))
  assert(page.includes(path) && resources.revision === revision)
  assert.equal(resources.cases['100M'].input.arcs, 100000000)
  assert.equal(Object.keys(resources.cases).length, 8)
  for (const { runs } of Object.values(resources.cases)) {
    assert.equal(runs.rustworkx.version, '0.18.1')
    for (const op of ['BFS', 'SSSP', 'WCC', 'SCC']) {
      assert.deepEqual(runs.rustworkx.tasks[op].check, runs.TG.tasks[op].check)
    }
  }
  assert(study.charts.includes('resources_rustworkx'))
  assert(page.includes(measurements + '/index.json'))
  const peerFigure = measurements + '/figures/study_peers.svg'
  assert(page.includes(peerFigure) && read(peerFigure.slice(1)).includes('<svg'))
  for (const suite of ['python', 'bfs_cache', 'pagerank', 'mst', 'sbm', 'operator_cost']) {
    const file = measurements + '/' + suite + '.json'
    assert(page.includes(file) && JSON.parse(read(file.slice(1))).revision === revision)
    assert(read(measurements.slice(1) + '/figures/' + suite + '.svg').includes('<svg'))
  }
}
assert.deepEqual(
  readFileSync(new URL(report.slice(1), output)),
  readFileSync(new URL('../public' + report, import.meta.url)),
)

const errorPage = read('404.html').split('</head>')[0]
assert(errorPage.includes('name="robots" content="noindex"'))
assert(!/hreflang=/i.test(errorPage))
console.log(`Verified ${urls.size} pages, language pairs, Markdown exports, metadata, ${entries.length} search entries and benchmark report files.`)
