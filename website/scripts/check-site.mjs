import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { origin, report } from '../src/site.ts'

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
  '/storage/loading-graphs',
  '/storage/postgresql',
  '/operators/construction',
  '/operators/algorithms',
  '/operators/communities',
  '/operators/ergm',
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
assert.deepEqual(
  readFileSync(new URL(report.slice(1), output)),
  readFileSync(new URL('../public' + report, import.meta.url)),
)

const errorPage = read('404.html').split('</head>')[0]
assert(errorPage.includes('name="robots" content="noindex"'))
assert(!/hreflang=/i.test(errorPage))
console.log(`Verified ${urls.size} pages, language pairs, Markdown exports, metadata, ${entries.length} search entries and benchmark report files.`)
