import assert from 'node:assert/strict'
import { globSync, readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

// The download and both translations must contain the same runnable program.
const docs = new URL('../src/content/docs/', import.meta.url)
const assets = new URL('../public/assets/cookbook/', import.meta.url)
const scripts = new Map()
for (const page of globSync('*/*.mdx', { cwd: fileURLToPath(docs) })) {
  const text = readFileSync(new URL(page, docs), 'utf8').replaceAll('\r\n', '\n')
  for (const [, name, code] of text.matchAll(/^```python title="([\w-]+\.py)"\n([\s\S]*?)^```[ \t]*$/gm)) {
    if (scripts.has(name)) assert.equal(code, scripts.get(name), 'Conflicting source for ' + name)
    scripts.set(name, code)
  }
}
for (const [name, code] of scripts) writeFileSync(new URL(name, assets), code)
