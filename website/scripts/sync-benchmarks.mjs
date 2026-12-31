import assert from 'node:assert/strict';
import { preview, revision, archive } from '../src/site.ts';
import { copyFileSync, writeFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, '..', '..');
const srcBenchDir = join(repoRoot, 'docs', 'benchmarks');
const srcAssetsDir = join(repoRoot, 'assets');
const dstPublicDir = resolve(__dirname, '..', 'public');
const dstAssetsDir = join(dstPublicDir, 'assets');
const dstBenchDir = join(dstPublicDir, 'benchmarks');

mkdirSync(dstAssetsDir, { recursive: true });
mkdirSync(dstBenchDir, { recursive: true });

const logoPath = join(srcAssetsDir, 'logo.svg');
if (existsSync(logoPath)) {
  copyFileSync(logoPath, join(dstAssetsDir, 'logo.svg'));
  copyFileSync(logoPath, join(dstPublicDir, 'favicon.svg'));
}

const pdfPath = join(srcBenchDir, 'report', 'tidegraph_benchmark_report.pdf');
mkdirSync(dirname(join(dstPublicDir, archive)), {recursive: true});
copyFileSync(pdfPath, join(dstPublicDir, archive));

const src = join(srcBenchDir, preview);
// The installed PyPI description links to this unversioned English report.
copyFileSync(join(src, 'report.en.pdf'), join(dstBenchDir, 'tidegraph_benchmark_report.pdf'));
const dest = join(dstBenchDir, preview);
mkdirSync(join(dest, 'figures'), {recursive: true});
const figures = JSON.parse(readFileSync(join(__dirname, '../src/data/preview.json'), 'utf8'));
assert.equal(figures.revision, revision);
for (const suite of ['python', 'bfs_cache', 'pagerank', 'mst', 'sbm', 'operator_cost']) {
  const filename = suite + '.json';
  const data = JSON.parse(readFileSync(join(src, filename), 'utf8'));
  assert.equal(data.revision, revision, filename);
  copyFileSync(join(src, filename), join(dest, filename));
  const chart = join('figures', suite + '.svg');
  copyFileSync(join(src, chart), join(dest, chart));
}
for (const file of ['report.pdf', 'report.en.pdf', 'cross_library.json', 'resources.json', 'resource-tables.tex', 'figures/study_peers.svg', 'README.md', 'checks.json', 'frontmatter.tex', 'report-layout.tex', 'report.tex', 'report.en.tex']) {
  copyFileSync(join(src, file), join(dest, file));
}
const study = JSON.parse(readFileSync(join(src, 'study', 'performance.json'), 'utf8'));
for (const op of ['sssp', 'scc']) {
  const measured = Object.fromEntries(Object.entries(study.python_competitors.w4_analytics_100k)
    .map(([name, result]) => [name, result[op].median_ms]));
  assert.deepEqual(figures[op], measured, op);
}
const index = JSON.parse(readFileSync(join(src, 'index.json'), 'utf8'));
mkdirSync(join(dest, 'study'), {recursive: true});
copyFileSync(join(src, 'index.json'), join(dest, 'index.json'));
for (const name of index.charts) {
  const chart = join('figures', name + '.svg');
  copyFileSync(join(src, chart), join(dest, chart));
}
for (const name of index.sources) {
  copyFileSync(join(src, 'study', name), join(dest, 'study', name));
}
console.log('[sync-benchmarks] Verified ' + preview + ' data for ' + revision.slice(0, 10));

// Send the medians to the homepage. The individual trials stay in the archive.
const resources = JSON.parse(readFileSync(join(src, 'resources.json'), 'utf8'))
assert.equal(resources.revision, revision)
const comparisons = Object.entries(resources.cases).map(([name, { input, runs }]) => ({
  name, nodes: input.nodes, arcs: input.arcs,
  values: ['TG', 'SciPy', 'NetworKit', 'igraph', 'rustworkx'].map(id => {
    const run = runs[id]
    const ms = ['BFS', 'SSSP', 'WCC', 'SCC'].map(task => {
      const { samples, check } = run.tasks[task]
      assert.deepEqual(check, runs.TG.tasks[task].check)
      assert.equal(samples.length, 3)
      return samples.map(s => s.ms).sort((a, b) => a - b)[1]
    })
    return { name: id === 'TG' ? 'TideGraph' : id, metrics: [...ms, run.end.peak_rss / 1048576] }
  }),
}))
writeFileSync(join(__dirname, '../src/data/comparisons.json'), JSON.stringify(comparisons) + '\n')
