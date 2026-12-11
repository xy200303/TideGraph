import { copyFileSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, '..', '..');
const srcBenchDir = join(repoRoot, 'docs', 'benchmarks');
const srcFigDir = join(srcBenchDir, 'figures');
const dstBenchDir = resolve(__dirname, '..', 'public', 'benchmarks');
const dstFigDir = join(dstBenchDir, 'figures');

mkdirSync(dstFigDir, { recursive: true });

const pdfPath = join(srcBenchDir, 'tidegraph_benchmark_report.pdf');
if (existsSync(pdfPath)) {
  copyFileSync(pdfPath, join(dstBenchDir, 'tidegraph_benchmark_report.pdf'));
}

if (existsSync(srcFigDir)) {
  for (const name of readdirSync(srcFigDir)) {
    if (name.endsWith('.svg')) {
      copyFileSync(join(srcFigDir, name), join(dstFigDir, name));
    }
  }
}

console.log('[sync-benchmarks] Synced benchmark PDF & vector SVG figures into website/public/benchmarks/');
