import { copyFileSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, '..', '..');
const srcBenchDir = join(repoRoot, 'docs', 'benchmarks');
const srcFigDir = join(srcBenchDir, 'figures');
const srcAssetsDir = join(repoRoot, 'assets');
const dstPublicDir = resolve(__dirname, '..', 'public');
const dstAssetsDir = join(dstPublicDir, 'assets');
const dstBenchDir = join(dstPublicDir, 'benchmarks');
const dstFigDir = join(dstBenchDir, 'figures');

mkdirSync(dstAssetsDir, { recursive: true });
mkdirSync(dstFigDir, { recursive: true });

const logoPath = join(srcAssetsDir, 'logo.svg');
if (existsSync(logoPath)) {
  copyFileSync(logoPath, join(dstAssetsDir, 'logo.svg'));
  copyFileSync(logoPath, join(dstPublicDir, 'favicon.svg'));
}

const pdfPath = join(srcBenchDir, 'report', 'tidegraph_benchmark_report.pdf');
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
