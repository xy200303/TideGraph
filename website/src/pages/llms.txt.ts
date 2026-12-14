import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import { normalizeDocSlug, sortDocs } from '../lib/llm';
import { toAbsoluteUrl } from '../lib/urls';

const SECTION_TITLES_EN: Record<string, string> = {
  guide: 'Getting Started & Core Guides',
  scale: 'Out-of-Core, GPU & Pluggable Distributed Backends',
  sdk: 'Multi-Language SDKs & C99 ABI',
  architecture: 'Architecture, Benchmarks & LLM Protocol',
};

const SECTION_TITLES_ZH: Record<string, string> = {
  guide: '快速开始与核心指南 (简体中文)',
  scale: '核外流式、GPU 与可插拔分布式后端 (简体中文)',
  sdk: '多语言 SDK 与 C99 ABI (简体中文)',
  architecture: '底层架构、压测与 AI 检索 (简体中文)',
};

export const GET: APIRoute = async ({ site }) => {
  const docs = sortDocs(await getCollection('docs'));

  const enDocs = docs.filter((d) => !normalizeDocSlug(d.id).startsWith('zh-cn/'));
  const zhDocs = docs.filter((d) => normalizeDocSlug(d.id).startsWith('zh-cn/'));

  const lines: string[] = [
    '# TideGraph',
    '',
    '> TideGraph is a general-purpose, all-scale graph computing and information mining engine written in Rust with a panic-guarded C99 ABI (`include/tidegraph.h`), zero-copy Apache Arrow C Data Interface bridges, and thin Python, Go (`CGO_ENABLED=0` cluster client + `cgo`), and C++20 RAII SDKs.',
    '',
    'TideGraph provides a zero-Context unified dual-state `Graph` handle (`import_*` eager in-memory CSR with lazy VRAM caching + `scan_*` `< 1 MB` out-of-core disk streaming), pluggable `BackendRegistry` routing with strict explicit-backend fail-fast guarantees, 3 graph construction kernels (`build_jaccard`, `build_minhash`, `build_cosine_knn`), 25 topology/centrality/traversal/community algorithms, zero-CSV GraphScope cluster integration, and single-process `tidegraphd` P2P distributed workers.',
    '',
    '## Machine-Readable LLM & RAG Bundles',
    '',
    `- [Compact Agent Cheatsheet (<12k tokens)](${toAbsoluteUrl(site, '/llms-small.txt')}): Single-file API signatures, 4 graph ingestion modes, Rust/Python/Go/C++20 recipes, and C99 ABI reference.`,
    `- [Full Documentation Corpus](${toAbsoluteUrl(site, '/llms-full.txt')}): Complete documentation concatenated into clean Markdown.`,
    `- [Structured RAG Chunks JSON](${toAbsoluteUrl(site, '/llms-chunks.json')}): Heading-segmented JSON index with anchor URLs, SDK tags, token counts, and extracted code blocks.`,
    `- [Coding Agent Skill File (SKILL.md)](${toAbsoluteUrl(site, '/SKILL.md')}): Ready-to-install SKILL.md for Claude Code, Cursor, Antigravity, and Codex.`,
    '',
  ];

  const groupBySection = (list: typeof docs, isZh: boolean) => {
    const groups = new Map<string, typeof docs>();
    for (const entry of list) {
      const slug = normalizeDocSlug(entry.id);
      const base = isZh ? slug.replace(/^zh-cn\//, '') : slug;
      const sec = base.split('/')[0] || 'guide';
      const arr = groups.get(sec) || [];
      arr.push(entry);
      groups.set(sec, arr);
    }
    return groups;
  };

  const enGroups = groupBySection(enDocs, false);
  for (const [sec, items] of enGroups) {
    lines.push(`## ${SECTION_TITLES_EN[sec] || sec}`);
    lines.push('');
    for (const entry of items) {
      const slug = normalizeDocSlug(entry.id);
      const mdUrl = toAbsoluteUrl(site, `/${slug}.md`);
      const desc = entry.data.description ? `: ${entry.data.description}` : '';
      lines.push(`- [${entry.data.title}](${mdUrl})${desc}`);
    }
    lines.push('');
  }

  const zhGroups = groupBySection(zhDocs, true);
  for (const [sec, items] of zhGroups) {
    lines.push(`## ${SECTION_TITLES_ZH[sec] || sec}`);
    lines.push('');
    for (const entry of items) {
      const slug = normalizeDocSlug(entry.id);
      const mdUrl = toAbsoluteUrl(site, `/${slug}.md`);
      const desc = entry.data.description ? `: ${entry.data.description}` : '';
      lines.push(`- [${entry.data.title}](${mdUrl})${desc}`);
    }
    lines.push('');
  }

  return new Response(lines.join('\n'), {
    headers: {
      'Content-Type': 'text/plain; charset=utf-8',
    },
  });
};
