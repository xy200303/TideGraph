import type { CollectionEntry } from 'astro:content';
import { toAbsoluteUrl } from './urls';

export interface RagChunk {
  id: string;
  doc_id: string;
  lang: 'en' | 'zh-cn';
  section: string;
  title: string;
  heading: string;
  url: string;
  markdown_url: string;
  sdk_tags: string[];
  token_estimate: number;
  code_blocks: Array<{ lang: string; code: string }>;
  content: string;
}

export function normalizeDocSlug(rawId: string): string {
  return rawId
    .replace(/\\/g, '/')
    .replace(/\.(mdx|md)$/i, '')
    .replace(/^\/+|\/+$/g, '')
    .replace(/\/index$/i, '');
}

export function slugifyHeading(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/`([^`]+)`/g, '$1')
    .replace(/[^\p{L}\p{N}\s-]/gu, '')
    .trim()
    .replace(/\s+/g, '-');
}

/**
 * Converts MDX body into clean GitHub Flavored Markdown without touching
 * imports or `#` comments inside fenced code blocks.
 */
export function cleanMdxBody(rawBody: string): string {
  const lines = rawBody.replace(/\r\n/g, '\n').split('\n');
  const out: string[] = [];
  let inFence = false;
  let fenceMarker = '';

  for (const line of lines) {
    const trimmed = line.trim();
    const fenceMatch = trimmed.match(/^(`{3,}|~{3,})/);
    if (fenceMatch) {
      const marker = fenceMatch[1][0];
      if (!inFence) {
        inFence = true;
        fenceMarker = marker;
      } else if (marker === fenceMarker && trimmed === fenceMatch[1]) {
        inFence = false;
        fenceMarker = '';
      }
      out.push(line);
      continue;
    }

    if (inFence) {
      out.push(line);
      continue;
    }

    // Strip top-level ESM imports in MDX
    if (/^import\s+[\s\S]*?from\s+['"][^'"]+['"];?\s*$/.test(trimmed)) {
      continue;
    }

    // Convert Starlight <TabItem label="..."> into clean Markdown subheadings
    const tabItemMatch = trimmed.match(/^<TabItem\s+[^>]*label=["']([^"']+)["'][^>]*>$/);
    if (tabItemMatch) {
      out.push(`#### ${tabItemMatch[1]}`);
      out.push('');
      continue;
    }

    if (
      /^<\/?(Tabs|TabItem|CardGrid|Steps)[^>]*>$/.test(trimmed)
    ) {
      continue;
    }

    const cardMatch = trimmed.match(/^<Card\s+[^>]*title=["']([^"']+)["'][^>]*>$/);
    if (cardMatch) {
      out.push(`#### ${cardMatch[1]}`);
      continue;
    }
    if (/^<\/Card>$/.test(trimmed)) {
      continue;
    }

    out.push(line);
  }

  return out
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export function renderFullMarkdownTwin(
  entry: CollectionEntry<'docs'>,
  site: URL | undefined
): string {
  const slug = normalizeDocSlug(entry.id);
  const htmlUrl = toAbsoluteUrl(site, `/${slug}/`);
  const title = entry.data.title;
  const description = entry.data.description;
  const body = cleanMdxBody(entry.body || '');

  const headerLines = [`# ${title}`, ''];
  if (description) {
    headerLines.push(`> ${description}`);
  }
  headerLines.push(`> Source: ${htmlUrl}`);
  headerLines.push('');

  return `${headerLines.join('\n')}\n${body}\n`;
}

const DOC_ORDER = [
  'guide/overview',
  'guide/quickstart',
  'guide/loading-graphs',
  'guide/algorithms',
  'scale/out-of-core',
  'scale/gpu-acceleration',
  'scale/distributed-ring',
  'sdk/rust',
  'sdk/python',
  'sdk/go',
  'sdk/cpp',
  'sdk/c-abi',
  'architecture/internals',
  'architecture/benchmarks',
  'architecture/llm-retrieval',
];

export function sortDocs(entries: CollectionEntry<'docs'>[]): CollectionEntry<'docs'>[] {
  return [...entries].sort((a, b) => {
    const slugA = normalizeDocSlug(a.id);
    const slugB = normalizeDocSlug(b.id);
    const isZhA = slugA.startsWith('zh-cn/');
    const isZhB = slugB.startsWith('zh-cn/');
    if (isZhA !== isZhB) return isZhA ? 1 : -1;

    const baseA = slugA.replace(/^zh-cn\//, '');
    const baseB = slugB.replace(/^zh-cn\//, '');
    const idxA = DOC_ORDER.indexOf(baseA);
    const idxB = DOC_ORDER.indexOf(baseB);
    if (idxA !== -1 && idxB !== -1) return idxA - idxB;
    if (idxA !== -1) return -1;
    if (idxB !== -1) return 1;
    return slugA.localeCompare(slugB);
  });
}

function detectSdkTags(baseSlug: string, codeBlocks: Array<{ lang: string; code: string }>): string[] {
  const tags = new Set<string>();
  if (baseSlug.includes('sdk/rust')) tags.add('rust');
  if (baseSlug.includes('sdk/python')) tags.add('python');
  if (baseSlug.includes('sdk/go')) tags.add('go');
  if (baseSlug.includes('sdk/cpp')) tags.add('cpp');
  if (baseSlug.includes('sdk/c-abi')) tags.add('c-abi');

  for (const b of codeBlocks) {
    const l = b.lang.toLowerCase();
    if (l === 'rust' || l === 'rs') tags.add('rust');
    if (l === 'python' || l === 'py') tags.add('python');
    if (l === 'go' || l === 'golang') tags.add('go');
    if (l === 'cpp' || l === 'c++') tags.add('cpp');
    if (l === 'c') tags.add('c-abi');
  }
  return Array.from(tags);
}

export function extractChunksFromDoc(
  entry: CollectionEntry<'docs'>,
  site: URL | undefined
): RagChunk[] {
  const slug = normalizeDocSlug(entry.id);
  const isZh = slug.startsWith('zh-cn/');
  const lang: 'en' | 'zh-cn' = isZh ? 'zh-cn' : 'en';
  const baseSlug = slug.replace(/^zh-cn\//, '');
  const section = baseSlug.split('/')[0] || 'general';
  const baseHtmlUrl = toAbsoluteUrl(site, `/${slug}/`);
  const mdUrl = toAbsoluteUrl(site, `/${slug}.md`);

  const cleaned = cleanMdxBody(entry.body || '');
  const lines = cleaned.split('\n');

  interface RawSection {
    heading: string;
    anchor: string;
    lines: string[];
  }

  const sections: RawSection[] = [];
  let current: RawSection = {
    heading: entry.data.title,
    anchor: '',
    lines: [],
  };

  let inFence = false;
  let fenceChar = '';

  for (const line of lines) {
    const trimmed = line.trim();
    const fenceMatch = trimmed.match(/^(`{3,}|~{3,})/);
    if (fenceMatch) {
      const ch = fenceMatch[1][0];
      if (!inFence) {
        inFence = true;
        fenceChar = ch;
      } else if (ch === fenceChar && trimmed === fenceMatch[1]) {
        inFence = false;
        fenceChar = '';
      }
      current.lines.push(line);
      continue;
    }

    if (!inFence) {
      const headingMatch = line.match(/^(#{2,3})\s+(.+)$/);
      if (headingMatch) {
        if (current.lines.join('\n').trim().length > 0) {
          sections.push(current);
        }
        const headingText = headingMatch[2].trim();
        current = {
          heading: headingText,
          anchor: slugifyHeading(headingText),
          lines: [line],
        };
        continue;
      }
    }

    current.lines.push(line);
  }

  if (current.lines.join('\n').trim().length > 0) {
    sections.push(current);
  }

  return sections.map((sec, idx) => {
    const content = sec.lines.join('\n').trim();
    const codeBlocks: Array<{ lang: string; code: string }> = [];
    const codeRegex = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;
    let m: RegExpExecArray | null;
    while ((m = codeRegex.exec(content)) !== null) {
      codeBlocks.push({
        lang: m[1] || 'text',
        code: m[2].trim(),
      });
    }

    const anchorSuffix = sec.anchor ? `#${sec.anchor}` : '';
    const chunkId = sec.anchor ? `${slug}#${sec.anchor}` : `${slug}#intro-${idx}`;

    return {
      id: chunkId,
      doc_id: slug,
      lang,
      section,
      title:
        sec.heading === entry.data.title
          ? entry.data.title
          : `${entry.data.title} — ${sec.heading}`,
      heading: sec.heading,
      url: `${baseHtmlUrl}${anchorSuffix}`,
      markdown_url: mdUrl,
      sdk_tags: detectSdkTags(baseSlug, codeBlocks),
      token_estimate: Math.max(1, Math.ceil(content.length / 3.8)),
      code_blocks: codeBlocks,
      content,
    };
  });
}
