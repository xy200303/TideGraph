import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import { renderFullMarkdownTwin, sortDocs } from '../lib/llm';
import { toAbsoluteUrl } from '../lib/urls';

export const GET: APIRoute = async ({ site }) => {
  const docs = sortDocs(await getCollection('docs'));
  const sections: string[] = [
    '# TideGraph — Complete Documentation Corpus (llms-full.txt)',
    '',
    `> Index: ${toAbsoluteUrl(site, '/llms.txt')}`,
    `> Compact Reference: ${toAbsoluteUrl(site, '/llms-small.txt')}`,
    `> Structured RAG Chunks: ${toAbsoluteUrl(site, '/llms-chunks.json')}`,
    '',
  ];

  for (const entry of docs) {
    sections.push('---');
    sections.push('');
    sections.push(renderFullMarkdownTwin(entry, site).trim());
    sections.push('');
  }

  return new Response(sections.join('\n'), {
    headers: {
      'Content-Type': 'text/plain; charset=utf-8',
    },
  });
};
