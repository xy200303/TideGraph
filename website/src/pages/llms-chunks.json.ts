import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import { extractChunksFromDoc, sortDocs } from '../lib/llm';
import { toAbsoluteUrl } from '../lib/urls';

export const GET: APIRoute = async ({ site }) => {
  const docs = sortDocs(await getCollection('docs'));
  const chunks = docs.flatMap((entry) => extractChunksFromDoc(entry, site));

  const payload = {
    schema_version: '1.0',
    project: 'TideGraph',
    repository: 'https://github.com/xy200303/TideGraph',
    endpoints: {
      llms_index: toAbsoluteUrl(site, '/llms.txt'),
      llms_small: toAbsoluteUrl(site, '/llms-small.txt'),
      llms_full: toAbsoluteUrl(site, '/llms-full.txt'),
      skill_md: toAbsoluteUrl(site, '/SKILL.md'),
    },
    stats: {
      total_documents: docs.length,
      total_chunks: chunks.length,
      total_estimated_tokens: chunks.reduce((acc, c) => acc + c.token_estimate, 0),
    },
    chunks,
  };

  return new Response(JSON.stringify(payload, null, 2), {
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
    },
  });
};
