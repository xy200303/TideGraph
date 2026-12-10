import type { APIRoute, GetStaticPaths } from 'astro';
import { getCollection, type CollectionEntry } from 'astro:content';
import { normalizeDocSlug, renderFullMarkdownTwin } from '../lib/llm';

export const getStaticPaths: GetStaticPaths = async () => {
  const docs = await getCollection('docs');
  return docs
    .map((entry) => ({
      slug: normalizeDocSlug(entry.id),
      entry,
    }))
    .filter((item) => item.slug.length > 0)
    .map((item) => ({
      params: { slug: item.slug },
      props: { entry: item.entry },
    }));
};

export const GET: APIRoute = async ({ props, site }) => {
  const { entry } = props as { entry: CollectionEntry<'docs'> };
  const markdown = renderFullMarkdownTwin(entry, site);
  return new Response(markdown, {
    headers: {
      'Content-Type': 'text/markdown; charset=utf-8',
    },
  });
};
