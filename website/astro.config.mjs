import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

const site = process.env.ASTRO_SITE || 'https://tg.xyun.dev';
const base = process.env.ASTRO_BASE || '/';

export default defineConfig({
  site,
  base,
  compressHTML: true,
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  },
  vite: {
    ssr: {
      noExternal: ['parse5', 'entities', 'hast-util-from-html', 'rehype-katex'],
    },
  },
  integrations: [
    starlight({
      title: 'TideGraph',
      logo: {
        src: './public/logo.svg',
        alt: 'TideGraph',
      },
      favicon: '/favicon.svg',
      defaultLocale: 'root',
      locales: {
        root: {
          label: 'English',
          lang: 'en',
        },
        'zh-cn': {
          label: '简体中文',
          lang: 'zh-CN',
        },
      },
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: 'https://github.com/xy200303/TideGraph',
        },
      ],
      editLink: {
        baseUrl: 'https://github.com/xy200303/TideGraph/edit/main/website/',
      },
      customCss: ['./src/styles/monochrome.css'],
      components: {
        Head: './src/components/Head.astro',
        PageTitle: './src/components/PageTitle.astro',
      },
      expressiveCode: {
        themes: ['github-dark-dimmed', 'github-light'],
        styleOverrides: {
          borderRadius: '8px',
          borderColor: 'var(--sl-color-hairline)',
          codeBackground: 'var(--tg-code-bg)',
        },
      },
      sidebar: [
        {
          label: 'Getting Started',
          translations: { 'zh-CN': '开始使用' },
          items: [
            {
              label: 'Overview',
              translations: { 'zh-CN': '概览' },
              slug: 'guide/overview',
            },
            {
              label: 'Quickstart',
              translations: { 'zh-CN': '快速上手' },
              slug: 'guide/quickstart',
            },
            {
              label: 'Loading & Storage',
              translations: { 'zh-CN': '导图与存储' },
              slug: 'guide/loading-graphs',
            },
            {
              label: 'Algorithms',
              translations: { 'zh-CN': '构图与图算法' },
              slug: 'guide/algorithms',
            },
          ],
        },
        {
          label: 'Scaling & Backends',
          translations: { 'zh-CN': '核外、GPU 与分布式' },
          items: [
            {
              label: 'Out-of-Core Streaming',
              translations: { 'zh-CN': '核外流式计算' },
              slug: 'scale/out-of-core',
            },
            {
              label: 'GPU Backends',
              translations: { 'zh-CN': 'GPU 后端' },
              slug: 'scale/gpu-acceleration',
            },
            {
              label: 'Distributed Backends',
              translations: { 'zh-CN': '分布式后端' },
              slug: 'scale/distributed-ring',
            },
          ],
        },
        {
          label: 'SDK Reference',
          translations: { 'zh-CN': '多语言 SDK' },
          items: [
            {
              label: 'Rust',
              translations: { 'zh-CN': 'Rust' },
              slug: 'sdk/rust',
            },
            {
              label: 'Python',
              translations: { 'zh-CN': 'Python' },
              slug: 'sdk/python',
            },
            {
              label: 'Go',
              translations: { 'zh-CN': 'Go' },
              slug: 'sdk/go',
            },
            {
              label: 'C++20',
              translations: { 'zh-CN': 'C++20' },
              slug: 'sdk/cpp',
            },
            {
              label: 'C99 ABI',
              translations: { 'zh-CN': 'C99 ABI' },
              slug: 'sdk/c-abi',
            },
          ],
        },
        {
          label: 'Architecture & Benchmarks',
          translations: { 'zh-CN': '架构与评测' },
          items: [
            {
              label: 'Internals',
              translations: { 'zh-CN': '架构设计' },
              slug: 'architecture/internals',
            },
            {
              label: 'Benchmarks',
              translations: { 'zh-CN': '性能与精度评测' },
              slug: 'architecture/benchmarks',
            },
            {
              label: 'Plain-Text Docs',
              translations: { 'zh-CN': '纯文本文档' },
              slug: 'architecture/llm-retrieval',
            },
          ],
        },
      ],
    }),
  ],
});
