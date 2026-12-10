import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

const site = process.env.ASTRO_SITE || 'https://xy200303.github.io';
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
        themes: ['min-dark', 'min-light'],
        styleOverrides: {
          borderRadius: '6px',
          borderColor: 'var(--sl-color-hairline)',
          codeBackground: 'var(--tg-code-bg)',
        },
      },
      sidebar: [
        {
          label: 'Getting Started',
          translations: { 'zh-CN': '快速开始' },
          items: [
            {
              label: 'Overview',
              translations: { 'zh-CN': '引擎概览' },
              slug: 'guide/overview',
            },
            {
              label: 'Quickstart',
              translations: { 'zh-CN': '5 分钟上手' },
              slug: 'guide/quickstart',
            },
            {
              label: 'Loading & Saving Graphs',
              translations: { 'zh-CN': '全尺度导图与存储' },
              slug: 'guide/loading-graphs',
            },
            {
              label: 'Co-Occurrence & Graph Mining',
              translations: { 'zh-CN': '共现构图与挖掘算子' },
              slug: 'guide/algorithms',
            },
          ],
        },
        {
          label: 'Scale & Acceleration',
          translations: { 'zh-CN': '规模化与硬件加速' },
          items: [
            {
              label: 'Out-of-Core Streaming',
              translations: { 'zh-CN': '核外双缓冲与断点续算' },
              slug: 'scale/out-of-core',
            },
            {
              label: 'Multi-Vendor GPU Backends',
              translations: { 'zh-CN': '多厂商 GPU 与动态插件' },
              slug: 'scale/gpu-acceleration',
            },
            {
              label: 'Distributed Ring & Bandwidth QoS',
              translations: { 'zh-CN': '分布式单向环与网卡限速' },
              slug: 'scale/distributed-ring',
            },
          ],
        },
        {
          label: 'SDK & ABI Reference',
          translations: { 'zh-CN': '多语言 SDK 与 ABI' },
          items: [
            {
              label: 'Rust Workspace Crates',
              translations: { 'zh-CN': 'Rust 原生接口' },
              slug: 'sdk/rust',
            },
            {
              label: 'Python SDK',
              translations: { 'zh-CN': 'Python SDK' },
              slug: 'sdk/python',
            },
            {
              label: 'Go SDK',
              translations: { 'zh-CN': 'Go SDK' },
              slug: 'sdk/go',
            },
            {
              label: 'C++20 RAII SDK',
              translations: { 'zh-CN': 'C++20 单头文件 SDK' },
              slug: 'sdk/cpp',
            },
            {
              label: 'C99 ABI & Arrow C Data',
              translations: { 'zh-CN': 'C99 ABI 与零拷贝协议' },
              slug: 'sdk/c-abi',
            },
          ],
        },
        {
          label: 'Architecture & LLM Index',
          translations: { 'zh-CN': '架构深潜与 AI 检索' },
          items: [
            {
              label: 'Engine Internals',
              translations: { 'zh-CN': '底层架构原理' },
              slug: 'architecture/internals',
            },
            {
              label: 'Benchmarks',
              translations: { 'zh-CN': '幂律压测与复现' },
              slug: 'architecture/benchmarks',
            },
            {
              label: 'LLM & RAG Retrieval Endpoints',
              translations: { 'zh-CN': 'LLM 与 RAG 检索协议' },
              slug: 'architecture/llm-retrieval',
            },
          ],
        },
      ],
    }),
  ],
});
