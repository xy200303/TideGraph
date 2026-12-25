import { createPress, recommendedPreset } from 'fumapress'
import { pageSchema, metaSchema } from 'fumapress/schema'
import { defineDocs } from 'fumadocs-mdx/macro'
import { zhCN } from '@fumapress/language/zh-cn'
import { defineI18n } from 'fumadocs-core/i18n'
import { lucideIconsPlugin } from 'fumadocs-core/source/plugins/lucide-icons'
import { origin, repo } from './src/site'
import { home } from './src/home'
import { pageMetadata, siteMetadata } from './src/metadata'

const i18n = defineI18n({
  languages: ['zh', 'en'],
  defaultLanguage: 'zh',
  hideLocale: 'default-locale',
})

const docs = defineDocs({
  dir: 'src/content/docs',
  docs: { schema: pageSchema },
  meta: { schema: metaSchema },
})

export const app = createPress({ docs: docs.toFumadocsSource() }, { i18n, loaderPlugins: [lucideIconsPlugin()] })

export default app.config({
  site: {
    name: 'TideGraph',
    baseUrl: origin,
    hreflang: { zh: 'zh-CN' },
    git: { user: 'xy200303', repo: 'TideGraph', branch: 'main' },
  },
  preset: recommendedPreset({
    sitemap: { path: '/sitemap-0.xml' },
    robots: false,
    rss: false,
    ogImage: false,
    image: false,
    llms: { autoRedirect: false },
  }),
  async head({ page, route, path, lang }) {
    if (page) return pageMetadata(page.url, lang, await this.getPageData(page))
    if (route && (path === '/' || path === '/en')) return pageMetadata(path, lang, home[lang])
    return siteMetadata
  },
  ui: {
    translations: i18n.translations().preset('zh', zhCN()).add({
      zh: { displayName: '简体中文' }, en: { displayName: 'English' },
    }),
    layoutProps({ lang }) {
      const en = lang === 'en'
      const base = en ? '/en' : ''
      return {
        nav: {
          url: base || '/',
          title: <span className="tg-brand">
            <img src="/assets/logo.svg?v=mono" alt="" width="32" height="32" />
            TideGraph
          </span>,
        },
        githubUrl: repo,
        links: [
          { url: base + '/guide/quickstart', text: en ? 'Guides' : '使用指南', on: 'nav' },
          { url: base + '/guide/algorithms', text: en ? 'Algorithms' : '构图与算法', on: 'nav' },
          { url: base + '/sdk/python', text: 'SDK & API', on: 'nav' },
          { url: base + '/architecture/internals', text: en ? 'Architecture' : '架构与选型', on: 'nav' },
          { url: base + '/architecture/benchmarks', text: en ? 'Benchmarks' : '实测报告', on: 'nav' },
        ],
      }
    },
    renderPage(props) {
      return props.type === 'docs'
        ? props.renderDefault({ layout: 'spacious' })
        : props.renderDefault()
    },
  },
})
