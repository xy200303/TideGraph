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
    layoutProps({ lang, page }) {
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
        links: page
          ? []
          : [
              { url: base + '/guide/overview', text: en ? 'User Guide' : '使用指南', on: 'nav' },
              { url: base + '/scale/out-of-core', text: en ? 'Scaling & Deployment' : '规模与部署', on: 'nav' },
              { url: base + '/sdk/python', text: en ? 'API Reference' : '接口参考', on: 'nav' },
              { url: base + '/architecture/internals', text: en ? 'Architecture & Benchmarks' : '架构与评测', on: 'nav' },
            ],
      }
    },
    renderPage(props) {
      return props.type === 'docs'
        ? props.renderDefault({
            layout: 'notebook',
            layoutProps: {
              tabMode: 'navbar',
              nav: { mode: 'top' },
              sidebar: { defaultOpenLevel: 2, collapsible: true },
            },
          })
        : props.renderDefault()
    },
  },
})
