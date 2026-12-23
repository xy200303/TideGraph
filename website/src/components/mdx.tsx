import { asMarkdown, md } from 'fumapress/markdown'
import type { ComponentProps } from 'react'
import defaultComponents from 'fumadocs-ui/mdx'
import { Tab, Tabs } from 'fumadocs-ui/components/tabs'
import { ArchitectureDiagram } from './ArchitectureDiagram'
import type { MDXComponents } from 'mdx/types'

export default {
  ...defaultComponents,
  ArchitectureDiagram,
  Tabs(props: ComponentProps<typeof Tabs>) {
    return asMarkdown() ? md`${props.children}` : <Tabs {...props} />
  },
  Tab(props: ComponentProps<typeof Tab>) {
    return asMarkdown() ? md`\n**${props.value}**\n\n${props.children}\n` : <Tab {...props} />
  },
} satisfies MDXComponents
