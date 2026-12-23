import type { ReactNode } from 'react'
import { HomeLayout } from 'fumadocs-ui/layouts/home'
import { getPressContext, type WakuRouteProps } from 'fumapress'
import type { app } from '../../press.config'

export default async function Layout({ lang, children }: WakuRouteProps<typeof app> & { children: ReactNode }) {
  const { nav, links, githubUrl, themeSwitch, searchToggle } =
    await getPressContext<typeof app>().getLayoutProps({ lang })

  return <HomeLayout {...{ nav, links, githubUrl, themeSwitch, searchToggle }}>{children}</HomeLayout>
}
