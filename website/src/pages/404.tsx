export const getConfig = () => ({
  autoI18n: false,
  data: { title: '404 · TideGraph', noindex: true },
})

export default function NotFound() {
  return (
    <main className="mx-auto my-32 text-center">
      <h1 className="text-5xl font-semibold">404</h1>
      <p className="my-5">找不到这个页面 · Page not found</p>
      <a className="text-fd-primary" href="/">返回首页</a> · <a href="/en">English home</a>
    </main>
  )
}
