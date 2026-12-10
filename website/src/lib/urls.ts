export function withBase(path: string): string {
  const base = (import.meta.env.BASE_URL || '/').replace(/\/$/, '');
  const clean = path.startsWith('/') ? path : `/${path}`;
  return `${base}${clean}`;
}

export function toAbsoluteUrl(site: URL | undefined, path: string): string {
  const origin = (site ? site.origin : 'https://tg.xyun.dev').replace(/\/$/, '');
  return `${origin}${withBase(path)}`;
}
