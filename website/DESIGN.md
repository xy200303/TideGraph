# TideGraph site design (Fumapress · Monochrome Ink & Paper)

Applies to the custom bilingual homepages (`src/pages/index.tsx`, `src/styles/home.css`), the computed Zachary karate club hero figure (`src/components/KarateFigure.tsx`, `src/data/karate.json`), global Fumapress / Fumadocs UI tokens (`src/app.css`, `press.config.tsx`), and vector brand assets (`public/assets/logo.svg`, `public/assets/og-image.svg`).

## Brand Mark (`logo.svg`)

Monochrome ink-and-chalk TideGraph badge (`viewBox="0 0 64 64"`):
- Rounded squircle container (`rx="15"`) in obsidian graphite (`#23262B` → `#141619` → `#0A0B0D`) with a subtle silver-slate rim highlight so it stays crisp on both white paper and dark slate surfaces.
- Inside: three solid `#FFFFFF` graph vertices spaced at 120° intervals, three `#E4E7EC` silver-white circular pipeline arcs with pure negative-space gaps, and the `#FFFFFF` center tidal sine wave.

## Colour

| Token | Light | Dark | Use |
| --- | --- | --- | --- |
| `--color-fd-background` | `#ffffff` | `#0e1013` | Primary page surface |
| `--tg-soft` | `#f6f7f9` | `#14171b` | Spacious docs canvas & boundary callout |
| `--tg-ink` | `#111418` | `#f2f4f7` | Display headings, primary button & primary ink |
| `--tg-muted` | `#525862` | `#a0a7b2` | Body copy & captions (≥ 7:1 contrast) |
| `--tg-line` | `#e2e5ea` | `#282d34` | Hairline structural dividers |
| `--tg-accent` | `#181b20` | `#eef1f5` | Primary highlights, relative bars & diagram strokes |

Code blocks retain Shiki multi-colour syntax highlighting in both light and dark modes so code remains vivid against the calm monochrome chrome.
