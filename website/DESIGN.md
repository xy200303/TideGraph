# TideGraph site design

Applies to the home pages (`src/components/LandingPage.astro`) and the Starlight docs (`src/styles/monochrome.css`, `src/components/PageTitle.astro`, `src/components/Head.astro`).

## Idea

The page reads like the first pages of a good technical paper: every claim sits next to the computation or measurement behind it. The hero figure is real output. `website/scripts/karate_figure.py` runs `cargo run --example site_figure`, which loads Zachary's karate club with `import_csv` and computes `leiden()` and `pagerank()`. networkx only provides the dataset and node positions. Rerun the script whenever the algorithms change.

## Colour

One accent. Everything else is paper, ink and rules.

| Token | Light | Dark | Use |
| --- | --- | --- | --- |
| `--paper` | `#f8f9fa` | `#121518` | page background |
| `--paper-2` | `#eef1f4` | `#181c20` | code blocks, alternate sections |
| `--ink` | `#14191e` | `#e5e9ec` | headings, body, primary button |
| `--ink-2` | `#434c55` | `#aab3bb` | secondary text |
| `--muted` | `#66707a` | `#7f8992` | captions, table heads |
| `--rule` | `#dce1e6` | `#2a3036` | hairlines |
| `--accent` | `#1d5b87` | `#86b2d4` | links, selected tab, TideGraph series in charts |

Community colours in the figure (`--c0` to `--c3`) are three steps of the accent hue plus one ochre, so four groups stay distinguishable without a rainbow.

Code uses Shiki `github-light` and `github-dark-dimmed`. Both are colourful enough to read and calm enough not to glow.

Not used anywhere: gradients, glows, coloured shadows, tinted badges or pills, coloured status dots.

## Type

- IBM Plex Sans 400, 500, 600 for all text. Chinese falls back to PingFang SC or Microsoft YaHei; never a serif, which would fall back to SimSun on Windows.
- IBM Plex Mono 400, 500 for code, function names and measured numbers only. Labels and table heads stay in the sans face.
- Sizes: h1 `clamp(2.1rem, 3.4vw, 3.1rem)`, h2 `clamp(1.7rem, 2.5vw, 2.35rem)`, lead 18px, body 16px, small 14px, code 13px.
- Numbers that are compared use `font-variant-numeric: tabular-nums`.

## Layout

- Container 1200px plus 32px gutters. Two-column splits use 5:7 or 4:8.
- Sections, in order: hero (claim and figure), import/scan/build switcher, measured results table, operator × backend matrix, where it runs (sticky head beside rows), install by language, footer.
- Neighbouring sections never share a composition. Tables use horizontal rules only.
- Radius 8px on panels, 6px on controls. No shadows except a 1px inset ring on the selected language tab.

## Writing

- Headings say what the section shows, in six words or fewer.
- One idea per sentence. No "赋能", "全尺度", "极致", "彻底", "零 xxx" stacking, no eyebrow labels, no ALL-CAPS labels, no arrows glued to links, no middle-dot meta strings.
- Every number comes from `benchmarks/results` or the technical report and keeps its conditions (machine, dataset size, baseline).
- Plain-text docs (`/llms.txt`, `.md` pages) exist and are linked once in the footer and once in the docs sidebar. They are not promoted elsewhere.

## Motion

Only state changes: colour and border transitions of 120ms ease-out on hover. No entrance animations, no looping animations. `prefers-reduced-motion` removes transitions.
