# TideGraph site design (Fumapress · Monochrome Ink & Paper)

Applies to the custom bilingual homepages (`src/pages/index.tsx`, `src/styles/home.css`), the interactive BFS example (`src/components/Neighborhood.tsx`, `src/data/neighborhood.json`), global Fumapress / Fumadocs UI tokens (`src/app.css`, `press.config.tsx`), and vector brand assets (`public/assets/logo.svg`, `public/assets/og-image.svg`).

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

## Documentation navigation

Show chapters and sections in reading order (`1.`, `1.1`) on desktop and mobile. Keep both languages in the same order and open chapters by default. Readers can collapse individual chapters without changing the numbering. The active section uses a blue label, tinted background and vertical marker. Keep this accent local to the sidebar.

## Homepage and data

The first screen pairs a short Rust and distributed computing headline with an interactive network. A pointer over a vertex changes the BFS source. Gold marks the source, blue traces the next three layers and node size reflects PageRank. Use the arrow keys to traverse the hubs or tap a vertex on touchscreens. Keep controls out of the figure. Respect reduced motion and restore the initial view on mouse exit.

Run `python website/scripts/neighborhood.py` from the root with the preview SDK. It writes a fixed layout, distances from all 140 vertices, CPU scores and two-partition scores after checking agreement. The browser draws these data locally. The illustration is separate from the timed datasets.

The comparison below the example reads `src/data/comparisons.json`. The site build derives medians and peak working sets from the archived runs, checks results against TG and keeps individual trials out of the client bundle. [Methods and samples](../docs/benchmarks/0.6.0/README.md).

## Verify examples before publishing

- Use the preview checkout documented in the quickstart. Build native examples with `cargo build --locked -p tidegraph -p tg-ffi`. Install the Python SDK with the preview features, NumPy, PyArrow, PyTorch, NetworkX, rustworkx, igraph and SciPy. Provide Rust, Go with cgo, GCC and G++ on the search path.
- Use a physical wgpu adapter for the GPU example. Point `TG_PG_DSN` at a disposable PostgreSQL instance. Set `TG_LOCATION` and `TIDEGRAPH_TOKEN` for a private test server with graph creation enabled. The remote example writes a uniquely named graph. Never use production credentials or a production graph space.
- From the root run `python website/scripts/verify-examples.py`. It runs identical programs once, including all matching translations and homepage tabs. Pass a language, page name or listing such as `quickstart/1` for a focused check. Follow a program with a `text title="stdout"` fence to check deterministic output in each translation. Run `python website/scripts/python-reference.py` with the same SDK to refresh signatures.
- Check the public datasets with `python website/scripts/verify-examples.py karate characters coauthors visualization` using Python 3.11, TideGraph 0.6.0, NetworkX 3.6.1 and Matplotlib 3.10.8. The coauthorship example downloads ca-GrQc from Stanford SNAP and verifies its digest. The site copies named Python blocks to downloadable scripts at the start of each build or dev session. To refresh a chart, run its named Python block in an empty folder and copy the generated PNG to `public/assets/cookbook/`.
- Run `npm run build` from `website`. Inspect the two homepages on mobile and desktop, check hover, focus and touch, switch the code language and verify the comparison controls. Preserve the dual-host acceptance caveat until verified on independent hosts.
