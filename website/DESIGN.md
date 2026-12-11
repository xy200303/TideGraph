# TideGraph Official Website — Design System (`DESIGN.md`)

## 1. Visual World & Positioning
- **Brand Archetype**: **Tidal Deep-Sea Precision Instrument** (`汐图 / TideGraph`).
- **Audience**: Infrastructure engineers, data scientists, ML/bioinformatics researchers, and systems architects evaluating an embedded Rust/C-ABI graph engine (`pip install tidegraph`, `cargo add tidegraph`).
- **Surface Split**:
  - **Product Launch Pages (`/`, `/zh-cn/`)**: *Persuade* mode — lead immediately with an interactive 4-ecosystem package installer (`pip` / `cargo` / `go` / `c++20`) synced to a 2-axis Shiki syntax-highlighted code workbench, followed by a semantic SVG dataflow schematic and an interactive 4-suite empirical benchmark & IEEE-754 `float64` accuracy explorer.
  - **Documentation & API Reference (`/guide/*`, `/scale/*`, `/sdk/*`, `/architecture/*`)**: *Read* mode — zero-JS Starlight static HTML with dual-theme `github-dark` / `github-light` Expressive Code highlighting, raw `.md` URL twins, and `llms.txt` / `SKILL.md` endpoints.

## 2. Semantic Color System (Tidal Slate + Semantic Hardware Roles)

| Token | Dark (`[data-theme="dark"]`) | Light (`[data-theme="light"]`) | Semantic Role |
| --- | --- | --- | --- |
| `--bg` | `#070B14` | `#FFFFFF` | Primary page canvas (with subtle top tidal radial glow) |
| `--bg-surface` | `#0C1220` | `#F8FAFC` | Alternating section band & card surface |
| `--bg-elevated` | `#111A2D` | `#F1F5F9` | Toolbars, tab bars, structural headers |
| `--code-bg` | `#0A101D` | `#F8FAFC` | Shiki syntax-highlighted code block canvas |
| `--border` | `#1E293B` | `#E2E8F0` | Structural 1px borders |
| `--fg` | `#F8FAFC` | `#0F172A` | Primary headings & high-contrast body ink |
| `--fg-secondary` | `#94A3B8` | `#334155` | Body prose & baseline measurements (≥ 7:1) |
| `--brand` / `--brand-text` | `#0EA5E9` / `#38BDF8` | `#0284C7` / `#0369A1` | Primary CTA button, active tabs, CPU track, TideGraph bar fill |
| `--ok` / `--ok-text` | `#10B981` / `#34D399` | `#059669` / `#047857` | Verified speedup badges, `<1 MB` Out-of-Core track, live receipts |
| `--gpu` / `--gpu-text` | `#8B5CF6` / `#A78BFA` | `#7C3AED` / `#6D28D9` | Dual physical GPU track (`CUDA PTX` + `wgpu`) & CLI verb token |
| `--ring` / `--ring-text` | `#F59E0B` / `#FBBF24` | `#D97706` / `#B45309` | Rate-limited Arrow Flight unidirectional ring track |
| `--warn` / `--warn-text` | `#EF4444` / `#F87171` | `#DC2626` / `#B91C1C` | Conventional OOM / Shuffle / Silent-fallback bottleneck tags |

## 3. Code Highlighting & Typography
- **Syntax Highlighting**:
  - Landing Page Workbench uses Astro `<Code />` (build-time Shiki) with `themes={{ light: 'github-light', dark: 'github-dark' }}` (`defaultColor={false}`), switching instantaneously via CSS custom properties (`--shiki-light` / `--shiki-dark`) with zero client-side JS parser payload.
  - Documentation pages use Starlight `expressiveCode` (`['github-dark', 'github-light']`).
- **Sans / Display (`--font-sans`)**: `'Geist'`, `'HarmonyOS Sans SC'`, `'PingFang SC'`, `'Noto Sans SC'`, `'Microsoft YaHei UI'`, `system-ui`, `sans-serif`.
- **Monospace (`--font-mono`)**: `'Geist Mono'`, `'JetBrains Mono'`, `'Cascadia Code'`, `Consolas`, `'HarmonyOS Sans SC'`, `'PingFang SC'`, `'Microsoft YaHei UI'`, `sans-serif` — ensuring CJK comments inside code blocks render in crisp modern sans-serif rather than Windows `SimSun`.

## 4. Layout & Craft Rules
- **No Eyebrows / Kickers**: Never place ALL-CAPS tracked-out kicker labels above headings.
- **Responsive Grid Discipline**: Every single-column mobile grid uses `minmax(0, 1fr)` with `min-width: 0` on children so `<pre>` blocks and badges never push `documentElement.scrollWidth` past `390px` viewports.
- **Non-Color State Distinction**: Every interactive tab, status tag, and hardware track pill pairs semantic color with distinct shape/border geometry (`border-bottom`, square vs dot sigil, and explicit text label).
