//! Self-contained offline single-file HTML assembly and safe text/JSON substitution.

use super::VizOpts;
use super::payload::{build_html_payload, serialize_payload_json};
use crate::graph_handle::Graph;
use std::path::Path;
use std::sync::OnceLock;
use tg_core::Result;

const TEMPLATE_HTML: &str = include_str!("assets/template.html");
const STYLE_CSS: &str = include_str!("assets/style.css");
const DATA_NEBULA_JS: &str = include_str!("assets/data_nebula.js");
const SCENES_JS: &str = include_str!("assets/scenes.js");
const RENDERER_JS: &str = include_str!("assets/renderer.js");
const UI_JS: &str = include_str!("assets/ui.js");

fn static_html_shell() -> &'static str {
    static SHELL: OnceLock<String> = OnceLock::new();
    SHELL.get_or_init(|| {
        let mut js = String::with_capacity(
            DATA_NEBULA_JS.len() + SCENES_JS.len() + RENDERER_JS.len() + UI_JS.len() + 4,
        );
        js.push_str(DATA_NEBULA_JS.trim_end_matches('\n'));
        js.push('\n');
        js.push_str(SCENES_JS.trim_end_matches('\n'));
        js.push('\n');
        js.push_str(RENDERER_JS.trim_end_matches('\n'));
        js.push('\n');
        js.push_str(UI_JS.trim_end_matches('\n'));
        TEMPLATE_HTML
            .replace("__TG_STYLE__", STYLE_CSS.trim_end_matches('\n'))
            .replace("__TG_SCRIPT__", &js)
    })
}

fn escape_html_text(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Render a self-contained interactive Cosmos.gl WebGL HTML document for `graph`.
pub fn render_interactive_html(graph: &Graph, opts: &VizOpts) -> Result<String> {
    let payload = build_html_payload(graph, opts)?;
    let json_raw = serialize_payload_json(&payload)?;
    let safe_title = escape_html_text(&opts.title);
    let theme_str = if opts.dark_mode { "dark" } else { "light" };
    Ok(static_html_shell()
        .replace("__TG_TITLE__", &safe_title)
        .replace("__TG_THEME__", theme_str)
        .replace("__TG_JSON_DATA__", &json_raw))
}

/// Export a pure zero-compute interactive Cosmograph HTML file to `html_path`.
pub fn export_interactive_html(graph: &Graph, html_path: &Path, opts: &VizOpts) -> Result<()> {
    if let Some(parent) = html_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let html = render_interactive_html(graph, opts)?;
    std::fs::write(html_path, html)?;
    Ok(())
}
