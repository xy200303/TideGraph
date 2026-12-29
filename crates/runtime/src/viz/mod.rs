//! Pure zero-compute interactive Cosmos.gl (`@cosmos.gl/graph` WebGL GPU) HTML serialization
//! (`export_html` / `to_html_with`) and explicit standalone 2D Barnes-Hut ForceAtlas2 layout
//! (`layout_forceatlas2`).
//!
//! Design rule: `export_html` / `to_html` strictly serializes the existing `Graph` topology and
//! only attaches `coords`, `communities`, or `node_scores` that the caller explicitly supplies —
//! it never triggers hidden community detection, centrality, or layout iterations.

mod layout;
mod payload;
mod render;
mod subset;

pub(super) const GOLDEN_ANGLE_RAD: f32 = 2.399_963_1;

/// Options controlling pure interactive Cosmograph HTML export (`export_html_with` / `to_html_with`).
///
/// No graph mining or iterative layout algorithm runs automatically during export:
/// - When `coords` is `None`, nodes start on an $O(N)$ closed-form spiral and Cosmograph's
///   browser-side WebGL GPU force simulation positions them interactively.
/// - When `communities` is `None`, nodes render in a uniform color without community panels.
/// - When `node_scores` is `None`, node radii scale by $O(1)$ CSR degree.
#[derive(Debug, Clone)]
pub struct VizOpts {
    /// Document title shown in the browser tab and top toolbar.
    pub title: String,
    /// Maximum number of vertices serialized into the HTML payload (`>= 1`).
    pub max_nodes: usize,
    /// Maximum number of edges serialized into the HTML payload (`>= 1`).
    pub max_edges: usize,
    /// Optional precomputed `(x, y)` coordinates (`each length == graph.num_nodes()`).
    pub coords: Option<(Vec<f32>, Vec<f32>)>,
    /// Optional precomputed community label per vertex (`length == graph.num_nodes()`).
    pub communities: Option<Vec<u32>>,
    /// Optional precomputed vertex score per vertex (`length == graph.num_nodes()`).
    pub node_scores: Option<Vec<f32>>,
    /// Open the HTML viewer in dark theme by default (`true` = dark, `false` = light).
    pub dark_mode: bool,
}

impl Default for VizOpts {
    fn default() -> Self {
        Self {
            title: "TideGraph Network Explorer".to_string(),
            max_nodes: 100_000,
            max_edges: 500_000,
            coords: None,
            communities: None,
            node_scores: None,
            dark_mode: true,
        }
    }
}

impl VizOpts {
    /// Construct default pure-export visualization options (`max_nodes = 100_000`, `max_edges = 500_000`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the viewer title.
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    /// Set maximum serialized node count (`>= 1`).
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes.max(1);
        self
    }

    /// Set maximum serialized edge count (`>= 1`).
    pub fn with_max_edges(mut self, max_edges: usize) -> Self {
        self.max_edges = max_edges.max(1);
        self
    }

    /// Attach explicit precomputed `(x, y)` coordinates (`each length == num_nodes`).
    pub fn with_coords(mut self, x: Vec<f32>, y: Vec<f32>) -> Self {
        self.coords = Some((x, y));
        self
    }

    /// Attach explicit precomputed [`Layout2D`] coordinates.
    pub fn with_layout(mut self, layout: &Layout2D) -> Self {
        self.coords = Some((layout.x.clone(), layout.y.clone()));
        self
    }

    /// Attach explicit precomputed per-vertex community IDs (`length == num_nodes`).
    pub fn with_communities(mut self, communities: Vec<u32>) -> Self {
        self.communities = Some(communities);
        self
    }

    /// Attach explicit precomputed per-vertex scores (`length == num_nodes`).
    pub fn with_node_scores(mut self, scores: Vec<f32>) -> Self {
        self.node_scores = Some(scores);
        self
    }

    /// Configure initial light/dark theme (`true` = dark, `false` = light).
    pub fn with_dark_mode(mut self, dark_mode: bool) -> Self {
        self.dark_mode = dark_mode;
        self
    }
}

pub use layout::{Layout2D, compute_layout_forceatlas2};
pub use render::{export_interactive_html, render_interactive_html};
