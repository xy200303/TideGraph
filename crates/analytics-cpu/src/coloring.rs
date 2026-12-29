//! Welsh-Powell largest-degree-first greedy vertex coloring (`compute_greedy_coloring_cpu`).

use crate::projection::SimpleUndirCsr;
use rayon::prelude::*;
use tg_backend::ColoringResult;
use tg_core::{CsrGraph, Result};

// ============================================================================
// 6. WELSH-POWELL BITSET GREEDY VERTEX COLORING (`greedy_coloring`)
// ============================================================================

/// Degree-descending Welsh-Powell greedy graph coloring using a reusable 64-bit word bitset.
pub fn compute_greedy_coloring_cpu(graph: &CsrGraph) -> Result<ColoringResult> {
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(ColoringResult {
            num_colors: 0,
            colors: Vec::new(),
        });
    }

    let sym = SimpleUndirCsr::from_csr(graph, false)?;
    let mut vertices: Vec<u32> = (0..(n as u32)).collect();
    vertices.par_sort_unstable_by(|&a, &b| {
        sym.degree(b as usize)
            .cmp(&sym.degree(a as usize))
            .then_with(|| a.cmp(&b))
    });

    let mut colors = vec![u32::MAX; n];
    let mut forbidden_words = vec![0_u64; (n / 64) + 2];
    let mut touched_words = Vec::<usize>::with_capacity(64);
    let mut max_color_plus_one = 0_u32;

    for u_u32 in vertices {
        let u = u_u32 as usize;
        for &v_u32 in sym.neighbors(u) {
            let c = colors[v_u32 as usize];
            if c != u32::MAX {
                let w_idx = (c as usize) >> 6;
                if forbidden_words[w_idx] == 0 {
                    touched_words.push(w_idx);
                }
                forbidden_words[w_idx] |= 1_u64 << (c & 63);
            }
        }

        let mut chosen = 0_u32;
        for (w_idx, &word) in forbidden_words.iter().enumerate() {
            if word != u64::MAX {
                let bit = (!word).trailing_zeros();
                chosen = ((w_idx as u32) << 6) + bit;
                break;
            }
        }
        colors[u] = chosen;
        if chosen + 1 > max_color_plus_one {
            max_color_plus_one = chosen + 1;
        }

        for w_idx in touched_words.drain(..) {
            forbidden_words[w_idx] = 0;
        }
    }

    Ok(ColoringResult {
        num_colors: max_color_plus_one,
        colors,
    })
}
