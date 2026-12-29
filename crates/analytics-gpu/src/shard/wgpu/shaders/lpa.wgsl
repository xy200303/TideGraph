struct Params {
    num_local_nodes: u32,
    start_node: u32,
    iter: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sym_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> sym_indices: array<u32>;
@group(0) @binding(3) var<storage, read> sym_weights: array<f32>;
@group(0) @binding(4) var<storage, read> cur_labels: array<u32>;
@group(0) @binding(5) var<storage, read_write> owned_next: array<u32>;
@group(0) @binding(6) var<storage, read_write> scratch_lbls: array<u32>;
@group(0) @binding(7) var<storage, read_write> scratch_ws: array<f32>;
@group(0) @binding(8) var<storage, read_write> changed_cnt: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.num_local_nodes) {
        return;
    }

    let global_u = params.start_node + local_u;
    let s = sym_indptr[local_u];
    let e = sym_indptr[local_u + 1u];
    let cur_u = cur_labels[local_u];
    if (s >= e) {
        owned_next[local_u] = cur_u;
        return;
    }

    let len = e - s;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        scratch_lbls[pos] = neighbor_value(pos);
        scratch_ws[pos] = sym_weights[pos];
    }

    var gaps: array<u32, 8> = array<u32, 8>(701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u);
    for (var gi: u32 = 0u; gi < 8u; gi = gi + 1u) {
        let gap = gaps[gi];
        if (gap >= len) {
            continue;
        }
        for (var i: u32 = gap; i < len; i = i + 1u) {
            let key_l = scratch_lbls[s + i];
            let key_w = scratch_ws[s + i];
            var j: u32 = i;
            while (j >= gap && scratch_lbls[s + j - gap] > key_l) {
                scratch_lbls[s + j] = scratch_lbls[s + j - gap];
                scratch_ws[s + j] = scratch_ws[s + j - gap];
                j = j - gap;
            }
            scratch_lbls[s + j] = key_l;
            scratch_ws[s + j] = key_w;
        }
    }

    var best_lbl: u32 = cur_u;
    var best_w: f32 = -1.0;
    var idx: u32 = s;
    while (idx < e) {
        let lbl = scratch_lbls[idx];
        var sum_w: f32 = 0.0;
        while (idx < e && scratch_lbls[idx] == lbl) {
            sum_w = sum_w + scratch_ws[idx];
            idx = idx + 1u;
        }
        if (sum_w > best_w + 1e-6 || (abs(sum_w - best_w) <= 1e-6 && lbl < best_lbl)) {
            best_w = sum_w;
            best_lbl = lbl;
        }
    }

    var chosen = best_lbl;
    if (((global_u + params.iter) & 1u) != 0u) {
        chosen = min(best_lbl, cur_u);
    }
    owned_next[local_u] = chosen;
    if (chosen != cur_u) {
        atomicAdd(&changed_cnt[0], 1u);
    }
}
