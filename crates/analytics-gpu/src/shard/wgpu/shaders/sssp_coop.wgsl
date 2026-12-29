struct Params {
    num_active: u32,
    reserved_word: u32,
    num_local_nodes: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> out_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> out_indices: array<u32>;
@group(0) @binding(3) var<storage, read> out_weights: array<f32>;
@group(0) @binding(4) var<storage, read> active_rows: array<u32>;
@group(0) @binding(5) var<storage, read> active_dists: array<f32>;
@group(0) @binding(6) var<storage, read_write> best_bits: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>
) {
    let idx = wg_id.y * 65535u + wg_id.x;
    if (idx >= params.num_active) {
        return;
    }
    let local_u = active_rows[idx];
    if (local_u >= params.num_local_nodes) {
        return;
    }
    let dist_u = active_dists[idx];
    let s = out_indptr[local_u];
    let e = out_indptr[local_u + 1u];
    let lid = lid_vec.x;
    for (var pos: u32 = s + lid; pos < e; pos = pos + 64u) {
        let dst = out_indices[pos];
        let cand = dist_u + out_weights[pos];
        atomicMin(&best_bits[dst], bitcast<u32>(cand));
    }
}
