struct Params {
    num_local_nodes: u32,
    mode_tag: u32,
    alpha_bits: u32,
    beta_bits: u32,
    use_teleport: u32,
    hub_count: u32,
    split_hubs: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> in_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> in_srcs: array<u32>;
@group(0) @binding(3) var<storage, read> in_w: array<f32>;
@group(0) @binding(4) var<storage, read> src_vals: array<f32>;
@group(0) @binding(5) var<storage, read> teleport: array<f32>;
@group(0) @binding(6) var<storage, read> hub_vids: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_vals: array<f32>;

var<workgroup> wg_partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>
) {
    let hub_idx = wg_id.y * 65535u + wg_id.x;
    let lid = lid_vec.x;
    var active_v: u32 = 0u;
    var acc: f32 = 0.0;
    if (hub_idx < params.hub_count) {
        active_v = hub_vids[hub_idx];
        let s = in_indptr[active_v];
        let e = in_indptr[active_v + 1u];
        for (var pos: u32 = s + lid; pos < e; pos = pos + 64u) {
            acc = acc + src_vals[in_srcs[pos]] * in_w[pos];
        }
    }
    wg_partial[lid] = acc;
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (lid < stride) {
            wg_partial[lid] = wg_partial[lid] + wg_partial[lid + stride];
        }
        workgroupBarrier();
    }

    if (lid == 0u && hub_idx < params.hub_count) {
        let sum_val = wg_partial[0];
        let alpha = bitcast<f32>(params.alpha_bits);
        let beta = bitcast<f32>(params.beta_bits);
        if (params.mode_tag == 1u) {
            out_vals[active_v] = sum_val;
        } else if (params.mode_tag == 0u && params.use_teleport != 0u) {
            out_vals[active_v] = beta * teleport[active_v] + alpha * sum_val;
        } else {
            out_vals[active_v] = beta + alpha * sum_val;
        }
    }
}
