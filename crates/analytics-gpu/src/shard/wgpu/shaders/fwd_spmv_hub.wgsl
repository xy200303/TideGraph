struct Params {
    num_local_nodes: u32,
    hub_count: u32,
    split_hubs: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> out_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> out_indices: array<u32>;
@group(0) @binding(3) var<storage, read> out_weights: array<f32>;
@group(0) @binding(4) var<storage, read> auth_vec: array<f32>;
@group(0) @binding(5) var<storage, read> hub_vids: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_hub: array<f32>;

var<workgroup> wg_partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>
) {
    let hub_idx = wg_id.y * 65535u + wg_id.x;
    let lid = lid_vec.x;
    var active_u: u32 = 0u;
    var acc: f32 = 0.0;
    if (hub_idx < params.hub_count) {
        active_u = hub_vids[hub_idx];
        let s = out_indptr[active_u];
        let e = out_indptr[active_u + 1u];
        for (var pos: u32 = s + lid; pos < e; pos = pos + 64u) {
            acc = acc + out_weights[pos] * auth_vec[out_indices[pos]];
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
        out_hub[active_u] = wg_partial[0];
    }
}
