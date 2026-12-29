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
@group(0) @binding(5) var<storage, read_write> out_hub: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.y * (65535u * 64u) + gid.x;
    if (u >= params.num_local_nodes) {
        return;
    }
    let s = out_indptr[u];
    let e = out_indptr[u + 1u];
    if (params.split_hubs != 0u && (e - s) >= 64u) {
        return;
    }
    var acc: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        acc = acc + out_weights[pos] * auth_vec[out_indices[pos]];
    }
    out_hub[u] = acc;
}
