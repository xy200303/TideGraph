struct Params {
    start_node: u32,
    chunk_nodes: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> chunk_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> chunk_indices: array<u32>;
@group(0) @binding(3) var<storage, read> chunk_weights: array<f32>;
@group(0) @binding(4) var<storage, read> auth_vec: array<f32>;
@group(0) @binding(5) var<storage, read_write> hub_out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.chunk_nodes) {
        return;
    }
    let s = chunk_indptr[local_u];
    let e = chunk_indptr[local_u + 1u];
    var acc: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        acc = acc + chunk_weights[pos] * auth_vec[chunk_indices[pos]];
    }
    hub_out[params.start_node + local_u] = acc;
}
