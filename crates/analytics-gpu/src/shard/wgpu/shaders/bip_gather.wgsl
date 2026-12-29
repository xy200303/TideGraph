struct Params {
    num_nodes: u32,
    restart_bits: u32,
    alpha_bits: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> node_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> node_entities: array<u32>;
@group(0) @binding(3) var<storage, read> seed_slice: array<f32>;
@group(0) @binding(4) var<storage, read> z_scaled: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_next_x: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.y * (65535u * 64u) + gid.x;
    if (u >= params.num_nodes) {
        return;
    }
    let s = node_indptr[u];
    let e = node_indptr[u + 1u];
    var walk_sum: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        walk_sum = walk_sum + z_scaled[node_entities[pos]];
    }
    let restart_c = bitcast<f32>(params.restart_bits);
    let alpha = bitcast<f32>(params.alpha_bits);
    out_next_x[u] = restart_c * seed_slice[u] + alpha * walk_sum;
}
