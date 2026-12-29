struct Params {
    num_nodes: u32,
    alpha_bits: u32,
    beta_bits: u32,
    use_teleport_vec: u32,
    hub_count: u32,
    split_hubs: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> indptr: array<u32>;
@group(0) @binding(2) var<storage, read> srcs: array<u32>;
@group(0) @binding(3) var<storage, read> edge_w: array<f32>;
@group(0) @binding(4) var<storage, read> cur_vec: array<f32>;
@group(0) @binding(5) var<storage, read> teleport_vec: array<f32>;
@group(0) @binding(6) var<storage, read_write> next_vec: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.y * (65535u * 64u) + gid.x;
    if (v >= params.num_nodes) {
        return;
    }
    let s = indptr[v];
    let e = indptr[v + 1u];
    if (params.split_hubs != 0u && (e - s) >= 64u) {
        return;
    }
    let alpha = bitcast<f32>(params.alpha_bits);
    let beta = bitcast<f32>(params.beta_bits);
    var acc: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        acc = acc + cur_vec[srcs[pos]] * edge_w[pos];
    }
    if (params.use_teleport_vec != 0u) {
        next_vec[v] = beta * teleport_vec[v] + alpha * acc;
    } else {
        next_vec[v] = beta + alpha * acc;
    }
}
