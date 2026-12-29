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
@group(0) @binding(6) var<storage, read_write> out_vals: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.y * (65535u * 64u) + gid.x;
    if (v >= params.num_local_nodes) {
        return;
    }
    let s = in_indptr[v];
    let e = in_indptr[v + 1u];
    if (params.split_hubs != 0u && (e - s) >= 64u) {
        return;
    }

    var acc: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        acc = acc + src_vals[in_srcs[pos]] * in_w[pos];
    }

    let alpha = bitcast<f32>(params.alpha_bits);
    let beta = bitcast<f32>(params.beta_bits);
    if (params.mode_tag == 1u) {
        out_vals[v] = acc;
    } else if (params.mode_tag == 0u && params.use_teleport != 0u) {
        out_vals[v] = beta * teleport[v] + alpha * acc;
    } else {
        out_vals[v] = beta + alpha * acc;
    }
}
