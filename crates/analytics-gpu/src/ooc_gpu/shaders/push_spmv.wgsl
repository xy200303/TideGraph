struct Params {
    start_node: u32,
    chunk_nodes: u32,
    alpha_bits: u32,
    use_norm_w: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> chunk_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> chunk_indices: array<u32>;
@group(0) @binding(3) var<storage, read> chunk_weights: array<f32>;
@group(0) @binding(4) var<storage, read> cur_vec: array<f32>;
@group(0) @binding(5) var<storage, read> inv_out_w: array<f32>;
@group(0) @binding(6) var<storage, read_write> accum_bits: array<atomic<u32>>;

fn atomic_add_f32(dst: u32, delta: f32) {
    if (delta == 0.0) {
        return;
    }
    var old_bits = atomicLoad(&accum_bits[dst]);
    loop {
        let sum = bitcast<f32>(old_bits) + delta;
        let new_bits = bitcast<u32>(sum);
        let res = atomicCompareExchangeWeak(&accum_bits[dst], old_bits, new_bits);
        if (res.exchanged) {
            break;
        }
        old_bits = res.old_value;
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.chunk_nodes) {
        return;
    }
    let u = params.start_node + local_u;
    let alpha = bitcast<f32>(params.alpha_bits);
    var scale = alpha * cur_vec[u];
    if (params.use_norm_w != 0u) {
        scale = scale * inv_out_w[u];
    }
    if (scale == 0.0) {
        return;
    }
    let s = chunk_indptr[local_u];
    let e = chunk_indptr[local_u + 1u];
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        atomic_add_f32(chunk_indices[pos], scale * chunk_weights[pos]);
    }
}
