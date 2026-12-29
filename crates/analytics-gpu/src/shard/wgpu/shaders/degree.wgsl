struct Params {
    num_local_nodes: u32,
    weighted: u32,
    scale_bits: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> out_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> weight_sums: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_scores: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.y * (65535u * 64u) + gid.x;
    if (u >= params.num_local_nodes) {
        return;
    }
    let scale = bitcast<f32>(params.scale_bits);
    if (params.weighted != 0u) {
        out_scores[u] = weight_sums[u] * scale;
    } else {
        out_scores[u] = f32(out_indptr[u + 1u] - out_indptr[u]) * scale;
    }
}
