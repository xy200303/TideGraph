struct Params {
    num_local_nodes: u32,
    start_node: u32,
    iter: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> mod_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> mod_indices: array<u32>;
@group(0) @binding(3) var<storage, read> mod_weights: array<f32>;
@group(0) @binding(4) var<storage, read> comm_labels: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_internal_w: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.num_local_nodes) {
        return;
    }
    let cu = comm_labels[local_u];
    let s = mod_indptr[local_u];
    let e = mod_indptr[local_u + 1u];
    var sum: f32 = 0.0;
    var c_comp: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        if (comm_labels[mod_indices[pos]] == cu) {
            let y = mod_weights[pos] - c_comp;
            let t = sum + y;
            c_comp = (t - sum) - y;
            sum = t;
        }
    }
    out_internal_w[local_u] = sum;
}
