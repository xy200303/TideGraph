struct Params {
    num_nodes: u32,
    cur_depth: u32,
    hub_count: u32,
    split_hubs: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> csc_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> csc_srcs: array<u32>;
@group(0) @binding(3) var<storage, read> csc_w: array<f32>;
@group(0) @binding(4) var<storage, read> dist_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> dist_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> changed_flag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.y * (65535u * 64u) + gid.x;
    if (v >= params.num_nodes) {
        return;
    }
    let s = csc_indptr[v];
    let e = csc_indptr[v + 1u];
    if (params.split_hubs != 0u && (e - s) >= 64u) {
        return;
    }
    var best = dist_in[v];
    var improved = false;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        let du = dist_in[csc_srcs[pos]];
        let cand = du + csc_w[pos];
        if (cand < best) {
            best = cand;
            improved = true;
        }
    }
    dist_out[v] = best;
    if (improved) {
        atomicStore(&changed_flag[0], 1u);
    }
}
