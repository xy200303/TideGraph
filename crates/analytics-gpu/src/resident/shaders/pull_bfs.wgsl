struct Params {
    num_nodes: u32,
    cur_depth: u32,
    hub_count: u32,
    split_hubs: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> csc_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> csc_srcs: array<u32>;
@group(0) @binding(3) var<storage, read> dist_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> dist_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> changed_flag: array<atomic<u32>>;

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
    let cur = dist_in[v];
    if (cur != 0xFFFFFFFFu) {
        dist_out[v] = cur;
        return;
    }
    let target_pred_depth = params.cur_depth;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        if (dist_in[csc_srcs[pos]] == target_pred_depth) {
            dist_out[v] = target_pred_depth + 1u;
            atomicStore(&changed_flag[0], 1u);
            return;
        }
    }
    dist_out[v] = 0xFFFFFFFFu;
}
