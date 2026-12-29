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
@group(0) @binding(6) var<storage, read> hub_vids: array<u32>;

var<workgroup> wg_found: array<u32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hub_idx = wgid.y * 65535u + wgid.x;
    let valid = hub_idx < params.hub_count;
    var v: u32 = 0u;
    var cur: u32 = 0u;
    var s: u32 = 0u;
    var e: u32 = 0u;
    if (valid) {
        v = hub_vids[hub_idx];
        cur = dist_in[v];
        if (cur == 0xFFFFFFFFu) {
            s = csc_indptr[v];
            e = csc_indptr[v + 1u];
        }
    }
    var found: u32 = 0u;
    let target_pred_depth = params.cur_depth;
    for (var pos: u32 = s + lid.x; pos < e; pos = pos + 64u) {
        if (dist_in[csc_srcs[pos]] == target_pred_depth) {
            found = 1u;
            break;
        }
    }
    wg_found[lid.x] = found;
    workgroupBarrier();
    if (lid.x < 32u) { wg_found[lid.x] = wg_found[lid.x] | wg_found[lid.x + 32u]; }
    workgroupBarrier();
    if (lid.x < 16u) { wg_found[lid.x] = wg_found[lid.x] | wg_found[lid.x + 16u]; }
    workgroupBarrier();
    if (lid.x < 8u) { wg_found[lid.x] = wg_found[lid.x] | wg_found[lid.x + 8u]; }
    workgroupBarrier();
    if (lid.x < 4u) { wg_found[lid.x] = wg_found[lid.x] | wg_found[lid.x + 4u]; }
    workgroupBarrier();
    if (lid.x < 2u) { wg_found[lid.x] = wg_found[lid.x] | wg_found[lid.x + 2u]; }
    workgroupBarrier();
    if (lid.x == 0u && valid) {
        if (cur != 0xFFFFFFFFu) {
            dist_out[v] = cur;
        } else if ((wg_found[0] | wg_found[1]) != 0u) {
            dist_out[v] = target_pred_depth + 1u;
            atomicStore(&changed_flag[0], 1u);
        } else {
            dist_out[v] = 0xFFFFFFFFu;
        }
    }
}
