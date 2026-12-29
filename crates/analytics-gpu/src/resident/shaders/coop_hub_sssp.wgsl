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
@group(0) @binding(7) var<storage, read> hub_vids: array<u32>;

var<workgroup> wg_best: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hub_idx = wgid.y * 65535u + wgid.x;
    let valid = hub_idx < params.hub_count;
    var v: u32 = 0u;
    var prev_best: f32 = 3.402823e38;
    var s: u32 = 0u;
    var e: u32 = 0u;
    if (valid) {
        v = hub_vids[hub_idx];
        prev_best = dist_in[v];
        s = csc_indptr[v];
        e = csc_indptr[v + 1u];
    }
    var local_best: f32 = prev_best;
    for (var pos: u32 = s + lid.x; pos < e; pos = pos + 64u) {
        let cand = dist_in[csc_srcs[pos]] + csc_w[pos];
        if (cand < local_best) {
            local_best = cand;
        }
    }
    wg_best[lid.x] = local_best;
    workgroupBarrier();
    if (lid.x < 32u) { wg_best[lid.x] = min(wg_best[lid.x], wg_best[lid.x + 32u]); }
    workgroupBarrier();
    if (lid.x < 16u) { wg_best[lid.x] = min(wg_best[lid.x], wg_best[lid.x + 16u]); }
    workgroupBarrier();
    if (lid.x < 8u) { wg_best[lid.x] = min(wg_best[lid.x], wg_best[lid.x + 8u]); }
    workgroupBarrier();
    if (lid.x < 4u) { wg_best[lid.x] = min(wg_best[lid.x], wg_best[lid.x + 4u]); }
    workgroupBarrier();
    if (lid.x < 2u) { wg_best[lid.x] = min(wg_best[lid.x], wg_best[lid.x + 2u]); }
    workgroupBarrier();
    if (lid.x == 0u && valid) {
        let best = min(wg_best[0], wg_best[1]);
        if (best < prev_best) {
            dist_out[v] = best;
            atomicStore(&changed_flag[0], 1u);
        } else {
            dist_out[v] = prev_best;
        }
    }
}
