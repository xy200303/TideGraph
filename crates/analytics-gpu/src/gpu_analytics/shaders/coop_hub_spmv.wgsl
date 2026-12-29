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
@group(0) @binding(7) var<storage, read> hub_vids: array<u32>;

var<workgroup> wg_partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hub_idx = wgid.y * 65535u + wgid.x;
    let valid = hub_idx < params.hub_count;
    var v: u32 = 0u;
    var s: u32 = 0u;
    var e: u32 = 0u;
    if (valid) {
        v = hub_vids[hub_idx];
        s = indptr[v];
        e = indptr[v + 1u];
    }
    var local_acc: f32 = 0.0;
    for (var pos: u32 = s + lid.x; pos < e; pos = pos + 64u) {
        local_acc = local_acc + cur_vec[srcs[pos]] * edge_w[pos];
    }
    wg_partial[lid.x] = local_acc;
    workgroupBarrier();
    if (lid.x < 32u) { wg_partial[lid.x] = wg_partial[lid.x] + wg_partial[lid.x + 32u]; }
    workgroupBarrier();
    if (lid.x < 16u) { wg_partial[lid.x] = wg_partial[lid.x] + wg_partial[lid.x + 16u]; }
    workgroupBarrier();
    if (lid.x < 8u) { wg_partial[lid.x] = wg_partial[lid.x] + wg_partial[lid.x + 8u]; }
    workgroupBarrier();
    if (lid.x < 4u) { wg_partial[lid.x] = wg_partial[lid.x] + wg_partial[lid.x + 4u]; }
    workgroupBarrier();
    if (lid.x < 2u) { wg_partial[lid.x] = wg_partial[lid.x] + wg_partial[lid.x + 2u]; }
    workgroupBarrier();
    if (lid.x == 0u && valid) {
        let acc = wg_partial[0] + wg_partial[1];
        let alpha = bitcast<f32>(params.alpha_bits);
        let beta = bitcast<f32>(params.beta_bits);
        if (params.use_teleport_vec != 0u) {
            next_vec[v] = beta * teleport_vec[v] + alpha * acc;
        } else {
            next_vec[v] = beta + alpha * acc;
        }
    }
}
