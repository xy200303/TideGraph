struct Params {
    start_node: u32,
    chunk_nodes: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> chunk_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> chunk_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> parents: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> changed_flag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.chunk_nodes) {
        return;
    }
    let u = params.start_node + local_u;
    let s = chunk_indptr[local_u];
    let e = chunk_indptr[local_u + 1u];
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        let v = chunk_indices[pos];
        let pu = atomicLoad(&parents[u]);
        let pv = atomicLoad(&parents[v]);
        if (pu != pv) {
            let hi = max(pu, pv);
            let lo = min(pu, pv);
            let old = atomicMin(&parents[hi], lo);
            if (old > lo) {
                atomicStore(&changed_flag[0], 1u);
            }
        }
    }
}
