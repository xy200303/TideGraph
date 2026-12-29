struct Params {
    start_node: u32,
    chunk_nodes: u32,
    cur_depth: u32,
    pad0: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> chunk_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> chunk_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> dist: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> changed_flag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.chunk_nodes) {
        return;
    }
    let u = params.start_node + local_u;
    if (atomicLoad(&dist[u]) != params.cur_depth) {
        return;
    }
    let next_d = params.cur_depth + 1u;
    let s = chunk_indptr[local_u];
    let e = chunk_indptr[local_u + 1u];
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        let v = chunk_indices[pos];
        let old = atomicMin(&dist[v], next_d);
        if (old > next_d) {
            atomicStore(&changed_flag[0], 1u);
        }
    }
}
