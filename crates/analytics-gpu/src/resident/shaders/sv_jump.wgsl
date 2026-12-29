struct Params {
    num_nodes: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> parents: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.y * (65535u * 64u) + gid.x;
    if (u >= params.num_nodes) {
        return;
    }
    let p = atomicLoad(&parents[u]);
    let gp = atomicLoad(&parents[p]);
    if (gp < p) {
        atomicMin(&parents[u], gp);
    }
}
