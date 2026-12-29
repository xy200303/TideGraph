struct Params {
    pairs: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> counters: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let edge = gid.y * (65535u * 64u) + gid.x;
    if (edge >= params.pairs) { return; }
    let span = rows(edge);
    var i = span.x;
    var j = span.z;
    var hits = 0u;
    while (i < span.y && j < span.w) {
        let a = indices[i];
        let b = indices[j];
        if (a == b) {
            terminal(i);
            hits += 1u;
        }
        if (a <= b) { i += 1u; }
        if (b <= a) { j += 1u; }
    }
    if (hits != 0u) { endpoints(edge, hits); }
}
