struct Params {
    num_local_nodes: u32,
    reserved_word: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> in_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> in_sources: array<u32>;
@group(0) @binding(3) var<storage, read_write> parents: array<atomic<u32>>;

// A zero-initialized slot is its own root. All other links strictly
// decrease, so workers can join endpoints concurrently without cycles.
fn root(slot: u32) -> u32 {
    var cur = slot;
    loop {
        let link = atomicLoad(&parents[cur]);
        if (link == 0u) { break; }
        let next = link - 1u;
        let grand = atomicLoad(&parents[next]);
        if (grand == 0u) { return next; }
        atomicMin(&parents[cur], grand);
        cur = grand - 1u;
    }
    return cur;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
    let row = (group.y * 65535u + group.x) * 8u + lane / 8u;
    if (row >= params.num_local_nodes) { return; }
    let end = in_indptr[row + 1u];
    for (var e = in_indptr[row] + lane % 8u; e < end; e += 8u) {
        let src = in_sources[e];
        loop {
            let a = root(row);
            let b = root(src);
            if (a == b) { break; }
            let hook = atomicCompareExchangeWeak(&parents[max(a, b)], 0u, min(a, b) + 1u);
            if (hook.exchanged) { break; }
        }
    }
}
