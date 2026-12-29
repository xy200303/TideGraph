@group(0) @binding(3) var<storage, read> indptr: array<u32>;
@group(0) @binding(4) var<storage, read> sources: array<u32>;

fn rows(edge: u32) -> vec4<u32> {
    let u = sources[edge];
    let v = indices[edge];
    return vec4<u32>(indptr[u], indptr[u + 1u], indptr[v], indptr[v + 1u]);
}

fn add_node(v: u32, delta: u32) {
    let old = atomicAdd(&counters[2u * v], delta);
    if (old + delta < old) {
        atomicAdd(&counters[2u * v + 1u], 1u);
    }
}
fn terminal(pos: u32) { add_node(indices[pos], 1u); }
fn endpoints(edge: u32, hits: u32) {
    add_node(sources[edge], hits);
    add_node(indices[edge], hits);
}
