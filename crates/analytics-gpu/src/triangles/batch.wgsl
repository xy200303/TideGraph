@group(0) @binding(3) var<storage, read> spans: array<vec4<u32>>;
fn rows(edge: u32) -> vec4<u32> { return spans[edge]; }

// One increment per matching pair at most. Both spans and counters are
// batch-local, even if a terminal vertex belongs to a different chunk.
fn terminal(pos: u32) { atomicAdd(&counters[params.pairs + pos], 1u); }
fn endpoints(edge: u32, hits: u32) { atomicStore(&counters[edge], hits); }
