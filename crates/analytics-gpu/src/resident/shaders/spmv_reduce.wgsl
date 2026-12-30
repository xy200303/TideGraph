// Each group writes a pair of partial sums. Only this small prefix crosses
// the device boundary while iterating. Modes: 0 residual, 1 residual and
// dangling mass, 2 squared norm, 3 normalize in place and measure residual.
struct Params {
    n: u32, alpha: u32, beta: u32, teleport: u32,
    hubs: u32, split: u32, mode: u32, scale_bits: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> previous: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> sums: array<vec2<f32>>;
var<workgroup> tmp: array<vec2<f32>, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lane: u32,
        @builtin(num_workgroups) grid: vec3<u32>) {
    var partial = vec2<f32>(0.0);
    for (var i = group.x * 64u + lane; i < p.n; i += grid.x * 64u) {
        var x = result[i];
        if (p.mode == 2u) {
            partial.x += x * x;
        } else {
            if (p.mode == 3u) {
                x = select(x * bitcast<f32>(p.scale_bits), 0.0, p.scale_bits == 0u);
                result[i] = x;
            }
            partial.x += abs(x - previous[i]);
            if (p.mode == 1u) {
                if (weights[i] <= 0.0) { partial.y += x; }
            }
        }
    }
    tmp[lane] = partial;
    workgroupBarrier();
    for (var d = 32u; d != 0u; d >>= 1u) {
        if (lane < d) { tmp[lane] += tmp[lane + d]; }
        workgroupBarrier();
    }
    if (lane == 0u) { sums[group.x] = tmp[0]; }
}
