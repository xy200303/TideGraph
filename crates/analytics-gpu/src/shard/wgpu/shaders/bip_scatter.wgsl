struct Params {
    num_entities: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> ent_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> ent_nodes: array<u32>;
@group(0) @binding(3) var<storage, read> scaled_x: array<f32>;
@group(0) @binding(4) var<storage, read> idf_w: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_entity_z: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let eid = gid.y * (65535u * 64u) + gid.x;
    if (eid >= params.num_entities) {
        return;
    }
    let s = ent_indptr[eid];
    let e = ent_indptr[eid + 1u];
    var sum_x: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        sum_x = sum_x + scaled_x[ent_nodes[pos]];
    }
    out_entity_z[eid] = sum_x * idf_w[eid];
}
