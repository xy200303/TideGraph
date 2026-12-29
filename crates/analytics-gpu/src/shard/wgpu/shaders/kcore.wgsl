struct Params {
    num_local_nodes: u32,
    start_node: u32,
    iter: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sym_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> sym_indices: array<u32>;
@group(0) @binding(3) var<storage, read> slot_core: array<u32>;
@group(0) @binding(4) var<storage, read_write> owned_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> changed_cnt: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.num_local_nodes) {
        return;
    }
    let cur_k = slot_core[local_u];
    if (cur_k == 0u) {
        owned_out[local_u] = 0u;
        return;
    }

    let s = sym_indptr[local_u];
    let e = sym_indptr[local_u + 1u];
    var new_h: u32 = 0u;

    if (cur_k <= 64u) {
        var counts: array<u32, 65>;
        for (var b: u32 = 0u; b <= cur_k; b = b + 1u) {
            counts[b] = 0u;
        }
        for (var pos: u32 = s; pos < e; pos = pos + 1u) {
            let nk = min(neighbor_value(pos), cur_k);
            counts[nk] = counts[nk] + 1u;
        }
        var acc: u32 = 0u;
        var h: u32 = cur_k;
        loop {
            if (h == 0u) {
                break;
            }
            acc = acc + counts[h];
            if (acc >= h) {
                new_h = h;
                break;
            }
            h = h - 1u;
        }
    } else {
        var lo: u32 = 0u;
        var hi: u32 = cur_k;
        while (lo < hi) {
            let mid = lo + ((hi - lo + 1u) >> 1u);
            var ge_cnt: u32 = 0u;
            for (var pos: u32 = s; pos < e; pos = pos + 1u) {
                if (neighbor_value(pos) >= mid) {
                    ge_cnt = ge_cnt + 1u;
                    if (ge_cnt >= mid) {
                        break;
                    }
                }
            }
            if (ge_cnt >= mid) {
                lo = mid;
            } else {
                hi = mid - 1u;
            }
        }
        new_h = lo;
    }

    owned_out[local_u] = new_h;
    if (new_h < cur_k) {
        atomicAdd(&changed_cnt[0], 1u);
    }
}
