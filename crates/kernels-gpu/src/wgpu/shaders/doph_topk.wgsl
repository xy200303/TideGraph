struct Params {
    num_anchor: u32,
    num_incoming: u32,
    anchor_start_id: u32,
    incoming_start_id: u32,
    top_k: u32,
    threshold_bits: u32,
    pad0: u32,
    pad1: u32,
};

struct Candidate {
    dst_id: u32,
    weight: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> anchor_sigs: array<u32>;
@group(0) @binding(2) var<storage, read> incoming_sigs: array<u32>;
@group(0) @binding(3) var<storage, read> anchor_empty: array<u32>;
@group(0) @binding(4) var<storage, read> incoming_empty: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_candidates: array<Candidate>;
@group(0) @binding(6) var<storage, read_write> out_lengths: array<u32>;

fn is_better(a_dst: u32, a_w: f32, b_dst: u32, b_w: f32) -> bool {
    if (a_w > b_w) { return true; }
    if (a_w < b_w) { return false; }
    return a_dst < b_dst;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_a = gid.x;
    if (local_a >= params.num_anchor) {
        return;
    }
    if (anchor_empty[local_a] != 0u) {
        out_lengths[local_a] = 0u;
        return;
    }

    let threshold = bitcast<f32>(params.threshold_bits);
    let top_k = params.top_k;
    let out_base = local_a * top_k;
    let sig_a_base = local_a * 16u;
    let global_src = params.anchor_start_id + local_a;

    var a_words: array<u32, 16>;
    for (var w: u32 = 0u; w < 16u; w = w + 1u) {
        a_words[w] = anchor_sigs[sig_a_base + w];
    }

    var heap_len: u32 = 0u;

    for (var local_b: u32 = 0u; local_b < params.num_incoming; local_b = local_b + 1u) {
        if (incoming_empty[local_b] != 0u) {
            continue;
        }
        let global_dst = params.incoming_start_id + local_b;
        if (global_dst == global_src) {
            continue;
        }

        let sig_b_base = local_b * 16u;
        var neq_bins: u32 = 0u;
        for (var w: u32 = 0u; w < 16u; w = w + 1u) {
            let diff = a_words[w] ^ incoming_sigs[sig_b_base + w];
            let collapsed = (diff | (diff >> 1u)) | ((diff >> 2u) | (diff >> 3u));
            neq_bins = neq_bins + countOneBits(collapsed & 0x11111111u);
        }

        let eq_bins = f32(128u - neq_bins);
        let raw_ratio = eq_bins / 128.0;
        let sim = clamp((raw_ratio - 0.0625) * (16.0 / 15.0), 0.0, 1.0);

        if (sim >= threshold) {
            if (heap_len < top_k) {
                out_candidates[out_base + heap_len] = Candidate(global_dst, sim);
                var idx = heap_len;
                heap_len = heap_len + 1u;
                while (idx > 0u) {
                    let parent = (idx - 1u) >> 1u;
                    let p_item = out_candidates[out_base + parent];
                    let c_item = out_candidates[out_base + idx];
                    if (is_better(p_item.dst_id, p_item.weight, c_item.dst_id, c_item.weight)) {
                        out_candidates[out_base + parent] = c_item;
                        out_candidates[out_base + idx] = p_item;
                        idx = parent;
                    } else {
                        break;
                    }
                }
            } else {
                let root = out_candidates[out_base];
                if (is_better(global_dst, sim, root.dst_id, root.weight)) {
                    out_candidates[out_base] = Candidate(global_dst, sim);
                    var idx: u32 = 0u;
                    loop {
                        let left = (idx << 1u) + 1u;
                        if (left >= top_k) { break; }
                        let right = left + 1u;
                        var worst = left;
                        if (right < top_k) {
                            let l_item = out_candidates[out_base + left];
                            let r_item = out_candidates[out_base + right];
                            if (is_better(l_item.dst_id, l_item.weight, r_item.dst_id, r_item.weight)) {
                                worst = right;
                            }
                        }
                        let cur_item = out_candidates[out_base + idx];
                        let w_item = out_candidates[out_base + worst];
                        if (is_better(cur_item.dst_id, cur_item.weight, w_item.dst_id, w_item.weight)) {
                            out_candidates[out_base + idx] = w_item;
                            out_candidates[out_base + worst] = cur_item;
                            idx = worst;
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }

    out_lengths[local_a] = heap_len;
}
