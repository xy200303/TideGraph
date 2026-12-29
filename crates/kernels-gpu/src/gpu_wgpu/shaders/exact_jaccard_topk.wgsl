struct Params {
    num_anchor: u32,
    num_incoming: u32,
    anchor_start_id: u32,
    incoming_start_id: u32,
    top_k: u32,
    threshold_bits: u32,
    postings_offset: u32,
    pad0: u32,
};

struct RowMeta {
    start: u32,
    end: u32,
    prefix_end: u32,
    weight_bits: u32,
};

struct Candidate {
    dst_id: u32,
    weight: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> anchor_meta: array<RowMeta>;
@group(0) @binding(2) var<storage, read> anchor_indices: array<u32>;
@group(0) @binding(3) var<storage, read> incoming_meta: array<RowMeta>;
@group(0) @binding(4) var<storage, read> incoming_indices: array<u32>;
@group(0) @binding(5) var<storage, read> idf_weights: array<f32>;
@group(0) @binding(6) var<storage, read> inv_flat: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_candidates: array<Candidate>;
@group(0) @binding(8) var<storage, read_write> out_lengths: array<u32>;

fn is_better(a_dst: u32, a_w: f32, b_dst: u32, b_w: f32) -> bool {
    if (a_w > b_w) { return true; }
    if (a_w < b_w) { return false; }
    return a_dst < b_dst;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_a = gid.y * (65535u * 64u) + gid.x;
    if (local_a >= params.num_anchor) {
        return;
    }

    let meta_a = anchor_meta[local_a];
    let w_a = bitcast<f32>(meta_a.weight_bits);
    if (meta_a.start >= meta_a.end || w_a <= 0.0) {
        out_lengths[local_a] = 0u;
        return;
    }

    let threshold = bitcast<f32>(params.threshold_bits);
    let top_k = params.top_k;
    let out_base = local_a * top_k;
    let global_src = params.anchor_start_id + local_a;
    let min_w_b = threshold * w_a - 1e-5;
    var max_w_b: f32 = 3.4e38;
    if (threshold > 1e-6) {
        max_w_b = (w_a / threshold) + 1e-5;
    }

    var heap_len: u32 = 0u;
    let postings_base = params.postings_offset;

    for (var p_pos: u32 = meta_a.start; p_pos < meta_a.prefix_end; p_pos = p_pos + 1u) {
        let trigger_eid = anchor_indices[p_pos];
        let inv_s = postings_base + inv_flat[trigger_eid];
        let inv_e = postings_base + inv_flat[trigger_eid + 1u];

        for (var inv_pos: u32 = inv_s; inv_pos < inv_e; inv_pos = inv_pos + 1u) {
            let local_b = inv_flat[inv_pos];
            let global_dst = params.incoming_start_id + local_b;
            if (global_dst == global_src) {
                continue;
            }

            let meta_b = incoming_meta[local_b];
            let w_b = bitcast<f32>(meta_b.weight_bits);
            if (w_b < min_w_b || w_b > max_w_b) {
                continue;
            }

            var effective_tau = threshold;
            if (heap_len == top_k) {
                let cur_min_w = out_candidates[out_base].weight;
                if (cur_min_w > effective_tau) {
                    effective_tau = cur_min_w;
                }
            }
            let min_req_overlap = (effective_tau / (1.0 + effective_tau)) * (w_a + w_b) - 1e-6;

            var i: u32 = meta_a.start;
            var j: u32 = meta_b.start;
            var overlap: f32 = 0.0;
            var rem_a: f32 = w_a;
            var rem_b: f32 = w_b;
            var skip_pair: bool = false;

            while (i < meta_a.end && j < meta_b.end) {
                let max_possible = overlap + min(rem_a, rem_b) + 1e-5;
                if (max_possible < min_req_overlap) {
                    skip_pair = true;
                    break;
                }
                let ea = anchor_indices[i];
                let eb = incoming_indices[j];
                if (ea == eb) {
                    if (ea < trigger_eid) {
                        // Already evaluated when scanning `ea` earlier in `local_a`'s prefix.
                        skip_pair = true;
                        break;
                    }
                    let fw = idf_weights[ea];
                    overlap = overlap + fw;
                    rem_a = rem_a - fw;
                    rem_b = rem_b - fw;
                    i = i + 1u;
                    j = j + 1u;
                } else if (ea < eb) {
                    rem_a = rem_a - idf_weights[ea];
                    i = i + 1u;
                } else {
                    rem_b = rem_b - idf_weights[eb];
                    j = j + 1u;
                }
            }

            if (skip_pair || overlap <= 0.0) {
                continue;
            }

            let denom = max(w_a + w_b - overlap, 1e-12);
            // Karp-Markstein FMA refinement upgrades GPU `v_rcp_f32` division to 0.5-ULP IEEE-754 RNE
            // so rational ties (e.g. 2/6 vs 1/3) break identically to CPU `fdiv`.
            let q0 = overlap / denom;
            let sim = min(q0 + (fma(-q0, denom, overlap) / denom), 1.0);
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
    }

    out_lengths[local_a] = heap_len;
}
