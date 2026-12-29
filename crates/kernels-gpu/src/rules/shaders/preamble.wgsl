fn tg_safe_div(a: f32, b: f32) -> f32 {
    if (abs(b) > 1e-30) { return a / b; }
    return 0.0;
}

fn tg_safe_mod(a: f32, b: f32) -> f32 {
    if (abs(b) > 1e-30) { return a - b * trunc(a / b); }
    return 0.0;
}

fn tg_safe_ln(x: f32) -> f32 {
    if (x > 0.0) { return log(x); }
    return -3.402823e38;
}

fn tg_i64_cmp(op: u32, a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> f32 {
    var r: bool = false;
    if (op == 0u) { r = (a_hi == b_hi) && (a_lo == b_lo); }
    else if (op == 1u) { r = (a_hi != b_hi) || (a_lo != b_lo); }
    else if (op == 2u) { r = (a_hi < b_hi) || ((a_hi == b_hi) && (a_lo < b_lo)); }
    else if (op == 3u) { r = (a_hi < b_hi) || ((a_hi == b_hi) && (a_lo <= b_lo)); }
    else if (op == 4u) { r = (a_hi > b_hi) || ((a_hi == b_hi) && (a_lo > b_lo)); }
    else { r = (a_hi > b_hi) || ((a_hi == b_hi) && (a_lo >= b_lo)); }
    return select(0.0, 1.0, r);
}

fn tg_i64_sub_f32(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> f32 {
    if ((a_hi > b_hi) || ((a_hi == b_hi) && (a_lo >= b_lo))) {
        let borrow: u32 = select(0u, 1u, a_lo < b_lo);
        let lo_diff: u32 = a_lo - b_lo;
        let hi_diff: u32 = (a_hi - b_hi) - borrow;
        return f32(hi_diff) * 4294967296.0 + f32(lo_diff);
    } else {
        let borrow: u32 = select(0u, 1u, b_lo < a_lo);
        let lo_diff: u32 = b_lo - a_lo;
        let hi_diff: u32 = (b_hi - a_hi) - borrow;
        return -(f32(hi_diff) * 4294967296.0 + f32(lo_diff));
    }
}

fn tg_i64_to_f32(lo: u32, hi: u32) -> f32 {
    let raw_hi = hi ^ 0x80000000u;
    if ((raw_hi & 0x80000000u) != 0u) {
        // Take the magnitude before rounding. For -1 the separate signed
        // high word and low word would round to -2^32 and +2^32.
        let low = (~lo) + 1u;
        let high = (~raw_hi) + select(0u, 1u, low == 0u);
        return -(f32(high) * 4294967296.0 + f32(low));
    }
    return f32(raw_hi) * 4294967296.0 + f32(lo);
}

fn tg_haversine_km(lat1_d: f32, lon1_d: f32, lat2_d: f32, lon2_d: f32) -> f32 {
    let rad = 0.01745329252;
    let dlat = (lat2_d - lat1_d) * rad;
    let dlon = (lon2_d - lon1_d) * rad;
    let s1 = sin(0.5 * dlat);
    let s2 = sin(0.5 * dlon);
    let a = clamp(s1 * s1 + cos(lat1_d * rad) * cos(lat2_d * rad) * s2 * s2, 0.0, 1.0);
    return 12742.0176 * asin(sqrt(a));
}
