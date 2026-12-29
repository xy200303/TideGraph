//! 2D workgroup dispatch helpers and degree-split cooperative workgroup threshold.

/// Degree threshold above which a vertex is routed to a 64-thread cooperative workgroup.
pub const HUB_DEGREE_THRESHOLD: u32 = 64;

/// Compute `(dispatch_x, dispatch_y)` respecting WebGPU's `65535` per-dimension workgroup limit.
#[inline]
pub(crate) fn dispatch_threads_2d(total_threads: usize, wg_size: u32) -> (u32, u32) {
    let total_wgs = (total_threads.div_ceil(wg_size as usize)) as u32;
    if total_wgs <= 65_535 {
        (total_wgs.max(1), 1)
    } else {
        (65_535, total_wgs.div_ceil(65_535))
    }
}

/// Compute `(dispatch_x, dispatch_y)` when launching 1 workgroup per item (e.g. per super-hub).
#[inline]
pub(crate) fn dispatch_workgroups_2d(total_wgs: u32) -> (u32, u32) {
    if total_wgs <= 65_535 {
        (total_wgs.max(1), 1)
    } else {
        (65_535, total_wgs.div_ceil(65_535))
    }
}
