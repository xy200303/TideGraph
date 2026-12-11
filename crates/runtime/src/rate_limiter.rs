//! Token-bucket network bandwidth rate limiter (`governor`) preventing NIC / switch saturation.

use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use governor::clock::DefaultClock;
use governor::state::{InMemoryState, NotKeyed};
use governor::{Quota, RateLimiter};

type DirectLimiter = RateLimiter<NotKeyed, InMemoryState, DefaultClock>;

/// Granularity chunk (in bytes) used to Slice large shard transmissions into smooth token-bucket bursts.
const BURST_QUANTUM_BYTES: u32 = 64 * 1024; // 64 KiB

/// Application-layer token-bucket bandwidth shaper enforcing `max_net_bw_bps` bytes/second.
#[derive(Clone)]
pub struct TokenBucketLimiter {
    max_net_bw_bps: u64,
    limiter: Option<Arc<DirectLimiter>>,
    burst_cap: u32,
    transmitted_bytes: Arc<AtomicU64>,
}

impl TokenBucketLimiter {
    /// Construct a new limiter capped at `max_net_bw_bps` bytes/second (`0` disables throttling).
    pub fn new(max_net_bw_bps: u64) -> Self {
        if max_net_bw_bps == 0 {
            return Self {
                max_net_bw_bps: 0,
                limiter: None,
                burst_cap: u32::MAX,
                transmitted_bytes: Arc::new(AtomicU64::new(0)),
            };
        }

        // Clamp rate into u32 range (up to ~4 GiB/s per limiter instance; higher rates run unthrottled).
        let rate_u32 = max_net_bw_bps.clamp(1024, u32::MAX as u64) as u32;
        let burst_u32 = rate_u32.max(BURST_QUANTUM_BYTES);
        let maybe_limiter = NonZeroU32::new(rate_u32).and_then(|nz_rate| {
            NonZeroU32::new(burst_u32).map(|nz_burst| {
                let quota = Quota::per_second(nz_rate).allow_burst(nz_burst);
                Arc::new(RateLimiter::direct(quota))
            })
        });

        Self {
            max_net_bw_bps,
            limiter: maybe_limiter,
            burst_cap: burst_u32,
            transmitted_bytes: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Configured maximum bandwidth ceiling in bytes per second (`0` = unlimited).
    #[inline]
    pub fn max_net_bw_bps(&self) -> u64 {
        self.max_net_bw_bps
    }

    /// Total cumulative bytes passed through this limiter.
    #[inline]
    pub fn total_transmitted_bytes(&self) -> u64 {
        self.transmitted_bytes.load(Ordering::Relaxed)
    }

    /// Asynchronously pace `num_bytes` according to the configured token-bucket bandwidth limit.
    pub async fn throttle_bytes_async(&self, num_bytes: usize) {
        if num_bytes == 0 {
            return;
        }
        if let Some(lim) = &self.limiter {
            let mut remaining = num_bytes;
            let max_step = (self.burst_cap as usize)
                .min(BURST_QUANTUM_BYTES as usize)
                .max(1);
            while remaining > 0 {
                let step = remaining.min(max_step) as u32;
                if let Some(nz) = NonZeroU32::new(step) {
                    let _ = lim.until_n_ready(nz).await;
                }
                remaining -= step as usize;
            }
        }
        self.transmitted_bytes
            .fetch_add(num_bytes as u64, Ordering::Relaxed);
    }

    /// Synchronously pace `num_bytes` (for blocking background prefetch threads).
    pub fn throttle_bytes_blocking(&self, num_bytes: usize) {
        if num_bytes == 0 {
            return;
        }
        if self.limiter.is_some() {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                // `block_in_place` panics on a current-thread runtime, which is exactly what a
                // background prefetch thread spawned inside `#[tokio::main(flavor = "current_thread")]`
                // would hit. Only take that path on a multi-thread runtime.
                if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread {
                    tokio::task::block_in_place(|| {
                        handle.block_on(self.throttle_bytes_async(num_bytes));
                    });
                    return;
                }
            }
            if let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
            {
                rt.block_on(self.throttle_bytes_async(num_bytes));
                return;
            }
        }
        self.transmitted_bytes
            .fetch_add(num_bytes as u64, Ordering::Relaxed);
    }
}
