//! Buffer payloads, excluding opaque driver allocations. Count a shared GPU
//! against both the device policy and the same physical pool as host arrays.
use super::{FrontierParams, GpuCsrHandle, SpmvParams};
use std::sync::Arc;
use tg_core::{
    Error, Headroom, Reservation, Resident,
    Resource::{Device, Host},
    ResourceBudget, Result, process_budget,
};
use tg_kernels_gpu::wgpu::WgpuSharedContext;

const SLOT: u32 = 0;
// Local TG policy for an unconfigured process, never an estimate of free VRAM.
// A worker with its own budget must configure Device(0) explicitly.
const DEFAULT_DEVICE_LIMIT_BYTES: usize = 256 << 20;

fn unsupported(op: &str, reason: String) -> Error {
    Error::BackendUnsupported {
        backend: "wgpu".into(),
        algorithm: op.into(),
        reason,
    }
}

pub(crate) use tg_core::workspace::staging::column as staging;

fn bytes(words: usize) -> Result<usize> {
    words
        .checked_mul(4)
        .ok_or_else(|| unsupported("buffer", "payload size overflow".into()))
}

fn reserve(
    budget: &Arc<ResourceBudget>,
    op: &str,
    device_bytes: usize,
    host_bytes: usize,
) -> Result<Reservation> {
    budget
        .reserve_measured(
            &[(Device(SLOT), device_bytes), (Host, host_bytes)],
            Headroom::measure_host,
        )
        .map_err(|e| match e {
            Error::BudgetExceeded {
                resource: Device(_),
                ..
            } => unsupported(op, e.to_string()),
            _ => e,
        })
}

/// Temporary host columns built for a device upload. No resident charge
/// survives the host-to-device copy.
pub(crate) fn upload_staging(words: usize) -> Result<Reservation> {
    process_budget().reserve_measured(&[(Host, bytes(words)?)], Headroom::measure_host)
}

/// Bound each binding before the driver sees it, including the one-word
/// placeholders used for absent columns on unweighted partitions.
pub(crate) fn symmetric(ctx: &WgpuSharedContext, words: &[usize]) -> Result<Reservation> {
    let limits = ctx.device.limits();
    let limit = limits
        .max_buffer_size
        .min(u64::from(limits.max_storage_buffer_binding_size));
    let mut total = 0usize;
    for &count in words {
        let n = bytes(count.max(1))?;
        if n as u64 > limit {
            return Err(unsupported(
                "symmetric shard",
                "column exceeds device binding limit".into(),
            ));
        }
        total = total
            .checked_add(n)
            .ok_or_else(|| unsupported("symmetric shard", "allocation overflow".into()))?;
    }
    let budget = process_budget();
    budget.register_device_limit(SLOT, DEFAULT_DEVICE_LIMIT_BYTES)?;
    reserve(
        budget,
        "symmetric shard",
        total,
        if ctx.shared_memory { total } else { 0 },
    )
}

/// The distributed driver reserves the returned host column. The two
/// device buffers overlap until readback. Shared adapters use host RAM too.
pub(crate) fn shard_wcc(
    ctx: &WgpuSharedContext,
    slots: usize,
    uniform_bytes: usize,
) -> Result<Reservation> {
    let limit = ctx.device.limits();
    let column = bytes(slots)?;
    if column as u64
        > limit
            .max_buffer_size
            .min(u64::from(limit.max_storage_buffer_binding_size))
    {
        return Err(unsupported(
            "wcc_forest",
            "partition parent column exceeds binding".into(),
        ));
    }
    let device = column
        .checked_mul(2)
        .and_then(|n| n.checked_add(uniform_bytes))
        .ok_or_else(|| unsupported("wcc_forest", "device size overflow".into()))?;
    let budget = process_budget();
    budget.register_device_limit(SLOT, DEFAULT_DEVICE_LIMIT_BYTES)?;
    reserve(
        budget,
        "wcc_forest",
        device,
        if ctx.shared_memory { device } else { 0 },
    )
}

/// Each count is one storage, uniform or readback buffer in 32-bit words.
/// Only the process budget installs defaults. A caller's unknown device
/// limit must not be treated as a positive capacity estimate.
pub(crate) fn neighbor_buffers(
    ctx: &WgpuSharedContext,
    budget: &Arc<ResourceBudget>,
    op: &str,
    counts: &[usize],
    mapped: usize,
    host_words: usize,
) -> Result<Upload> {
    if Arc::ptr_eq(budget, process_budget()) {
        budget.register_device_limit(SLOT, DEFAULT_DEVICE_LIMIT_BYTES)?;
    }
    let limits = ctx.device.limits();
    let max = limits
        .max_buffer_size
        .min(u64::from(limits.max_storage_buffer_binding_size));
    let mut device = 0usize;
    for &count in counts {
        let size = bytes(count.max(1))?;
        if size as u64 > max {
            return Err(unsupported(
                op,
                format!("binding needs {size} bytes, maximum {max}"),
            ));
        }
        device = device
            .checked_add(size)
            .ok_or_else(|| unsupported(op, "device size overflow".into()))?;
    }
    let host = bytes(host_words)?
        .checked_add(if ctx.shared_memory {
            device
        } else {
            bytes(mapped)?
        })
        .ok_or_else(|| unsupported(op, "host size overflow".into()))?;
    let quota = reserve(budget, op, device, host)?;
    Ok(Upload {
        quota,
        device_bytes: device,
        retained_host_bytes: host,
    })
}

pub(crate) struct Upload {
    quota: Reservation,
    retained_host_bytes: usize,
    device_bytes: usize,
}

pub(crate) struct Cached {
    _device: Reservation,
    _host: Option<Resident>,
}

impl Upload {
    pub(super) fn check_shape(ctx: &WgpuSharedContext, nodes: usize, edges: usize) -> Result<()> {
        let limits = ctx.device.limits();
        let cap = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let largest = bytes(nodes.saturating_add(1).max(edges))?;
        if largest as u64 > cap {
            return Err(unsupported(
                "upload_csr",
                format!("largest topology binding needs {largest} bytes, limit {cap}"),
            ));
        }
        Ok(())
    }

    pub(super) fn begin(
        ctx: &WgpuSharedContext,
        budget: &Arc<ResourceBudget>,
        nodes: usize,
        edges: usize,
        out_hubs: usize,
        in_hubs: usize,
    ) -> Result<Self> {
        if Arc::ptr_eq(budget, process_budget()) {
            budget.register_device_limit(SLOT, DEFAULT_DEVICE_LIMIT_BYTES)?;
        }
        // Two row pointers, five edge columns and two hub lists. Empty
        // storage bindings still get one word. Host staging borrows both
        // edge arrays from the CSR and the source IDs from the CSC.
        let pointers = 2 * (nodes as u64 + 1);
        let device_words =
            pointers + 5 * (edges as u64).max(1) + out_hubs.max(1) as u64 + in_hubs.max(1) as u64;
        let temp_words = pointers + 2 * edges as u64 + out_hubs as u64 + in_hubs as u64;
        let bounded = |words| {
            usize::try_from(words)
                .map_err(|_| unsupported("upload_csr", "topology too large".into()))
                .and_then(bytes)
        };
        let device_bytes = bounded(device_words)?;
        let retained_host_bytes =
            bounded(nodes as u64 + if ctx.shared_memory { device_words } else { 0 })?;
        let host_bytes = retained_host_bytes
            .checked_add(bounded(temp_words)?)
            .ok_or_else(|| unsupported("upload_csr", "staging size overflow".into()))?;
        let quota = reserve(budget, "upload_csr", device_bytes, host_bytes)?;
        Ok(Self {
            quota,
            retained_host_bytes,
            device_bytes,
        })
    }

    pub(crate) fn finish(mut self) -> Result<Cached> {
        let device = self.quota.split(Device(SLOT), self.device_bytes)?;
        // into_resident returns the unused staging quota.
        let resident = if self.retained_host_bytes > 0 {
            Some(self.quota.into_resident(self.retained_host_bytes)?)
        } else {
            None
        };
        Ok(Cached {
            _device: device,
            _host: resident,
        })
    }
}

impl GpuCsrHandle {
    // One synchronous readback ends each submission. Retain the reservation
    // across every iteration and the final map_async + poll + unmap.
    fn workspace(
        &self,
        op: &str,
        device_bytes: usize,
        mapped_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<Reservation> {
        let shared = if self.ctx.shared_memory {
            device_bytes
        } else {
            mapped_bytes
        };
        let host_bytes = scratch_bytes
            .checked_add(shared)
            .ok_or_else(|| unsupported(op, "host workspace size overflow".into()))?;
        reserve(&self.host_budget, op, device_bytes, host_bytes)
    }

    pub(super) fn spmv_quota(
        &self,
        op: &str,
        personalized: bool,
        hits: bool,
    ) -> Result<Reservation> {
        let n = self.num_nodes;
        let tp = if personalized { n } else { 1 };
        let weights = if matches!(op, "pagerank" | "ppr") {
            n
        } else {
            1
        };
        let sums = 2 * super::spmv::groups(n);
        let mapped = n.max(sums);
        // Two state columns per recurrence. Both HITS recurrences share the
        // parameter block, partial sums, and a single mapped readback buffer.
        let state = if hits { 4 * n } else { 2 * n };
        let device_bytes =
            bytes(state + mapped + tp + weights + sums + size_of::<SpmvParams>() / 4)?;
        self.workspace(
            op,
            device_bytes,
            bytes(mapped)?,
            bytes(if personalized { n } else { 0 })?,
        )
    }

    pub(super) fn frontier_quota(
        &self,
        op: &str,
        vectors: usize,
        keep_params: bool,
    ) -> Result<Reservation> {
        let n = self.num_nodes;
        let params = size_of::<FrontierParams>() / 4;
        // Compute keeps a flag and its mapped copy. At readback only the
        // mapped flag remains. BFS binds fresh parameters inside each step.
        let step = bytes(vectors * n + 2 + params)?;
        let output = bytes((vectors + 1) * n + 1 + if keep_params { params } else { 0 })?;
        self.workspace(op, step.max(output), bytes(n + 1)?, bytes(2 * n)?)
    }
}

/// Disk frontier kernels retain one node column between chunks. The last
/// copy-back and an upload do not overlap. Reserve the former up front and
/// only the excess, if any, for the actual chunk through device.poll(Wait).
pub(crate) struct DiskFrontier<'a> {
    budget: &'a Arc<ResourceBudget>,
    cap: u64,
    shared: bool,
    op: &'static str,
    spare_bytes: usize,
    _workspace: Reservation,
}

impl<'a> DiskFrontier<'a> {
    pub(crate) fn begin(
        ctx: &WgpuSharedContext,
        disk: &'a tg_core::DiskGraphCatalog,
        op: &'static str,
        retained_uniform_bytes: usize,
    ) -> Result<Self> {
        let budget = disk.resource_budget();
        if Arc::ptr_eq(budget, process_budget()) {
            budget.register_device_limit(SLOT, DEFAULT_DEVICE_LIMIT_BYTES)?;
        }
        let limits = ctx.device.limits();
        let cap = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let column = bytes(disk.num_nodes)?;
        if column as u64 > cap {
            return Err(unsupported(
                op,
                format!("vertex binding needs {column} bytes, limit {cap}"),
            ));
        }
        let overflow = || unsupported(op, "disk workspace size overflow".into());
        // Vertex array, output staging, optional jump uniform and mapped change flag.
        let device = column
            .checked_mul(2)
            .and_then(|b| b.checked_add(retained_uniform_bytes + 4))
            .ok_or_else(overflow)?;
        let mapped = if ctx.shared_memory {
            device
        } else {
            column + 4
        };
        // The complete result grant covers initialization and subsequent readback.
        // During scanning the decoded chunk, read-ahead and u32 indptr coexist.
        let decoded = disk
            .single_window_bytes()?
            .checked_mul(disk.num_chunks.min(2))
            .ok_or_else(overflow)?;
        let staging = bytes(disk.chunk_nodes.min(disk.num_nodes).saturating_add(1))?;
        let host = decoded
            .checked_add(staging)
            .and_then(|v| v.checked_add(mapped))
            .ok_or_else(overflow)?;
        Ok(Self {
            budget,
            cap,
            shared: ctx.shared_memory,
            op,
            spare_bytes: column,
            _workspace: reserve(budget, op, device, host)?,
        })
    }

    pub(crate) fn admit(
        &self,
        chunk: &tg_core::CsrChunk,
        uniform_bytes: usize,
        weight_count: usize,
    ) -> Result<Option<Reservation>> {
        let pointers = bytes(chunk.indptr.len())?;
        let indices = bytes(chunk.indices.len())?;
        let weights = bytes(weight_count)?;
        if pointers.max(indices).max(weights) as u64 > self.cap {
            return Err(unsupported(
                self.op,
                format!(
                    "chunk {} exceeds binding limit {} bytes",
                    chunk.chunk_idx, self.cap
                ),
            ));
        }
        // The current flag, uniform and edge columns may reuse capacity
        // reserved for the final readback allocation.
        let step = pointers
            .checked_add(indices)
            .and_then(|v| v.checked_add(weights))
            .and_then(|v| v.checked_add(uniform_bytes + 4))
            .ok_or_else(|| unsupported(self.op, "disk upload size overflow".into()))?;
        let extra = step.saturating_sub(self.spare_bytes);
        if extra == 0 {
            return Ok(None);
        }
        reserve(
            self.budget,
            self.op,
            extra,
            if self.shared { extra } else { 0 },
        )
        .map(Some)
    }
}
