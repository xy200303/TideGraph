//! Synchronous observations at graph assembly, cache publication, registered
//! kernel dispatch and graph upload boundaries. Capture on the submitting
//! thread so concurrent requests cannot affect each other's reports.
use std::cell::Cell;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct ExecutionWork {
    pub kernel_calls: u64,
    pub cpu_kernel_calls: u64,
    pub full_materializations: u64,
    pub full_coo_exports: u64,
    pub full_transposes: u64,
    pub full_csc_builds: u64,
    pub backend_cache_writes: u64,
    /// Host payload passed to graph storage buffers, including dummy elements.
    /// Excludes driver padding, uniforms, scratch and device-to-device copies.
    pub gpu_upload_bytes: u64,
}

thread_local! {
    static WORK: Cell<ExecutionWork> = const { Cell::new(ExecutionWork {
        kernel_calls: 0, cpu_kernel_calls: 0, full_materializations: 0,
        full_coo_exports: 0, full_transposes: 0, full_csc_builds: 0,
        backend_cache_writes: 0, gpu_upload_bytes: 0,
    }) };
}

impl ExecutionWork {
    /// Take snapshots on the same thread, without yielding to unrelated tasks.
    /// Deltas include nested operations, never work from unrelated threads.
    pub fn current() -> Self {
        WORK.get()
    }

    pub fn since(self) -> Self {
        let end = Self::current();
        Self {
            kernel_calls: end.kernel_calls.saturating_sub(self.kernel_calls),
            cpu_kernel_calls: end.cpu_kernel_calls.saturating_sub(self.cpu_kernel_calls),
            full_materializations: end
                .full_materializations
                .saturating_sub(self.full_materializations),
            full_coo_exports: end.full_coo_exports.saturating_sub(self.full_coo_exports),
            full_transposes: end.full_transposes.saturating_sub(self.full_transposes),
            full_csc_builds: end.full_csc_builds.saturating_sub(self.full_csc_builds),
            backend_cache_writes: end
                .backend_cache_writes
                .saturating_sub(self.backend_cache_writes),
            gpu_upload_bytes: end.gpu_upload_bytes.saturating_sub(self.gpu_upload_bytes),
        }
    }

    #[inline]
    fn update(record: impl FnOnce(&mut Self)) {
        let mut work = WORK.get();
        record(&mut work);
        WORK.set(work);
    }

    #[doc(hidden)]
    pub fn enter_kernel(local_cpu: bool) {
        Self::update(|work| {
            work.kernel_calls = work.kernel_calls.saturating_add(1);
            work.cpu_kernel_calls = work.cpu_kernel_calls.saturating_add(u64::from(local_cpu));
        });
    }

    pub(crate) fn export_coo() {
        Self::update(|work| work.full_coo_exports = work.full_coo_exports.saturating_add(1));
    }

    pub(crate) fn transpose() {
        Self::update(|work| work.full_transposes = work.full_transposes.saturating_add(1));
    }

    pub(crate) fn build_csc() {
        Self::update(|work| work.full_csc_builds = work.full_csc_builds.saturating_add(1));
    }

    pub(crate) fn materialized() {
        Self::update(|work| {
            work.full_materializations = work.full_materializations.saturating_add(1)
        });
    }

    #[doc(hidden)]
    pub fn cache_published() {
        Self::update(|work| {
            work.backend_cache_writes = work.backend_cache_writes.saturating_add(1)
        });
    }

    /// Plugins submitting graph uploads on other threads report their total
    /// once on the caller thread before returning. Do not include TG uploads twice.
    pub fn record_gpu_upload(payload_bytes: usize) {
        Self::update(|work| {
            work.gpu_upload_bytes = work.gpu_upload_bytes.saturating_add(payload_bytes as u64)
        });
    }
}
