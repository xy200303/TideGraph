//! Read-only resource snapshots. A failed probe never becomes unlimited capacity.
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Headroom {
    pub physical_bytes: Option<usize>,
    pub process_bytes: Option<usize>,
    pub container_bytes: Option<usize>,
    pub scratch_bytes: Option<usize>,
    pub limits_known: bool,
}

impl Headroom {
    /// Physical memory left for the OS before applying the process and
    /// container ceilings. Independent of the budget's percentage watermark.
    pub const DEFAULT_HOST_RESERVE_BYTES: usize = 64 << 20;

    /// Planning must preserve the difference between zero and an unknown probe.
    pub fn default_host_bytes(&self) -> Option<usize> {
        self.host_bytes(Self::DEFAULT_HOST_RESERVE_BYTES)
    }

    /// Callback for measured reservations. Sample inside the budget lock on
    /// every attempt, including retries after eviction. Unknown admits no bytes.
    pub fn measure_host() -> [(crate::Resource, usize); 1] {
        [(
            crate::Resource::Host,
            Self::local(None).default_host_bytes().unwrap_or(0),
        )]
    }

    pub fn local(scratch_dir: Option<&Path>) -> Self {
        let mut info = memory();
        info.scratch_bytes = scratch_dir
            .and_then(existing_dir)
            .and_then(|p| free_space(&p));
        info
    }

    pub fn host_bytes(&self, reserve_bytes: usize) -> Option<usize> {
        if !self.limits_known {
            return None;
        }
        let available = self.physical_bytes?.saturating_sub(reserve_bytes);
        Some(
            available
                .min(self.process_bytes.unwrap_or(usize::MAX))
                .min(self.container_bytes.unwrap_or(usize::MAX)),
        )
    }
}

// A preferred cache directory may not exist yet. Only inspect its parent volume.
fn existing_dir(path: &Path) -> Option<PathBuf> {
    let absolute = std::path::absolute(path).ok()?;
    #[cfg(windows)]
    if matches!(absolute.components().next(), Some(std::path::Component::Prefix(p))
        if matches!(p.kind(),std::path::Prefix::UNC(..) | std::path::Prefix::VerbatimUNC(..)))
    {
        return None;
    }
    for p in absolute.ancestors() {
        match p.metadata() {
            Ok(m) => return m.is_dir().then(|| p.to_owned()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return None,
        }
    }
    None
}

#[cfg(windows)]
fn memory() -> Headroom {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut state = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: the buffer is initialized, writable, and has the required length.
    if unsafe { GlobalMemoryStatusEx(&mut state) } == 0 {
        return Headroom::default();
    }
    Headroom {
        physical_bytes: usize::try_from(state.ullAvailPhys).ok(),
        process_bytes: usize::try_from(state.ullAvailPageFile.min(state.ullAvailVirtual)).ok(),
        limits_known: true,
        ..Default::default()
    }
}

#[cfg(windows)]
fn free_space(path: &Path) -> Option<usize> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let mut name: Vec<u16> = path.as_os_str().encode_wide().collect();
    if name.contains(&0) {
        return None;
    }
    name.push(0);
    let mut available = 0;
    // SAFETY: a nul-terminated string and the caller's output variable remain live.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            name.as_ptr(),
            &mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        None
    } else {
        usize::try_from(available).ok()
    }
}

#[cfg(unix)]
fn free_space(path: &Path) -> Option<usize> {
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: statvfs initializes the entire output on success.
    if unsafe { libc::statvfs(name.as_ptr(), stats.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: the syscall succeeded.
    let stats = unsafe { stats.assume_init() };
    let bytes = u128::from(stats.f_bavail) * u128::from(stats.f_frsize);
    usize::try_from(bytes).ok()
}

#[cfg(any(target_os = "linux", test))]
mod linux;

#[cfg(target_os = "linux")]
fn memory() -> Headroom {
    use std::fs::read_to_string;
    let available = read_to_string("/proc/meminfo")
        .ok()
        .and_then(|raw| linux::available(&raw));
    let process = read_to_string("/proc/self/limits")
        .ok()
        .and_then(|raw| linux::address_space(&raw, || read_to_string("/proc/self/status").ok()));
    let limits = read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|raw| linux::container(&raw, Path::new("/sys/fs/cgroup")));
    Headroom {
        physical_bytes: available,
        process_bytes: process.flatten(),
        container_bytes: limits.flatten(),
        limits_known: limits.is_some() && process.is_some(),
        ..Default::default()
    }
}

#[cfg(target_os = "macos")]
fn memory() -> Headroom {
    // Cache one process-wide send right. Acquiring another right per probe
    // would leak a reference on every admission check.
    #[allow(deprecated)]
    static HOST: std::sync::LazyLock<libc::mach_port_t> =
        // SAFETY: mach_host_self takes no arguments, and returns a host port.
        std::sync::LazyLock::new(|| unsafe { libc::mach_host_self() });
    let mut stats = std::mem::MaybeUninit::<libc::vm_statistics64>::zeroed();
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: the flavor and element count match the writable vm_statistics64.
    let status = unsafe {
        libc::host_statistics64(
            *HOST,
            libc::HOST_VM_INFO64,
            stats.as_mut_ptr().cast(),
            &mut count,
        )
    };
    // Darwin returns the revision supported by the running kernel. free_count
    // is the first 32-bit word in every revision, even with a newer libc.
    if status != libc::KERN_SUCCESS || count == 0 || count > libc::HOST_VM_INFO64_COUNT {
        return Headroom::default();
    }
    // SAFETY: at least the first word was written. Read only that field.
    let pages = unsafe { (*stats.as_ptr()).free_count };
    // SAFETY: _SC_PAGESIZE is a valid sysconf selector. Negative means unknown.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    // Inactive pages can contain dirty data. Do not promise them to a loader.
    let physical_bytes = usize::try_from(size)
        .ok()
        .filter(|&bytes| bytes != 0)
        .and_then(|bytes| bytes.checked_mul(pages as usize));
    Headroom {
        physical_bytes,
        limits_known: physical_bytes.is_some(),
        ..Default::default()
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn memory() -> Headroom {
    Headroom::default()
}

#[cfg(not(any(windows, unix)))]
fn free_space(_: &Path) -> Option<usize> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "macos")]
    #[test]
    fn host_statistics_reports_free_pages_on_the_running_kernel() {
        assert!(memory().physical_bytes.is_some());
    }

    #[test]
    fn default_reserve_keeps_unknown_distinct_from_exhaustion() {
        let mut info = Headroom::default();
        assert_eq!(info.default_host_bytes(), None);
        info.limits_known = true;
        info.physical_bytes = Some(63 << 20);
        assert_eq!(info.default_host_bytes(), Some(0));
        info.physical_bytes = Some(80 << 20);
        assert_eq!(info.default_host_bytes(), Some(16 << 20));
        info.container_bytes = Some(7 << 20);
        assert_eq!(info.default_host_bytes(), Some(7 << 20));
        info.process_bytes = Some(5 << 20);
        assert_eq!(info.default_host_bytes(), Some(5 << 20));
        assert_eq!(info.host_bytes(79 << 20), Some(1 << 20));
    }

    #[test]
    fn physical_commit_and_container_caps_are_independent() {
        let mut info = Headroom {
            physical_bytes: Some(2048),
            process_bytes: Some(1200),
            container_bytes: Some(1024),
            limits_known: true,
            ..Default::default()
        };
        assert_eq!(info.host_bytes(64), Some(1024));
        assert_eq!(info.host_bytes(1200), Some(848));
        info.limits_known = false;
        assert_eq!(info.host_bytes(0), None);
    }
}
