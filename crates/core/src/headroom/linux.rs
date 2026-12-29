use std::path::{Component, Path};

pub(super) fn available(raw: &str) -> Option<usize> {
    bytes_from_kb(raw, "MemAvailable:")
}

fn bytes_from_kb(raw: &str, field: &str) -> Option<usize> {
    let line = raw.lines().find_map(|line| line.strip_prefix(field))?;
    let mut parts = line.split_whitespace();
    let kb = parts.next()?.parse::<usize>().ok()?;
    if parts.next() != Some("kB") {
        return None;
    }
    kb.checked_mul(1024)
}

// An unlimited soft limit needs no process status read.
pub(super) fn address_space(
    limits: &str,
    status: impl FnOnce() -> Option<String>,
) -> Option<Option<usize>> {
    let limit = limits
        .lines()
        .find_map(|line| line.strip_prefix("Max address space"))?
        .split_whitespace()
        .next()?;
    if limit == "unlimited" {
        return Some(None);
    }
    let cap = limit.parse::<usize>().ok()?;
    let used = bytes_from_kb(&status()?, "VmSize:")?;
    Some(Some(cap.saturating_sub(used)))
}

// Outer None means unreadable. Inner None means no finite limit in the visible hierarchy.
pub(super) fn container(raw: &str, mount: &Path) -> Option<Option<usize>> {
    // On hybrid hosts a mounted v1 memory controller owns the limit.
    for line in raw.lines() {
        let mut columns = line.splitn(3, ':');
        columns.next()?;
        if columns.next()?.split(',').any(|v| v == "memory") {
            let path = columns.next()?.strip_prefix('/')?;
            return hierarchy(path, &mount.join("memory"), true);
        }
    }
    if let Some(path) = raw.lines().find_map(|line| line.strip_prefix("0::/")) {
        return hierarchy(path, mount, false);
    }
    Some(None)
}

fn hierarchy(path: &str, mount: &Path, v1: bool) -> Option<Option<usize>> {
    let (maximum, usage) = if v1 {
        ("memory.limit_in_bytes", "memory.usage_in_bytes")
    } else {
        ("memory.max", "memory.current")
    };
    if Path::new(path)
        .components()
        .any(|p| !matches!(p, Component::Normal(_)))
    {
        return None;
    }
    let current = mount.join(path);
    let mut limit = None;
    for dir in current.ancestors() {
        let max = match std::fs::read_to_string(dir.join(maximum)) {
            Ok(value) => value,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound && !v1 && dir == mount => {
                std::fs::metadata(dir.join("cgroup.controllers")).ok()?;
                return Some(limit);
            }
            Err(_) => return None,
        };
        if max.trim() != "max" {
            let cap = max.trim().parse::<usize>().ok()?;
            let used = std::fs::read_to_string(dir.join(usage))
                .ok()?
                .trim()
                .parse::<usize>()
                .ok()?;
            limit = Some(cap.saturating_sub(used).min(limit.unwrap_or(usize::MAX)));
        }
        if dir == mount {
            return Some(limit);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    #[test]
    fn hybrid_cgroup_and_process_headroom() -> crate::Result<()> {
        let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
        let mount = root.join("memory");
        fs::create_dir_all(&mount)?;
        fs::write(mount.join("memory.limit_in_bytes"), "1000")?;
        fs::write(mount.join("memory.usage_in_bytes"), "800")?;
        assert_eq!(container("0::/other\n6:memory:/", &root), Some(Some(200)));
        assert_eq!(container("1:cpu:/other", &root), Some(None));
        assert_eq!(
            address_space("Max address space unlimited unlimited bytes", || None),
            Some(None)
        );
        let cap = "Max address space 4096 unlimited bytes";
        assert_eq!(
            address_space(cap, || Some("VmSize: 3 kB".into())),
            Some(Some(1024))
        );
        assert_eq!(
            address_space(cap, || Some("VmSize: 5 kB".into())),
            Some(Some(0))
        );
        assert_eq!(address_space(cap, || None), None);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn cgroup_includes_ancestors_and_missing_readings_remain_unknown() -> crate::Result<()> {
        assert_eq!(
            available("MemTotal: 500 kB\nMemAvailable: 60 kB\n"),
            Some(61440)
        );
        assert_eq!(available("MemTotal: 500 kB\n"), None);
        let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
        let tenant = root.join("tenant");
        let job = tenant.join("job");
        fs::create_dir_all(&job)?;
        fs::write(root.join("cgroup.controllers"), "memory")?;
        fs::write(tenant.join("memory.max"), "1000")?;
        fs::write(tenant.join("memory.current"), "800")?;
        fs::write(job.join("memory.max"), "600")?;
        let path = "0::/tenant/job";
        assert_eq!(container(path, &root), None);
        fs::write(job.join("memory.current"), "100")?;
        assert_eq!(container(path, &root), Some(Some(200)));
        fs::write(job.join("memory.max"), "max")?;
        assert_eq!(container(path, &root), Some(Some(200)));
        fs::write(tenant.join("memory.max"), "max")?;
        assert_eq!(container(path, &root), Some(None));
        assert_eq!(container("0::/../outside", &root), None);
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
