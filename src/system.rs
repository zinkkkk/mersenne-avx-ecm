//! Host topology used when choosing worker concurrency and L3 cache budgets.
use std::{fs, path::PathBuf, sync::LazyLock};

static TOPOLOGY: LazyLock<(usize, usize)> = LazyLock::new(probe);

fn probe() -> (usize, usize) {
    let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") else {
        return (0, 0);
    };
    let allowed = fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
                .map(str::to_owned)
        });
    let mut cores = std::collections::BTreeSet::new();
    let mut l3 = 0;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Ok(cpu) = name
            .to_string_lossy()
            .trim_start_matches("cpu")
            .parse::<usize>()
        else {
            continue;
        };
        if allowed.as_ref().is_some_and(|list| {
            !list.trim().split(',').any(|part| {
                let (first, last) = part.split_once('-').unwrap_or((part, part));
                first
                    .parse::<usize>()
                    .ok()
                    .zip(last.parse::<usize>().ok())
                    .is_some_and(|(first, last)| (first..=last).contains(&cpu))
            })
        }) {
            continue;
        }
        let path = entry.path();
        let number = |file: PathBuf| fs::read_to_string(file).ok()?.trim().parse::<i32>().ok();
        if let Some(pair) = number(path.join("topology/physical_package_id"))
            .zip(number(path.join("topology/core_id")))
        {
            cores.insert(pair);
        }
        if let Ok(caches) = fs::read_dir(path.join("cache")) {
            for cache in caches.flatten() {
                let dir = cache.path();
                if number(dir.join("level")) == Some(3)
                    && let Ok(size) = fs::read_to_string(dir.join("size"))
                {
                    let size = size.trim();
                    let kb = if let Some(kb) = size.strip_suffix('K') {
                        kb.parse::<usize>().unwrap_or(0)
                    } else if let Some(mb) = size.strip_suffix('M') {
                        mb.parse::<usize>().unwrap_or(0).saturating_mul(1024)
                    } else {
                        0
                    };
                    l3 = l3.max(kb);
                }
            }
        }
    }
    (l3, cores.len())
}

/// Size in KiB of the largest accessible L3 cache on Linux. Zero means unknown.
pub fn l3_cache_kb() -> usize {
    TOPOLOGY.0
}

/// Count accessible physical cores (respects Linux cgroup/taskset CPU affinity when available,
/// falling back to cross-platform `num_cpus::get_physical()` on macOS/Windows).
pub fn physical_cores() -> usize {
    let linux_cores = TOPOLOGY.1;
    if linux_cores > 0 {
        linux_cores
    } else {
        num_cpus::get_physical().max(1)
    }
}
