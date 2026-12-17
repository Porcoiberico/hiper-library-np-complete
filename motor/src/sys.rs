use std::ffi::c_void;

/// Ancla el hilo actual al núcleo lógico `core_id` (política First-Touch y caché L1/L2).
/// Devuelve `true` si el sistema operativo confirmó el cambio.
#[cfg(target_os = "windows")]
pub fn pin_thread_to_core(core_id: usize) -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
    }

    let bits = usize::BITS as usize;
    if core_id >= bits {
        return false;
    }
    let mask = 1usize << core_id;
    unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) != 0 }
}

#[cfg(target_os = "linux")]
pub fn pin_thread_to_core(core_id: usize) -> bool {
    #[repr(C)]
    struct CpuSet([u64; 16]); // 1024 bits

    unsafe extern "C" {
        fn pthread_self() -> usize;
        fn pthread_setaffinity_np(thread: usize, cpusetsize: usize, cpuset: *const CpuSet) -> i32;
    }

    if core_id >= 1024 {
        return false;
    }
    let mut set = CpuSet([0u64; 16]);
    set.0[core_id / 64] |= 1u64 << (core_id % 64);
    unsafe {
        pthread_setaffinity_np(pthread_self(), std::mem::size_of::<CpuSet>(), &set) == 0
    }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
pub fn pin_thread_to_core(_core_id: usize) -> bool {
    let _ = std::ptr::null::<c_void>();
    false
}

/// Consulta la memoria RAM física disponible actualmente en bytes.
#[cfg(target_os = "windows")]
pub fn available_ram_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };

    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok != 0 {
        Some(status.ull_avail_phys)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
pub fn available_ram_bytes() -> Option<u64> {
    let _ = std::ptr::null::<c_void>();
    let content = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
pub fn available_ram_bytes() -> Option<u64> {
    None
}

/// Plan de hilos y población calculado según la RAM física disponible.
#[derive(Clone, Copy, Debug)]
pub struct MemoryPlan {
    pub num_workers: usize,
    pub population_size: usize,
    pub estimated_bytes: u64,
    pub budget_bytes: u64,
}

/// Calcula dinámicamente cuántos trabajadores y qué tamaño de población caben en RAM
/// sin provocar intercambio a disco (swapping).
pub fn plan_resources(
    max_workers: usize,
    desired_pop: usize,
    shared_bytes: u64,
    bytes_per_worker: u64,
    bytes_per_individual: u64,
    safety_ratio: f64,
    explicit_budget_bytes: Option<u64>,
) -> MemoryPlan {
    let detected = available_ram_bytes().unwrap_or(8 * 1024 * 1024 * 1024);
    let raw_budget = explicit_budget_bytes.unwrap_or(detected);
    let ratio = safety_ratio.clamp(0.10, 0.95);
    let budget_bytes = ((raw_budget as f64) * ratio) as u64;

    let max_workers = max_workers.max(1);
    let desired_pop = desired_pop.max(2);

    let usable = budget_bytes.saturating_sub(shared_bytes);
    let mut workers = if bytes_per_worker == 0 {
        max_workers
    } else {
        (usable / bytes_per_worker).clamp(1, max_workers as u64) as usize
    };

    let mut pop = desired_pop;
    loop {
        let est = shared_bytes
            .saturating_add((workers as u64).saturating_mul(bytes_per_worker))
            .saturating_add((pop as u64).saturating_mul(bytes_per_individual));
        if est <= budget_bytes || (workers == 1 && pop <= 2) {
            return MemoryPlan {
                num_workers: workers,
                population_size: pop,
                estimated_bytes: est,
                budget_bytes,
            };
        }
        if pop > (workers * 2).max(2) {
            pop -= 1;
        } else if workers > 1 {
            workers -= 1;
        } else {
            pop = pop.saturating_sub(1).max(2);
        }
    }
}
