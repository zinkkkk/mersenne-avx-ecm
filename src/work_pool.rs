use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// 64-byte cache-line aligned wrapper preventing false sharing across worker slots.
#[repr(align(64))]
#[derive(Default)]
pub struct CacheAligned<T>(pub T);

type DispatchFn = unsafe fn(*const (), usize, usize);

struct PoolShared {
    /// Monotonically incremented (`Release` / `SeqCst`) by coordinator to publish each dispatch.
    generation: AtomicU64,
    shutdown: AtomicBool,
    func: UnsafeCell<DispatchFn>,
    ctx: AtomicPtr<()>,
    active_workers: AtomicUsize,
    remaining: AtomicUsize,
    /// Prevents concurrent re-entry by two threads on `&WorkPool`.
    in_flight: AtomicBool,
    /// Per-worker cache-aligned parked flag (`SeqCst` Dekker handshake with `thread::park`/`unpark`).
    worker_parked: Vec<CacheAligned<AtomicBool>>,
}

unsafe impl Sync for PoolShared {}

/// Persistent, lock-free scoped-barrier worker pool (`0` `Mutex`, `0` `Condvar`, `0` `Arc`).
///
/// Threads persist for the lifetime of `PolyContext` and coordinate via generation counters,
/// atomic `fetch_add` work indices, and a `SeqCst` `park`/`unpark` handshake for idle states.
pub struct WorkPool {
    num_workers: usize,
    shared: Box<PoolShared>,
    threads: Vec<JoinHandle<()>>,
    spin_iters: u32,
}

unsafe fn nop_dispatch(_ctx: *const (), _tid: usize, _nthreads: usize) {}

impl WorkPool {
    pub fn new(num_workers: usize, spin_iters: u32) -> Self {
        let num_workers = num_workers.max(1);
        let worker_parked = (0..num_workers)
            .map(|_| CacheAligned(AtomicBool::new(false)))
            .collect();

        let shared = Box::new(PoolShared {
            generation: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            func: UnsafeCell::new(nop_dispatch),
            ctx: AtomicPtr::new(std::ptr::null_mut()),
            active_workers: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            in_flight: AtomicBool::new(false),
            worker_parked,
        });

        let mut threads = Vec::with_capacity(num_workers.saturating_sub(1));
        if num_workers > 1 {
            let shared_addr = (&*shared as *const PoolShared) as usize;
            for tid in 1..num_workers {
                let handle = thread::Builder::new()
                    .name(format!("s2-worker-{tid}"))
                    .spawn(move || {
                        let shared = unsafe { &*(shared_addr as *const PoolShared) };
                        worker_loop(shared, tid, spin_iters);
                    })
                    .expect("spawn Stage-2 worker thread");
                threads.push(handle);
            }
        }

        Self {
            num_workers,
            shared,
            threads,
            spin_iters,
        }
    }

    #[inline]
    pub fn num_workers(&self) -> usize {
        self.num_workers
    }

    /// Executes `f(worker_id, num_active_workers)` across up to `self.num_workers` threads
    /// (capped by `max_workers`) without locking and waits cleanly for completion.
    pub fn scope_workers<F>(&self, max_workers: usize, f: &F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let active = max_workers.clamp(1, self.num_workers);
        if active == 1 {
            f(0, 1);
            return;
        }

        assert!(
            self.shared
                .in_flight
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok(),
            "WorkPool::scope_workers cannot be entered concurrently"
        );

        unsafe fn call_erased<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            tid: usize,
            nthreads: usize,
        ) {
            let func = unsafe { &*(ctx as *const F) };
            func(tid, nthreads);
        }

        // Write dispatch payload BEFORE publishing the new generation (`SeqCst`).
        unsafe {
            *self.shared.func.get() = call_erased::<F>;
        }
        self.shared
            .ctx
            .store((f as *const F).cast::<()>().cast_mut(), Ordering::Relaxed);
        self.shared.active_workers.store(active, Ordering::Relaxed);
        self.shared.remaining.store(active - 1, Ordering::Release);

        let next_gen = self.shared.generation.load(Ordering::Relaxed).wrapping_add(1);
        self.shared.generation.store(next_gen, Ordering::SeqCst);

        for w in 1..active {
            if self.shared.worker_parked[w].0.load(Ordering::SeqCst) {
                self.threads[w - 1].thread().unpark();
            }
        }

        // Calling thread executes worker 0 directly.
        f(0, active);

        // Adaptive lock-free barrier wait: fast spin -> brief yields -> 20us idle backoff.
        let mut spins = 0_u32;
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            if spins < self.spin_iters {
                std::hint::spin_loop();
                spins += 1;
            } else if spins < self.spin_iters + 64 {
                thread::yield_now();
                spins += 1;
            } else {
                thread::sleep(Duration::from_micros(20));
            }
        }

        self.shared.in_flight.store(false, Ordering::Release);
    }

    /// Non-blocking dynamic atomic work-sharing loop across `[0..total_items)`.
    /// Each worker pulls `grain` items via atomic `fetch_add` until exhausted.
    pub fn parallel_for_grain<F>(&self, total_items: usize, grain: usize, f: F)
    where
        F: Fn(usize, usize, usize) + Sync,
    {
        if total_items == 0 {
            return;
        }
        let grain = grain.max(1);
        let max_workers = total_items.div_ceil(grain).min(self.num_workers);
        if max_workers <= 1 {
            f(0, 0, total_items);
            return;
        }
        let cursor = CacheAligned(AtomicUsize::new(0));
        self.scope_workers(max_workers, &|tid, _| {
            loop {
                let start = cursor.0.fetch_add(grain, Ordering::Relaxed);
                if start >= total_items {
                    break;
                }
                let end = (start + grain).min(total_items);
                f(tid, start, end);
            }
        });
    }
}

fn worker_loop(shared: &PoolShared, tid: usize, spin_iters: u32) {
    let mut seen_gen = 0_u64;
    let slot = &shared.worker_parked[tid].0;
    loop {
        let mut spins = 0_u32;
        loop {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            let cur_gen = shared.generation.load(Ordering::Acquire);
            if cur_gen != seen_gen {
                seen_gen = cur_gen;
                break;
            }
            if spins < spin_iters {
                std::hint::spin_loop();
                spins += 1;
            } else {
                // SeqCst Dekker handshake guarantees no lost wakeup against `scope_workers` or `Drop`.
                slot.store(true, Ordering::SeqCst);
                if shared.shutdown.load(Ordering::SeqCst) {
                    slot.store(false, Ordering::Release);
                    return;
                }
                if shared.generation.load(Ordering::SeqCst) == seen_gen {
                    thread::park();
                }
                slot.store(false, Ordering::Release);
                spins = 0;
            }
        }

        let active = shared.active_workers.load(Ordering::Relaxed);
        if tid < active {
            let func = unsafe { *shared.func.get() };
            let ctx = shared.ctx.load(Ordering::Relaxed) as *const ();
            unsafe { func(ctx, tid, active) };
            shared.remaining.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for WorkPool {
    fn drop(&mut self) {
        if self.threads.is_empty() {
            return;
        }
        self.shared.shutdown.store(true, Ordering::SeqCst);
        for (idx, h) in self.threads.iter().enumerate() {
            if self.shared.worker_parked[idx + 1].0.load(Ordering::SeqCst) {
                h.thread().unpark();
            }
        }
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}
