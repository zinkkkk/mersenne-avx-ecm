//! D4 Experimental Partitioned Correlation (Frequency-Domain Delay Line) Middle-Product Engine.
//!
//! Splits a long filter `u_hat` of length `n_u` into `J = ceil(n_u / B)` partitions of power-of-two
//! length `B = 2^{part_log2}` with transform length `Lp = 2 * B = 2^{part_depth}`, executing
//! prime-wave-major across `W <= 8` primes with an in-memory frequency-domain delay line of `J`
//! segments per wave prime.
//!
//! Each sequence half-block of length `B` is reduced mod `q_j` and forward-FFT'd ONCE per prime
//! across all `S` consecutive output blocks in a group.

use crate::stage2::eds_bgs::flint_ffi::{
    AlignedF64Buf, FlintPrimeFft, inv_mod_u64, mul_mod_u64, normalize_flint_coeff,
};
use crate::stage2::eds_bgs::mod_arith::MpSpec;
use crate::stage2::eds_bgs::poly_conv::{
    ConvProfileStats, FlintCrtSharedCtx, PackedWindowView, Split25Wts, eds_profile_enabled,
    finalize_crt_elem, reduce_slice_to_f64, reduce_window_to_f64, uses_fast_50bit_fold,
};
use crate::work_pool::WorkPool;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

struct SyncMutPtr<T>(*mut T);
impl<T> Clone for SyncMutPtr<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SyncMutPtr<T> {}
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}
impl<T> SyncMutPtr<T> {
    #[inline(always)]
    fn as_ptr(&self) -> *mut T {
        self.0
    }
}

#[inline]
fn elapsed_ns(t0: Option<Instant>) -> u64 {
    t0.map_or(0, |t| t.elapsed().as_nanos() as u64)
}

#[repr(align(64))]
#[derive(Default)]
struct PartCrtScratch {
    tile_t: Vec<u64>,
    acc: Vec<u128>,
    wide: Vec<u64>,
    folded: Vec<u64>,
    q_term: Vec<u64>,
    val_out: Vec<u64>,
    p_acc: Vec<u64>,
    p_tmp: Vec<u64>,
    p_prod: Vec<u64>,
}

impl PartCrtScratch {
    fn ensure(&mut self, w: usize, tile_len: usize) {
        let wp = w.next_multiple_of(8);
        let w2p = (2 * w).next_multiple_of(8);
        let tp = tile_len.next_multiple_of(8);
        if self.tile_t.len() < tp {
            self.tile_t.resize(tp, 0);
        }
        if self.acc.len() < wp {
            self.acc.resize(wp, 0);
        }
        if self.wide.len() < w2p {
            self.wide.resize(w2p, 0);
        }
        if self.folded.len() < wp {
            self.folded.resize(wp, 0);
        }
        if self.q_term.len() < wp {
            self.q_term.resize(wp, 0);
        }
        if self.val_out.len() < wp {
            self.val_out.resize(wp, 0);
        }
        if self.p_acc.len() < wp {
            self.p_acc.resize(wp, 0);
        }
        if self.p_tmp.len() < wp {
            self.p_tmp.resize(wp, 0);
        }
        if self.p_prod.len() < w2p {
            self.p_prod.resize(w2p, 0);
        }
    }
}

#[derive(Default)]
struct PartProfileAtomics {
    calls: AtomicU64,
    blocks: AtomicU64,
    outputs: AtomicU64,
    fft_ops: AtomicU64,
    filter_fft_recomputes: AtomicU64,
    reduce_pack_cpu_ns: AtomicU64,
    filter_fft_cpu_ns: AtomicU64,
    seq_fft_cpu_ns: AtomicU64,
    point_mul_cpu_ns: AtomicU64,
    ifft_cpu_ns: AtomicU64,
    extract_transpose_cpu_ns: AtomicU64,
    crt_recon_cpu_ns: AtomicU64,
    block_prod_cpu_ns: AtomicU64,
    worker_alloc_cpu_ns: AtomicU64,
    pass1_wall_ns: AtomicU64,
    pass2_wall_ns: AtomicU64,
    peak_buf_bytes: AtomicU64,
    filter_reductions: AtomicU64,
    seq_reductions: AtomicU64,
    fallback_prime_reductions: AtomicU64,
    copied_bytes: AtomicU64,
    zeroed_bytes: AtomicU64,
    reduce_arith_cpu_ns: AtomicU64,
    reduce_zero_copy_cpu_ns: AtomicU64,
}

impl PartProfileAtomics {
    fn record_buf_bytes(&self, bytes: u64) {
        let mut cur = self.peak_buf_bytes.load(Ordering::Relaxed);
        while bytes > cur {
            match self.peak_buf_bytes.compare_exchange_weak(
                cur,
                bytes,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    fn snapshot(&self, lp_len: usize, k_crt: usize, wave_w: usize, workers: usize) -> ConvProfileStats {
        let s = |a: &AtomicU64| (a.load(Ordering::Relaxed) as f64) * 1e-9;
        ConvProfileStats {
            calls: self.calls.load(Ordering::Relaxed),
            blocks: self.blocks.load(Ordering::Relaxed),
            outputs: self.outputs.load(Ordering::Relaxed),
            fft_ops: self.fft_ops.load(Ordering::Relaxed),
            filter_fft_recomputes: self.filter_fft_recomputes.load(Ordering::Relaxed),
            l_len: lp_len,
            k_crt,
            wave_w,
            workers,
            major_buf_bytes: self.peak_buf_bytes.load(Ordering::Relaxed),
            reduce_pack_cpu_sec: s(&self.reduce_pack_cpu_ns),
            filter_fft_cpu_sec: s(&self.filter_fft_cpu_ns),
            seq_fft_cpu_sec: s(&self.seq_fft_cpu_ns),
            point_mul_cpu_sec: s(&self.point_mul_cpu_ns),
            ifft_cpu_sec: s(&self.ifft_cpu_ns),
            extract_transpose_cpu_sec: s(&self.extract_transpose_cpu_ns),
            crt_recon_cpu_sec: s(&self.crt_recon_cpu_ns),
            block_prod_cpu_sec: s(&self.block_prod_cpu_ns),
            worker_alloc_cpu_sec: s(&self.worker_alloc_cpu_ns),
            pass1_wall_sec: s(&self.pass1_wall_ns),
            pass2_wall_sec: s(&self.pass2_wall_ns),
            filter_unique_elems: 0,
            seq_unique_elems: 0,
            filter_reductions: self.filter_reductions.load(Ordering::Relaxed),
            seq_reductions: self.seq_reductions.load(Ordering::Relaxed),
            overlap_reused_elems: 0,
            fallback_prime_reductions: self.fallback_prime_reductions.load(Ordering::Relaxed),
            zeroed_bytes: self.zeroed_bytes.load(Ordering::Relaxed),
            copied_bytes: self.copied_bytes.load(Ordering::Relaxed),
            reduce_arith_cpu_sec: s(&self.reduce_arith_cpu_ns),
            reduce_zero_copy_cpu_sec: s(&self.reduce_zero_copy_cpu_ns),
        }
    }
}

#[derive(Default)]
struct PartitionedScratch {
    /// `[wave_w * j_parts]` filter partition spectra of length `lp_len`.
    h_bufs: Vec<AlignedF64Buf>,
    /// `[wave_w * j_parts]` circular frequency-domain delay line of length `lp_len`.
    x_ring: Vec<AlignedF64Buf>,
    /// `[wave_w]` output inverse-FFT buffers of length `lp_len`.
    r_bufs: Vec<AlignedF64Buf>,
    /// `[wave_w]` previous reduced sequence half-blocks of length `part_b`.
    prev_half: Vec<Vec<f64>>,
    acc_limbs: Vec<u64>,
    acc_q_est: Vec<f64>,
    crt_workers: Vec<PartCrtScratch>,
    pool: Option<WorkPool>,
}

pub struct PartitionedMiddleProduct {
    shared: Arc<FlintCrtSharedCtx>,
    u_hat_packed: Arc<Vec<u64>>,
    n_u: usize,
    part_b: usize,
    part_depth: usize,
    lp_len: usize,
    j_parts: usize,
    workers: usize,
    wave_cap: usize,
    filter_limb_wts: Vec<Vec<u64>>,
    filter_split25_wts: Vec<Split25Wts>,
    scratch: std::sync::Mutex<PartitionedScratch>,
    prof: Arc<PartProfileAtomics>,
}

impl PartitionedMiddleProduct {
    /// Build a partitioned correlation engine with partition block size `B = 2^{part_log2}`
    /// (`part_log2 >= 7`, transform length `Lp = 2 * B = 2^{part_log2 + 1}`).
    pub fn build(
        shared: Arc<FlintCrtSharedCtx>,
        spec: &MpSpec,
        u_hat_packed: Arc<Vec<u64>>,
        n_u: usize,
        part_log2: usize,
        workers: usize,
        wave_cap: usize,
    ) -> Result<Self, String> {
        let w = spec.limbs;
        assert_eq!(u_hat_packed.len(), n_u * w);
        let part_log2 = part_log2.max(7);
        let part_depth = part_log2 + 1;
        if part_depth > shared.max_depth {
            return Err(format!(
                "Partitioned part_depth={part_depth} exceeds FlintCrtSharedCtx max_depth={}",
                shared.max_depth
            ));
        }
        let part_b = 1usize << part_log2;
        let lp_len = part_b << 1;
        let j_parts = n_u.div_ceil(part_b).max(1);

        let k_crt = shared.primes.len();
        let lp_u64 = lp_len as u64;
        let mut filter_limb_wts = Vec::with_capacity(k_crt);
        let mut filter_split25_wts = Vec::with_capacity(k_crt);
        for j in 0..k_crt {
            let qj = shared.primes[j];
            let l_inv = if part_depth <= shared.fft_cache_depth {
                shared.ffts[j].l_inv_at(part_depth)
            } else {
                inv_mod_u64(lp_u64 % qj, qj)
                    .ok_or_else(|| format!("Failed to invert 2^{part_depth} mod {qj}"))?
            };
            let sc = mul_mod_u64(l_inv, shared.w_inv_crt[j], qj);
            filter_limb_wts.push(
                shared.limb_wts[j]
                    .iter()
                    .map(|&wt| mul_mod_u64(wt, sc, qj))
                    .collect(),
            );
            filter_split25_wts.push(Split25Wts::new_scaled(w, qj, sc));
        }

        Ok(Self {
            shared,
            u_hat_packed,
            n_u,
            part_b,
            part_depth,
            lp_len,
            j_parts,
            workers: workers.max(1),
            wave_cap: wave_cap.clamp(1, 8),
            filter_limb_wts,
            filter_split25_wts,
            scratch: std::sync::Mutex::new(PartitionedScratch::default()),
            prof: Arc::new(PartProfileAtomics::default()),
        })
    }

    pub fn part_b(&self) -> usize {
        self.part_b
    }

    pub fn lp_len(&self) -> usize {
        self.lp_len
    }

    pub fn j_parts(&self) -> usize {
        self.j_parts
    }

    pub fn fft_count(&self) -> u64 {
        self.prof.fft_ops.load(Ordering::Relaxed)
    }

    pub fn profile_stats(&self) -> ConvProfileStats {
        let k_crt = self.shared.primes.len();
        let wave_w = self.workers.clamp(1, self.wave_cap).min(k_crt);
        self.prof
            .snapshot(self.lp_len, k_crt, wave_w, self.workers)
    }

    pub fn middle_product_blocks_view(
        &self,
        spec: &MpSpec,
        r_view: PackedWindowView<'_>,
        total_out: usize,
        y_out: &mut [u64],
    ) -> Result<(), String> {
        let _ = self.execute_partitioned(spec, r_view, total_out, Some(y_out))?;
        Ok(())
    }

    pub fn middle_product_block_product_view(
        &self,
        spec: &MpSpec,
        r_view: PackedWindowView<'_>,
        total_out: usize,
    ) -> Result<Vec<u64>, String> {
        self.execute_partitioned(spec, r_view, total_out, None)
    }

    fn execute_partitioned(
        &self,
        spec: &MpSpec,
        r_view: PackedWindowView<'_>,
        total_out: usize,
        mut y_out: Option<&mut [u64]>,
    ) -> Result<Vec<u64>, String> {
        let w = spec.limbs;
        let n_r = r_view.len_elems();
        if let Some(ref y) = y_out {
            assert!(y.len() >= total_out * w);
        }
        if total_out == 0 {
            return Ok(spec.one());
        }

        let prof_en = eds_profile_enabled();
        let k_crt = self.shared.primes.len();
        let wave_w = self.workers.clamp(1, self.wave_cap).min(k_crt);
        let num_waves = k_crt.div_ceil(wave_w);
        let part_b = self.part_b;
        let lp_len = self.lp_len;
        let j_parts = self.j_parts;
        let num_blocks = total_out.div_ceil(part_b);
        let acc_w = w + 1;
        let max_blk_out = total_out.min(part_b);
        const TILE: usize = 64;
        const TILE_RED: usize = 512;

        self.prof.calls.fetch_add(1, Ordering::Relaxed);
        self.prof.blocks.fetch_add(num_blocks as u64, Ordering::Relaxed);
        self.prof.outputs.fetch_add(total_out as u64, Ordering::Relaxed);

        let ta = prof_en.then(Instant::now);
        let mut scratch = {
            let mut guard = self.scratch.lock().unwrap();
            std::mem::take(&mut *guard)
        };
        let req_part_bufs = wave_w * j_parts;
        while scratch.h_bufs.len() < req_part_bufs {
            let idx = scratch.h_bufs.len();
            scratch
                .h_bufs
                .push(AlignedF64Buf::zeroed_staggered(lp_len, ((2 * idx) % 32) * 160));
        }
        while scratch.x_ring.len() < req_part_bufs {
            let idx = scratch.x_ring.len();
            scratch
                .x_ring
                .push(AlignedF64Buf::zeroed_staggered(lp_len, ((2 * idx + 1) % 32) * 160));
        }
        while scratch.r_bufs.len() < wave_w {
            let idx = scratch.r_bufs.len();
            scratch
                .r_bufs
                .push(AlignedF64Buf::zeroed_staggered(lp_len, ((idx + 11) % 32) * 160));
            scratch.prev_half.push(vec![0.0f64; part_b]);
        }
        if num_waves > 1 {
            if scratch.acc_limbs.len() < total_out * acc_w {
                scratch.acc_limbs.resize(total_out * acc_w, 0);
            }
            if scratch.acc_q_est.len() < total_out {
                scratch.acc_q_est.resize(total_out, 0.0);
            }
        }
        let max_out_threads = self.workers.min(max_blk_out.div_ceil(TILE).max(1));
        while scratch.crt_workers.len() < max_out_threads {
            scratch.crt_workers.push(PartCrtScratch::default());
        }
        for cw in &mut scratch.crt_workers[..max_out_threads] {
            cw.ensure(w, TILE * wave_w);
        }
        if self.workers > 1 && scratch.pool.is_none() {
            scratch.pool = Some(WorkPool::new(self.workers, 2000));
        }
        if prof_en {
            self.prof
                .worker_alloc_cpu_ns
                .fetch_add(elapsed_ns(ta), Ordering::Relaxed);
            let buf_bytes = ((2 * req_part_bufs + wave_w) * lp_len * 8
                + wave_w * part_b * 8
                + if num_waves > 1 {
                    total_out * (acc_w * 8 + 8)
                } else {
                    0
                }) as u64;
            self.prof.record_buf_bytes(buf_bytes);
        }

        let mut total_acc = spec.one();
        let mut g_tmp = vec![0_u64; w];
        let mut g_prod = vec![0_u64; 2 * w];

        for w_idx in 0..num_waves {
            let wave_start = w_idx * wave_w;
            let wave_len = (k_crt - wave_start).min(wave_w);
            let is_first = w_idx == 0;
            let is_last = w_idx + 1 == num_waves;

            let t_wave_setup = prof_en.then(Instant::now);

            // Step A: Lease/build `wave_len` FFT contexts at `part_depth` ONCE for the wave.
            let transient_ffts: Vec<FlintPrimeFft> = if self.part_depth <= self.shared.fft_cache_depth {
                Vec::new()
            } else if wave_len == 1 || self.workers <= 1 {
                let ta_c = prof_en.then(Instant::now);
                let out: Vec<FlintPrimeFft> = (0..wave_len)
                    .map(|t| {
                        let qj = self.shared.primes[wave_start + t];
                        FlintPrimeFft::new(qj, self.part_depth)
                            .expect("valid pre-checked 50-bit NTT prime")
                    })
                    .collect();
                if prof_en {
                    self.prof
                        .worker_alloc_cpu_ns
                        .fetch_add(elapsed_ns(ta_c), Ordering::Relaxed);
                }
                out
            } else {
                let mut slots: Vec<Option<FlintPrimeFft>> = (0..wave_len).map(|_| None).collect();
                let pool = scratch.pool.as_ref().expect("WorkPool initialized");
                let slots_ptr = SyncMutPtr(slots.as_mut_ptr());
                pool.scope_workers(wave_len, &|tid, _| {
                    let ta_c = prof_en.then(Instant::now);
                    let qj = self.shared.primes[wave_start + tid];
                    let ctx = FlintPrimeFft::new(qj, self.part_depth)
                        .expect("valid pre-checked 50-bit NTT prime");
                    unsafe {
                        *slots_ptr.as_ptr().add(tid) = Some(ctx);
                    }
                    if prof_en {
                        self.prof
                            .worker_alloc_cpu_ns
                            .fetch_add(elapsed_ns(ta_c), Ordering::Relaxed);
                    }
                });
                slots.into_iter().map(|x| x.unwrap()).collect()
            };
            let wave_ffts: &[FlintPrimeFft] = if transient_ffts.is_empty() {
                &self.shared.ffts[wave_start..wave_start + wave_len]
            } else {
                &transient_ffts[..]
            };

            // Step B: Reduce and transform all `j_parts` filter partitions for `0..wave_len` ONCE.
            // Partition `p` places `u[k_lo..k_hi]` forward into `h_buf[dst_off..part_b]` where
            // `m_lo = p * part_b`, `m_hi = min((p+1)*part_b, n_u)`, `k_lo = n_u - m_hi`, `k_hi = n_u - m_lo`,
            // `dst_off = part_b - (m_hi - m_lo)`.
            self.prof
                .fft_ops
                .fetch_add((wave_len * j_parts) as u64, Ordering::Relaxed);
            self.prof
                .filter_fft_recomputes
                .fetch_add((wave_len * j_parts) as u64, Ordering::Relaxed);
            {
                let h_ptr = SyncMutPtr(scratch.h_bufs.as_mut_ptr());
                let u_hat_ref = &self.u_hat_packed;
                for p in 0..j_parts {
                    let m_lo = p * part_b;
                    let m_hi = ((p + 1) * part_b).min(self.n_u);
                    let cnt_p = m_hi - m_lo;
                    let k_lo = self.n_u - m_hi;
                    let dst_off = part_b - cnt_p;

                    // Wave-tiled C3 reduction of `u_hat[k_lo .. k_lo + cnt_p]` into `h_buf[t*j_parts + p][dst_off..part_b]`.
                    let red_threads = self.workers.min(cnt_p.div_ceil(TILE_RED).max(1));
                    let chunk = cnt_p.div_ceil(red_threads).next_multiple_of(8);
                    let run_part_red = |start: usize, end: usize| {
                        let tr = prof_en.then(Instant::now);
                        let mut i0 = start;
                        while i0 < end {
                            let c = (end - i0).min(TILE_RED);
                            let src = &u_hat_ref[(k_lo + i0) * w..(k_lo + i0 + c) * w];
                            for t in 0..wave_len {
                                let j = wave_start + t;
                                let hb = unsafe { &mut *h_ptr.as_ptr().add(t * j_parts + p) };
                                reduce_slice_to_f64(
                                    &mut hb.as_mut_slice()[dst_off + i0..dst_off + i0 + c],
                                    src,
                                    w,
                                    &self.filter_limb_wts[j],
                                    &self.filter_split25_wts[j],
                                    self.shared.primes[j],
                                    self.shared.r_neg_50[j],
                                    self.shared.r2_mod_q[j],
                                );
                            }
                            i0 += c;
                        }
                        if prof_en {
                            let ns = elapsed_ns(tr);
                            self.prof.reduce_pack_cpu_ns.fetch_add(ns, Ordering::Relaxed);
                            self.prof.reduce_arith_cpu_ns.fetch_add(ns, Ordering::Relaxed);
                        }
                    };
                    if red_threads <= 1 {
                        run_part_red(0, cnt_p);
                    } else {
                        let pool = scratch.pool.as_ref().expect("WorkPool initialized");
                        pool.scope_workers(red_threads, &|tid, _| {
                            let start = (tid * chunk).min(cnt_p);
                            let end = (start + chunk).min(cnt_p);
                            if start < end {
                                run_part_red(start, end);
                            }
                        });
                    }
                    if prof_en {
                        self.prof
                            .filter_reductions
                            .fetch_add((wave_len * cnt_p) as u64, Ordering::Relaxed);
                    }
                }

                // Parallel forward FFT + reduce_spectrum_half across all `wave_len` primes (each handles `j_parts`).
                let run_h_ffts = |t: usize| {
                    let fft = &wave_ffts[t];
                    for p in 0..j_parts {
                        let m_lo = p * part_b;
                        let m_hi = ((p + 1) * part_b).min(self.n_u);
                        let cnt_p = m_hi - m_lo;
                        let dst_off = part_b - cnt_p;
                        let hb = unsafe { &mut *h_ptr.as_ptr().add(t * j_parts + p) };
                        if dst_off > 0 {
                            let tz = prof_en.then(Instant::now);
                            hb.as_mut_slice()[..dst_off].fill(0.0);
                            if prof_en {
                                let ns = elapsed_ns(tz);
                                self.prof.reduce_pack_cpu_ns.fetch_add(ns, Ordering::Relaxed);
                                self.prof.reduce_zero_copy_cpu_ns.fetch_add(ns, Ordering::Relaxed);
                                self.prof.zeroed_bytes.fetch_add((dst_off * 8) as u64, Ordering::Relaxed);
                            }
                        }
                        let tff = prof_en.then(Instant::now);
                        fft.fft_forward_at(self.part_depth, hb, part_b, lp_len);
                        fft.reduce_spectrum_half_at(self.part_depth, hb, lp_len);
                        if prof_en {
                            self.prof
                                .filter_fft_cpu_ns
                                .fetch_add(elapsed_ns(tff), Ordering::Relaxed);
                        }
                    }
                };
                if wave_len == 1 || self.workers <= 1 {
                    for t in 0..wave_len {
                        run_h_ffts(t);
                    }
                } else {
                    let pool = scratch.pool.as_ref().expect("WorkPool initialized");
                    pool.scope_workers(wave_len, &|tid, _| {
                        run_h_ffts(tid);
                    });
                }
            }

            // Step C: Reduce initial half-block `half_0` into `prev_half[0..wave_len]`.
            {
                let avail0 = n_r.min(part_b);
                let ph_ptr = SyncMutPtr(scratch.prev_half.as_mut_ptr());
                if avail0 > 0 {
                    let h0_view = r_view.subrange(0, avail0);
                    let red_threads = self.workers.min(avail0.div_ceil(TILE_RED).max(1));
                    let chunk = avail0.div_ceil(red_threads).next_multiple_of(8);
                    let run_h0 = |start: usize, end: usize| {
                        let tr = prof_en.then(Instant::now);
                        let mut i0 = start;
                        while i0 < end {
                            let c = (end - i0).min(TILE_RED);
                            let tv = h0_view.subrange(i0, c);
                            for t in 0..wave_len {
                                let j = wave_start + t;
                                let ph = unsafe { &mut *ph_ptr.as_ptr().add(t) };
                                reduce_window_to_f64(
                                    &mut ph[i0..i0 + c],
                                    tv,
                                    &self.shared.limb_wts[j],
                                    &self.shared.split25_wts[j],
                                    self.shared.primes[j],
                                    self.shared.r_neg_50[j],
                                    self.shared.r2_mod_q[j],
                                );
                            }
                            i0 += c;
                        }
                        if prof_en {
                            let ns = elapsed_ns(tr);
                            self.prof.reduce_pack_cpu_ns.fetch_add(ns, Ordering::Relaxed);
                            self.prof.reduce_arith_cpu_ns.fetch_add(ns, Ordering::Relaxed);
                        }
                    };
                    if red_threads <= 1 {
                        run_h0(0, avail0);
                    } else {
                        let pool = scratch.pool.as_ref().expect("WorkPool initialized");
                        pool.scope_workers(red_threads, &|tid, _| {
                            let start = (tid * chunk).min(avail0);
                            let end = (start + chunk).min(avail0);
                            if start < end {
                                run_h0(start, end);
                            }
                        });
                    }
                    if prof_en {
                        self.prof
                            .seq_reductions
                            .fetch_add((wave_len * avail0) as u64, Ordering::Relaxed);
                    }
                }
                if avail0 < part_b {
                    for ph in scratch.prev_half.iter_mut().take(wave_len) {
                        ph[avail0..part_b].fill(0.0);
                    }
                }
            }

            // Helper closure to build sequence segment `q` (`[half_q, half_{q+1}]`) into `x_ring[t*j_parts + q%j_parts]`.
            let build_x_segment = |q: usize,
                                   x_ring: &mut [AlignedF64Buf],
                                   prev_half: &mut [Vec<f64>],
                                   pool_opt: Option<&WorkPool>| {
                let slot = q % j_parts;
                let half_next_base = (q + 1) * part_b;
                let avail_next = n_r.saturating_sub(half_next_base).min(part_b);
                let x_ptr = SyncMutPtr(x_ring.as_mut_ptr());
                let ph_ptr = SyncMutPtr(prev_half.as_mut_ptr());

                if avail_next > 0 {
                    let next_view = r_view.subrange(half_next_base, avail_next);
                    let red_threads = self.workers.min(avail_next.div_ceil(TILE_RED).max(1));
                    let chunk = avail_next.div_ceil(red_threads).next_multiple_of(8);
                    let run_red = |start: usize, end: usize| {
                        let tr = prof_en.then(Instant::now);
                        let mut i0 = start;
                        while i0 < end {
                            let c = (end - i0).min(TILE_RED);
                            let tv = next_view.subrange(i0, c);
                            for t in 0..wave_len {
                                let j = wave_start + t;
                                let xb = unsafe { &mut *x_ptr.as_ptr().add(t * j_parts + slot) };
                                reduce_window_to_f64(
                                    &mut xb.as_mut_slice()[part_b + i0..part_b + i0 + c],
                                    tv,
                                    &self.shared.limb_wts[j],
                                    &self.shared.split25_wts[j],
                                    self.shared.primes[j],
                                    self.shared.r_neg_50[j],
                                    self.shared.r2_mod_q[j],
                                );
                            }
                            i0 += c;
                        }
                        if prof_en {
                            let ns = elapsed_ns(tr);
                            self.prof.reduce_pack_cpu_ns.fetch_add(ns, Ordering::Relaxed);
                            self.prof.reduce_arith_cpu_ns.fetch_add(ns, Ordering::Relaxed);
                        }
                    };
                    if red_threads <= 1 {
                        run_red(0, avail_next);
                    } else {
                        let pool = pool_opt.expect("WorkPool initialized");
                        pool.scope_workers(red_threads, &|tid, _| {
                            let start = (tid * chunk).min(avail_next);
                            let end = (start + chunk).min(avail_next);
                            if start < end {
                                run_red(start, end);
                            }
                        });
                    }
                    if prof_en {
                        self.prof
                            .seq_reductions
                            .fetch_add((wave_len * avail_next) as u64, Ordering::Relaxed);
                        for t in 0..wave_len {
                            if !uses_fast_50bit_fold(w, self.shared.r_neg_50[wave_start + t]) {
                                self.prof
                                    .fallback_prime_reductions
                                    .fetch_add(avail_next as u64, Ordering::Relaxed);
                            }
                        }
                    }
                }

                self.prof.fft_ops.fetch_add(wave_len as u64, Ordering::Relaxed);
                let run_seg_fft = |t: usize| {
                    let xb = unsafe { &mut *x_ptr.as_ptr().add(t * j_parts + slot) };
                    let ph = unsafe { &mut *ph_ptr.as_ptr().add(t) };
                    let tc = prof_en.then(Instant::now);
                    {
                        let xs = xb.as_mut_slice();
                        xs[..part_b].copy_from_slice(&ph[..part_b]);
                        if avail_next < part_b {
                            xs[part_b + avail_next..lp_len].fill(0.0);
                        }
                        ph[..part_b].copy_from_slice(&xs[part_b..lp_len]);
                    }
                    if prof_en {
                        let ns = elapsed_ns(tc);
                        self.prof.reduce_pack_cpu_ns.fetch_add(ns, Ordering::Relaxed);
                        self.prof.reduce_zero_copy_cpu_ns.fetch_add(ns, Ordering::Relaxed);
                        self.prof
                            .copied_bytes
                            .fetch_add((2 * part_b * 8) as u64, Ordering::Relaxed);
                    }
                    let tsf = prof_en.then(Instant::now);
                    wave_ffts[t].fft_forward_at(self.part_depth, xb, (part_b + avail_next).max(1), lp_len);
                    if prof_en {
                        self.prof
                            .seq_fft_cpu_ns
                            .fetch_add(elapsed_ns(tsf), Ordering::Relaxed);
                    }
                };
                if wave_len == 1 || self.workers <= 1 {
                    for t in 0..wave_len {
                        run_seg_fft(t);
                    }
                } else {
                    let pool = pool_opt.expect("WorkPool initialized");
                    pool.scope_workers(wave_len, &|tid, _| {
                        run_seg_fft(tid);
                    });
                }
            };

            // Pre-fill initial `j_parts - 1` delay-line segments `q = 0..j_parts - 1`.
            for q in 0..(j_parts - 1) {
                build_x_segment(
                    q,
                    &mut scratch.x_ring,
                    &mut scratch.prev_half,
                    scratch.pool.as_ref(),
                );
            }
            if prof_en {
                self.prof
                    .pass1_wall_ns
                    .fetch_add(elapsed_ns(t_wave_setup), Ordering::Relaxed);
            }

            // Step D: Stream all `num_blocks` consecutive output blocks through the delay line!
            for b in 0..num_blocks {
                let out_base = b * part_b;
                let out_cnt = (total_out - out_base).min(part_b);

                let t_p1 = prof_en.then(Instant::now);
                // 1. Ingest new segment `q_new = b + j_parts - 1` into circular delay line.
                build_x_segment(
                    b + j_parts - 1,
                    &mut scratch.x_ring,
                    &mut scratch.prev_half,
                    scratch.pool.as_ref(),
                );

                // 2. Pointwise MAC across `j_parts` partitions + inverse FFT per wave prime.
                self.prof.fft_ops.fetch_add(wave_len as u64, Ordering::Relaxed);
                {
                    let r_ptr = SyncMutPtr(scratch.r_bufs.as_mut_ptr());
                    let h_ref = &scratch.h_bufs[..];
                    let x_ref = &scratch.x_ring[..];
                    let run_mac_ifft = |t: usize| {
                        let r_buf = unsafe { &mut *r_ptr.as_ptr().add(t) };
                        let mut h_list: Vec<&AlignedF64Buf> = Vec::with_capacity(j_parts);
                        let mut x_list: Vec<&AlignedF64Buf> = Vec::with_capacity(j_parts);
                        for p in 0..j_parts {
                            h_list.push(&h_ref[t * j_parts + p]);
                            x_list.push(&x_ref[t * j_parts + ((b + p) % j_parts)]);
                        }
                        let tpm = prof_en.then(Instant::now);
                        wave_ffts[t].point_mac_list_at(self.part_depth, r_buf, &h_list, &x_list);
                        let pm_ns = elapsed_ns(tpm);

                        let tif = prof_en.then(Instant::now);
                        wave_ffts[t].fft_inverse_at(self.part_depth, r_buf, lp_len);
                        let ifft_ns = elapsed_ns(tif);

                        if prof_en {
                            self.prof.point_mul_cpu_ns.fetch_add(pm_ns, Ordering::Relaxed);
                            self.prof.ifft_cpu_ns.fetch_add(ifft_ns, Ordering::Relaxed);
                        }
                    };
                    if wave_len == 1 || self.workers <= 1 {
                        for t in 0..wave_len {
                            run_mac_ifft(t);
                        }
                    } else {
                        let pool = scratch.pool.as_ref().expect("WorkPool initialized");
                        pool.scope_workers(wave_len, &|tid, _| {
                            run_mac_ifft(tid);
                        });
                    }
                }
                if prof_en {
                    self.prof
                        .pass1_wall_ns
                        .fetch_add(elapsed_ns(t_p1), Ordering::Relaxed);
                }

                // 3. Pass 2 Wave Additive CRT directly from `r_bufs[0..wave_len]` at `out_offset = part_b - 1`!
                let t_p2 = prof_en.then(Instant::now);
                let out_offset = part_b - 1;
                let r_bufs_ref = &scratch.r_bufs[..wave_len];
                let out_threads = self.workers.min(out_cnt.div_ceil(TILE).max(1));

                let run_crt_slice = |my_base: usize,
                                     cnt: usize,
                                     acc_l_slice: &mut [u64],
                                     acc_q_slice: &mut [f64],
                                     mut ch_y: Option<&mut [u64]>,
                                     cw: &mut PartCrtScratch| {
                    let mut tr_ns = 0u64;
                    let mut crt_ns = 0u64;
                    let mut bp_ns = 0u64;

                    if w == 26 && wave_len <= 8 {
                        let mut tile_t = [0_u64; TILE * 8];
                        let mut wide = [0_u64; 52];
                        let mut folded = [0_u64; 26];
                        let mut q_term = [0_u64; 26];
                        let mut val_out = [0_u64; 26];
                        let mut p_acc = [0_u64; 26];
                        p_acc[0] = 1;
                        let mut p_tmp = [0_u64; 26];
                        let mut p_prod = [0_u64; 52];

                        let mut off = 0usize;
                        while off < cnt {
                            let t_len = (cnt - off).min(TILE);
                            let g_start = my_base + off;
                            let tt = prof_en.then(Instant::now);
                            for t in 0..wave_len {
                                let qj = self.shared.primes[wave_start + t];
                                let src = &r_bufs_ref[t].as_slice()
                                    [out_offset + g_start..out_offset + g_start + t_len];
                                for (s, &v) in src.iter().enumerate() {
                                    tile_t[s * wave_len + t] = normalize_flint_coeff(v, qj);
                                }
                            }
                            tr_ns += elapsed_ns(tt);

                            let tc = prof_en.then(Instant::now);
                            for s in 0..t_len {
                                let local_idx = off + s;
                                let u_row = &tile_t[s * wave_len..(s + 1) * wave_len];
                                let mut dq_est = if is_first { 0.0 } else { acc_q_slice[local_idx] };
                                let mut acc26 = [0_u128; 26];
                                for (t, &uj) in u_row.iter().enumerate() {
                                    let j = wave_start + t;
                                    dq_est += (uj as f64) * self.shared.inv_q_f64[j];
                                    if uj == 0 {
                                        continue;
                                    }
                                    let uj128 = uj as u128;
                                    let qh: &[u64; 26] = self.shared.q_hat_mod_mp
                                        [j * 26..(j + 1) * 26]
                                        .try_into()
                                        .unwrap();
                                    for i in 0..26 {
                                        acc26[i] += uj128 * (qh[i] as u128);
                                    }
                                }
                                if !is_last {
                                    let dst = &mut acc_l_slice[local_idx * 27..(local_idx + 1) * 27];
                                    let mut carry = 0u128;
                                    if is_first {
                                        for i in 0..26 {
                                            let v = acc26[i] + carry;
                                            dst[i] = v as u64;
                                            carry = v >> 64;
                                        }
                                        dst[26] = carry as u64;
                                    } else {
                                        for i in 0..26 {
                                            let v = (dst[i] as u128) + acc26[i] + carry;
                                            dst[i] = v as u64;
                                            carry = v >> 64;
                                        }
                                        dst[26] = ((dst[26] as u128) + carry) as u64;
                                    }
                                    acc_q_slice[local_idx] = dq_est;
                                } else {
                                    wide[27..52].fill(0);
                                    let mut carry = 0u128;
                                    if is_first {
                                        for i in 0..26 {
                                            let v = acc26[i] + carry;
                                            wide[i] = v as u64;
                                            carry = v >> 64;
                                        }
                                        wide[26] = carry as u64;
                                    } else {
                                        let src = &acc_l_slice[local_idx * 27..(local_idx + 1) * 27];
                                        for i in 0..26 {
                                            let v = (src[i] as u128) + acc26[i] + carry;
                                            wide[i] = v as u64;
                                            carry = v >> 64;
                                        }
                                        wide[26] = ((src[26] as u128) + carry) as u64;
                                    }
                                    if let Some(ref mut ch) = ch_y {
                                        finalize_crt_elem(
                                            spec,
                                            &self.shared,
                                            &wide,
                                            dq_est,
                                            &mut folded,
                                            &mut q_term,
                                            &mut ch[local_idx * 26..(local_idx + 1) * 26],
                                        );
                                    } else {
                                        finalize_crt_elem(
                                            spec,
                                            &self.shared,
                                            &wide,
                                            dq_est,
                                            &mut folded,
                                            &mut q_term,
                                            &mut val_out,
                                        );
                                        let tbp = prof_en.then(Instant::now);
                                        spec.mul_mod_scratch(
                                            &p_acc,
                                            &val_out,
                                            &mut p_tmp,
                                            &mut p_prod,
                                        );
                                        p_acc = p_tmp;
                                        bp_ns += elapsed_ns(tbp);
                                    }
                                }
                            }
                            crt_ns += elapsed_ns(tc);
                            off += t_len;
                        }
                        cw.p_acc[..26].copy_from_slice(&p_acc);
                    } else {
                        cw.p_acc[..w].fill(0);
                        cw.p_acc[0] = 1;
                        let mut off = 0usize;
                        while off < cnt {
                            let t_len = (cnt - off).min(TILE);
                            let g_start = my_base + off;
                            let tt = prof_en.then(Instant::now);
                            for t in 0..wave_len {
                                let qj = self.shared.primes[wave_start + t];
                                let src = &r_bufs_ref[t].as_slice()
                                    [out_offset + g_start..out_offset + g_start + t_len];
                                for (s, &v) in src.iter().enumerate() {
                                    cw.tile_t[s * wave_len + t] = normalize_flint_coeff(v, qj);
                                }
                            }
                            tr_ns += elapsed_ns(tt);

                            let tc = prof_en.then(Instant::now);
                            for s in 0..t_len {
                                let local_idx = off + s;
                                let u_row = &cw.tile_t[s * wave_len..(s + 1) * wave_len];
                                let mut dq_est = if is_first { 0.0 } else { acc_q_slice[local_idx] };
                                cw.acc[..w].fill(0);
                                for (t, &uj) in u_row.iter().enumerate() {
                                    let j = wave_start + t;
                                    dq_est += (uj as f64) * self.shared.inv_q_f64[j];
                                    if uj == 0 {
                                        continue;
                                    }
                                    let uj128 = uj as u128;
                                    let qh = &self.shared.q_hat_mod_mp[j * w..(j + 1) * w];
                                    for i in 0..w {
                                        cw.acc[i] += uj128 * (qh[i] as u128);
                                    }
                                }
                                if !is_last {
                                    let dst =
                                        &mut acc_l_slice[local_idx * acc_w..(local_idx + 1) * acc_w];
                                    let mut carry = 0u128;
                                    if is_first {
                                        for i in 0..w {
                                            let v = cw.acc[i] + carry;
                                            dst[i] = v as u64;
                                            carry = v >> 64;
                                        }
                                        dst[w] = carry as u64;
                                    } else {
                                        for i in 0..w {
                                            let v = (dst[i] as u128) + cw.acc[i] + carry;
                                            dst[i] = v as u64;
                                            carry = v >> 64;
                                        }
                                        dst[w] = ((dst[w] as u128) + carry) as u64;
                                    }
                                    acc_q_slice[local_idx] = dq_est;
                                } else {
                                    cw.wide[w + 1..2 * w].fill(0);
                                    let mut carry = 0u128;
                                    if is_first {
                                        for i in 0..w {
                                            let v = cw.acc[i] + carry;
                                            cw.wide[i] = v as u64;
                                            carry = v >> 64;
                                        }
                                        cw.wide[w] = carry as u64;
                                    } else {
                                        let src =
                                            &acc_l_slice[local_idx * acc_w..(local_idx + 1) * acc_w];
                                        for i in 0..w {
                                            let v = (src[i] as u128) + cw.acc[i] + carry;
                                            cw.wide[i] = v as u64;
                                            carry = v >> 64;
                                        }
                                        cw.wide[w] = ((src[w] as u128) + carry) as u64;
                                    }
                                    if let Some(ref mut ch) = ch_y {
                                        finalize_crt_elem(
                                            spec,
                                            &self.shared,
                                            &cw.wide[..2 * w],
                                            dq_est,
                                            &mut cw.folded[..w],
                                            &mut cw.q_term[..w],
                                            &mut ch[local_idx * w..(local_idx + 1) * w],
                                        );
                                    } else {
                                        finalize_crt_elem(
                                            spec,
                                            &self.shared,
                                            &cw.wide[..2 * w],
                                            dq_est,
                                            &mut cw.folded[..w],
                                            &mut cw.q_term[..w],
                                            &mut cw.val_out[..w],
                                        );
                                        let tbp = prof_en.then(Instant::now);
                                        spec.mul_mod_scratch(
                                            &cw.p_acc[..w],
                                            &cw.val_out[..w],
                                            &mut cw.p_tmp[..w],
                                            &mut cw.p_prod[..2 * w],
                                        );
                                        cw.p_acc[..w].copy_from_slice(&cw.p_tmp[..w]);
                                        bp_ns += elapsed_ns(tbp);
                                    }
                                }
                            }
                            crt_ns += elapsed_ns(tc);
                            off += t_len;
                        }
                    }

                    if prof_en {
                        self.prof
                            .extract_transpose_cpu_ns
                            .fetch_add(tr_ns, Ordering::Relaxed);
                        self.prof
                            .crt_recon_cpu_ns
                            .fetch_add(crt_ns.saturating_sub(bp_ns), Ordering::Relaxed);
                        self.prof.block_prod_cpu_ns.fetch_add(bp_ns, Ordering::Relaxed);
                    }
                };

                let (acc_l_active, acc_q_active) = if num_waves > 1 {
                    (
                        &mut scratch.acc_limbs[out_base * acc_w..(out_base + out_cnt) * acc_w],
                        &mut scratch.acc_q_est[out_base..out_base + out_cnt],
                    )
                } else {
                    (&mut [][..], &mut [][..])
                };
                let mut blk_y_opt = if is_last {
                    y_out
                        .as_deref_mut()
                        .map(|y| &mut y[out_base * w..(out_base + out_cnt) * w])
                } else {
                    None
                };

                if out_threads <= 1 {
                    run_crt_slice(
                        0,
                        out_cnt,
                        acc_l_active,
                        acc_q_active,
                        blk_y_opt.as_deref_mut(),
                        &mut scratch.crt_workers[0],
                    );
                    if is_last && y_out.is_none() {
                        let tbp = prof_en.then(Instant::now);
                        spec.mul_mod_scratch(
                            &total_acc,
                            &scratch.crt_workers[0].p_acc[..w],
                            &mut g_tmp,
                            &mut g_prod,
                        );
                        total_acc.copy_from_slice(&g_tmp);
                        if prof_en {
                            self.prof
                                .block_prod_cpu_ns
                                .fetch_add(elapsed_ns(tbp), Ordering::Relaxed);
                        }
                    }
                } else {
                    let out_chunk = out_cnt.div_ceil(out_threads);
                    let pool = scratch.pool.as_ref().expect("WorkPool initialized");
                    let cw_ptr = SyncMutPtr(scratch.crt_workers.as_mut_ptr());
                    let has_acc = !acc_l_active.is_empty();
                    let l_ptr = SyncMutPtr(acc_l_active.as_mut_ptr());
                    let q_ptr = SyncMutPtr(acc_q_active.as_mut_ptr());
                    let y_ptr_opt = blk_y_opt.map(|y| SyncMutPtr(y.as_mut_ptr()));
                    pool.scope_workers(out_threads, &|tid, _| {
                        let my_base = tid * out_chunk;
                        let cw = unsafe { &mut *cw_ptr.as_ptr().add(tid) };
                        if my_base >= out_cnt {
                            cw.p_acc[..w].fill(0);
                            cw.p_acc[0] = 1;
                            return;
                        }
                        let cnt = (out_cnt - my_base).min(out_chunk);
                        let l_ch = if has_acc {
                            unsafe {
                                std::slice::from_raw_parts_mut(
                                    l_ptr.as_ptr().add(my_base * acc_w),
                                    cnt * acc_w,
                                )
                            }
                        } else {
                            &mut [][..]
                        };
                        let q_ch = if has_acc {
                            unsafe {
                                std::slice::from_raw_parts_mut(q_ptr.as_ptr().add(my_base), cnt)
                            }
                        } else {
                            &mut [][..]
                        };
                        let ch_y = y_ptr_opt.map(|yp| unsafe {
                            std::slice::from_raw_parts_mut(yp.as_ptr().add(my_base * w), cnt * w)
                        });
                        run_crt_slice(my_base, cnt, l_ch, q_ch, ch_y, cw);
                    });
                    if is_last && y_out.is_none() {
                        let tbp = prof_en.then(Instant::now);
                        for cw in &scratch.crt_workers[..out_threads] {
                            spec.mul_mod_scratch(
                                &total_acc,
                                &cw.p_acc[..w],
                                &mut g_tmp,
                                &mut g_prod,
                            );
                            total_acc.copy_from_slice(&g_tmp);
                        }
                        if prof_en {
                            self.prof
                                .block_prod_cpu_ns
                                .fetch_add(elapsed_ns(tbp), Ordering::Relaxed);
                        }
                    }
                }
                if prof_en {
                    self.prof
                        .pass2_wall_ns
                        .fetch_add(elapsed_ns(t_p2), Ordering::Relaxed);
                }
            }
        }

        {
            let mut guard = self.scratch.lock().unwrap();
            *guard = scratch;
        }
        Ok(total_acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::mod_pos;
    use crate::stage2::eds_bgs::poly_conv::{
        FlintStreamedMiddleProduct, PackedRingWindow, StreamedEngineOpts,
    };
    use rug::Integer;

    fn schoolbook_middle_product(
        spec: &MpSpec,
        u_hat: &[u64],
        r_window: &[u64],
        n_u: usize,
        total_out: usize,
    ) -> Vec<u64> {
        let w = spec.limbs;
        let u_ints: Vec<Integer> = (0..n_u)
            .map(|k| spec.to_integer(&u_hat[k * w..(k + 1) * w]))
            .collect();
        let n_r = total_out + n_u - 1;
        let r_ints: Vec<Integer> = (0..n_r)
            .map(|i| spec.to_integer(&r_window[i * w..(i + 1) * w]))
            .collect();
        let mut out = vec![0_u64; total_out * w];
        for i in 0..total_out {
            let mut acc = Integer::from(0);
            for k in 0..n_u {
                acc += &u_ints[k] * &r_ints[i + (n_u - 1 - k)];
            }
            let r = mod_pos(&acc, &spec.m_full);
            let limbs = spec.from_integer(&r);
            out[i * w..(i + 1) * w].copy_from_slice(&limbs);
        }
        out
    }

    #[test]
    fn d4_partitioned_matches_schoolbook_across_boundaries_and_adversarial() {
        let spec = MpSpec::new(1619);
        let w = spec.limbs;
        let max_elem = spec.from_integer(&(&spec.m_full - Integer::from(1)));

        // part_log2 = 7 -> B = 128, Lp = 256.
        // Test:
        //  - exact multiple n_u = 256 (J = 2)
        //  - partial partition n_u = 257 (J = 3, final part = 1)
        //  - partial partition n_u = 643 (J = 6, > 4 terms so mid-loop reduction triggers!)
        //  - adversarial M_p - 1 and zero entries at boundaries
        //  - wrapped circular PackedRingWindow + partial tail total_out
        for &(n_u, part_log2, total_out, adversarial) in &[
            (256usize, 7usize, 300usize, false),
            (257, 7, 400, false),
            (643, 7, 520, false),
            (319, 7, 130, true),
            (128, 7, 1, false),
        ] {
            let n_r = total_out + n_u - 1;
            let mut u_hat = vec![0_u64; n_u * w];
            let mut r_full = vec![0_u64; n_r * w];
            let mut rng = 0xd400_1234_5678_9abcu64 ^ (n_u as u64);
            for (idx, c) in u_hat.chunks_exact_mut(w).enumerate() {
                if adversarial {
                    if idx % 5 == 0 {
                        c.fill(0);
                    } else {
                        c.copy_from_slice(&max_elem);
                    }
                } else {
                    for limb in c.iter_mut() {
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                        *limb = rng;
                    }
                    c[w - 1] &= spec.top_mask;
                    spec.canonicalize_in_place(c);
                }
            }
            for (idx, c) in r_full.chunks_exact_mut(w).enumerate() {
                if adversarial {
                    if idx % 7 == 0 {
                        c.fill(0);
                    } else {
                        c.copy_from_slice(&max_elem);
                    }
                } else {
                    for limb in c.iter_mut() {
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        *limb = rng;
                    }
                    c[w - 1] &= spec.top_mask;
                    spec.canonicalize_in_place(c);
                }
            }

            let mut ring = PackedRingWindow::new(n_r, w);
            ring.advance(53 % n_r.max(1));
            let (d1, d2) = ring.mut_slices_for(0, n_r);
            let n1 = d1.len() / w;
            d1.copy_from_slice(&r_full[..n1 * w]);
            if !d2.is_empty() {
                d2.copy_from_slice(&r_full[n1 * w..n_r * w]);
            }
            let view = ring.view(0, n_r);

            let shared = Arc::new(
                FlintCrtSharedCtx::new_with_cache_depth(&spec, part_log2 + 1, 8, n_u, 0).unwrap(),
            );
            let part_eng = PartitionedMiddleProduct::build(
                shared,
                &spec,
                Arc::new(u_hat.clone()),
                n_u,
                part_log2,
                4,
                8,
            )
            .unwrap();

            let expected = schoolbook_middle_product(&spec, &u_hat, &r_full, n_u, total_out);
            let mut got = vec![0_u64; total_out * w];
            part_eng
                .middle_product_blocks_view(&spec, view, total_out, &mut got)
                .unwrap();
            assert_eq!(
                got, expected,
                "D4 partitioned mismatch n_u={n_u} B={} total_out={total_out} adv={adversarial}",
                1usize << part_log2
            );

            let got_prod = part_eng
                .middle_product_block_product_view(&spec, view, total_out)
                .unwrap();
            let mut exp_prod = spec.one();
            let mut tmp = vec![0_u64; w];
            let mut prod = vec![0_u64; 2 * w];
            for s in 0..total_out {
                spec.mul_mod_scratch(&exp_prod, &expected[s * w..(s + 1) * w], &mut tmp, &mut prod);
                exp_prod.copy_from_slice(&tmp);
            }
            assert_eq!(got_prod, exp_prod, "D4 block_product mismatch n_u={n_u}");
        }
    }

    fn proc_rss_hwm_mib() -> (f64, f64) {
        let mut rss = 0.0;
        let mut hwm = 0.0;
        if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
            for ln in s.lines() {
                if let Some(v) = ln.strip_prefix("VmRSS:") {
                    rss = v.split_whitespace().next().and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0) / 1024.0;
                } else if let Some(v) = ln.strip_prefix("VmHWM:") {
                    hwm = v.split_whitespace().next().and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0) / 1024.0;
                }
            }
        }
        (rss, hwm)
    }

    /// Head-to-head sustained-throughput benchmark at the exact M1619 deep-B2 geometry:
    /// `D = 116,396,280`, `n_u = 19,906,562`, `w = 26`, `K = 67`, `W = 8`, 8 workers.
    /// Run in release mode with:
    ///   `ECM_EDS_PROFILE=1 cargo test --release deep_l25_head_to_head_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "manual deep-B2 benchmark"]
    fn deep_l25_head_to_head_bench() {
        let spec = MpSpec::new(1619);
        let w = spec.limbs;
        let n_u = 19_906_562usize;
        let workers = 8usize;

        // Allocate `u_hat` (3.86 GiB) and `r_win` sized for max `total_out = 25,165,824` (6 * 2^22 -> 8.73 GiB).
        let max_out = 25_165_824usize;
        let max_nr = max_out + n_u - 1;
        eprintln!(
            "[deep-bench] allocating M1619 D=116.4M fixtures: u_hat={:.2} GiB, r_win={:.2} GiB...",
            (n_u * w * 8) as f64 / (1024.0 * 1024.0 * 1024.0),
            (max_nr * w * 8) as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        let mut u_hat = vec![0_u64; n_u * w];
        let mut r_win = vec![0_u64; max_nr * w];
        // Fast deterministic fill across 8 threads.
        std::thread::scope(|s| {
            let u_ch = n_u.div_ceil(workers);
            for (tid, ch) in u_hat.chunks_mut(u_ch * w).enumerate() {
                s.spawn(move || {
                    let mut rng = 0x1111_2222_3333_4444u64 ^ ((tid as u64) * 0x9e37_79b9);
                    for c in ch.chunks_exact_mut(w) {
                        for limb in c.iter_mut() {
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                            *limb = rng;
                        }
                        c[w - 1] &= spec.top_mask;
                    }
                });
            }
            let r_ch = max_nr.div_ceil(workers);
            for (tid, ch) in r_win.chunks_mut(r_ch * w).enumerate() {
                s.spawn(move || {
                    let mut rng = 0xaaaa_bbbb_cccc_ddddu64 ^ ((tid as u64) * 0xbf58_476d);
                    for c in ch.chunks_exact_mut(w) {
                        for limb in c.iter_mut() {
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            *limb = rng;
                        }
                        c[w - 1] &= spec.top_mask;
                    }
                });
            }
        });
        let u_arc = Arc::new(u_hat);
        let shared = Arc::new(
            FlintCrtSharedCtx::new_with_cache_depth_workers(&spec, 25, 20, n_u, 0, workers).unwrap(),
        );
        let (rss0, hwm0) = proc_rss_hwm_mib();
        eprintln!("[deep-bench] fixtures ready: rss={rss0:.1} MiB hwm={hwm0:.1} MiB");

        // Helper to print standardized summary line.
        let report = |label: &str, total_out: usize, dt: f64, st: &ConvProfileStats| {
            let (rss, hwm) = proc_rss_hwm_mib();
            let rate = (total_out as f64) / dt;
            let hrs_1e18 = (8_591_340_000.0 / rate) / 3600.0;
            eprintln!(
                "[deep-bench] {label:<26} out={total_out:>8} wall={dt:6.2}s rate={:7.0} out/s (1e18_conv~{hrs_1e18:5.2}h) rss={rss:7.1}MiB hwm={hwm:7.1}MiB | red={:.1}s ffft={:.1}s sfft={:.1}s pm={:.1}s ifft={:.1}s tr={:.1}s crt={:.1}s bp={:.1}s alloc={:.1}s",
                rate,
                st.reduce_pack_cpu_sec,
                st.filter_fft_cpu_sec,
                st.seq_fft_cpu_sec,
                st.point_mul_cpu_sec,
                st.ifft_cpu_sec,
                st.extract_transpose_cpu_sec,
                st.crt_recon_cpu_sec,
                st.block_prod_cpu_sec,
                st.worker_alloc_cpu_sec,
            );
        };

        // 1. D1 baseline (L=2^25, S=1, b=m_blk=13,647,871, tiled=0) — 1 full block
        let m_blk = (1usize << 25) - n_u + 1;
        {
            let eng = FlintStreamedMiddleProduct::build_with_opts(
                Arc::clone(&shared),
                &spec,
                Arc::clone(&u_arc),
                n_u,
                25,
                workers,
                StreamedEngineOpts {
                    wave_cap: 8,
                    block_out: m_blk,
                    cache_spectra: 0,
                    tiled_c3: false,
                    reduced_halo: false,
                },
            )
            .unwrap();
            let view = PackedWindowView::contiguous(&r_win, m_blk + n_u - 1, w);
            let t0 = Instant::now();
            let p = eng.middle_product_block_product_view(&spec, view, m_blk).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(&p);
            report("D1_L25_S1_notiled", m_blk, dt, &eng.profile_stats());
        }

        // 2. D2 tiled (L=2^25, S=1, b=m_blk=13,647,871, tiled=1) — 1 full block
        {
            let eng = FlintStreamedMiddleProduct::build_with_opts(
                Arc::clone(&shared),
                &spec,
                Arc::clone(&u_arc),
                n_u,
                25,
                workers,
                StreamedEngineOpts {
                    wave_cap: 8,
                    block_out: m_blk,
                    cache_spectra: 0,
                    tiled_c3: true,
                    reduced_halo: false,
                },
            )
            .unwrap();
            let view = PackedWindowView::contiguous(&r_win, m_blk + n_u - 1, w);
            let t0 = Instant::now();
            let p = eng.middle_product_block_product_view(&spec, view, m_blk).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(&p);
            report("D2_L25_S1_tiled", m_blk, dt, &eng.profile_stats());
        }

        // 3. D3 (L=2^25, S=2, b=12,582,912 -> total_out = 25,165,824, tiled=1, halo=0)
        // Exact same `total_out = 25,165,824 = 6 * 2^22 = 3 * 2^23` so we cross-check bit-for-bit vs D4!
        let ref_prod_25m;
        {
            let eng = FlintStreamedMiddleProduct::build_with_opts(
                Arc::clone(&shared),
                &spec,
                Arc::clone(&u_arc),
                n_u,
                25,
                workers,
                StreamedEngineOpts {
                    wave_cap: 8,
                    block_out: max_out / 2,
                    cache_spectra: 0,
                    tiled_c3: true,
                    reduced_halo: false,
                },
            )
            .unwrap();
            let view = PackedWindowView::contiguous(&r_win, max_out + n_u - 1, w);
            let t0 = Instant::now();
            ref_prod_25m = eng.middle_product_block_product_view(&spec, view, max_out).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            report("D3_L25_S2_b12.58M", max_out, dt, &eng.profile_stats());
        }

        // 3b. D3 + reduced_halo (L=2^25, S=2, b=12,582,912, tiled=1, halo=1)
        {
            let eng = FlintStreamedMiddleProduct::build_with_opts(
                Arc::clone(&shared),
                &spec,
                Arc::clone(&u_arc),
                n_u,
                25,
                workers,
                StreamedEngineOpts {
                    wave_cap: 8,
                    block_out: max_out / 2,
                    cache_spectra: 0,
                    tiled_c3: true,
                    reduced_halo: true,
                },
            )
            .unwrap();
            let view = PackedWindowView::contiguous(&r_win, max_out + n_u - 1, w);
            let t0 = Instant::now();
            let p = eng.middle_product_block_product_view(&spec, view, max_out).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            assert_eq!(p, ref_prod_25m, "D3 halo1 product mismatch!");
            report("D3_L25_S2_b12.58M_halo1", max_out, dt, &eng.profile_stats());
        }

        // 4. D4 (B=2^22, Lp=2^23, J=5, S=6 -> total_out = 25,165,824, W=8)
        {
            let eng = PartitionedMiddleProduct::build(
                Arc::clone(&shared),
                &spec,
                Arc::clone(&u_arc),
                n_u,
                22,
                workers,
                8,
            )
            .unwrap();
            let view = PackedWindowView::contiguous(&r_win, max_out + n_u - 1, w);
            let t0 = Instant::now();
            let p = eng.middle_product_block_product_view(&spec, view, max_out).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            assert_eq!(p, ref_prod_25m, "D4 B=2^22 product mismatch vs D3 at n_u=19.9M!");
            report("D4_B22_J5_S6_W8", max_out, dt, &eng.profile_stats());
        }

        // 5. D4 (B=2^21, Lp=2^22, J=10, S=12 -> total_out = 25,165,824, W=8)
        {
            let eng = PartitionedMiddleProduct::build(
                Arc::clone(&shared),
                &spec,
                Arc::clone(&u_arc),
                n_u,
                21,
                workers,
                8,
            )
            .unwrap();
            let view = PackedWindowView::contiguous(&r_win, max_out + n_u - 1, w);
            let t0 = Instant::now();
            let p = eng.middle_product_block_product_view(&spec, view, max_out).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            assert_eq!(p, ref_prod_25m, "D4 B=2^21 product mismatch vs D3 at n_u=19.9M!");
            report("D4_B21_J10_S12_W8", max_out, dt, &eng.profile_stats());
        }

        // 6. D4 (B=2^23, Lp=2^24, J=3, S=3 -> total_out = 25,165,824, W=4)
        {
            let eng = PartitionedMiddleProduct::build(
                Arc::clone(&shared),
                &spec,
                Arc::clone(&u_arc),
                n_u,
                23,
                workers,
                4,
            )
            .unwrap();
            let view = PackedWindowView::contiguous(&r_win, max_out + n_u - 1, w);
            let t0 = Instant::now();
            let p = eng.middle_product_block_product_view(&spec, view, max_out).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            assert_eq!(p, ref_prod_25m, "D4 B=2^23 W=4 product mismatch vs D3 at n_u=19.9M!");
            report("D4_B23_J3_S3_W4", max_out, dt, &eng.profile_stats());
        }

        // 7. D4 (B=2^23, Lp=2^24, J=3, S=2 -> total_out = 16,777,216, W=8)
        {
            let out_16m = 2 * (1usize << 23);
            let eng = PartitionedMiddleProduct::build(
                Arc::clone(&shared),
                &spec,
                Arc::clone(&u_arc),
                n_u,
                23,
                workers,
                8,
            )
            .unwrap();
            let view = PackedWindowView::contiguous(&r_win, out_16m + n_u - 1, w);
            let t0 = Instant::now();
            let p = eng.middle_product_block_product_view(&spec, view, out_16m).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            std::hint::black_box(&p);
            report("D4_B23_J3_S2_W8", out_16m, dt, &eng.profile_stats());
        }
    }

    /// Focused release micro-benchmark for D3 `L=2^25, S=2` at full `block_out = m_blk = 13,647,871`
    /// (`total_out = 27,295,742`) to test `ECM_EDS_FFT_WORKERS` and `W=8 vs W=4` + `perf stat`.
    #[test]
    #[ignore = "manual L=2^25 tuning benchmark"]
    fn d3_l25_tuning_bench() {
        let spec = MpSpec::new(1619);
        let w = spec.limbs;
        let n_u = 19_906_562usize;
        let m_blk = (1usize << 25) - n_u + 1;
        let total_out = 2 * m_blk; // 27,295,742
        let workers = 8usize;
        let wave_cap = std::env::var("ECM_EDS_TEST_WAVE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8);
        let fft_w = std::env::var("ECM_EDS_FFT_WORKERS").unwrap_or_else(|_| "auto".to_string());
        let nr = total_out + n_u - 1;
        let mut u_hat = vec![0_u64; n_u * w];
        let mut r_win = vec![0_u64; nr * w];
        std::thread::scope(|s| {
            let u_ch = n_u.div_ceil(workers);
            for (tid, ch) in u_hat.chunks_mut(u_ch * w).enumerate() {
                s.spawn(move || {
                    let mut rng = 0x1111_2222_3333_4444u64 ^ ((tid as u64) * 0x9e37_79b9);
                    for c in ch.chunks_exact_mut(w) {
                        for limb in c.iter_mut() {
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                            *limb = rng;
                        }
                        c[w - 1] &= spec.top_mask;
                    }
                });
            }
            let r_ch = nr.div_ceil(workers);
            for (tid, ch) in r_win.chunks_mut(r_ch * w).enumerate() {
                s.spawn(move || {
                    let mut rng = 0xaaaa_bbbb_cccc_ddddu64 ^ ((tid as u64) * 0xbf58_476d);
                    for c in ch.chunks_exact_mut(w) {
                        for limb in c.iter_mut() {
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            *limb = rng;
                        }
                        c[w - 1] &= spec.top_mask;
                    }
                });
            }
        });
        let u_arc = Arc::new(u_hat);
        let shared = Arc::new(
            FlintCrtSharedCtx::new_with_cache_depth_workers(&spec, 25, 20, n_u, 0, workers).unwrap(),
        );
        let eng = FlintStreamedMiddleProduct::build_with_opts(
            Arc::clone(&shared),
            &spec,
            Arc::clone(&u_arc),
            n_u,
            25,
            workers,
            StreamedEngineOpts {
                wave_cap,
                block_out: m_blk,
                cache_spectra: 0,
                tiled_c3: true,
                reduced_halo: false,
            },
        )
        .unwrap();
        let view = PackedWindowView::contiguous(&r_win, nr, w);
        let t0 = Instant::now();
        let p = eng.middle_product_block_product_view(&spec, view, total_out).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(&p);
        let st = eng.profile_stats();
        let (rss, hwm) = proc_rss_hwm_mib();
        let rate = (total_out as f64) / dt;
        let hrs_1e18 = (8_591_340_000.0 / rate) / 3600.0;
        eprintln!(
            "[d3-tune] W={wave_cap} fft_w={fft_w:<4} out={total_out} wall={dt:6.2}s rate={rate:7.0} out/s (1e18_conv~{hrs_1e18:5.2}h) rss={rss:7.1}MiB hwm={hwm:7.1}MiB | red={:.1}s ffft={:.1}s sfft={:.1}s pm={:.1}s ifft={:.1}s tr={:.1}s crt={:.1}s bp={:.1}s alloc={:.1}s",
            st.reduce_pack_cpu_sec,
            st.filter_fft_cpu_sec,
            st.seq_fft_cpu_sec,
            st.point_mul_cpu_sec,
            st.ifft_cpu_sec,
            st.extract_transpose_cpu_sec,
            st.crt_recon_cpu_sec,
            st.block_prod_cpu_sec,
            st.worker_alloc_cpu_sec,
        );
    }
}
