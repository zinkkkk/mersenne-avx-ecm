//! Step-5 Middle-Product Polynomial Convolution Engine:
//! FLINT 50-bit `sd_fft` + Additive Explicit Mersenne CRT (cached and wave-streamed modes).

use crate::stage2::eds_bgs::flint_ffi::{
    AlignedF64Buf, FlintPrimeFft, generate_50bit_fft_primes, inv_mod_u64, mul_mod_u64,
    normalize_flint_coeff,
};
use crate::stage2::eds_bgs::mod_arith::MpSpec;
use crate::work_pool::WorkPool;
use fearless_simd::{Level, Simd, SimdBase, dispatch};
use rug::Integer;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

/// Optional explicit cap on concurrent large-FFT workers (`ECM_EDS_FFT_WORKERS=N`, 0 = auto).
#[inline]
pub fn eds_fft_workers_override() -> usize {
    static VAL: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        std::env::var("ECM_EDS_FFT_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
    });
    *VAL
}

/// Optimal concurrent FFT thread count for `conv_depth`.
///
/// Out-of-L3 FFTs (`conv_depth >= 24`, >=128 MiB/buffer) saturate dual-channel DRAM at ~4 threads
/// and thrash L3/DRAM row buffers at 8 threads (measured +8.7% wall speedup at `L = 2^25` on 8-core
/// Ryzen 7 5800X). Scales linearly with `(total_workers / 2)` on >8-core multi-channel workstations.
#[inline]
fn effective_fft_workers(conv_depth: usize, max_parallel: usize, total_workers: usize) -> usize {
    let base = max_parallel.min(total_workers).max(1);
    let ov = eds_fft_workers_override();
    if ov > 0 {
        return base.min(ov).max(1);
    }
    if conv_depth >= 24 && base > 4 {
        (total_workers / 2).clamp(4, base)
    } else {
        base
    }
}

/// Opt-out flag disabling P3c transposed truncated FFT selection (`ECM_EDS_NO_TRANSPOSED=1`).
#[inline]
fn eds_transposed_fft_disabled() -> bool {
    static DISABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("ECM_EDS_NO_TRANSPOSED")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false)
    });
    *DISABLED
}

/// Active transform size for transposed truncated middle products (`256`-block granularity when `depth > 8`).
#[inline]
fn transposed_trunc_len(conv_depth: usize, n_u: usize, out_cnt: usize, l_len: usize) -> usize {
    if conv_depth <= 8 {
        l_len
    } else {
        (n_u + out_cnt.max(1) - 1).next_multiple_of(256).min(l_len)
    }
}

/// Opt-out flag forcing scalar modular input reduction (`ECM_EDS_REDUCE_SCALAR=1`).
#[inline]
pub fn eds_reduce_scalar_only() -> bool {
    static SCALAR_ONLY: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("ECM_EDS_REDUCE_SCALAR")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false)
    });
    *SCALAR_ONLY
}

/// Check once at runtime whether hardware SIMD reduction is available and enabled.
#[inline]
fn use_simd_reduce() -> bool {
    static USE_SIMD: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !eds_reduce_scalar_only() && !Level::new().is_fallback());
    *USE_SIMD
}

/// Opt-in detailed EDS-BGS profiler gate (`ECM_EDS_PROFILE=1`).
#[inline]
pub fn eds_profile_enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("ECM_EDS_PROFILE")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false)
    });
    *ENABLED
}

/// Unified conservative CRT 50-bit prime count for convolution of length `n_u` modulo `M_p`.
/// Guarantees `prod(q_j) >= 2^(2p + ceil(log2(n_u)) + 8) >= 8 * n_u * M_p^2`.
#[inline]
pub fn crt_prime_count(p: usize, n_u: usize) -> usize {
    let nu_bits = (n_u.max(2).ilog2() as usize) + 1;
    (2 * p + nu_bits + 8).div_ceil(49)
}

/// Snapshot of middle-product CRT / 2D-DWT sub-phase timings (wall and summed worker CPU).
#[derive(Debug, Default, Clone)]
pub struct ConvProfileStats {
    pub calls: u64,
    pub blocks: u64,
    pub outputs: u64,
    pub fft_ops: u64,
    pub filter_fft_recomputes: u64,
    pub l_len: usize,
    pub k_crt: usize,
    pub wave_w: usize,
    pub workers: usize,
    pub major_buf_bytes: u64,
    pub reduce_pack_cpu_sec: f64,
    pub filter_fft_cpu_sec: f64,
    pub seq_fft_cpu_sec: f64,
    pub point_mul_cpu_sec: f64,
    pub ifft_cpu_sec: f64,
    pub extract_transpose_cpu_sec: f64,
    pub crt_recon_cpu_sec: f64,
    pub block_prod_cpu_sec: f64,
    pub worker_alloc_cpu_sec: f64,
    pub pass1_wall_sec: f64,
    pub pass2_wall_sec: f64,
    pub filter_unique_elems: u64,
    pub seq_unique_elems: u64,
    pub filter_reductions: u64,
    pub seq_reductions: u64,
    pub overlap_reused_elems: u64,
    pub fallback_prime_reductions: u64,
    pub zeroed_bytes: u64,
    pub copied_bytes: u64,
    pub reduce_arith_cpu_sec: f64,
    pub reduce_zero_copy_cpu_sec: f64,
}

impl ConvProfileStats {
    pub fn accumulate(&mut self, other: &Self) {
        self.calls += other.calls;
        self.blocks += other.blocks;
        self.outputs += other.outputs;
        self.fft_ops += other.fft_ops;
        self.filter_fft_recomputes += other.filter_fft_recomputes;
        self.l_len = self.l_len.max(other.l_len);
        self.k_crt = self.k_crt.max(other.k_crt);
        self.wave_w = self.wave_w.max(other.wave_w);
        self.workers = self.workers.max(other.workers);
        self.major_buf_bytes = self.major_buf_bytes.max(other.major_buf_bytes);
        self.reduce_pack_cpu_sec += other.reduce_pack_cpu_sec;
        self.filter_fft_cpu_sec += other.filter_fft_cpu_sec;
        self.seq_fft_cpu_sec += other.seq_fft_cpu_sec;
        self.point_mul_cpu_sec += other.point_mul_cpu_sec;
        self.ifft_cpu_sec += other.ifft_cpu_sec;
        self.extract_transpose_cpu_sec += other.extract_transpose_cpu_sec;
        self.crt_recon_cpu_sec += other.crt_recon_cpu_sec;
        self.block_prod_cpu_sec += other.block_prod_cpu_sec;
        self.worker_alloc_cpu_sec += other.worker_alloc_cpu_sec;
        self.pass1_wall_sec += other.pass1_wall_sec;
        self.pass2_wall_sec += other.pass2_wall_sec;
        self.filter_unique_elems += other.filter_unique_elems;
        self.seq_unique_elems += other.seq_unique_elems;
        self.filter_reductions += other.filter_reductions;
        self.seq_reductions += other.seq_reductions;
        self.overlap_reused_elems += other.overlap_reused_elems;
        self.fallback_prime_reductions += other.fallback_prime_reductions;
        self.zeroed_bytes += other.zeroed_bytes;
        self.copied_bytes += other.copied_bytes;
        self.reduce_arith_cpu_sec += other.reduce_arith_cpu_sec;
        self.reduce_zero_copy_cpu_sec += other.reduce_zero_copy_cpu_sec;
    }

    pub fn summed_worker_cpu_sec(&self) -> f64 {
        self.reduce_pack_cpu_sec
            + self.filter_fft_cpu_sec
            + self.seq_fft_cpu_sec
            + self.point_mul_cpu_sec
            + self.ifft_cpu_sec
            + self.extract_transpose_cpu_sec
            + self.crt_recon_cpu_sec
            + self.block_prod_cpu_sec
            + self.worker_alloc_cpu_sec
    }
}

#[derive(Default)]
struct ConvProfileAtomics {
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
    filter_unique_elems: AtomicU64,
    seq_unique_elems: AtomicU64,
    filter_reductions: AtomicU64,
    seq_reductions: AtomicU64,
    overlap_reused_elems: AtomicU64,
    fallback_prime_reductions: AtomicU64,
    zeroed_bytes: AtomicU64,
    copied_bytes: AtomicU64,
    reduce_arith_cpu_ns: AtomicU64,
    reduce_zero_copy_cpu_ns: AtomicU64,
}

impl ConvProfileAtomics {
    #[inline]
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

    fn snapshot(&self, l_len: usize, k_crt: usize, wave_w: usize, workers: usize) -> ConvProfileStats {
        let s = |a: &AtomicU64| (a.load(Ordering::Relaxed) as f64) * 1e-9;
        ConvProfileStats {
            calls: self.calls.load(Ordering::Relaxed),
            blocks: self.blocks.load(Ordering::Relaxed),
            outputs: self.outputs.load(Ordering::Relaxed),
            fft_ops: self.fft_ops.load(Ordering::Relaxed),
            filter_fft_recomputes: self.filter_fft_recomputes.load(Ordering::Relaxed),
            l_len,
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
            filter_unique_elems: self.filter_unique_elems.load(Ordering::Relaxed),
            seq_unique_elems: self.seq_unique_elems.load(Ordering::Relaxed),
            filter_reductions: self.filter_reductions.load(Ordering::Relaxed),
            seq_reductions: self.seq_reductions.load(Ordering::Relaxed),
            overlap_reused_elems: self.overlap_reused_elems.load(Ordering::Relaxed),
            fallback_prime_reductions: self.fallback_prime_reductions.load(Ordering::Relaxed),
            zeroed_bytes: self.zeroed_bytes.load(Ordering::Relaxed),
            copied_bytes: self.copied_bytes.load(Ordering::Relaxed),
            reduce_arith_cpu_sec: s(&self.reduce_arith_cpu_ns),
            reduce_zero_copy_cpu_sec: s(&self.reduce_zero_copy_cpu_ns),
        }
    }
}

#[inline]
fn elapsed_ns(t0: Option<Instant>) -> u64 {
    t0.map_or(0, |t| t.elapsed().as_nanos() as u64)
}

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

/// Two-slice logical view over a contiguous or circular packed `w`-limb sequence.
/// Avoids per-element modulo and eliminates multi-GiB `copy_within` overlap shifts.
#[derive(Clone, Copy)]
pub struct PackedWindowView<'a> {
    pub first: &'a [u64],
    pub second: &'a [u64],
    pub w: usize,
}

impl<'a> PackedWindowView<'a> {
    #[inline]
    pub fn contiguous(words: &'a [u64], n_elems: usize, w: usize) -> Self {
        debug_assert!(words.len() >= n_elems * w);
        Self {
            first: &words[..n_elems * w],
            second: &[],
            w,
        }
    }

    #[inline]
    pub fn len_elems(&self) -> usize {
        (self.first.len() + self.second.len())
            .checked_div(self.w)
            .unwrap_or(0)
    }

    #[inline]
    pub fn subrange(&self, elem_off: usize, elem_cnt: usize) -> Self {
        let w = self.w;
        let n1 = self.first.len() / w;
        let total = self.len_elems();
        let off = elem_off.min(total);
        let cnt = elem_cnt.min(total - off);
        if off < n1 {
            let take1 = cnt.min(n1 - off);
            let take2 = cnt - take1;
            Self {
                first: &self.first[off * w..(off + take1) * w],
                second: &self.second[..take2 * w],
                w,
            }
        } else {
            let off2 = off - n1;
            Self {
                first: &self.second[off2 * w..(off2 + cnt) * w],
                second: &[],
                w,
            }
        }
    }

    /// Materialize into a contiguous slice (zero-copy when already contiguous).
    pub fn to_contiguous_cow(&self) -> std::borrow::Cow<'a, [u64]> {
        if self.second.is_empty() {
            std::borrow::Cow::Borrowed(self.first)
        } else {
            let mut v = Vec::with_capacity(self.first.len() + self.second.len());
            v.extend_from_slice(self.first);
            v.extend_from_slice(self.second);
            std::borrow::Cow::Owned(v)
        }
    }
}

/// Circular ring buffer of packed `w`-limb elements for zero-copy overlap-save Step 5 windows.
pub struct PackedRingWindow {
    data: Vec<u64>,
    cap: usize,
    w: usize,
    head: usize,
}

impl PackedRingWindow {
    pub fn new(cap_elems: usize, w: usize) -> Self {
        let cap = cap_elems.max(1);
        Self {
            data: vec![0_u64; cap * w],
            cap,
            w,
            head: 0,
        }
    }

    #[inline]
    pub fn byte_len(&self) -> u64 {
        (self.data.len() * 8) as u64
    }

    #[inline]
    pub fn advance(&mut self, elems: usize) {
        self.head = (self.head + elems) % self.cap;
    }

    #[inline]
    pub fn view(&self, logical_off: usize, count: usize) -> PackedWindowView<'_> {
        debug_assert!(logical_off + count <= self.cap);
        let w = self.w;
        let phys_lo = (self.head + logical_off) % self.cap;
        let first_elems = count.min(self.cap - phys_lo);
        let second_elems = count - first_elems;
        PackedWindowView {
            first: &self.data[phys_lo * w..(phys_lo + first_elems) * w],
            second: &self.data[..second_elems * w],
            w,
        }
    }

    #[inline]
    pub fn mut_slices_for(&mut self, logical_off: usize, count: usize) -> (&mut [u64], &mut [u64]) {
        debug_assert!(logical_off + count <= self.cap);
        let w = self.w;
        let phys_lo = (self.head + logical_off) % self.cap;
        let first_elems = count.min(self.cap - phys_lo);
        let second_elems = count - first_elems;
        if second_elems == 0 {
            (&mut self.data[phys_lo * w..(phys_lo + first_elems) * w], &mut [])
        } else {
            let (head_part, tail_part) = self.data.split_at_mut(phys_lo * w);
            (tail_part, &mut head_part[..second_elems * w])
        }
    }
}

/// Configuration options for the unified streamed FLINT middle-product engine (D2 + D3).
#[derive(Debug, Clone, Copy)]
pub struct StreamedEngineOpts {
    pub wave_cap: usize,
    /// Per-block output count `b <= m_blk` (`0` = default `m_blk`).
    pub block_out: usize,
    /// Number of full-block filter spectra cached in RAM (`0..=k_crt`).
    pub cache_spectra: usize,
    /// Enable L2 wave-tiled C3 reduction across all primes in a wave.
    pub tiled_c3: bool,
    /// Reuse wave-local reduced overlap halos across consecutive blocks inside a multi-block group.
    pub reduced_halo: bool,
}

impl Default for StreamedEngineOpts {
    fn default() -> Self {
        Self {
            wave_cap: 8,
            block_out: 0,
            cache_spectra: 0,
            tiled_c3: true,
            reduced_halo: false,
        }
    }
}

/// Persistent per-worker scratch buffers for Pass 2 CRT reconstruction & product accumulation.
/// Cache-line aligned to eliminate false sharing across workers.
#[repr(align(64))]
#[derive(Default)]
struct CrtWorkerScratch {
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

impl CrtWorkerScratch {
    fn ensure(&mut self, w: usize, tile_len: usize) {
        let w_pad = w.next_multiple_of(8);
        let w2_pad = (2 * w).next_multiple_of(8);
        let t_pad = tile_len.next_multiple_of(8);
        if self.tile_t.len() < t_pad {
            self.tile_t.resize(t_pad, 0);
        }
        if self.acc.len() < w_pad {
            self.acc.resize(w_pad, 0);
        }
        if self.wide.len() < w2_pad {
            self.wide.resize(w2_pad, 0);
        }
        if self.folded.len() < w_pad {
            self.folded.resize(w_pad, 0);
        }
        if self.q_term.len() < w_pad {
            self.q_term.resize(w_pad, 0);
        }
        if self.val_out.len() < w_pad {
            self.val_out.resize(w_pad, 0);
        }
        if self.p_acc.len() < w_pad {
            self.p_acc.resize(w_pad, 0);
        }
        if self.p_tmp.len() < w_pad {
            self.p_tmp.resize(w_pad, 0);
        }
        if self.p_prod.len() < w2_pad {
            self.p_prod.resize(w2_pad, 0);
        }
    }
}

pub trait MiddleProductBackend: Send + Sync {
    fn l_len(&self) -> usize;
    fn n_u(&self) -> usize;
    fn m_blk(&self) -> usize;

    /// Compute exact middle products modulo `M_p` over `num_blocks` contiguous overlapped
    /// windows of stride `m_blk` from `r_window` (`r_window` has `n_r * spec.limbs` words,
    /// outputting `total_out` elements of `spec.limbs` words into `y_out`).
    ///
    /// Element `out_idx` (`0 <= out_idx < total_out`, corresponding to block `b = out_idx / m_blk`
    /// and local index `s = out_idx % m_blk`) equals:
    ///   `sum_{k=0}^{n_u - 1} u_hat[k] * r_window[b * m_blk + s + (n_u - 1 - k)]  (mod M_p)`
    /// Note: caller provides `u_hat` in forward order `[u_hat[0], ..., u_hat[n_u - 1]]`,
    /// which internally is reversed when padded into FFT slot `0..n_u` so convolution output
    /// at index `n_u - 1 + s` equals the exact cross-correlation `sum_k u_hat[k] * r[s + n_u - 1 - k]`!
    fn middle_product_blocks(
        &self,
        spec: &MpSpec,
        r_window: &[u64],
        n_r: usize,
        total_out: usize,
        y_out: &mut [u64],
    ) -> Result<(), String>;
}

pub enum MiddleProductEngine {
    FlintCrt(FlintMiddleProduct),
    FlintStreamed(FlintStreamedMiddleProduct),
}

impl MiddleProductEngine {
    pub fn build(
        spec: &MpSpec,
        u_hat: &[u64],
        n_u: usize,
        conv_depth: usize,
        num_crt_primes: usize,
        workers: usize,
    ) -> Result<Self, String> {
        Self::build_with_shared(None, spec, u_hat, n_u, conv_depth, num_crt_primes, workers)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_shared(
        shared: Option<Arc<FlintCrtSharedCtx>>,
        spec: &MpSpec,
        u_hat: &[u64],
        n_u: usize,
        conv_depth: usize,
        num_crt_primes: usize,
        workers: usize,
    ) -> Result<Self, String> {
        let ctx = match shared {
            Some(s) => s,
            None => Arc::new(FlintCrtSharedCtx::new(
                spec,
                conv_depth,
                n_u,
                num_crt_primes,
            )?),
        };
        Ok(Self::FlintCrt(FlintMiddleProduct::build_with_shared(
            ctx, spec, u_hat, n_u, conv_depth, workers,
        )?))
    }

    /// Build using caller-owned `Arc<Vec<u64>>` so streamed-u engines avoid duplicating `u_hat`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_shared_owned_wave_opts(
        shared: Option<Arc<FlintCrtSharedCtx>>,
        spec: &MpSpec,
        u_hat: Arc<Vec<u64>>,
        n_u: usize,
        conv_depth: usize,
        num_crt_primes: usize,
        streamed_u: bool,
        workers: usize,
        wave_cap: usize,
        max_out_hint: Option<usize>,
    ) -> Result<Self, String> {
        if streamed_u {
            let ctx = match shared {
                Some(s) => s,
                None => Arc::new(FlintCrtSharedCtx::new_with_cache_depth(
                    spec,
                    conv_depth,
                    conv_depth.min(20),
                    n_u,
                    num_crt_primes,
                )?),
            };
            Ok(Self::FlintStreamed(FlintStreamedMiddleProduct::build_with_shared_wave(
                ctx,
                spec,
                u_hat,
                n_u,
                conv_depth,
                workers,
                wave_cap,
            )?))
        } else {
            let ctx = match shared {
                Some(s) => s,
                None => Arc::new(FlintCrtSharedCtx::new(
                    spec,
                    conv_depth,
                    n_u,
                    num_crt_primes,
                )?),
            };
            Ok(Self::FlintCrt(FlintMiddleProduct::build_with_shared_opts(
                ctx,
                spec,
                &u_hat,
                n_u,
                conv_depth,
                workers,
                max_out_hint,
            )?))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_streamed_opts(
        shared: Option<Arc<FlintCrtSharedCtx>>,
        spec: &MpSpec,
        u_hat: Arc<Vec<u64>>,
        n_u: usize,
        conv_depth: usize,
        num_crt_primes: usize,
        workers: usize,
        opts: StreamedEngineOpts,
    ) -> Result<Self, String> {
        let ctx = match shared {
            Some(s) => s,
            None => Arc::new(FlintCrtSharedCtx::new_with_cache_depth(
                spec,
                conv_depth,
                conv_depth.min(20),
                n_u,
                num_crt_primes,
            )?),
        };
        Ok(Self::FlintStreamed(FlintStreamedMiddleProduct::build_with_opts(
            ctx, spec, u_hat, n_u, conv_depth, workers, opts,
        )?))
    }

    pub fn l_len(&self) -> usize {
        match self {
            Self::FlintCrt(e) => e.l_len(),
            Self::FlintStreamed(e) => e.l_len(),
        }
    }

    pub fn n_u(&self) -> usize {
        match self {
            Self::FlintCrt(e) => e.n_u(),
            Self::FlintStreamed(e) => e.n_u(),
        }
    }

    pub fn m_blk(&self) -> usize {
        match self {
            Self::FlintCrt(e) => e.m_blk(),
            Self::FlintStreamed(e) => e.m_blk(),
        }
    }

    pub fn middle_product_blocks(
        &self,
        spec: &MpSpec,
        r_window: &[u64],
        n_r: usize,
        total_out: usize,
        y_out: &mut [u64],
    ) -> Result<(), String> {
        let view = PackedWindowView::contiguous(r_window, n_r, spec.limbs);
        self.middle_product_blocks_view(spec, view, total_out, y_out)
    }

    pub fn middle_product_blocks_view(
        &self,
        spec: &MpSpec,
        r_view: PackedWindowView<'_>,
        total_out: usize,
        y_out: &mut [u64],
    ) -> Result<(), String> {
        match self {
            Self::FlintCrt(e) => e.middle_product_blocks_view(spec, r_view, total_out, y_out),
            Self::FlintStreamed(e) => e.middle_product_blocks_view(spec, r_view, total_out, y_out),
        }
    }

    pub fn fft_count(&self) -> u64 {
        match self {
            Self::FlintCrt(e) => e.fft_count(),
            Self::FlintStreamed(e) => e.fft_count(),
        }
    }

    pub fn maxerr(&self) -> f64 {
        0.0
    }

    pub fn dwt_length(&self) -> Option<usize> {
        None
    }

    pub fn profile_stats(&self) -> ConvProfileStats {
        match self {
            Self::FlintCrt(e) => e.profile_stats(),
            Self::FlintStreamed(e) => e.profile_stats(),
        }
    }

    /// Compute the modular product `prod_{s=0..total_out-1} y_s (mod M_p)` directly inside
    /// Pass 2 without materializing `y_out` in memory.
    pub fn middle_product_block_product(
        &self,
        spec: &MpSpec,
        r_window: &[u64],
        n_r: usize,
        total_out: usize,
    ) -> Result<Vec<u64>, String> {
        let view = PackedWindowView::contiguous(r_window, n_r, spec.limbs);
        self.middle_product_block_product_view(spec, view, total_out)
    }

    pub fn middle_product_block_product_view(
        &self,
        spec: &MpSpec,
        r_view: PackedWindowView<'_>,
        total_out: usize,
    ) -> Result<Vec<u64>, String> {
        match self {
            Self::FlintCrt(e) => e.middle_product_block_product_view(spec, r_view, total_out),
            Self::FlintStreamed(e) => e.middle_product_block_product_view(spec, r_view, total_out),
        }
    }
}

/// Reduce `w`-limb integer `x` modulo 50-bit prime `q` using precomputed `wts[t] = 2^(64*t) mod q`.
/// Uses division-free base-`2^50` folding whenever `r_neg_50 = 2^50 - q < 2^30` and `x.len() <= 256`.
#[inline]
fn reduce_limbs_mod_50(x: &[u64], wts: &[u64], q: u64, r_neg_50: u64, r2_mod_q: u64) -> u64 {
    let acc: u128 = if x.len() == 26 && wts.len() == 26 {
        let xa: &[u64; 26] = x.try_into().unwrap();
        let wa: &[u64; 26] = wts.try_into().unwrap();
        let mut s: u128 = 0;
        for t in 0..26 {
            s += (xa[t] as u128) * (wa[t] as u128);
        }
        s
    } else {
        let mut s: u128 = 0;
        for (&xi, &wi) in x.iter().zip(wts.iter()) {
            s += (xi as u128) * (wi as u128);
        }
        s
    };

    fold_u128_mod_50(acc, x.len(), q, r_neg_50, r2_mod_q)
}

#[inline(always)]
pub(crate) fn uses_fast_50bit_fold(w: usize, r_neg_50: u64) -> bool {
    r_neg_50 != 0 && r_neg_50 < (1u64 << 40) && w <= 256
}

#[inline(always)]
fn fold_u128_mod_50(acc: u128, w: usize, q: u64, r_neg_50: u64, r2_mod_q: u64) -> u64 {
    const M50_128: u128 = (1u128 << 50) - 1;
    const M50_64: u64 = (1u64 << 50) - 1;
    if r_neg_50 != 0 && r_neg_50 < (1u64 << 36) && w <= 256 {
        let r = r_neg_50 as u128;
        let v1 = (acc & M50_128)
            + ((acc >> 50) & M50_128) * r
            + (acc >> 100) * (r2_mod_q as u128);
        let v2 = (v1 & M50_128) + (v1 >> 50) * r;
        let v3 = ((v2 & M50_128) + (v2 >> 50) * r) as u64;
        let mut v4 = (v3 & M50_64) + (v3 >> 50) * r_neg_50;
        if v4 >= (1u64 << 50) {
            v4 = (v4 & M50_64) + r_neg_50;
        }
        if v4 >= q {
            v4 -= q;
        }
        return v4;
    }
    if r_neg_50 != 0 && r_neg_50 < (1u64 << 40) && w <= 256 {
        let r = r_neg_50 as u128;
        let v1 = (acc & M50_128)
            + ((acc >> 50) & M50_128) * r
            + (acc >> 100) * (r2_mod_q as u128);
        let v2 = (v1 & M50_128) + (v1 >> 50) * r;
        let v3 = (v2 & M50_128) + (v2 >> 50) * r;
        let v4 = ((v3 & M50_128) + (v3 >> 50) * r) as u64;
        let mut v5 = (v4 & M50_64) + (v4 >> 50) * r_neg_50;
        if v5 >= (1u64 << 50) {
            v5 = (v5 & M50_64) + r_neg_50;
        }
        if v5 >= (1u64 << 50) {
            v5 = (v5 & M50_64) + r_neg_50;
        }
        if v5 >= q {
            v5 -= q;
        }
        return v5;
    }
    (acc % (q as u128)) as u64
}

/// 4-way unrolled reduction keeping `wts` hot in registers across 4 consecutive elements.
#[inline]
fn reduce_limbs_4x_mod_50(
    r4: &[u64],
    w: usize,
    wts: &[u64],
    q: u64,
    r_neg_50: u64,
    r2_mod_q: u64,
) -> [u64; 4] {
    let mut s0: u128 = 0;
    let mut s1: u128 = 0;
    let mut s2: u128 = 0;
    let mut s3: u128 = 0;
    if w == 26 && wts.len() == 26 {
        let wa: &[u64; 26] = wts.try_into().unwrap();
        let x0 = &r4[0..26];
        let x1 = &r4[26..52];
        let x2 = &r4[52..78];
        let x3 = &r4[78..104];
        for t in 0..26 {
            let wt = wa[t] as u128;
            s0 += (x0[t] as u128) * wt;
            s1 += (x1[t] as u128) * wt;
            s2 += (x2[t] as u128) * wt;
            s3 += (x3[t] as u128) * wt;
        }
    } else {
        let x0 = &r4[0..w];
        let x1 = &r4[w..2 * w];
        let x2 = &r4[2 * w..3 * w];
        let x3 = &r4[3 * w..4 * w];
        for (t, &wi) in wts.iter().enumerate() {
            let wt = wi as u128;
            s0 += (x0[t] as u128) * wt;
            s1 += (x1[t] as u128) * wt;
            s2 += (x2[t] as u128) * wt;
            s3 += (x3[t] as u128) * wt;
        }
    }
    [
        fold_u128_mod_50(s0, w, q, r_neg_50, r2_mod_q),
        fold_u128_mod_50(s1, w, q, r_neg_50, r2_mod_q),
        fold_u128_mod_50(s2, w, q, r_neg_50, r2_mod_q),
        fold_u128_mod_50(s3, w, q, r_neg_50, r2_mod_q),
    ]
}

/// Split 25+25-bit weights `2^{32*k} mod q_j = w0[k] + (w1[k] << 25)` stored as `u32`
/// (each `< 2^25`), enabling exact single-instruction `32x32->64` widening products in SIMD.
pub struct Split25Wts {
    pub w0: Vec<u32>,
    pub w1: Vec<u32>,
}

impl Split25Wts {
    pub fn new(w: usize, q: u64) -> Self {
        Self::new_scaled(w, q, 1)
    }

    /// Build split 25+25-bit weights for `(scale * 2^{32*k}) mod q`.
    /// Because every weight stays `< q < 2^50`, both halves remain `< 2^25` and SIMD/scalar
    /// accumulator bounds are identical to `Split25Wts::new`.
    pub fn new_scaled(w: usize, q: u64, scale: u64) -> Self {
        const M25: u64 = (1u64 << 25) - 1;
        let step32 = ((1u128 << 32) % (q as u128)) as u64;
        let mut w0 = Vec::with_capacity(2 * w);
        let mut w1 = Vec::with_capacity(2 * w);
        let mut cur = scale % q;
        for _ in 0..(2 * w) {
            w0.push((cur & M25) as u32);
            w1.push((cur >> 25) as u32);
            cur = mul_mod_u64(cur, step32, q);
        }
        Self { w0, w1 }
    }
}

/// Portable native-width SIMD reduction using exact 25+25-bit `32x32->64` partial products
/// and vectorized base-`2^50` folding when `r_neg_50 < 2^36`.
/// Runs 8-wide on AVX-512 (`u64x8`), 4-wide on AVX2 (`u64x4`), and 2-wide on NEON/SSE/WASM (`u64x2`).
#[fearless_simd_macros::simd]
#[allow(clippy::too_many_arguments)]
fn reduce_slice_simd_dot25<S: Simd, const REVERSE: bool>(
    simd: S,
    dst: &mut [f64],
    src_words: &[u64],
    w: usize,
    wts: &[u64],
    sw: &Split25Wts,
    q: u64,
    r_neg_50: u64,
    r2_mod_q: u64,
) {
    const M50: u64 = (1u64 << 50) - 1;
    const M25: u64 = (1u64 << 25) - 1;
    let lanes = S::u64s::LEN;
    let count = dst.len();
    assert!(
        src_words.len() >= count.saturating_mul(w)
            && sw.w0.len() >= 2 * w
            && sw.w1.len() >= 2 * w
    );
    let w0_sl = &sw.w0[..2 * w];
    let w1_sl = &sw.w1[..2 * w];
    let mask32 = S::u64s::splat(simd, 0xFFFF_FFFF_u64);
    let fast_fold = w <= 60 && r_neg_50 != 0 && r_neg_50 < (1u64 << 36);
    let m50_v = S::u64s::splat(simd, M50);
    let m25_v = S::u64s::splat(simd, M25);
    let d_lo_v = S::u64s::splat(simd, u64::from((r_neg_50 & M25) as u32));
    let d_hi_v = S::u64s::splat(simd, u64::from((r_neg_50 >> 25) as u32));

    let mut idx = 0usize;
    while idx + lanes <= count {
        let mut tot0 = [0u64; 8];
        let mut tot1 = [0u64; 8];
        let mut has_prev = false;
        let mut out_fast = [0u64; 8];
        let mut used_fast = false;
        let batch_base = idx * w;

        let mut chunk_start = 0usize;
        while chunk_start < w {
            let chunk_end = (chunk_start + 60).min(w);
            let mut acc0 = S::u64s::splat(simd, 0);
            let mut acc1 = S::u64s::splat(simd, 0);

            for t in chunk_start..chunk_end {
                let v = S::u64s::from_fn(simd, |l| unsafe {
                    *src_words.get_unchecked(batch_base + l * w + t)
                });
                let k = 2 * t;
                let lo = v & mask32;
                let hi = v >> 32_u32;
                let (w0_lo, w1_lo, w0_hi, w1_hi) = unsafe {
                    (
                        S::u64s::splat(simd, u64::from(*w0_sl.get_unchecked(k))),
                        S::u64s::splat(simd, u64::from(*w1_sl.get_unchecked(k))),
                        S::u64s::splat(simd, u64::from(*w0_sl.get_unchecked(k + 1))),
                        S::u64s::splat(simd, u64::from(*w1_sl.get_unchecked(k + 1))),
                    )
                };
                acc0 += lo * w0_lo;
                acc1 += lo * w1_lo;
                acc0 += hi * w0_hi;
                acc1 += hi * w1_hi;
            }

            if fast_fold {
                let c0 = (acc0 & m50_v) + ((acc1 & m25_v) << 25_u32);
                let c1 = (acc0 >> 50_u32) + (acc1 >> 25_u32);
                let c1_lo = c1 & m25_v;
                let c1_hi = c1 >> 25_u32;
                let p0_v = c1_lo * d_lo_v;
                let p1_v = c1_lo * d_hi_v + c1_hi * d_lo_v;
                let p2_v = c1_hi * d_hi_v;

                let low = (c0 + p0_v) + ((p1_v & m25_v) << 25_u32);
                let d2 = ((low >> 50_u32) + (p1_v >> 25_u32)) + p2_v;
                let f0 = d2 * d_lo_v;
                let f1 = d2 * d_hi_v;
                let s1 = ((low & m50_v) + f0) + ((f1 & m25_v) << 25_u32);
                let d3 = (s1 >> 50_u32) + (f1 >> 25_u32);
                let out_v = (s1 & m50_v) + (d3 * d_lo_v + ((d3 * d_hi_v) << 25_u32));
                out_v.store_slice(&mut out_fast[..lanes]);
                for v in &mut out_fast[..lanes] {
                    if *v >= (1u64 << 50) {
                        *v = (*v & M50) + r_neg_50;
                    }
                    if *v >= q {
                        *v -= q;
                    }
                }
                used_fast = true;
                break;
            }

            let mut a0_arr = [0u64; 8];
            let mut a1_arr = [0u64; 8];
            acc0.store_slice(&mut a0_arr[..lanes]);
            acc1.store_slice(&mut a1_arr[..lanes]);
            if !has_prev {
                tot0[..lanes].copy_from_slice(&a0_arr[..lanes]);
                tot1[..lanes].copy_from_slice(&a1_arr[..lanes]);
                has_prev = true;
            } else {
                for l in 0..lanes {
                    let s = (tot0[l] as u128) + (a0_arr[l] as u128) + ((a1_arr[l] as u128) << 25);
                    tot0[l] = fold_u128_mod_50(s, w, q, r_neg_50, r2_mod_q);
                }
                chunk_start = chunk_end;
                continue;
            }
            if chunk_end < w {
                for l in 0..lanes {
                    let s = (tot0[l] as u128) + ((tot1[l] as u128) << 25);
                    tot0[l] = fold_u128_mod_50(s, w, q, r_neg_50, r2_mod_q);
                    tot1[l] = 0;
                }
            }
            chunk_start = chunk_end;
        }

        if used_fast {
            for (l, &val) in out_fast.iter().enumerate().take(lanes) {
                let dst_i = if REVERSE { count - 1 - (idx + l) } else { idx + l };
                dst[dst_i] = val as f64;
            }
        } else {
            for l in 0..lanes {
                let val = fold_u128_mod_50(
                    (tot0[l] as u128) + ((tot1[l] as u128) << 25),
                    w,
                    q,
                    r_neg_50,
                    r2_mod_q,
                );
                let dst_i = if REVERSE { count - 1 - (idx + l) } else { idx + l };
                dst[dst_i] = val as f64;
            }
        }
        idx += lanes;
    }

    while idx < count {
        let s = &src_words[idx * w..(idx + 1) * w];
        let val = reduce_limbs_mod_50(s, wts, q, r_neg_50, r2_mod_q) as f64;
        let dst_i = if REVERSE { count - 1 - idx } else { idx };
        dst[dst_i] = val;
        idx += 1;
    }
}

/// Reduce `count` elements of `w` limbs mod `qj` into `buf[..count]`, zeroing only `buf[count..zero_limit]`.
/// When `already_zeroed` is true, skips zero-filling `[count..zero_limit]`.
/// When `reverse` is true, writes elements in reversed order `[src[count-1], ..., src[0]]`.
/// Returns `(zero_ns, arith_ns, zeroed_bytes)`.
#[allow(clippy::too_many_arguments)]
fn fill_reduced_f64_buf(
    buf: &mut AlignedF64Buf,
    src_words: &[u64],
    count: usize,
    zero_limit: usize,
    w: usize,
    wts: &[u64],
    split25: &Split25Wts,
    qj: u64,
    r50: u64,
    r2q: u64,
    already_zeroed: bool,
    reverse: bool,
    prof_en: bool,
) -> (u64, u64, u64) {
    let tz = prof_en.then(Instant::now);
    let bs = buf.as_mut_slice();
    let lim = zero_limit.min(bs.len());
    let mut z_bytes = 0u64;
    if !already_zeroed && count < lim {
        z_bytes = ((lim - count) * 8) as u64;
        bs[count..lim].fill(0.0);
    }
    let zero_ns = elapsed_ns(tz);
    let ta = prof_en.then(Instant::now);
    if reverse {
        reduce_slice_rev_to_f64(&mut bs[..count], src_words, w, wts, split25, qj, r50, r2q);
    } else {
        reduce_slice_to_f64(&mut bs[..count], src_words, w, wts, split25, qj, r50, r2q);
    }
    (zero_ns, elapsed_ns(ta), z_bytes)
}

/// Reduce `count` elements from a two-slice `PackedWindowView` mod `qj` into `dst[..count]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn reduce_window_to_f64(
    dst: &mut [f64],
    view: PackedWindowView<'_>,
    wts: &[u64],
    split25: &Split25Wts,
    qj: u64,
    r50: u64,
    r2q: u64,
) {
    let count = dst.len();
    let w = view.w;
    let n1 = (view.first.len() / w).min(count);
    if n1 > 0 {
        reduce_slice_to_f64(&mut dst[..n1], view.first, w, wts, split25, qj, r50, r2q);
    }
    if count > n1 {
        reduce_slice_to_f64(&mut dst[n1..count], view.second, w, wts, split25, qj, r50, r2q);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn reduce_slice_rev_to_f64(
    dst: &mut [f64],
    src_words: &[u64],
    w: usize,
    wts: &[u64],
    split25: &Split25Wts,
    qj: u64,
    r50: u64,
    r2q: u64,
) {
    if use_simd_reduce() {
        dispatch!(Level::new(), simd => reduce_slice_simd_dot25::<_, true>(simd, dst, src_words, w, wts, split25, qj, r50, r2q));
        return;
    }
    let count = dst.len();
    let mut idx = 0usize;
    while idx + 4 <= count {
        let r4 = &src_words[idx * w..(idx + 4) * w];
        let res4 = reduce_limbs_4x_mod_50(r4, w, wts, qj, r50, r2q);
        dst[count - 1 - idx] = res4[0] as f64;
        dst[count - 2 - idx] = res4[1] as f64;
        dst[count - 3 - idx] = res4[2] as f64;
        dst[count - 4 - idx] = res4[3] as f64;
        idx += 4;
    }
    while idx < count {
        let s = &src_words[idx * w..(idx + 1) * w];
        dst[count - 1 - idx] = reduce_limbs_mod_50(s, wts, qj, r50, r2q) as f64;
        idx += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn reduce_slice_to_f64(
    dst: &mut [f64],
    src_words: &[u64],
    w: usize,
    wts: &[u64],
    split25: &Split25Wts,
    qj: u64,
    r50: u64,
    r2q: u64,
) {
    if use_simd_reduce() {
        dispatch!(Level::new(), simd => reduce_slice_simd_dot25::<_, false>(simd, dst, src_words, w, wts, split25, qj, r50, r2q));
        return;
    }
    let count = dst.len();
    let mut idx = 0usize;
    while idx + 4 <= count {
        let r4 = &src_words[idx * w..(idx + 4) * w];
        let res4 = reduce_limbs_4x_mod_50(r4, w, wts, qj, r50, r2q);
        dst[idx] = res4[0] as f64;
        dst[idx + 1] = res4[1] as f64;
        dst[idx + 2] = res4[2] as f64;
        dst[idx + 3] = res4[3] as f64;
        idx += 4;
    }
    while idx < count {
        let s = &src_words[idx * w..(idx + 1) * w];
        dst[idx] = reduce_limbs_mod_50(s, wts, qj, r50, r2q) as f64;
        idx += 1;
    }
}

/// Complete Additive Explicit Mersenne CRT reconstruction for one output in `[0, M_p)`.
#[inline(always)]
pub(crate) fn finalize_crt_elem(
    spec: &MpSpec,
    shared: &FlintCrtSharedCtx,
    wide: &[u64],
    q_est: f64,
    folded: &mut [u64],
    q_term: &mut [u64],
    dst: &mut [u64],
) {
    spec.fold_wide_2w(wide, folded);
    let q_int = (q_est + 0.25).floor() as u64;
    spec.mul_u64_mod(&shared.q_mod_mp, q_int, q_term);
    spec.sub_mod(folded, q_term, dst);
}

/// Shared read-only FLINT 50-bit FFT contexts and Additive Explicit Mersenne CRT constants
/// initialized once per Stage 2 invocation and reused across Tool 3 stages and Step 5.
pub struct FlintCrtSharedCtx {
    pub max_depth: usize,
    pub fft_cache_depth: usize,
    pub primes: Vec<u64>,
    pub r_neg_50: Vec<u64>,
    pub r2_mod_q: Vec<u64>,
    pub ffts: Vec<FlintPrimeFft>,
    pub limb_wts: Vec<Vec<u64>>,
    pub split25_wts: Vec<Split25Wts>,
    pub inv_q_f64: Vec<f64>,
    pub w_inv_crt: Vec<u64>,
    pub q_hat_mod_mp: Vec<u64>,
    pub q_mod_mp: Vec<u64>,
}

impl FlintCrtSharedCtx {
    pub fn new(
        spec: &MpSpec,
        max_depth: usize,
        max_nu: usize,
        min_crt_primes: usize,
    ) -> Result<Self, String> {
        Self::new_with_cache_depth(spec, max_depth, max_depth, max_nu, min_crt_primes)
    }

    pub fn new_with_cache_depth(
        spec: &MpSpec,
        max_depth: usize,
        fft_cache_depth: usize,
        max_nu: usize,
        min_crt_primes: usize,
    ) -> Result<Self, String> {
        let default_w = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8);
        Self::new_with_cache_depth_workers(
            spec,
            max_depth,
            fft_cache_depth,
            max_nu,
            min_crt_primes,
            default_w,
        )
    }

    pub fn new_with_cache_depth_workers(
        spec: &MpSpec,
        max_depth: usize,
        fft_cache_depth: usize,
        max_nu: usize,
        min_crt_primes: usize,
        max_workers: usize,
    ) -> Result<Self, String> {
        let w = spec.limbs;
        let max_depth = max_depth.max(8);
        let fft_cache_depth = fft_cache_depth.clamp(8, max_depth);
        let mut k_crt = min_crt_primes.max(crt_prime_count(spec.p, max_nu));

        // Ensure strict `Q >= 8 * max_nu * M_p^2` (so C/Q < 0.125 and floor(q_est + 0.25) is exact)
        // AND keep `k_crt <= 8192` so `u128` limb accumulation `acc[t] += u_j * qh[t]` (< k_crt * 2^114) never overflows.
        let m_sq = Integer::from(&spec.m_full * &spec.m_full);
        let min_q = Integer::from(max_nu.max(1) as u64) * 8u64 * m_sq;
        let primes = loop {
            if k_crt > 8192 {
                return Err(format!(
                    "CRT prime count k_crt={k_crt} exceeds u128 accumulation safety limit (8192) for p={}, max_nu={max_nu}",
                    spec.p
                ));
            }
            let cand = generate_50bit_fft_primes(k_crt, max_depth)?;
            let mut prod_q = Integer::from(1);
            for &qj in &cand {
                prod_q *= qj;
            }
            if prod_q >= min_q {
                break cand;
            }
            k_crt += 1;
        };
        let mut r_neg_50 = Vec::with_capacity(k_crt);
        let mut r2_mod_q = Vec::with_capacity(k_crt);
        let mut limb_wts = Vec::with_capacity(k_crt);
        let mut split25_wts = Vec::with_capacity(k_crt);
        let mut inv_q_f64 = Vec::with_capacity(k_crt);

        let mut q_total = Integer::from(1);
        for &qj in &primes {
            q_total *= qj;
            let r = (1u64 << 50).saturating_sub(qj);
            r_neg_50.push(r);
            r2_mod_q.push((((r as u128) * (r as u128)) % (qj as u128)) as u64);

            let mut wts = Vec::with_capacity(w);
            let step64 = ((1u128 << 64) % (qj as u128)) as u64;
            let mut cur = 1u64;
            for _ in 0..w {
                wts.push(cur);
                cur = mul_mod_u64(cur, step64, qj);
            }
            limb_wts.push(wts);
            split25_wts.push(Split25Wts::new(w, qj));
            inv_q_f64.push(1.0 / (qj as f64));
        }

        // Parallelize FLINT FFT context initialization & w_inv / q_hat packing capped to `max_workers`.
        let init_workers = max_workers.clamp(1, 8).min(k_crt);
        let mut ffts_opt: Vec<Option<Result<FlintPrimeFft, String>>> = (0..k_crt).map(|_| None).collect();
        let mut w_inv_crt = vec![0_u64; k_crt];
        let mut q_hat_mod_mp = vec![0_u64; k_crt * w];
        let next_j = AtomicUsize::new(0);
        let q_total_ref = &q_total;
        let primes_ref = &primes;

        if init_workers <= 1 {
            for j in 0..k_crt {
                let qj = primes[j];
                ffts_opt[j] = Some(FlintPrimeFft::new(qj, fft_cache_depth));
                let qj_big = Integer::from(q_total_ref / qj);
                let qj_mod_p = Integer::from(&qj_big % qj).to_u64().expect("fits u64");
                w_inv_crt[j] = inv_mod_u64(qj_mod_p, qj)
                    .ok_or_else(|| format!("CRT prime {qj} not coprime to product"))?;
                let packed = spec.from_integer(&qj_big);
                q_hat_mod_mp[j * w..(j + 1) * w].copy_from_slice(&packed);
            }
        } else {
            // Safe disjoint indexing by atomic cursor using raw pointers or scoped chunking:
            // Collect owned per-prime results per worker chunk (clean safe Vec).
            type CrtInitItem = Result<(FlintPrimeFft, u64, Vec<u64>), String>;
            let mut per_j_res: Vec<CrtInitItem> = Vec::with_capacity(k_crt);
            let mut slots: Vec<Option<CrtInitItem>> = (0..k_crt).map(|_| None).collect();
            let slots_mutex = std::sync::Mutex::new(&mut slots);
            std::thread::scope(|scope| {
                for _ in 0..init_workers {
                    scope.spawn(|| {
                        let mut local = Vec::new();
                        loop {
                            let j = next_j.fetch_add(1, Ordering::Relaxed);
                            if j >= k_crt {
                                break;
                            }
                            let qj = primes_ref[j];
                            let res = (|| {
                                let fft = FlintPrimeFft::new(qj, fft_cache_depth)?;
                                let qj_big = Integer::from(q_total_ref / qj);
                                let qj_mod_p = Integer::from(&qj_big % qj).to_u64().expect("fits u64");
                                let w_inv = inv_mod_u64(qj_mod_p, qj)
                                    .ok_or_else(|| format!("CRT prime {qj} not coprime to product"))?;
                                let packed = spec.from_integer(&qj_big);
                                Ok((fft, w_inv, packed))
                            })();
                            local.push((j, res));
                        }
                        let mut guard = slots_mutex.lock().unwrap();
                        for (j, res) in local {
                            guard[j] = Some(res);
                        }
                    });
                }
            });
            for slot in slots {
                per_j_res.push(slot.unwrap());
            }
            for (j, res) in per_j_res.into_iter().enumerate() {
                let (fft, wi, packed) = res?;
                ffts_opt[j] = Some(Ok(fft));
                w_inv_crt[j] = wi;
                q_hat_mod_mp[j * w..(j + 1) * w].copy_from_slice(&packed);
            }
        }

        let mut ffts = Vec::with_capacity(k_crt);
        for item in ffts_opt {
            ffts.push(item.unwrap()?);
        }
        let q_mod_mp = spec.from_integer(&q_total);

        Ok(Self {
            max_depth,
            fft_cache_depth,
            primes,
            r_neg_50,
            r2_mod_q,
            ffts,
            limb_wts,
            split25_wts,
            inv_q_f64,
            w_inv_crt,
            q_hat_mod_mp,
            q_mod_mp,
        })
    }

    /// Return `(delta_min, delta_p50, delta_max, fast_fold_primes, total_primes)`
    /// where `delta_j = 2^50 - q_j`.
    pub fn prime_delta_summary(&self) -> (u64, u64, u64, usize, usize) {
        if self.r_neg_50.is_empty() {
            return (0, 0, 0, 0, 0);
        }
        let mut sorted = self.r_neg_50.clone();
        sorted.sort_unstable();
        let fast_cnt = sorted
            .iter()
            .filter(|&&d| d != 0 && d < (1u64 << 40))
            .count();
        (
            sorted[0],
            sorted[sorted.len() / 2],
            *sorted.last().unwrap(),
            fast_cnt,
            sorted.len(),
        )
    }
}

#[derive(Default)]
struct CachedScratch {
    u_mat: Vec<u64>,
    p1_bufs: Vec<AlignedF64Buf>,
    p1_halos: Vec<Vec<f64>>,
    crt_workers: Vec<CrtWorkerScratch>,
    pool: Option<WorkPool>,
}

pub struct FlintMiddleProduct {
    shared: Arc<FlintCrtSharedCtx>,
    conv_depth: usize,
    l_len: usize,
    n_u: usize,
    m_blk: usize,
    workers: usize,
    /// When `Some(t_max)`, `u_hat_ffts` holds the reversed, pre-scaled filter `u_hat` truncated to
    /// `t_max` evaluation points and reduced into `[-q/2 - 2, q/2 + 2]` for 1-mul pointwise products.
    transposed_t_max: Option<usize>,
    u_hat_ffts: Vec<AlignedF64Buf>,
    /// Reusable Pass 1 / Pass 2 scratch buffers and persistent worker pool.
    scratch: std::sync::Mutex<CachedScratch>,
    prof: Arc<ConvProfileAtomics>,
}

impl FlintMiddleProduct {
    pub fn build(
        spec: &MpSpec,
        u_hat: &[u64],
        n_u: usize,
        conv_depth: usize,
        min_crt_primes: usize,
        workers: usize,
    ) -> Result<Self, String> {
        let shared = Arc::new(FlintCrtSharedCtx::new(
            spec,
            conv_depth,
            n_u,
            min_crt_primes,
        )?);
        Self::build_with_shared(shared, spec, u_hat, n_u, conv_depth, workers)
    }

    pub fn build_with_shared(
        shared: Arc<FlintCrtSharedCtx>,
        spec: &MpSpec,
        u_hat: &[u64],
        n_u: usize,
        conv_depth: usize,
        workers: usize,
    ) -> Result<Self, String> {
        Self::build_with_shared_opts(shared, spec, u_hat, n_u, conv_depth, workers, None)
    }

    pub fn build_with_shared_opts(
        shared: Arc<FlintCrtSharedCtx>,
        spec: &MpSpec,
        u_hat: &[u64],
        n_u: usize,
        conv_depth: usize,
        workers: usize,
        max_out_hint: Option<usize>,
    ) -> Result<Self, String> {
        let w = spec.limbs;
        assert_eq!(u_hat.len(), n_u * w);
        let conv_depth = conv_depth.max(8);
        if conv_depth > shared.fft_cache_depth {
            return Err(format!(
                "conv_depth={conv_depth} exceeds FlintCrtSharedCtx fft_cache_depth={}",
                shared.fft_cache_depth
            ));
        }
        let l_len = 1usize << conv_depth;
        if l_len < n_u {
            return Err(format!("L={l_len} must be >= n_u={n_u}"));
        }
        let m_blk = l_len - n_u + 1;
        let transposed_t_max = if !eds_transposed_fft_disabled()
            && let Some(max_out) = max_out_hint
            && max_out <= m_blk
        {
            let t_max = transposed_trunc_len(conv_depth, n_u, max_out, l_len);
            (t_max < l_len).then_some(t_max)
        } else {
            None
        };
        let filter_otrunc = transposed_t_max.unwrap_or(l_len);
        let filter_rev = transposed_t_max.is_some();

        let k_crt = shared.primes.len();
        let fused_scales: Vec<u64> = (0..k_crt)
            .map(|j| {
                mul_mod_u64(
                    shared.ffts[j].l_inv_at(conv_depth),
                    shared.w_inv_crt[j],
                    shared.primes[j],
                )
            })
            .collect();
        let filter_limb_wts: Vec<Vec<u64>> = (0..k_crt)
            .map(|j| {
                let qj = shared.primes[j];
                let sc = fused_scales[j];
                shared.limb_wts[j]
                    .iter()
                    .map(|&wt| mul_mod_u64(wt, sc, qj))
                    .collect()
            })
            .collect();
        let filter_split25_wts: Vec<Split25Wts> = (0..k_crt)
            .map(|j| Split25Wts::new_scaled(w, shared.primes[j], fused_scales[j]))
            .collect();

        let n_threads = workers.max(1).min(k_crt);
        let mut u_hat_ffts: Vec<Option<AlignedF64Buf>> = (0..k_crt).map(|_| None).collect();

        let prof = Arc::new(ConvProfileAtomics::default());
        let prof_en = eds_profile_enabled();
        let prof_ref = &prof;

        if n_threads <= 1 {
            for (j, slot) in u_hat_ffts.iter_mut().enumerate() {
                let t0 = prof_en.then(Instant::now);
                let mut buf = AlignedF64Buf::zeroed(l_len);
                let t1 = prof_en.then(Instant::now);
                let (z_ns, a_ns, zb) = fill_reduced_f64_buf(
                    &mut buf,
                    u_hat,
                    n_u,
                    n_u,
                    w,
                    &filter_limb_wts[j],
                    &filter_split25_wts[j],
                    shared.primes[j],
                    shared.r_neg_50[j],
                    shared.r2_mod_q[j],
                    true,
                    filter_rev,
                    prof_en,
                );
                let t2 = prof_en.then(Instant::now);
                shared.ffts[j].fft_forward_at(conv_depth, &mut buf, n_u, filter_otrunc);
                shared.ffts[j].reduce_spectrum_half_at(conv_depth, &mut buf, filter_otrunc);
                let t3 = prof_en.then(Instant::now);
                if prof_en {
                    prof.worker_alloc_cpu_ns.fetch_add(
                        elapsed_ns(t0).saturating_sub(elapsed_ns(t1)),
                        Ordering::Relaxed,
                    );
                    prof.reduce_pack_cpu_ns
                        .fetch_add(z_ns + a_ns, Ordering::Relaxed);
                    prof.reduce_zero_copy_cpu_ns
                        .fetch_add(z_ns, Ordering::Relaxed);
                    prof.reduce_arith_cpu_ns
                        .fetch_add(a_ns, Ordering::Relaxed);
                    prof.filter_reductions
                        .fetch_add(n_u as u64, Ordering::Relaxed);
                    prof.zeroed_bytes
                        .fetch_add(zb, Ordering::Relaxed);
                    if !uses_fast_50bit_fold(w, shared.r_neg_50[j]) {
                        prof.fallback_prime_reductions
                            .fetch_add(n_u as u64, Ordering::Relaxed);
                    }
                    prof.filter_fft_cpu_ns.fetch_add(
                        elapsed_ns(t2).saturating_sub(elapsed_ns(t3)),
                        Ordering::Relaxed,
                    );
                }
                *slot = Some(buf);
            }
        } else {
            let next_j = AtomicUsize::new(0);
            let slots_mutex = std::sync::Mutex::new(&mut u_hat_ffts);
            let shared_ref = &shared;
            let flw_ref = &filter_limb_wts;
            let fsw_ref = &filter_split25_wts;
            std::thread::scope(|scope| {
                for _ in 0..n_threads {
                    scope.spawn(|| {
                        let mut local: Vec<(usize, AlignedF64Buf)> = Vec::new();
                        let mut alloc_ns = 0u64;
                        let mut red_ns = 0u64;
                        let mut zc_ns = 0u64;
                        let mut ar_ns = 0u64;
                        let mut fallback_elems = 0u64;
                        let mut z_bytes = 0u64;
                        let mut filt_elems = 0u64;
                        let mut fft_ns = 0u64;
                        loop {
                            let j = next_j.fetch_add(1, Ordering::Relaxed);
                            if j >= k_crt {
                                break;
                            }
                            let ta = prof_en.then(Instant::now);
                            let mut buf = AlignedF64Buf::zeroed(l_len);
                            alloc_ns += elapsed_ns(ta);
                            let (z_ns, a_ns, zb) = fill_reduced_f64_buf(
                                &mut buf,
                                u_hat,
                                n_u,
                                n_u,
                                w,
                                &flw_ref[j],
                                &fsw_ref[j],
                                shared_ref.primes[j],
                                shared_ref.r_neg_50[j],
                                shared_ref.r2_mod_q[j],
                                true,
                                filter_rev,
                                prof_en,
                            );
                            if prof_en {
                                zc_ns += z_ns;
                                ar_ns += a_ns;
                                red_ns += z_ns + a_ns;
                                z_bytes += zb;
                                filt_elems += n_u as u64;
                                if !uses_fast_50bit_fold(w, shared_ref.r_neg_50[j]) {
                                    fallback_elems += n_u as u64;
                                }
                            }
                            let tf = prof_en.then(Instant::now);
                            shared_ref.ffts[j].fft_forward_at(conv_depth, &mut buf, n_u, filter_otrunc);
                            shared_ref.ffts[j].reduce_spectrum_half_at(conv_depth, &mut buf, filter_otrunc);
                            fft_ns += elapsed_ns(tf);
                            local.push((j, buf));
                        }
                        if prof_en {
                            prof_ref.worker_alloc_cpu_ns.fetch_add(alloc_ns, Ordering::Relaxed);
                            prof_ref.reduce_pack_cpu_ns.fetch_add(red_ns, Ordering::Relaxed);
                            prof_ref.reduce_zero_copy_cpu_ns.fetch_add(zc_ns, Ordering::Relaxed);
                            prof_ref.reduce_arith_cpu_ns.fetch_add(ar_ns, Ordering::Relaxed);
                            prof_ref.filter_reductions.fetch_add(filt_elems, Ordering::Relaxed);
                            prof_ref.zeroed_bytes.fetch_add(z_bytes, Ordering::Relaxed);
                            if fallback_elems > 0 {
                                prof_ref.fallback_prime_reductions.fetch_add(fallback_elems, Ordering::Relaxed);
                            }
                            prof_ref.filter_fft_cpu_ns.fetch_add(fft_ns, Ordering::Relaxed);
                        }
                        let mut guard = slots_mutex.lock().unwrap();
                        for (j, buf) in local {
                            guard[j] = Some(buf);
                        }
                    });
                }
            });
        }
        if prof_en {
            prof.filter_unique_elems
                .fetch_add(n_u as u64, Ordering::Relaxed);
        }
        prof.fft_ops.fetch_add(k_crt as u64, Ordering::Relaxed);
        prof.record_buf_bytes((k_crt * l_len * 8) as u64);
        let u_hat_ffts = u_hat_ffts.into_iter().map(|x| x.unwrap()).collect();

        Ok(Self {
            shared,
            conv_depth,
            l_len,
            n_u,
            m_blk,
            workers: workers.max(1),
            transposed_t_max,
            u_hat_ffts,
            scratch: std::sync::Mutex::new(CachedScratch::default()),
            prof,
        })
    }

    pub fn fft_count(&self) -> u64 {
        self.prof.fft_ops.load(Ordering::Relaxed)
    }

    pub fn profile_stats(&self) -> ConvProfileStats {
        let k_crt = self.shared.primes.len();
        self.prof
            .snapshot(self.l_len, k_crt, k_crt.min(self.workers), self.workers)
    }

    fn execute_pass1_and_pass2(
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
        let num_blocks = total_out.div_ceil(self.m_blk);
        let n_threads = effective_fft_workers(self.conv_depth, k_crt, self.workers);
        const TILE: usize = 64;
        let out_threads = self.workers.min(total_out.div_ceil(TILE).max(1));

        // Reuse persistent scratch & worker pool across blocks.
        let t_alloc = prof_en.then(Instant::now);
        let mut scratch = {
            let mut guard = self.scratch.lock().unwrap();
            std::mem::take(&mut *guard)
        };
        let req_len = k_crt * total_out;
        if scratch.u_mat.len() < req_len {
            scratch.u_mat.resize(req_len, 0);
        }
        while scratch.p1_bufs.len() < n_threads {
            let idx = scratch.p1_bufs.len();
            scratch
                .p1_bufs
                .push(AlignedF64Buf::zeroed_staggered(self.l_len, (idx % 32) * 160));
            scratch.p1_halos.push(Vec::new());
        }
        let halo_cap = if num_blocks > 1 { self.n_u.saturating_sub(1) } else { 0 };
        for i in 0..n_threads {
            if scratch.p1_bufs[i].len() < self.l_len {
                scratch.p1_bufs[i] = AlignedF64Buf::zeroed_staggered(self.l_len, (i % 32) * 160);
            }
            if scratch.p1_halos[i].capacity() < halo_cap {
                let cur_len = scratch.p1_halos[i].len();
                scratch.p1_halos[i].reserve(halo_cap.saturating_sub(cur_len));
            }
        }
        while scratch.crt_workers.len() < out_threads {
            scratch.crt_workers.push(CrtWorkerScratch::default());
        }
        for cw in &mut scratch.crt_workers[..out_threads] {
            cw.ensure(w, TILE * k_crt);
        }
        if self.workers > 1 && scratch.pool.is_none() {
            scratch.pool = Some(WorkPool::new(self.workers, 2000));
        }
        let alloc_ns = elapsed_ns(t_alloc);
        self.prof.calls.fetch_add(1, Ordering::Relaxed);
        self.prof.blocks.fetch_add(num_blocks as u64, Ordering::Relaxed);
        self.prof.outputs.fetch_add(total_out as u64, Ordering::Relaxed);
        self.prof
            .fft_ops
            .fetch_add((k_crt * num_blocks * 2) as u64, Ordering::Relaxed);
        if prof_en {
            let last_b = num_blocks - 1;
            let last_out_base = last_b * self.m_blk;
            let last_out_cnt = (total_out - last_out_base).min(self.m_blk);
            let last_needed = (self.n_u - 1 + last_out_cnt).min(self.l_len);
            let unique_seq = ((last_b * self.m_blk + last_needed).min(n_r)) as u64;
            self.prof.seq_unique_elems.fetch_add(unique_seq, Ordering::Relaxed);
            self.prof.worker_alloc_cpu_ns.fetch_add(alloc_ns, Ordering::Relaxed);
            self.prof
                .record_buf_bytes(((k_crt * self.l_len + req_len + n_threads * self.l_len) * 8) as u64);
        }

        // Pass 1: Parallelize dynamically across CRT primes j = 0..k_crt.
        let t_p1 = prof_en.then(Instant::now);
        let run_pass1_row = |j: usize, dst_row: &mut [u64], buf: &mut AlignedF64Buf, halo_buf: &mut Vec<f64>| {
            let qj = self.shared.primes[j];
            let r50 = self.shared.r_neg_50[j];
            let r2q = self.shared.r2_mod_q[j];
            let wts = &self.shared.limb_wts[j];
            let sw = &self.shared.split25_wts[j];
            let fft = &self.shared.ffts[j];
            let u_fft = &self.u_hat_ffts[j];
            let mut red_ns = 0u64;
            let mut zc_ns = 0u64;
            let mut ar_ns = 0u64;
            let mut seq_reds = 0u64;
            let mut ov_reused = 0u64;
            let mut fallback_reds = 0u64;
            let mut z_bytes = 0u64;
            let mut cp_bytes = 0u64;
            let mut sfft_ns = 0u64;
            let mut pm_ns = 0u64;
            let mut ifft_ns = 0u64;
            let mut ext_ns = 0u64;
            let mut prev_overlap = 0usize;

            for b in 0..num_blocks {
                let r_base = b * self.m_blk;
                let out_base = b * self.m_blk;
                let out_cnt = (total_out - out_base).min(self.m_blk);
                let needed_in = (self.n_u - 1 + out_cnt).min(self.l_len);
                let avail = n_r.saturating_sub(r_base).min(needed_in);
                let cur_overlap = if b > 0 { prev_overlap.min(avail) } else { 0 };
                let fresh_cnt = avail - cur_overlap;
                let tr_t_blk = self.transposed_t_max.map(|t_max| {
                    assert!(
                        b == 0 && total_out <= self.m_blk,
                        "transposed cached engine called with multi-block total_out={total_out} > m_blk={}",
                        self.m_blk
                    );
                    let t_blk = transposed_trunc_len(self.conv_depth, self.n_u, out_cnt, self.l_len);
                    assert!(
                        t_blk <= t_max,
                        "transposed call t_blk={t_blk} exceeds precomputed t_max={t_max}"
                    );
                    t_blk
                });
                let zero_lim = tr_t_blk.unwrap_or(self.l_len);

                let tz = prof_en.then(Instant::now);
                let bs = buf.as_mut_slice();
                if cur_overlap > 0 {
                    bs[..cur_overlap].copy_from_slice(&halo_buf[..cur_overlap]);
                }
                if avail < zero_lim {
                    bs[avail..zero_lim].fill(0.0);
                }
                let mut z_ns = elapsed_ns(tz);
                let tr = prof_en.then(Instant::now);
                if fresh_cnt > 0 {
                    let sub_view = r_view.subrange(r_base + cur_overlap, fresh_cnt);
                    reduce_window_to_f64(
                        &mut bs[cur_overlap..avail],
                        sub_view,
                        wts,
                        sw,
                        qj,
                        r50,
                        r2q,
                    );
                }
                let a_ns = elapsed_ns(tr);

                // Retain trailing overlap `h = n_u - 1` coefficients before FFT overwrites `buf`.
                let next_overlap = if tr_t_blk.is_none() && b + 1 < num_blocks {
                    avail.saturating_sub(self.m_blk).min(self.n_u - 1)
                } else {
                    0
                };
                if next_overlap > 0 {
                    let tc = prof_en.then(Instant::now);
                    if halo_buf.len() < next_overlap {
                        halo_buf.resize(next_overlap, 0.0);
                    }
                    halo_buf[..next_overlap]
                        .copy_from_slice(&bs[self.m_blk..self.m_blk + next_overlap]);
                    z_ns += elapsed_ns(tc);
                }
                prev_overlap = next_overlap;

                if prof_en {
                    zc_ns += z_ns;
                    ar_ns += a_ns;
                    red_ns += z_ns + a_ns;
                    seq_reds += fresh_cnt as u64;
                    ov_reused += cur_overlap as u64;
                    if avail < zero_lim {
                        z_bytes += ((zero_lim - avail) * 8) as u64;
                    }
                    cp_bytes += ((cur_overlap + next_overlap) * 8) as u64;
                    if !uses_fast_50bit_fold(w, r50) {
                        fallback_reds += fresh_cnt as u64;
                    }
                }

                if let Some(t_blk) = tr_t_blk {
                    let ts = prof_en.then(Instant::now);
                    fft.ifft_tr_at(self.conv_depth, buf, t_blk);
                    sfft_ns += elapsed_ns(ts);

                    let tp = prof_en.then(Instant::now);
                    fft.point_mul_unit_trunc_at(self.conv_depth, buf, u_fft, t_blk);
                    pm_ns += elapsed_ns(tp);

                    let ti = prof_en.then(Instant::now);
                    fft.fft_tr_at(self.conv_depth, buf, out_cnt, t_blk);
                    ifft_ns += elapsed_ns(ti);

                    let te = prof_en.then(Instant::now);
                    let res_slice = buf.as_slice();
                    for s in 0..out_cnt {
                        dst_row[out_base + s] = fft.normalize_coeff(res_slice[s]);
                    }
                    ext_ns += elapsed_ns(te);
                } else {
                    let ts = prof_en.then(Instant::now);
                    fft.fft_forward_at(self.conv_depth, buf, avail.max(1), self.l_len);
                    sfft_ns += elapsed_ns(ts);

                    let tp = prof_en.then(Instant::now);
                    fft.point_mul_unit_trunc_at(self.conv_depth, buf, u_fft, self.l_len);
                    pm_ns += elapsed_ns(tp);

                    let ti = prof_en.then(Instant::now);
                    let prod_len = self.n_u + avail.max(1) - 1;
                    let ifft_trunc = if prod_len <= self.l_len {
                        prod_len
                    } else {
                        self.l_len
                    };
                    fft.fft_inverse_at(self.conv_depth, buf, ifft_trunc);
                    ifft_ns += elapsed_ns(ti);

                    let te = prof_en.then(Instant::now);
                    let res_slice = buf.as_slice();
                    for s in 0..out_cnt {
                        dst_row[out_base + s] = fft.normalize_coeff(res_slice[self.n_u - 1 + s]);
                    }
                    ext_ns += elapsed_ns(te);
                }
            }
            if prof_en {
                self.prof.reduce_pack_cpu_ns.fetch_add(red_ns, Ordering::Relaxed);
                self.prof.reduce_zero_copy_cpu_ns.fetch_add(zc_ns, Ordering::Relaxed);
                self.prof.reduce_arith_cpu_ns.fetch_add(ar_ns, Ordering::Relaxed);
                self.prof.seq_reductions.fetch_add(seq_reds, Ordering::Relaxed);
                self.prof.overlap_reused_elems.fetch_add(ov_reused, Ordering::Relaxed);
                self.prof.zeroed_bytes.fetch_add(z_bytes, Ordering::Relaxed);
                self.prof.copied_bytes.fetch_add(cp_bytes, Ordering::Relaxed);
                if fallback_reds > 0 {
                    self.prof.fallback_prime_reductions.fetch_add(fallback_reds, Ordering::Relaxed);
                }
                self.prof.seq_fft_cpu_ns.fetch_add(sfft_ns, Ordering::Relaxed);
                self.prof.point_mul_cpu_ns.fetch_add(pm_ns, Ordering::Relaxed);
                self.prof.ifft_cpu_ns.fetch_add(ifft_ns, Ordering::Relaxed);
                self.prof.extract_transpose_cpu_ns.fetch_add(ext_ns, Ordering::Relaxed);
            }
        };

        if n_threads <= 1 {
            let buf = &mut scratch.p1_bufs[0];
            let halo_buf = &mut scratch.p1_halos[0];
            for j in 0..k_crt {
                let dst_row = &mut scratch.u_mat[j * total_out..(j + 1) * total_out];
                run_pass1_row(j, dst_row, buf, halo_buf);
            }
        } else {
            let pool = scratch.pool.as_ref().expect("WorkPool initialized");
            let u_mat_ptr = SyncMutPtr(scratch.u_mat.as_mut_ptr());
            let bufs_ptr = SyncMutPtr(scratch.p1_bufs.as_mut_ptr());
            let halos_ptr = SyncMutPtr(scratch.p1_halos.as_mut_ptr());
            let next_j = AtomicUsize::new(0);
            pool.scope_workers(n_threads, &|tid, _| {
                let buf = unsafe { &mut *bufs_ptr.as_ptr().add(tid) };
                let halo_buf = unsafe { &mut *halos_ptr.as_ptr().add(tid) };
                loop {
                    let j = next_j.fetch_add(1, Ordering::Relaxed);
                    if j >= k_crt {
                        break;
                    }
                    let dst_row = unsafe {
                        std::slice::from_raw_parts_mut(
                            u_mat_ptr.as_ptr().add(j * total_out),
                            total_out,
                        )
                    };
                    run_pass1_row(j, dst_row, buf, halo_buf);
                }
            });
        }
        if prof_en {
            self.prof.pass1_wall_ns.fetch_add(elapsed_ns(t_p1), Ordering::Relaxed);
        }

        // Pass 2: Parallel Additive Explicit Mersenne CRT reconstruction across outputs.
        let t_p2 = prof_en.then(Instant::now);
        let run_pass2_slice = |my_base: usize,
                               cnt: usize,
                               u_ref: &[u64],
                               mut ch_out: Option<&mut [u64]>,
                               cw: &mut CrtWorkerScratch| {
            cw.p_acc.fill(0);
            cw.p_acc[0] = 1;
            let mut tr_ns = 0u64;
            let mut crt_ns = 0u64;
            let mut bp_ns = 0u64;

            let mut off = 0usize;
            while off < cnt {
                let t_len = (cnt - off).min(TILE);
                let g_start = my_base + off;
                let tt = prof_en.then(Instant::now);
                for j in 0..k_crt {
                    let src = &u_ref[j * total_out + g_start..j * total_out + g_start + t_len];
                    for (s, &v) in src.iter().enumerate() {
                        cw.tile_t[s * k_crt + j] = v;
                    }
                }
                tr_ns += elapsed_ns(tt);

                let tc = prof_en.then(Instant::now);
                for s in 0..t_len {
                    let u_row = &cw.tile_t[s * k_crt..(s + 1) * k_crt];
                    let mut q_est = 0.0f64;
                    if w == 26 {
                        let mut acc26 = [0_u128; 26];
                        for j in 0..k_crt {
                            let uj = u_row[j];
                            q_est += (uj as f64) * self.shared.inv_q_f64[j];
                            if uj == 0 {
                                continue;
                            }
                            let uj128 = uj as u128;
                            let qh: &[u64; 26] = self.shared.q_hat_mod_mp[j * 26..(j + 1) * 26]
                                .try_into()
                                .unwrap();
                            for t in 0..26 {
                                acc26[t] += uj128 * (qh[t] as u128);
                            }
                        }
                        cw.wide[27..52].fill(0);
                        let mut carry = 0u128;
                        for t in 0..26 {
                            let v = acc26[t] + carry;
                            cw.wide[t] = v as u64;
                            carry = v >> 64;
                        }
                        cw.wide[26] = carry as u64;
                    } else {
                        cw.acc[..w].fill(0);
                        for j in 0..k_crt {
                            let uj = u_row[j];
                            q_est += (uj as f64) * self.shared.inv_q_f64[j];
                            if uj == 0 {
                                continue;
                            }
                            let uj128 = uj as u128;
                            let qh = &self.shared.q_hat_mod_mp[j * w..(j + 1) * w];
                            for t in 0..w {
                                cw.acc[t] += uj128 * (qh[t] as u128);
                            }
                        }
                        cw.wide[w + 1..2 * w].fill(0);
                        let mut carry = 0u128;
                        for t in 0..w {
                            let v = cw.acc[t] + carry;
                            cw.wide[t] = v as u64;
                            carry = v >> 64;
                        }
                        cw.wide[w] = carry as u64;
                    }
                    spec.fold_wide_2w(&cw.wide[..2 * w], &mut cw.folded[..w]);

                    let q_int = (q_est + 0.25).floor() as u64;
                    spec.mul_u64_mod(&self.shared.q_mod_mp, q_int, &mut cw.q_term[..w]);
                    if let Some(ref mut ch) = ch_out {
                        let dst_off = (off + s) * w;
                        spec.sub_mod(&cw.folded[..w], &cw.q_term[..w], &mut ch[dst_off..dst_off + w]);
                    } else {
                        spec.sub_mod(&cw.folded[..w], &cw.q_term[..w], &mut cw.val_out[..w]);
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
                crt_ns += elapsed_ns(tc);
                off += t_len;
            }
            if prof_en {
                self.prof.extract_transpose_cpu_ns.fetch_add(tr_ns, Ordering::Relaxed);
                self.prof.crt_recon_cpu_ns.fetch_add(crt_ns.saturating_sub(bp_ns), Ordering::Relaxed);
                self.prof.block_prod_cpu_ns.fetch_add(bp_ns, Ordering::Relaxed);
            }
        };

        let u_ref = &scratch.u_mat[..req_len];
        let total_acc = if out_threads <= 1 {
            run_pass2_slice(
                0,
                total_out,
                u_ref,
                y_out.as_deref_mut().map(|s| &mut s[..total_out * w]),
                &mut scratch.crt_workers[0],
            );
            scratch.crt_workers[0].p_acc[..w].to_vec()
        } else {
            let out_chunk = total_out.div_ceil(out_threads);
            let pool = scratch.pool.as_ref().expect("WorkPool initialized");
            let cw_ptr = SyncMutPtr(scratch.crt_workers.as_mut_ptr());
            let y_ptr_opt = y_out.as_deref_mut().map(|y| SyncMutPtr(y.as_mut_ptr()));
            pool.scope_workers(out_threads, &|tid, _| {
                let my_base = tid * out_chunk;
                let cw = unsafe { &mut *cw_ptr.as_ptr().add(tid) };
                if my_base >= total_out {
                    cw.p_acc.fill(0);
                    cw.p_acc[0] = 1;
                    return;
                }
                let cnt = (total_out - my_base).min(out_chunk);
                let ch_out = y_ptr_opt.map(|yp| unsafe {
                    std::slice::from_raw_parts_mut(yp.as_ptr().add(my_base * w), cnt * w)
                });
                run_pass2_slice(my_base, cnt, u_ref, ch_out, cw);
            });
            if y_out.is_some() {
                spec.one()
            } else {
                let tbp = prof_en.then(Instant::now);
                let mut total = spec.one();
                let mut tmp = vec![0_u64; w];
                let mut prod = vec![0_u64; 2 * w];
                for cw in &scratch.crt_workers[..out_threads] {
                    spec.mul_mod_scratch(&total, &cw.p_acc[..w], &mut tmp, &mut prod);
                    total.copy_from_slice(&tmp);
                }
                if prof_en {
                    self.prof.block_prod_cpu_ns.fetch_add(elapsed_ns(tbp), Ordering::Relaxed);
                }
                total
            }
        };
        if prof_en {
            self.prof.pass2_wall_ns.fetch_add(elapsed_ns(t_p2), Ordering::Relaxed);
        }

        // Return reusable scratch (preserving largest allocation).
        {
            let mut guard = self.scratch.lock().unwrap();
            if scratch.u_mat.capacity() >= guard.u_mat.capacity() {
                *guard = scratch;
            }
        }

        Ok(total_acc)
    }

    pub fn middle_product_block_product(
        &self,
        spec: &MpSpec,
        r_window: &[u64],
        n_r: usize,
        total_out: usize,
    ) -> Result<Vec<u64>, String> {
        let view = PackedWindowView::contiguous(r_window, n_r, spec.limbs);
        self.execute_pass1_and_pass2(spec, view, total_out, None)
    }

    pub fn middle_product_block_product_view(
        &self,
        spec: &MpSpec,
        r_view: PackedWindowView<'_>,
        total_out: usize,
    ) -> Result<Vec<u64>, String> {
        self.execute_pass1_and_pass2(spec, r_view, total_out, None)
    }

    pub fn middle_product_blocks_view(
        &self,
        spec: &MpSpec,
        r_view: PackedWindowView<'_>,
        total_out: usize,
        y_out: &mut [u64],
    ) -> Result<(), String> {
        let _ = self.execute_pass1_and_pass2(spec, r_view, total_out, Some(y_out))?;
        Ok(())
    }
}

impl MiddleProductBackend for FlintMiddleProduct {
    fn l_len(&self) -> usize {
        self.l_len
    }

    fn n_u(&self) -> usize {
        self.n_u
    }

    fn m_blk(&self) -> usize {
        self.m_blk
    }

    fn middle_product_blocks(
        &self,
        spec: &MpSpec,
        r_window: &[u64],
        n_r: usize,
        total_out: usize,
        y_out: &mut [u64],
    ) -> Result<(), String> {
        let view = PackedWindowView::contiguous(r_window, n_r, spec.limbs);
        let _ = self.execute_pass1_and_pass2(spec, view, total_out, Some(y_out))?;
        Ok(())
    }
}

struct CachedFilterEntry {
    buf: AlignedF64Buf,
    transposed: bool,
    t_blk: usize,
}

#[derive(Default)]
struct StreamedScratch {
    u_bufs: Vec<AlignedF64Buf>,
    r_bufs: Vec<AlignedF64Buf>,
    halo_bufs: Vec<Vec<f64>>,
    cached_spectra: Vec<Option<CachedFilterEntry>>,
    acc_limbs: Vec<u64>,
    acc_q_est: Vec<f64>,
    crt_workers: Vec<CrtWorkerScratch>,
    pool: Option<WorkPool>,
}

/// Unified prime-wave-major streamed FLINT middle-product engine (D1 + D2 + D3).
///
/// - Zero-copy CRT extraction directly from `r_bufs` (no `wave_buf`).
/// - Scale-in-filter-reduction + 1-multiply AVX2+FMA pointwise products.
/// - Staggered `u_bufs`/`r_bufs` + stack-local L1 CRT scratch for M1619 (`w == 26`).
/// - Optional L2 wave-tiled C3 reduction (`tiled_c3`), budgeted filter-spectrum cache
///   (`cache_spectra`), prime-wave-major multi-block groups (`block_out` + `total_out > block_out`),
///   and wave-local reduced halo reuse (`reduced_halo`).
pub struct FlintStreamedMiddleProduct {
    shared: Arc<FlintCrtSharedCtx>,
    u_hat_packed: Arc<Vec<u64>>,
    conv_depth: usize,
    l_len: usize,
    n_u: usize,
    m_blk: usize,
    block_out: usize,
    workers: usize,
    wave_cap: usize,
    cache_spectra: usize,
    tiled_c3: bool,
    reduced_halo: bool,
    /// Pre-scaled filter reduction weights `(fused_scales[j] * 2^{64*t}) mod q_j` (~70 KiB total),
    /// absorbing `L^{-1} * w_inv_crt[j]` into filter reduction so pointwise multiply uses 1 mulmod.
    filter_limb_wts: Vec<Vec<u64>>,
    filter_split25_wts: Vec<Split25Wts>,
    scratch: std::sync::Mutex<StreamedScratch>,
    prof: Arc<ConvProfileAtomics>,
}

impl FlintStreamedMiddleProduct {
    pub fn build_with_shared(
        shared: Arc<FlintCrtSharedCtx>,
        spec: &MpSpec,
        u_hat_packed: Arc<Vec<u64>>,
        n_u: usize,
        conv_depth: usize,
        workers: usize,
    ) -> Result<Self, String> {
        Self::build_with_shared_wave(shared, spec, u_hat_packed, n_u, conv_depth, workers, 8)
    }

    pub fn build_with_shared_wave(
        shared: Arc<FlintCrtSharedCtx>,
        spec: &MpSpec,
        u_hat_packed: Arc<Vec<u64>>,
        n_u: usize,
        conv_depth: usize,
        workers: usize,
        wave_cap: usize,
    ) -> Result<Self, String> {
        Self::build_with_opts(
            shared,
            spec,
            u_hat_packed,
            n_u,
            conv_depth,
            workers,
            StreamedEngineOpts {
                wave_cap,
                ..Default::default()
            },
        )
    }

    pub fn build_with_opts(
        shared: Arc<FlintCrtSharedCtx>,
        spec: &MpSpec,
        u_hat_packed: Arc<Vec<u64>>,
        n_u: usize,
        conv_depth: usize,
        workers: usize,
        opts: StreamedEngineOpts,
    ) -> Result<Self, String> {
        let w = spec.limbs;
        assert_eq!(u_hat_packed.len(), n_u * w);
        let conv_depth = conv_depth.max(8);
        if conv_depth > shared.max_depth {
            return Err(format!(
                "conv_depth={conv_depth} exceeds FlintCrtSharedCtx max_depth={}",
                shared.max_depth
            ));
        }
        let l_len = 1usize << conv_depth;
        if l_len < n_u {
            return Err(format!("L={l_len} must be >= n_u={n_u}"));
        }
        let m_blk = l_len - n_u + 1;
        let block_out = if opts.block_out == 0 {
            m_blk
        } else {
            opts.block_out.clamp(1, m_blk)
        };
        let k_crt = shared.primes.len();
        let l_u64 = l_len as u64;
        let mut filter_limb_wts = Vec::with_capacity(k_crt);
        let mut filter_split25_wts = Vec::with_capacity(k_crt);
        for j in 0..k_crt {
            let qj = shared.primes[j];
            let l_inv = if conv_depth <= shared.fft_cache_depth {
                shared.ffts[j].l_inv_at(conv_depth)
            } else {
                inv_mod_u64(l_u64 % qj, qj)
                    .ok_or_else(|| format!("Failed to invert 2^{conv_depth} mod {qj}"))?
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

        let cache_spectra = opts.cache_spectra.min(k_crt);
        let init_scratch = StreamedScratch {
            cached_spectra: (0..cache_spectra).map(|_| None).collect(),
            ..Default::default()
        };

        Ok(Self {
            shared,
            u_hat_packed,
            conv_depth,
            l_len,
            n_u,
            m_blk,
            block_out,
            workers: workers.max(1),
            wave_cap: opts.wave_cap.clamp(1, 8),
            cache_spectra,
            tiled_c3: opts.tiled_c3,
            reduced_halo: opts.reduced_halo,
            filter_limb_wts,
            filter_split25_wts,
            scratch: std::sync::Mutex::new(init_scratch),
            prof: Arc::new(ConvProfileAtomics::default()),
        })
    }

    pub fn fft_count(&self) -> u64 {
        self.prof.fft_ops.load(Ordering::Relaxed)
    }

    pub fn profile_stats(&self) -> ConvProfileStats {
        let k_crt = self.shared.primes.len();
        let wave_w = self.workers.clamp(1, self.wave_cap).min(k_crt);
        self.prof
            .snapshot(self.l_len, k_crt, wave_w, self.workers)
    }

    fn execute_streamed(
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
        let num_blocks = total_out.div_ceil(self.block_out);
        let acc_w = w + 1;
        let max_blk_out = total_out.min(self.block_out);
        const TILE: usize = 64;
        const TILE_RED: usize = 512;

        // Group orientation determined by block 0 (the largest block in the group):
        // every subsequent block `b` has `out_cnt_b <= blk0_out`, so `t_blk_b <= group_t_blk`
        // and the filter spectrum computed once per wave is exact for all blocks in the group.
        let blk0_out = total_out.min(self.block_out);
        let group_t_blk = transposed_trunc_len(self.conv_depth, self.n_u, blk0_out, self.l_len);
        let group_transposed = !eds_transposed_fft_disabled() && group_t_blk < self.l_len;
        let filter_otrunc = if group_transposed { group_t_blk } else { self.l_len };
        let out_offset = if group_transposed { 0usize } else { self.n_u - 1 };

        self.prof.calls.fetch_add(1, Ordering::Relaxed);
        self.prof.blocks.fetch_add(num_blocks as u64, Ordering::Relaxed);
        self.prof.outputs.fetch_add(total_out as u64, Ordering::Relaxed);

        let ta = prof_en.then(Instant::now);
        let mut scratch = {
            let mut guard = self.scratch.lock().unwrap();
            std::mem::take(&mut *guard)
        };
        if scratch.cached_spectra.len() < self.cache_spectra {
            scratch.cached_spectra.resize_with(self.cache_spectra, || None);
        }
        while scratch.u_bufs.len() < wave_w {
            let idx = scratch.u_bufs.len();
            scratch
                .u_bufs
                .push(AlignedF64Buf::zeroed_staggered(self.l_len, ((2 * idx) % 32) * 160));
            scratch
                .r_bufs
                .push(AlignedF64Buf::zeroed_staggered(self.l_len, ((2 * idx + 1) % 32) * 160));
        }
        for i in 0..wave_w {
            if scratch.u_bufs[i].len() < self.l_len {
                scratch.u_bufs[i] =
                    AlignedF64Buf::zeroed_staggered(self.l_len, ((2 * i) % 32) * 160);
            }
            if scratch.r_bufs[i].len() < self.l_len {
                scratch.r_bufs[i] =
                    AlignedF64Buf::zeroed_staggered(self.l_len, ((2 * i + 1) % 32) * 160);
            }
        }
        let use_halo = self.reduced_halo && num_blocks > 1 && self.n_u > 1;
        if use_halo {
            let h_len = self.n_u - 1;
            while scratch.halo_bufs.len() < wave_w {
                scratch.halo_bufs.push(vec![0.0f64; h_len]);
            }
            for hb in &mut scratch.halo_bufs[..wave_w] {
                if hb.len() < h_len {
                    hb.resize(h_len, 0.0);
                }
            }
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
            scratch.crt_workers.push(CrtWorkerScratch::default());
        }
        for cw in &mut scratch.crt_workers[..max_out_threads] {
            cw.ensure(w, TILE * wave_w);
        }
        if self.workers > 1 && scratch.pool.is_none() {
            scratch.pool = Some(WorkPool::new(self.workers, 2000));
        }
        if prof_en {
            let last_b = num_blocks - 1;
            let last_out_base = last_b * self.block_out;
            let last_out_cnt = (total_out - last_out_base).min(self.block_out);
            let last_needed = (self.n_u - 1 + last_out_cnt).min(self.l_len);
            let unique_seq = ((last_b * self.block_out + last_needed).min(n_r)) as u64;
            self.prof.filter_unique_elems.fetch_add(self.n_u as u64, Ordering::Relaxed);
            self.prof.seq_unique_elems.fetch_add(unique_seq, Ordering::Relaxed);
            self.prof.worker_alloc_cpu_ns.fetch_add(elapsed_ns(ta), Ordering::Relaxed);
            let cached_bytes = scratch
                .cached_spectra
                .iter()
                .filter(|x| x.is_some())
                .count()
                * self.l_len
                * 8;
            let halo_bytes = if use_halo {
                wave_w * (self.n_u - 1) * 8
            } else {
                0
            };
            let buf_bytes = (2 * wave_w * self.l_len * 8
                + cached_bytes
                + halo_bytes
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

        // Prime-Wave-Major outer loop: each wave builds/leases high-depth contexts and filter
        // spectra ONCE, then streams all `num_blocks` consecutive blocks through Pass 1 + Pass 2.
        for w_idx in 0..num_waves {
            let wave_start = w_idx * wave_w;
            let wave_len = (k_crt - wave_start).min(wave_w);
            let is_first = w_idx == 0;
            let is_last = w_idx + 1 == num_waves;

            let t_wave_setup = prof_en.then(Instant::now);

            // Step A: Build/lease `wave_len` FFT contexts ONCE for all `num_blocks` in this wave.
            let transient_ffts: Vec<FlintPrimeFft> = if self.conv_depth <= self.shared.fft_cache_depth {
                Vec::new()
            } else if wave_len == 1 || self.workers <= 1 {
                let ta_c = prof_en.then(Instant::now);
                let out: Vec<FlintPrimeFft> = (0..wave_len)
                    .map(|t| {
                        let qj = self.shared.primes[wave_start + t];
                        FlintPrimeFft::new(qj, self.conv_depth)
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
                    let ctx = FlintPrimeFft::new(qj, self.conv_depth)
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

            // Step B: Prepare filter spectra for any uncached primes in this wave ONCE for all `num_blocks`.
            let mut cache_hit = [false; 8];
            let mut uncached_pairs = [(0usize, 0usize); 8];
            let mut uncached_cnt = 0usize;
            for (t, ch) in cache_hit.iter_mut().enumerate().take(wave_len) {
                let j = wave_start + t;
                let hit = j < scratch.cached_spectra.len()
                    && scratch.cached_spectra[j].as_ref().is_some_and(|e| {
                        e.transposed == group_transposed
                            && (!group_transposed || group_t_blk <= e.t_blk)
                    });
                *ch = hit;
                if !hit {
                    uncached_pairs[uncached_cnt] = (t, j);
                    uncached_cnt += 1;
                }
            }

            if uncached_cnt > 0 {
                self.prof
                    .fft_ops
                    .fetch_add(uncached_cnt as u64, Ordering::Relaxed);
                self.prof
                    .filter_fft_recomputes
                    .fetch_add(uncached_cnt as u64, Ordering::Relaxed);

                let active_uncached = &uncached_pairs[..uncached_cnt];
                if self.tiled_c3 {
                    // Wave-tiled C3 filter reduction: reads `u_hat_packed` ONCE across all uncached
                    // primes in this wave in L2-resident tiles of `TILE_RED = 512` (~104 KiB).
                    let n_u = self.n_u;
                    let red_threads = self.workers.min(n_u.div_ceil(TILE_RED).max(1));
                    let chunk = n_u.div_ceil(red_threads).next_multiple_of(8);
                    let u_ptr = SyncMutPtr(scratch.u_bufs.as_mut_ptr());
                    let u_hat_ref = &self.u_hat_packed;
                    let run_filter_tile_range = |start: usize, end: usize| {
                        let tr = prof_en.then(Instant::now);
                        let mut i0 = start;
                        while i0 < end {
                            let cnt = (end - i0).min(TILE_RED);
                            let src = &u_hat_ref[i0 * w..(i0 + cnt) * w];
                            for &(t, j) in active_uncached {
                                let qj = self.shared.primes[j];
                                let r50 = self.shared.r_neg_50[j];
                                let r2q = self.shared.r2_mod_q[j];
                                let buf = unsafe { &mut *u_ptr.as_ptr().add(t) };
                                let bs = buf.as_mut_slice();
                                if group_transposed {
                                    let dst_lo = n_u - (i0 + cnt);
                                    reduce_slice_rev_to_f64(
                                        &mut bs[dst_lo..dst_lo + cnt],
                                        src,
                                        w,
                                        &self.filter_limb_wts[j],
                                        &self.filter_split25_wts[j],
                                        qj,
                                        r50,
                                        r2q,
                                    );
                                } else {
                                    reduce_slice_to_f64(
                                        &mut bs[i0..i0 + cnt],
                                        src,
                                        w,
                                        &self.filter_limb_wts[j],
                                        &self.filter_split25_wts[j],
                                        qj,
                                        r50,
                                        r2q,
                                    );
                                }
                            }
                            i0 += cnt;
                        }
                        if prof_en {
                            let a_ns = elapsed_ns(tr);
                            self.prof.reduce_pack_cpu_ns.fetch_add(a_ns, Ordering::Relaxed);
                            self.prof.reduce_arith_cpu_ns.fetch_add(a_ns, Ordering::Relaxed);
                        }
                    };
                    if red_threads <= 1 {
                        run_filter_tile_range(0, n_u);
                    } else {
                        let pool = scratch.pool.as_ref().expect("WorkPool initialized");
                        pool.scope_workers(red_threads, &|tid, _| {
                            let start = (tid * chunk).min(n_u);
                            let end = (start + chunk).min(n_u);
                            if start < end {
                                run_filter_tile_range(start, end);
                            }
                        });
                    }
                    if prof_en {
                        self.prof
                            .filter_reductions
                            .fetch_add((uncached_cnt * n_u) as u64, Ordering::Relaxed);
                        for &(_, j) in active_uncached {
                            if !uses_fast_50bit_fold(w, self.shared.r_neg_50[j]) {
                                self.prof
                                    .fallback_prime_reductions
                                    .fetch_add(n_u as u64, Ordering::Relaxed);
                            }
                        }
                    }

                    // Filter forward FFTs in parallel across `active_uncached`.
                    let fft_thr = effective_fft_workers(self.conv_depth, uncached_cnt, self.workers);
                    let pre_reduce_u = num_blocks >= 8;
                    let run_filter_fft = |idx: usize| {
                        let (t, j) = active_uncached[idx];
                        let u_buf = unsafe { &mut *u_ptr.as_ptr().add(t) };
                        let tff = prof_en.then(Instant::now);
                        wave_ffts[t].fft_forward_at(self.conv_depth, u_buf, self.n_u, filter_otrunc);
                        if pre_reduce_u || j < self.cache_spectra {
                            wave_ffts[t].reduce_spectrum_half_at(
                                self.conv_depth,
                                u_buf,
                                filter_otrunc,
                            );
                        }
                        if prof_en {
                            self.prof
                                .filter_fft_cpu_ns
                                .fetch_add(elapsed_ns(tff), Ordering::Relaxed);
                        }
                    };
                    if fft_thr <= 1 {
                        for idx in 0..uncached_cnt {
                            run_filter_fft(idx);
                        }
                    } else {
                        let pool = scratch.pool.as_ref().expect("WorkPool initialized");
                        pool.scope_workers(fft_thr, &|tid, _| {
                            let mut idx = tid;
                            while idx < uncached_cnt {
                                run_filter_fft(idx);
                                idx += fft_thr;
                            }
                        });
                    }
                } else {
                    // Non-tiled per-prime filter reduction + filter FFT.
                    let u_ptr = SyncMutPtr(scratch.u_bufs.as_mut_ptr());
                    let pre_reduce_u = num_blocks >= 8;
                    let run_filter_prime = |idx: usize| {
                        let (t, j) = active_uncached[idx];
                        let qj = self.shared.primes[j];
                        let r50 = self.shared.r_neg_50[j];
                        let r2q = self.shared.r2_mod_q[j];
                        let u_buf = unsafe { &mut *u_ptr.as_ptr().add(t) };
                        let (z1_ns, a1_ns, z1_b) = fill_reduced_f64_buf(
                            u_buf,
                            &self.u_hat_packed,
                            self.n_u,
                            self.n_u,
                            w,
                            &self.filter_limb_wts[j],
                            &self.filter_split25_wts[j],
                            qj,
                            r50,
                            r2q,
                            false,
                            group_transposed,
                            prof_en,
                        );
                        let tff = prof_en.then(Instant::now);
                        wave_ffts[t].fft_forward_at(self.conv_depth, u_buf, self.n_u, filter_otrunc);
                        if pre_reduce_u || j < self.cache_spectra {
                            wave_ffts[t].reduce_spectrum_half_at(
                                self.conv_depth,
                                u_buf,
                                filter_otrunc,
                            );
                        }
                        let ffft_ns = elapsed_ns(tff);
                        if prof_en {
                            self.prof
                                .reduce_pack_cpu_ns
                                .fetch_add(z1_ns + a1_ns, Ordering::Relaxed);
                            self.prof
                                .reduce_zero_copy_cpu_ns
                                .fetch_add(z1_ns, Ordering::Relaxed);
                            self.prof
                                .reduce_arith_cpu_ns
                                .fetch_add(a1_ns, Ordering::Relaxed);
                            self.prof
                                .filter_reductions
                                .fetch_add(self.n_u as u64, Ordering::Relaxed);
                            self.prof.zeroed_bytes.fetch_add(z1_b, Ordering::Relaxed);
                            if !uses_fast_50bit_fold(w, r50) {
                                self.prof
                                    .fallback_prime_reductions
                                    .fetch_add(self.n_u as u64, Ordering::Relaxed);
                            }
                            self.prof
                                .filter_fft_cpu_ns
                                .fetch_add(ffft_ns, Ordering::Relaxed);
                        }
                    };
                    if uncached_cnt == 1 || self.workers <= 1 {
                        for idx in 0..uncached_cnt {
                            run_filter_prime(idx);
                        }
                    } else {
                        let pool = scratch.pool.as_ref().expect("WorkPool initialized");
                        pool.scope_workers(uncached_cnt, &|tid, _| {
                            run_filter_prime(tid);
                        });
                    }
                }

                // Populate budgeted spectrum cache for any `j < self.cache_spectra` computed on this wave.
                for &(t, j) in active_uncached {
                    if j < scratch.cached_spectra.len() && scratch.cached_spectra[j].is_none() {
                        let ta_c = prof_en.then(Instant::now);
                        let mut copy_buf = AlignedF64Buf::zeroed_staggered(
                            self.l_len,
                            ((2 * (j % 16)) % 32) * 160,
                        );
                        copy_buf.as_mut_slice()[..filter_otrunc]
                            .copy_from_slice(&scratch.u_bufs[t].as_slice()[..filter_otrunc]);
                        scratch.cached_spectra[j] = Some(CachedFilterEntry {
                            buf: copy_buf,
                            transposed: group_transposed,
                            t_blk: filter_otrunc,
                        });
                        cache_hit[t] = true;
                        if prof_en {
                            self.prof
                                .worker_alloc_cpu_ns
                                .fetch_add(elapsed_ns(ta_c), Ordering::Relaxed);
                        }
                    }
                }
            }
            if prof_en {
                self.prof
                    .pass1_wall_ns
                    .fetch_add(elapsed_ns(t_wave_setup), Ordering::Relaxed);
            }

            // Step C: Stream all `num_blocks` consecutive blocks through this wave's primes!
            let mut prev_overlap = 0usize;
            for b in 0..num_blocks {
                let r_base = b * self.block_out;
                let out_base = b * self.block_out;
                let out_cnt = (total_out - out_base).min(self.block_out);
                let needed_in = (self.n_u - 1 + out_cnt).min(self.l_len);
                let avail = n_r.saturating_sub(r_base).min(needed_in);
                let t_blk = if group_transposed {
                    transposed_trunc_len(self.conv_depth, self.n_u, out_cnt, self.l_len)
                        .min(group_t_blk)
                } else {
                    self.l_len
                };
                let cur_overlap = if use_halo && b > 0 {
                    prev_overlap.min(avail)
                } else {
                    0
                };
                let fresh_cnt = avail - cur_overlap;
                let next_overlap = if use_halo && b + 1 < num_blocks {
                    avail.saturating_sub(self.block_out).min(self.n_u - 1)
                } else {
                    0
                };
                let fresh_view = r_view.subrange(r_base + cur_overlap, fresh_cnt);

                self.prof
                    .fft_ops
                    .fetch_add((wave_len * 2) as u64, Ordering::Relaxed);

                // Step C1 + C2: Sequence reduction + FFT + 1-mul pointwise + inverse FFT.
                let t_p1 = prof_en.then(Instant::now);

                if cur_overlap > 0 {
                    let r_ptr = SyncMutPtr(scratch.r_bufs.as_mut_ptr());
                    let h_ptr = SyncMutPtr(scratch.halo_bufs.as_mut_ptr());
                    let copy_halo_in = |t: usize| {
                        let tc = prof_en.then(Instant::now);
                        let rb = unsafe { &mut *r_ptr.as_ptr().add(t) };
                        let hb = unsafe { &*h_ptr.as_ptr().add(t) };
                        rb.as_mut_slice()[..cur_overlap].copy_from_slice(&hb[..cur_overlap]);
                        if prof_en {
                            let ns = elapsed_ns(tc);
                            self.prof.reduce_pack_cpu_ns.fetch_add(ns, Ordering::Relaxed);
                            self.prof.reduce_zero_copy_cpu_ns.fetch_add(ns, Ordering::Relaxed);
                            self.prof
                                .copied_bytes
                                .fetch_add((cur_overlap * 8) as u64, Ordering::Relaxed);
                            self.prof
                                .overlap_reused_elems
                                .fetch_add(cur_overlap as u64, Ordering::Relaxed);
                        }
                    };
                    if wave_len == 1 || self.workers <= 1 {
                        for t in 0..wave_len {
                            copy_halo_in(t);
                        }
                    } else {
                        let pool = scratch.pool.as_ref().expect("WorkPool initialized");
                        pool.scope_workers(wave_len, &|tid, _| {
                            copy_halo_in(tid);
                        });
                    }
                }

                if self.tiled_c3 && fresh_cnt > 0 {
                    // Wave-tiled C3 sequence reduction: reads `fresh_view` ONCE across all `wave_len` primes!
                    let red_threads = self.workers.min(fresh_cnt.div_ceil(TILE_RED).max(1));
                    let chunk = fresh_cnt.div_ceil(red_threads).next_multiple_of(8);
                    let r_ptr = SyncMutPtr(scratch.r_bufs.as_mut_ptr());
                    let run_seq_tile_range = |start: usize, end: usize| {
                        let tr = prof_en.then(Instant::now);
                        let mut i0 = start;
                        while i0 < end {
                            let cnt = (end - i0).min(TILE_RED);
                            let tile_v = fresh_view.subrange(i0, cnt);
                            for t in 0..wave_len {
                                let j = wave_start + t;
                                let rb = unsafe { &mut *r_ptr.as_ptr().add(t) };
                                reduce_window_to_f64(
                                    &mut rb.as_mut_slice()[cur_overlap + i0..cur_overlap + i0 + cnt],
                                    tile_v,
                                    &self.shared.limb_wts[j],
                                    &self.shared.split25_wts[j],
                                    self.shared.primes[j],
                                    self.shared.r_neg_50[j],
                                    self.shared.r2_mod_q[j],
                                );
                            }
                            i0 += cnt;
                        }
                        if prof_en {
                            let a_ns = elapsed_ns(tr);
                            self.prof.reduce_pack_cpu_ns.fetch_add(a_ns, Ordering::Relaxed);
                            self.prof.reduce_arith_cpu_ns.fetch_add(a_ns, Ordering::Relaxed);
                        }
                    };
                    if red_threads <= 1 {
                        run_seq_tile_range(0, fresh_cnt);
                    } else {
                        let pool = scratch.pool.as_ref().expect("WorkPool initialized");
                        pool.scope_workers(red_threads, &|tid, _| {
                            let start = (tid * chunk).min(fresh_cnt);
                            let end = (start + chunk).min(fresh_cnt);
                            if start < end {
                                run_seq_tile_range(start, end);
                            }
                        });
                    }
                    if prof_en {
                        self.prof
                            .seq_reductions
                            .fetch_add((wave_len * fresh_cnt) as u64, Ordering::Relaxed);
                        for t in 0..wave_len {
                            let j = wave_start + t;
                            if !uses_fast_50bit_fold(w, self.shared.r_neg_50[j]) {
                                self.prof
                                    .fallback_prime_reductions
                                    .fetch_add(fresh_cnt as u64, Ordering::Relaxed);
                            }
                        }
                    }
                }

                // Per-prime sequence FFT + pointwise multiply + inverse FFT (and non-tiled reduce if `!tiled_c3`).
                {
                    let r_ptr = SyncMutPtr(scratch.r_bufs.as_mut_ptr());
                    let u_bufs_ref = &scratch.u_bufs[..wave_len];
                    let cached_ref = &scratch.cached_spectra[..];
                    let h_ptr_opt = if next_overlap > 0 {
                        Some(SyncMutPtr(scratch.halo_bufs.as_mut_ptr()))
                    } else {
                        None
                    };
                    let run_seq_prime = |t: usize| {
                        let j = wave_start + t;
                        let qj = self.shared.primes[j];
                        let r50 = self.shared.r_neg_50[j];
                        let r2q = self.shared.r2_mod_q[j];
                        let fft = &wave_ffts[t];
                        let r_buf = unsafe { &mut *r_ptr.as_ptr().add(t) };

                        let mut z2_ns = 0u64;
                        let mut a2_ns = 0u64;
                        let mut z2_b = 0u64;
                        if !self.tiled_c3 {
                            let tz = prof_en.then(Instant::now);
                            let bs = r_buf.as_mut_slice();
                            if avail < t_blk {
                                bs[avail..t_blk].fill(0.0);
                                z2_b = ((t_blk - avail) * 8) as u64;
                            }
                            z2_ns = elapsed_ns(tz);
                            let ta2 = prof_en.then(Instant::now);
                            if fresh_cnt > 0 {
                                reduce_window_to_f64(
                                    &mut bs[cur_overlap..avail],
                                    fresh_view,
                                    &self.shared.limb_wts[j],
                                    &self.shared.split25_wts[j],
                                    qj,
                                    r50,
                                    r2q,
                                );
                            }
                            a2_ns = elapsed_ns(ta2);
                        } else if avail < t_blk {
                            let tz = prof_en.then(Instant::now);
                            r_buf.as_mut_slice()[avail..t_blk].fill(0.0);
                            z2_b = ((t_blk - avail) * 8) as u64;
                            z2_ns = elapsed_ns(tz);
                        }

                        if let Some(hp) = h_ptr_opt {
                            let tc = prof_en.then(Instant::now);
                            let hb = unsafe { &mut *hp.as_ptr().add(t) };
                            hb[..next_overlap].copy_from_slice(
                                &r_buf.as_slice()[self.block_out..self.block_out + next_overlap],
                            );
                            let cp_ns = elapsed_ns(tc);
                            z2_ns += cp_ns;
                            if prof_en {
                                self.prof
                                    .copied_bytes
                                    .fetch_add((next_overlap * 8) as u64, Ordering::Relaxed);
                            }
                        }

                        let u_spec: &AlignedF64Buf = if cache_hit[t] {
                            &cached_ref[j].as_ref().unwrap().buf
                        } else {
                            &u_bufs_ref[t]
                        };
                        let u_half_reduced = cache_hit[t] || num_blocks >= 8 || j < self.cache_spectra;

                        let (sfft_ns, pm_ns, ifft_ns) = if group_transposed {
                            let tsf = prof_en.then(Instant::now);
                            fft.ifft_tr_at(self.conv_depth, r_buf, t_blk);
                            let sfft_ns = elapsed_ns(tsf);

                            let tpm = prof_en.then(Instant::now);
                            if u_half_reduced {
                                fft.point_mul_unit_trunc_at(self.conv_depth, r_buf, u_spec, t_blk);
                            } else {
                                fft.point_mul_unit_safe_trunc_at(
                                    self.conv_depth,
                                    r_buf,
                                    u_spec,
                                    t_blk,
                                );
                            }
                            let pm_ns = elapsed_ns(tpm);

                            let tif = prof_en.then(Instant::now);
                            fft.fft_tr_at(self.conv_depth, r_buf, out_cnt, t_blk);
                            let ifft_ns = elapsed_ns(tif);
                            (sfft_ns, pm_ns, ifft_ns)
                        } else {
                            let tsf = prof_en.then(Instant::now);
                            fft.fft_forward_at(self.conv_depth, r_buf, avail.max(1), self.l_len);
                            let sfft_ns = elapsed_ns(tsf);

                            let tpm = prof_en.then(Instant::now);
                            if u_half_reduced {
                                fft.point_mul_unit_trunc_at(
                                    self.conv_depth,
                                    r_buf,
                                    u_spec,
                                    self.l_len,
                                );
                            } else {
                                fft.point_mul_unit_safe_trunc_at(
                                    self.conv_depth,
                                    r_buf,
                                    u_spec,
                                    self.l_len,
                                );
                            }
                            let pm_ns = elapsed_ns(tpm);

                            let tif = prof_en.then(Instant::now);
                            let prod_len = self.n_u + avail.max(1) - 1;
                            let ifft_trunc = prod_len.min(self.l_len);
                            fft.fft_inverse_at(self.conv_depth, r_buf, ifft_trunc);
                            let ifft_ns = elapsed_ns(tif);
                            (sfft_ns, pm_ns, ifft_ns)
                        };

                        if prof_en {
                            if !self.tiled_c3 {
                                self.prof
                                    .reduce_pack_cpu_ns
                                    .fetch_add(z2_ns + a2_ns, Ordering::Relaxed);
                                self.prof
                                    .reduce_arith_cpu_ns
                                    .fetch_add(a2_ns, Ordering::Relaxed);
                                self.prof
                                    .seq_reductions
                                    .fetch_add(fresh_cnt as u64, Ordering::Relaxed);
                                if !uses_fast_50bit_fold(w, r50) {
                                    self.prof
                                        .fallback_prime_reductions
                                        .fetch_add(fresh_cnt as u64, Ordering::Relaxed);
                                }
                            } else if z2_ns > 0 {
                                self.prof.reduce_pack_cpu_ns.fetch_add(z2_ns, Ordering::Relaxed);
                            }
                            if z2_ns > 0 {
                                self.prof
                                    .reduce_zero_copy_cpu_ns
                                    .fetch_add(z2_ns, Ordering::Relaxed);
                            }
                            if z2_b > 0 {
                                self.prof.zeroed_bytes.fetch_add(z2_b, Ordering::Relaxed);
                            }
                            self.prof.seq_fft_cpu_ns.fetch_add(sfft_ns, Ordering::Relaxed);
                            self.prof.point_mul_cpu_ns.fetch_add(pm_ns, Ordering::Relaxed);
                            self.prof.ifft_cpu_ns.fetch_add(ifft_ns, Ordering::Relaxed);
                        }
                    };

                    let seq_thr = effective_fft_workers(self.conv_depth, wave_len, self.workers);
                    if seq_thr <= 1 {
                        for t in 0..wave_len {
                            run_seq_prime(t);
                        }
                    } else {
                        let pool = scratch.pool.as_ref().expect("WorkPool initialized");
                        pool.scope_workers(seq_thr, &|tid, _| {
                            let mut t = tid;
                            while t < wave_len {
                                run_seq_prime(t);
                                t += seq_thr;
                            }
                        });
                    }
                }
                prev_overlap = next_overlap;
                if prof_en {
                    self.prof
                        .pass1_wall_ns
                        .fetch_add(elapsed_ns(t_p1), Ordering::Relaxed);
                }

                // Step C3: Wave Additive CRT Accumulate directly from staggered `r_bufs[0..wave_len]`!
                let t_p2 = prof_en.then(Instant::now);
                let r_bufs_ref = &scratch.r_bufs[..wave_len];
                let out_threads = self.workers.min(out_cnt.div_ceil(TILE).max(1));
                let run_wave_crt_slice = |my_base: usize,
                                          cnt: usize,
                                          acc_l_slice: &mut [u64],
                                          acc_q_slice: &mut [f64],
                                          mut ch_y: Option<&mut [u64]>,
                                          cw: &mut CrtWorkerScratch| {
                    let mut tr_ns = 0u64;
                    let mut crt_ns = 0u64;
                    let mut bp_ns = 0u64;

                    if w == 26 && wave_len <= 8 {
                        // L1 stack-resident scratch for M1619: zero heap pointer indirection or false sharing.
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
                    run_wave_crt_slice(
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
                        run_wave_crt_slice(my_base, cnt, l_ch, q_ch, ch_y, cw);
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

    pub fn middle_product_block_product(
        &self,
        spec: &MpSpec,
        r_window: &[u64],
        n_r: usize,
        total_out: usize,
    ) -> Result<Vec<u64>, String> {
        let view = PackedWindowView::contiguous(r_window, n_r, spec.limbs);
        self.execute_streamed(spec, view, total_out, None)
    }

    pub fn middle_product_block_product_view(
        &self,
        spec: &MpSpec,
        r_view: PackedWindowView<'_>,
        total_out: usize,
    ) -> Result<Vec<u64>, String> {
        self.execute_streamed(spec, r_view, total_out, None)
    }

    pub fn middle_product_blocks_view(
        &self,
        spec: &MpSpec,
        r_view: PackedWindowView<'_>,
        total_out: usize,
        y_out: &mut [u64],
    ) -> Result<(), String> {
        let _ = self.execute_streamed(spec, r_view, total_out, Some(y_out))?;
        Ok(())
    }
}

impl MiddleProductBackend for FlintStreamedMiddleProduct {
    fn l_len(&self) -> usize {
        self.l_len
    }

    fn n_u(&self) -> usize {
        self.n_u
    }

    fn m_blk(&self) -> usize {
        self.m_blk
    }

    fn middle_product_blocks(
        &self,
        spec: &MpSpec,
        r_window: &[u64],
        n_r: usize,
        total_out: usize,
        y_out: &mut [u64],
    ) -> Result<(), String> {
        let view = PackedWindowView::contiguous(r_window, n_r, spec.limbs);
        let _ = self.execute_streamed(spec, view, total_out, Some(y_out))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::config::mod_pos;
    use super::*;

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
    fn gate2_flint_matches_schoolbook_middle_product() {
        for &(p, n_u, depth, total_out) in &[
            (41usize, 6usize, 8usize, 8usize),
            (1279usize, 60usize, 8usize, 140usize),
            (1619usize, 110usize, 8usize, 190usize),
            (1619usize, 260usize, 10usize, 500usize),
        ] {
            let spec = MpSpec::new(p);
            let w = spec.limbs;
            let n_r = total_out + n_u - 1;

            let mut u_hat = vec![0_u64; n_u * w];
            let mut rng = 0x1234_5678_9abc_def0u64;
            for k in 0..n_u {
                for t in 0..w {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    u_hat[k * w + t] = rng;
                }
                u_hat[k * w + w - 1] &= spec.top_mask;
                spec.canonicalize_in_place(&mut u_hat[k * w..(k + 1) * w]);
            }

            let mut r_window = vec![0_u64; n_r * w];
            for i in 0..n_r {
                for t in 0..w {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    r_window[i * w + t] = rng;
                }
                r_window[i * w + w - 1] &= spec.top_mask;
                spec.canonicalize_in_place(&mut r_window[i * w..(i + 1) * w]);
            }

            let engine = MiddleProductEngine::build(&spec, &u_hat, n_u, depth, 0, 2).unwrap();
            let mut got = vec![0_u64; total_out * w];
            engine
                .middle_product_blocks(&spec, &r_window, n_r, total_out, &mut got)
                .unwrap();

            let expected = schoolbook_middle_product(&spec, &u_hat, &r_window, n_u, total_out);
            assert_eq!(got, expected, "Gate 2 mismatch p={p}");

            let u_arc = Arc::new(u_hat.clone());
            let streamed = MiddleProductEngine::build_with_shared_owned_wave_opts(
                None, &spec, u_arc, n_u, depth, 0, true, 4, 8, None,
            )
            .unwrap();
            let mut got_s = vec![0_u64; total_out * w];
            streamed
                .middle_product_blocks(&spec, &r_window, n_r, total_out, &mut got_s)
                .unwrap();
            assert_eq!(got_s, expected, "Gate 2 streamed mismatch p={p}");

            let prod_s = streamed
                .middle_product_block_product(&spec, &r_window, n_r, total_out)
                .unwrap();
            let prod_c = engine
                .middle_product_block_product(&spec, &r_window, n_r, total_out)
                .unwrap();
            assert_eq!(prod_s, prod_c, "Gate 2 block_product mismatch p={p}");
        }
    }

    #[test]
    fn p0_crt_adversarial_bound_exact() {
        // Adversarial near-maximal operands `M_p - 1` test exactness of Q >= 8 * n_u * M_p^2 and q_int.
        for &(p, n_u, depth, total_out) in &[(41usize, 12usize, 8usize, 20usize), (1619usize, 64usize, 8usize, 40usize)] {
            let spec = MpSpec::new(p);
            let w = spec.limbs;
            let n_r = total_out + n_u - 1;
            let max_elem = spec.from_integer(&(&spec.m_full - Integer::from(1)));
            let mut u_hat = vec![0_u64; n_u * w];
            let mut r_win = vec![0_u64; n_r * w];
            for k in 0..n_u {
                u_hat[k * w..(k + 1) * w].copy_from_slice(&max_elem);
            }
            for i in 0..n_r {
                r_win[i * w..(i + 1) * w].copy_from_slice(&max_elem);
            }
            let engine = MiddleProductEngine::build(&spec, &u_hat, n_u, depth, 0, 2).unwrap();
            let mut got = vec![0_u64; total_out * w];
            engine.middle_product_blocks(&spec, &r_win, n_r, total_out, &mut got).unwrap();
            let expected = schoolbook_middle_product(&spec, &u_hat, &r_win, n_u, total_out);
            assert_eq!(got, expected, "adversarial M_p-1 CRT mismatch p={p}");
        }
    }

    #[test]
    fn p3a_reduction_and_overlap_boundaries() {
        // 1. Word and 50-bit boundary widths including w > 60 multi-chunk AVX2 reduction (p=3900 -> w=61).
        let test_primes: &[u64] = &[
            (1u64 << 50) - 1,                     // delta = 1
            (1u64 << 50) - ((1u64 << 30) - 1),   // delta = 2^30 - 1
            (1u64 << 50) - ((1u64 << 36) - 1),   // delta = 2^36 - 1 (exact fast AVX2 fold ceiling)
            (1u64 << 50) - ((1u64 << 40) - 1),   // delta = 2^40 - 1 (3-step scalar fold ceiling)
            (1u64 << 50) - (1u64 << 42) - 12345, // delta >= 2^40 -> generic `% q` fallback
        ];

        for &p in &[49usize, 50, 51, 63, 64, 65, 127, 1619, 3900] {
            let spec = MpSpec::new(p);
            let w = spec.limbs;
            let count = 11usize; // tests 2x4 vectors + 3 scalar tail elements
            let mut elems = vec![0_u64; count * w];
            // [0]: 0
            // [1]: M_p - 1 (all ones if below M_p, else top limb near mask)
            let mp_m1 = spec.from_integer(&(&spec.m_full - Integer::from(1)));
            elems[w..2 * w].copy_from_slice(&mp_m1);
            // [2]: 2^50 - 1 (maximal base-2^50 single digit)
            elems[2 * w] = (1u64 << 50) - 1;
            // [3..11]: deterministic pseudo-random canonical values
            let mut rng = 0xfeed_face_cafe_babeu64 ^ (p as u64);
            for i in 3..count {
                for t in 0..w {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    elems[i * w + t] = rng;
                }
                elems[i * w + w - 1] &= spec.top_mask;
                spec.canonicalize_in_place(&mut elems[i * w..(i + 1) * w]);
            }

            let expected_ints: Vec<Integer> = (0..count)
                .map(|i| spec.to_integer(&elems[i * w..(i + 1) * w]))
                .collect();

            for &q in test_primes {
                let r50 = (1u64 << 50) - q;
                let r2q = (((r50 as u128) * (r50 as u128)) % (q as u128)) as u64;
                let mut wts = Vec::with_capacity(w);
                let step64 = ((1u128 << 64) % (q as u128)) as u64;
                let mut cur = 1u64;
                for _ in 0..w {
                    wts.push(cur);
                    cur = mul_mod_u64(cur, step64, q);
                }
                let sw = Split25Wts::new(w, q);

                // Near-q values directly inserted into first 4 elements when p >= 50
                let mut test_elems = elems.clone();
                if p >= 50 {
                    let q_m1 = spec.from_integer(&Integer::from(q - 1));
                    let q_exact = spec.from_integer(&Integer::from(q));
                    test_elems[3 * w..4 * w].copy_from_slice(&q_m1);
                    test_elems[4 * w..5 * w].copy_from_slice(&q_exact);
                }
                let gmp_vals: Vec<u64> = (0..count)
                    .map(|i| {
                        let iv = if p >= 50 && (i == 3 || i == 4) {
                            spec.to_integer(&test_elems[i * w..(i + 1) * w])
                        } else {
                            expected_ints[i].clone()
                        };
                        Integer::from(&iv % q).to_u64().unwrap()
                    })
                    .collect();

                for tail_cnt in 0..=8usize {
                    let c = tail_cnt.min(count);
                    let buf_len = 16usize;
                    let mut buf = AlignedF64Buf::zeroed(buf_len);
                    buf.as_mut_slice().fill(12345.0); // dirty buffer to verify tail-only zeroing
                    fill_reduced_f64_buf(
                        &mut buf,
                        &test_elems,
                        c,
                        buf_len,
                        w,
                        &wts,
                        &sw,
                        q,
                        r50,
                        r2q,
                        false,
                        false,
                        false,
                    );
                    let got: Vec<u64> = buf.as_slice()[..c].iter().map(|&x| x as u64).collect();
                    assert_eq!(got, gmp_vals[..c], "fill_reduced mismatch p={p} q={q} count={c}");
                    for (z_idx, &zv) in buf.as_slice()[c..].iter().enumerate() {
                        assert_eq!(zv, 0.0, "tail not zeroed p={p} c={c} z={z_idx}");
                    }
                }
                // Directly test scalar 4x vs portable SIMD dot25 across all elements regardless of env flags.
                let mut simd_fwd = vec![0.0_f64; count];
                let mut simd_rev = vec![0.0_f64; count];
                dispatch!(Level::new(), simd => reduce_slice_simd_dot25::<_, false>(simd, &mut simd_fwd, &test_elems, w, &wts, &sw, q, r50, r2q));
                dispatch!(Level::new(), simd => reduce_slice_simd_dot25::<_, true>(simd, &mut simd_rev, &test_elems, w, &wts, &sw, q, r50, r2q));
                for idx in 0..count {
                    assert_eq!(simd_fwd[idx] as u64, gmp_vals[idx], "simd fwd mismatch p={p} q={q} idx={idx}");
                    assert_eq!(simd_rev[count - 1 - idx] as u64, gmp_vals[idx], "simd rev mismatch p={p} q={q} idx={idx}");
                }
                for idx in (0..count).step_by(4) {
                    if idx + 4 <= count {
                        let r4 = &test_elems[idx * w..(idx + 4) * w];
                        let sc4 = reduce_limbs_4x_mod_50(r4, w, &wts, q, r50, r2q);
                        assert_eq!(&sc4[..], &gmp_vals[idx..idx + 4], "scalar 4x mismatch p={p} q={q}");
                    }
                }
            }
        }

        // 2. Actual M1619 67-prime pool + multi-block cached & streamed overlap boundaries.
        let spec = MpSpec::new(1619);
        let w = spec.limbs;
        let depth = 8usize; // L = 256
        let n_u = 90usize; // overlap h = 89, m_blk = 167 -> tests 1..5 blocks + partial tails
        let mut u_hat = vec![0_u64; n_u * w];
        let mut rng = 0x1357_2468_ace0_bdbdu64;
        for k in 0..n_u {
            for t in 0..w {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                u_hat[k * w + t] = rng;
            }
            u_hat[k * w + w - 1] &= spec.top_mask;
            spec.canonicalize_in_place(&mut u_hat[k * w..(k + 1) * w]);
        }
        let max_out = 720usize; // up to 5 blocks
        let max_nr = max_out + n_u - 1;
        let mut r_full = vec![0_u64; max_nr * w];
        for i in 0..max_nr {
            for t in 0..w {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                r_full[i * w + t] = rng;
            }
            r_full[i * w + w - 1] &= spec.top_mask;
            spec.canonicalize_in_place(&mut r_full[i * w..(i + 1) * w]);
        }

        let u_arc = Arc::new(u_hat.clone());
        let shared = Arc::new(FlintCrtSharedCtx::new(&spec, depth, n_u, 0).unwrap());
        let cached = MiddleProductEngine::build_with_shared_owned_wave_opts(
            Some(Arc::clone(&shared)), &spec, Arc::clone(&u_arc), n_u, depth, 0, false, 4, 8, None,
        ).unwrap();
        let streamed = MiddleProductEngine::build_with_shared_owned_wave_opts(
            Some(shared), &spec, u_arc, n_u, depth, 0, true, 4, 8, None,
        ).unwrap();

        for &total_out in &[1usize, 166, 167, 168, 334, 505, 720] {
            let n_r = total_out + n_u - 1;
            let expected = schoolbook_middle_product(&spec, &u_hat, &r_full[..n_r * w], n_u, total_out);
            let mut got_c = vec![0_u64; total_out * w];
            let mut got_s = vec![0_u64; total_out * w];
            cached.middle_product_blocks(&spec, &r_full[..n_r * w], n_r, total_out, &mut got_c).unwrap();
            streamed.middle_product_blocks(&spec, &r_full[..n_r * w], n_r, total_out, &mut got_s).unwrap();
            assert_eq!(got_c, expected, "cached multi-block overlap mismatch total_out={total_out}");
            assert_eq!(got_s, expected, "streamed multi-block mismatch total_out={total_out}");
        }
    }

    #[test]
    fn p3c_transposed_truncated_matches_schoolbook() {
        // Test depth > 8 (L=1024, 2048) where transposed T_blk < L is selected in both cached & streamed modes.
        let spec = MpSpec::new(1619);
        let w = spec.limbs;
        for &(depth, n_u, max_out) in &[(10usize, 220usize, 370usize), (11usize, 500usize, 800usize)] {
            let mut u_hat = vec![0_u64; n_u * w];
            let mut rng = 0x517c_c1b7_2722_0a95u64 ^ (depth as u64);
            for k in 0..n_u {
                for t in 0..w {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    u_hat[k * w + t] = rng;
                }
                u_hat[k * w + w - 1] &= spec.top_mask;
                spec.canonicalize_in_place(&mut u_hat[k * w..(k + 1) * w]);
            }
            let max_nr = max_out + n_u - 1;
            let mut r_full = vec![0_u64; max_nr * w];
            for i in 0..max_nr {
                for t in 0..w {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    r_full[i * w + t] = rng;
                }
                r_full[i * w + w - 1] &= spec.top_mask;
                spec.canonicalize_in_place(&mut r_full[i * w..(i + 1) * w]);
            }

            let u_arc = Arc::new(u_hat.clone());
            let shared = Arc::new(FlintCrtSharedCtx::new(&spec, depth, n_u, 0).unwrap());
            let cached_tr = MiddleProductEngine::build_with_shared_owned_wave_opts(
                Some(Arc::clone(&shared)),
                &spec,
                Arc::clone(&u_arc),
                n_u,
                depth,
                0,
                false,
                4,
                8,
                Some(max_out),
            )
            .unwrap();
            let streamed_tr = MiddleProductEngine::build_with_shared_owned_wave_opts(
                Some(Arc::clone(&shared)),
                &spec,
                Arc::clone(&u_arc),
                n_u,
                depth,
                0,
                true,
                4,
                8,
                Some(max_out),
            )
            .unwrap();
            let cached_std = MiddleProductEngine::build_with_shared_owned_wave_opts(
                Some(shared),
                &spec,
                u_arc,
                n_u,
                depth,
                0,
                false,
                4,
                8,
                None,
            )
            .unwrap();

            for &out_cnt in &[1usize, 137, max_out] {
                let n_r = out_cnt + n_u - 1;
                let expected = schoolbook_middle_product(&spec, &u_hat, &r_full[..n_r * w], n_u, out_cnt);
                let mut got_c_tr = vec![0_u64; out_cnt * w];
                let mut got_s_tr = vec![0_u64; out_cnt * w];
                let mut got_std = vec![0_u64; out_cnt * w];
                cached_tr.middle_product_blocks(&spec, &r_full[..n_r * w], n_r, out_cnt, &mut got_c_tr).unwrap();
                streamed_tr.middle_product_blocks(&spec, &r_full[..n_r * w], n_r, out_cnt, &mut got_s_tr).unwrap();
                cached_std.middle_product_blocks(&spec, &r_full[..n_r * w], n_r, out_cnt, &mut got_std).unwrap();
                assert_eq!(got_c_tr, expected, "cached transposed mismatch depth={depth} out={out_cnt}");
                assert_eq!(got_s_tr, expected, "streamed transposed mismatch depth={depth} out={out_cnt}");
                assert_eq!(got_std, expected, "cached standard mismatch depth={depth} out={out_cnt}");
            }

            // Also test truncated r_window where n_r < max_out + n_u - 1 (partial tail zeros).
            let partial_nr = max_out + n_u - 1 - 17;
            let mut r_partial_padded = vec![0_u64; (max_out + n_u - 1) * w];
            r_partial_padded[..partial_nr * w].copy_from_slice(&r_full[..partial_nr * w]);
            let expected_part = schoolbook_middle_product(&spec, &u_hat, &r_partial_padded, n_u, max_out);
            let mut got_part_c = vec![0_u64; max_out * w];
            let mut got_part_s = vec![0_u64; max_out * w];
            cached_tr.middle_product_blocks(&spec, &r_full[..partial_nr * w], partial_nr, max_out, &mut got_part_c).unwrap();
            streamed_tr.middle_product_blocks(&spec, &r_full[..partial_nr * w], partial_nr, max_out, &mut got_part_s).unwrap();
            assert_eq!(got_part_c, expected_part, "cached transposed partial n_r mismatch depth={depth}");
            assert_eq!(got_part_s, expected_part, "streamed transposed partial n_r mismatch depth={depth}");
        }
    }

    #[test]
    fn d1_packed_ring_window_wrap_alignment_matches_exact() {
        let spec = MpSpec::new(1619);
        let w = spec.limbs;
        let depth = 9usize; // L = 512
        let n_u = 113usize; // odd, non-multiple of 4
        let out_cnt = 157usize; // tests multiple wrap alignments
        let n_r = out_cnt + n_u - 1;
        let cap = n_r;

        let mut u_hat = vec![0_u64; n_u * w];
        let mut r_full = vec![0_u64; (n_r + 300) * w];
        let mut rng = 0xabcd_1234_5678_ef01u64;
        for c in u_hat.chunks_exact_mut(w) {
            for limb in c.iter_mut() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *limb = rng;
            }
            c[w - 1] &= spec.top_mask;
            spec.canonicalize_in_place(c);
        }
        for c in r_full.chunks_exact_mut(w) {
            for limb in c.iter_mut() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *limb = rng;
            }
            c[w - 1] &= spec.top_mask;
            spec.canonicalize_in_place(c);
        }

        let u_arc = Arc::new(u_hat.clone());
        let shared = Arc::new(FlintCrtSharedCtx::new(&spec, depth, n_u, 0).unwrap());
        let cached = MiddleProductEngine::build_with_shared_owned_wave_opts(
            Some(Arc::clone(&shared)),
            &spec,
            Arc::clone(&u_arc),
            n_u,
            depth,
            0,
            false,
            4,
            8,
            None,
        )
        .unwrap();
        let streamed = MiddleProductEngine::build_with_shared_owned_wave_opts(
            Some(shared),
            &spec,
            u_arc,
            n_u,
            depth,
            0,
            true,
            4,
            8,
            None,
        )
        .unwrap();

        let mut ring = PackedRingWindow::new(cap, w);
        let (s1, s2) = ring.mut_slices_for(0, n_r);
        assert!(s2.is_empty());
        s1.copy_from_slice(&r_full[..n_r * w]);

        let mut base = 0usize;
        // Advance through 5 steps of varying non-4-aligned lengths to hit every wrap residue mod 4.
        for &step in &[0usize, 13, 37, 61, 79] {
            if step > 0 {
                ring.advance(step);
                let ov = n_r - step;
                let (d1, d2) = ring.mut_slices_for(ov, step);
                let n1 = d1.len() / w;
                let n2 = d2.len() / w;
                assert_eq!(n1 + n2, step);
                let src_base = base + n_r;
                if n1 > 0 {
                    d1.copy_from_slice(&r_full[src_base * w..(src_base + n1) * w]);
                }
                if n2 > 0 {
                    d2.copy_from_slice(&r_full[(src_base + n1) * w..(src_base + step) * w]);
                }
                base += step;
            }
            let view = ring.view(0, n_r);
            let expected = schoolbook_middle_product(&spec, &u_hat, &r_full[base * w..(base + n_r) * w], n_u, out_cnt);
            let mut got_c = vec![0_u64; out_cnt * w];
            let mut got_s = vec![0_u64; out_cnt * w];
            cached.middle_product_blocks_view(&spec, view, out_cnt, &mut got_c).unwrap();
            streamed.middle_product_blocks_view(&spec, view, out_cnt, &mut got_s).unwrap();
            assert_eq!(got_c, expected, "ring cached mismatch base={base}");
            assert_eq!(got_s, expected, "ring streamed mismatch base={base}");

            let prod_c = cached.middle_product_block_product_view(&spec, view, out_cnt).unwrap();
            let prod_s = streamed.middle_product_block_product_view(&spec, view, out_cnt).unwrap();
            assert_eq!(prod_c, prod_s, "ring block_product mismatch base={base}");
        }
    }

    #[test]
    fn d2_d3_tiled_cache_multiblock_halo_match_schoolbook() {
        let spec = MpSpec::new(1619);
        let w = spec.limbs;
        // depth = 10 -> L = 1024; n_u = 259 -> m_blk = 766.
        // Test BOTH cyclic (block_out = m_blk = 766) AND decoupled transposed (block_out = 500 < 766),
        // across S = 1..4 blocks (including partial tail blocks), tiled_c3, cache_spectra = 0/12/67,
        // wave_cap = 4/8, and reduced_halo = false/true, on wrapped circular PackedRingWindow!
        let depth = 10usize;
        let n_u = 259usize;
        let max_out = 1650usize; // > 3 blocks of 500, > 2 blocks of 766
        let max_nr = max_out + n_u - 1;

        let mut u_hat = vec![0_u64; n_u * w];
        let mut r_full = vec![0_u64; (max_nr + 200) * w];
        let mut rng = 0xd2d3_beef_cafe_0123u64;
        for c in u_hat.chunks_exact_mut(w) {
            for limb in c.iter_mut() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *limb = rng;
            }
            c[w - 1] &= spec.top_mask;
            spec.canonicalize_in_place(c);
        }
        for c in r_full.chunks_exact_mut(w) {
            for limb in c.iter_mut() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *limb = rng;
            }
            c[w - 1] &= spec.top_mask;
            spec.canonicalize_in_place(c);
        }

        let u_arc = Arc::new(u_hat.clone());
        // Use fft_cache_depth = 8 < conv_depth = 10 to ALSO exercise transient high-depth FFT context reuse!
        let shared = Arc::new(
            FlintCrtSharedCtx::new_with_cache_depth(&spec, depth, 8, n_u, 0).unwrap(),
        );

        let configs = [
            StreamedEngineOpts { wave_cap: 8, block_out: 0, cache_spectra: 0, tiled_c3: true, reduced_halo: false },
            StreamedEngineOpts { wave_cap: 8, block_out: 0, cache_spectra: 12, tiled_c3: true, reduced_halo: true },
            StreamedEngineOpts { wave_cap: 8, block_out: 500, cache_spectra: 16, tiled_c3: true, reduced_halo: false },
            StreamedEngineOpts { wave_cap: 8, block_out: 500, cache_spectra: 67, tiled_c3: true, reduced_halo: true },
            StreamedEngineOpts { wave_cap: 4, block_out: 500, cache_spectra: 8, tiled_c3: false, reduced_halo: true },
        ];

        // Put r_full into a wrapped ring buffer starting at offset 73 (non-4-aligned!).
        let mut ring = PackedRingWindow::new(max_nr, w);
        ring.advance(73);
        let (d1, d2) = ring.mut_slices_for(0, max_nr);
        let n1 = d1.len() / w;
        d1.copy_from_slice(&r_full[..n1 * w]);
        if !d2.is_empty() {
            d2.copy_from_slice(&r_full[n1 * w..max_nr * w]);
        }

        for (ci, &opts) in configs.iter().enumerate() {
            let eng = MiddleProductEngine::build_with_streamed_opts(
                Some(Arc::clone(&shared)),
                &spec,
                Arc::clone(&u_arc),
                n_u,
                depth,
                0,
                4,
                opts,
            )
            .unwrap();

            // Run two consecutive calls to exercise both cache population (call 1) and cache hits (call 2),
            // including partial tail outputs!
            for &total_out in &[1137usize, max_out, 319usize] {
                let n_r = total_out + n_u - 1;
                let view = ring.view(0, n_r);
                let expected = schoolbook_middle_product(&spec, &u_hat, &r_full[..n_r * w], n_u, total_out);
                let mut got = vec![0_u64; total_out * w];
                eng.middle_product_blocks_view(&spec, view, total_out, &mut got).unwrap();
                assert_eq!(got, expected, "D2/D3 config #{ci} ({opts:?}) total_out={total_out} mismatch");

                let got_prod = eng.middle_product_block_product_view(&spec, view, total_out).unwrap();
                let mut exp_prod = spec.one();
                let mut tmp = vec![0_u64; w];
                let mut prod = vec![0_u64; 2 * w];
                for s in 0..total_out {
                    spec.mul_mod_scratch(&exp_prod, &expected[s * w..(s + 1) * w], &mut tmp, &mut prod);
                    exp_prod.copy_from_slice(&tmp);
                }
                assert_eq!(got_prod, exp_prod, "D2/D3 config #{ci} block_product mismatch");
            }
        }
    }

    #[test]
    #[ignore = "manual reduction micro-benchmark"]
    fn p3a_isolated_reduce_bench() {
        let spec = MpSpec::new(1619);
        let w = spec.limbs;
        assert_eq!(w, 26);
        let ctx = FlintCrtSharedCtx::new(&spec, 22, 1_658_882, 0).unwrap();
        let k_crt = ctx.primes.len();
        let count = 65_536usize;
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut src = vec![0u64; count * w];
        for i in 0..count {
            for t in 0..w {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                src[i * w + t] = rng;
            }
            src[i * w + w - 1] &= spec.top_mask;
            spec.canonicalize_in_place(&mut src[i * w..(i + 1) * w]);
        }
        let mut buf = AlignedF64Buf::zeroed(count);
        let trials = 5usize;
        type BenchFn<'a> = Box<dyn FnMut(&mut [f64]) + 'a>;
        let mut bench = |name: &str, mut f: BenchFn<'_>| {
            let mut times_ms = Vec::with_capacity(trials);
            let mut chk = 0.0f64;
            for _ in 0..trials {
                let t0 = Instant::now();
                f(buf.as_mut_slice());
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                times_ms.push(ms);
                chk += buf.as_slice()[17];
            }
            times_ms.sort_by(|a, b| a.total_cmp(b));
            let total_reds = (count * k_crt) as f64;
            let med_ms = times_ms[trials / 2];
            let med_ns = (med_ms * 1e6) / total_reds;
            eprintln!(
                "[p3a-bench] {name:<28} min={:.2}ms med={:.2}ms max={:.2}ms med={:.2}ns/elem (chk={:.0})",
                times_ms[0], med_ms, times_ms[trials - 1], med_ns, chk
            );
        };
        bench(
            "A1_scalar_u128_fixed_fold",
            Box::new(|bs| {
                for j in 0..k_crt {
                    let q = ctx.primes[j];
                    let r50 = ctx.r_neg_50[j];
                    let r2q = ctx.r2_mod_q[j];
                    let wts = &ctx.limb_wts[j];
                    for idx in (0..count).step_by(4) {
                        let res = reduce_limbs_4x_mod_50(&src[idx * w..(idx + 4) * w], w, wts, q, r50, r2q);
                        bs[idx] = res[0] as f64;
                        bs[idx + 1] = res[1] as f64;
                        bs[idx + 2] = res[2] as f64;
                        bs[idx + 3] = res[3] as f64;
                    }
                }
            }),
        );
        bench(
            "C3_prod_simd_dot25",
            Box::new(|bs| {
                for j in 0..k_crt {
                    let q = ctx.primes[j];
                    let r50 = ctx.r_neg_50[j];
                    let r2q = ctx.r2_mod_q[j];
                    let wts = &ctx.limb_wts[j];
                    let sw = &ctx.split25_wts[j];
                    dispatch!(Level::new(), simd => reduce_slice_simd_dot25::<_, false>(simd, &mut bs[..count], &src, w, wts, sw, q, r50, r2q));
                }
            }),
        );
    }

    /// Fold an integer of `len <= 67` limbs modulo `M_p = 2^p - 1` cleanly into `spec.limbs`.
    fn fold_multi_limb_mod_mp(spec: &MpSpec, limbs: &[u64], dst: &mut [u64]) {
        let w = spec.limbs;
        dst.fill(0);
        // Process from high to low `2w`-sized or general carry folding:
        // First accumulate `limbs[0..2w]` via `fold_wide_2w`, then fold `limbs[2w..]` shifted by `2*w*64 - p` bits.
        if limbs.len() <= 2 * w {
            let mut wide = vec![0_u64; 2 * w];
            wide[..limbs.len()].copy_from_slice(limbs);
            spec.fold_wide_2w(&wide, dst);
            return;
        }
        let mut wide = vec![0_u64; 2 * w];
        wide.copy_from_slice(&limbs[..2 * w]);
        spec.fold_wide_2w(&wide, dst);
        // Any remaining limbs `t >= 2 * w` have weight `2^{64 * t} mod (2^p - 1) = 2^{(64 * t) % p}`.
        let mut tmp = vec![0_u64; w];
        for (idx, &val) in limbs[2 * w..].iter().enumerate() {
            if val == 0 {
                continue;
            }
            let shift_bits = (64 * (2 * w + idx)) % spec.p;
            let li = shift_bits >> 6;
            let bo = shift_bits & 63;
            tmp.fill(0);
            tmp[li] = val << bo;
            if bo != 0 {
                let hi = val >> (64 - bo);
                if li + 1 < w {
                    tmp[li + 1] = hi;
                } else {
                    // Wrap bit `w * 64` back by `2^{w*64 - p}` via simple wide fold
                    let mut w2 = vec![0_u64; 2 * w];
                    w2[w] = hi;
                    let mut folded_hi = vec![0_u64; w];
                    spec.fold_wide_2w(&w2, &mut folded_hi);
                    let mut acc_t = vec![0_u64; w];
                    spec.add_mod(dst, &folded_hi, &mut acc_t);
                    dst.copy_from_slice(&acc_t);
                }
            }
            // Fold any bits >= p in `tmp`
            let mut w2 = vec![0_u64; 2 * w];
            w2[..w].copy_from_slice(&tmp);
            let mut folded = vec![0_u64; w];
            spec.fold_wide_2w(&w2, &mut folded);
            let mut sum = vec![0_u64; w];
            spec.add_mod(dst, &folded, &mut sum);
            dst.copy_from_slice(&sum);
        }
    }

    #[test]
    fn p3d_flint_multi_mod_crt_matches_exact() {
        let spec = MpSpec::new(1619);
        let w = spec.limbs;
        let ctx = FlintCrtSharedCtx::new(&spec, 10, 256, 0).unwrap();
        let k_crt = ctx.primes.len();
        let len = 37usize;
        let mut rng = 0xdead_beef_1234_5678u64;
        let mut x = vec![0_u64; len * w];
        for i in 0..len {
            for t in 0..w {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                x[i * w + t] = rng;
            }
            x[i * w + w - 1] &= spec.top_mask;
            spec.canonicalize_in_place(&mut x[i * w..(i + 1) * w]);
        }

        let flint_crt = crate::stage2::eds_bgs::flint_ffi::FlintMpnCrtCtx::new(
            &ctx.primes,
            crate::stage2::eds_bgs::flint_ffi::FLINT_MPN_CRT_MOD
                | crate::stage2::eds_bgs::flint_ffi::FLINT_MPN_CRT_CRT,
        );
        let mut tmp = vec![0_u64; 16384];
        let mut residues = vec![0_u64; k_crt * len];
        flint_crt.multi_mod_vec(&mut residues, len, &x, w, len, Some(&mut tmp));

        for j in 0..k_crt {
            let mut f64_buf = AlignedF64Buf::zeroed(len);
            reduce_slice_to_f64(
                f64_buf.as_mut_slice(),
                &x,
                w,
                &ctx.limb_wts[j],
                &ctx.split25_wts[j],
                ctx.primes[j],
                ctx.r_neg_50[j],
                ctx.r2_mod_q[j],
            );
            for i in 0..len {
                assert_eq!(residues[j * len + i], f64_buf.as_slice()[i] as u64, "multi_mod mismatch j={j} i={i}");
            }
        }

        // Test exact roundtrip reconstruction via multi_crt_vec + Mersenne fold.
        let out_stride = k_crt;
        let mut raw_recon = vec![0_u64; len * out_stride];
        flint_crt.multi_crt_vec(&mut raw_recon, out_stride, &residues, len, len, Some(&mut tmp));
        let mut folded = vec![0_u64; w];
        for i in 0..len {
            fold_multi_limb_mod_mp(&spec, &raw_recon[i * out_stride..(i + 1) * out_stride], &mut folded);
            assert_eq!(&folded[..], &x[i * w..(i + 1) * w], "multi_crt roundtrip mismatch i={i}");
        }

        // Also test full 67-prime multi-limb values (< Q_prod / 16, 52 limbs = 2*w) with additive CRT,
        // and directly test `fold_multi_limb_mod_mp` on 67 random limbs against bit-by-bit mod M_p.
        let ctx_full = FlintCrtSharedCtx::new(&spec, 22, 1_658_882, 0).unwrap();
        let k_full = ctx_full.primes.len();
        let flint_full = crate::stage2::eds_bgs::flint_ffi::FlintMpnCrtCtx::new(
            &ctx_full.primes,
            crate::stage2::eds_bgs::flint_ffi::FLINT_MPN_CRT_MOD
                | crate::stage2::eds_bgs::flint_ffi::FLINT_MPN_CRT_CRT,
        );
        let big_limbs = 51usize;
        let mut x_big = vec![0_u64; len * big_limbs];
        for i in 0..len {
            for t in 0..big_limbs {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                x_big[i * big_limbs + t] = rng;
            }
            x_big[i * big_limbs + big_limbs - 1] &= (1u64 << 52) - 1;
        }
        let mut res_big = vec![0_u64; k_full * len];
        let mut raw_big = vec![0_u64; len * k_full];
        flint_full.multi_mod_vec(&mut res_big, len, &x_big, big_limbs, len, Some(&mut tmp));
        flint_full.multi_crt_vec(&mut raw_big, k_full, &res_big, len, len, Some(&mut tmp));
        let mut wide_tmp = vec![0_u64; w];
        let mut q_term = vec![0_u64; w];
        let mut y_add = vec![0_u64; w];
        for i in 0..len {
            let mut q_est = 0.0f64;
            let mut wide = vec![0_u64; 2 * w];
            let mut acc = vec![0_u128; w];
            for j in 0..k_full {
                let rj = ((res_big[j * len + i] as u128) * (ctx_full.w_inv_crt[j] as u128)
                    % (ctx_full.primes[j] as u128)) as u64;
                q_est += (rj as f64) * ctx_full.inv_q_f64[j];
                if rj != 0 {
                    for t in 0..w {
                        acc[t] += (rj as u128) * (ctx_full.q_hat_mod_mp[j * w + t] as u128);
                    }
                }
            }
            let mut carry = 0u128;
            for t in 0..w {
                let v = acc[t] + carry;
                wide[t] = v as u64;
                carry = v >> 64;
            }
            wide[w] = carry as u64;
            finalize_crt_elem(&spec, &ctx_full, &wide, q_est, &mut wide_tmp, &mut q_term, &mut y_add);
            fold_multi_limb_mod_mp(&spec, &raw_big[i * k_full..(i + 1) * k_full], &mut folded);
            assert_eq!(folded, y_add, "67-prime 51-limb fold vs additive CRT mismatch i={i}");
        }

        // Stress `fold_multi_limb_mod_mp` on full 67-limb inputs against exact per-bit 2^bit % M_p folding.
        let mut limbs67 = vec![0_u64; 67];
        for idx in 0..16 {
            for limb in &mut limbs67 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *limb = rng;
            }
            fold_multi_limb_mod_mp(&spec, &limbs67, &mut folded);
            let mut ref_acc = vec![0_u64; w];
            let mut bit_val = vec![0_u64; w];
            let mut sum = vec![0_u64; w];
            for (t, &word) in limbs67.iter().enumerate() {
                for b in 0..64 {
                    if ((word >> b) & 1) != 0 {
                        let pos = (t * 64 + b) % spec.p;
                        bit_val.fill(0);
                        bit_val[pos >> 6] = 1u64 << (pos & 63);
                        spec.add_mod(&ref_acc, &bit_val, &mut sum);
                        ref_acc.copy_from_slice(&sum);
                    }
                }
            }
            assert_eq!(folded, ref_acc, "67-limb fold bit-reference mismatch idx={idx}");
        }
    }

    #[test]
    #[ignore = "manual multi-prime convolution benchmark"]
    fn p3d_multiprime_conv_bench() {
        use crate::stage2::eds_bgs::flint_ffi::{
            FLINT_MPN_CRT_CRT, FLINT_MPN_CRT_MOD, FlintMpnCrtCtx,
        };
        let spec = MpSpec::new(1619);
        let spec_ref = &spec;
        let w = spec.limbs;
        let ctx = FlintCrtSharedCtx::new(&spec, 22, 1_658_882, 0).unwrap();
        let k_crt = ctx.primes.len();
        let flint_all = FlintMpnCrtCtx::new(&ctx.primes, FLINT_MPN_CRT_MOD | FLINT_MPN_CRT_CRT);
        let crt_g8: Vec<FlintMpnCrtCtx> = ctx
            .primes
            .chunks(8)
            .map(|ch| FlintMpnCrtCtx::new(ch, FLINT_MPN_CRT_MOD))
            .collect();
        let crt_g16: Vec<FlintMpnCrtCtx> = ctx
            .primes
            .chunks(16)
            .map(|ch| FlintMpnCrtCtx::new(ch, FLINT_MPN_CRT_MOD))
            .collect();

        for &(label, n_elems, trials) in &[("L3_65k", 65_536usize, 3usize), ("DRAM_1M", 1_048_576usize, 2usize)] {
            let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ (n_elems as u64);
            let mut x = vec![0_u64; n_elems * w];
            for i in 0..n_elems {
                for t in 0..w {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    x[i * w + t] = rng;
                }
                x[i * w + w - 1] &= spec.top_mask;
                spec.canonicalize_in_place(&mut x[i * w..(i + 1) * w]);
            }

            // Benchmark buffers: group buffer `[16][tile_max]` or `[67][n_elems]` for full-matrix vs grouped
            let mut res_mat_f64 = vec![0.0_f64; k_crt * n_elems];
            let mut res_mat_u64 = vec![0_u64; k_crt * n_elems];
            let mut tmp = vec![0_u64; 16384];
            let total_reds = (n_elems * k_crt) as f64;

            eprintln!("=== P3d Pass 1 ({label}, N={n_elems}, K={k_crt}, 1-thread & 8-thread) ===");

            // Variant A: Current C3 AVX2 prime-major (1-thread & 8-thread)
            for &threads in &[1usize, 8usize] {
                let mut best = f64::MAX;
                for _ in 0..trials {
                    let t0 = Instant::now();
                    if threads == 1 {
                        for j in 0..k_crt {
                            reduce_slice_to_f64(
                                &mut res_mat_f64[j * n_elems..(j + 1) * n_elems],
                                &x,
                                w,
                                &ctx.limb_wts[j],
                                &ctx.split25_wts[j],
                                ctx.primes[j],
                                ctx.r_neg_50[j],
                                ctx.r2_mod_q[j],
                            );
                        }
                    } else {
                        let next_j = AtomicUsize::new(0);
                        let rows: Vec<std::sync::Mutex<&mut [f64]>> = res_mat_f64
                            .chunks_mut(n_elems)
                            .map(std::sync::Mutex::new)
                            .collect();
                        std::thread::scope(|s| {
                            for _ in 0..threads {
                                s.spawn(|| loop {
                                    let j = next_j.fetch_add(1, Ordering::Relaxed);
                                    if j >= k_crt {
                                        break;
                                    }
                                    let mut row = rows[j].lock().unwrap();
                                    reduce_slice_to_f64(
                                        &mut row,
                                        &x,
                                        w,
                                        &ctx.limb_wts[j],
                                        &ctx.split25_wts[j],
                                        ctx.primes[j],
                                        ctx.r_neg_50[j],
                                        ctx.r2_mod_q[j],
                                    );
                                });
                            }
                        });
                    }
                    best = best.min(t0.elapsed().as_secs_f64());
                }
                eprintln!(
                    "[p3d-p1] {label} VariantA_C3_PrimeMajor ({threads}T): {:.2}ms ({:.2}ns/red)",
                    best * 1e3,
                    best * 1e9 / total_reds
                );
            }

            // Variant B: Current C3 AVX2 coefficient-tiled + prime groups G in {8, 16, 67}
            for &tile in &[256usize, 1024, 4096, 16384, 65536] {
                if tile > n_elems {
                    continue;
                }
                for &g in &[8usize, 16, 67] {
                    // Single-thread tiled across groups -> out[j * n_elems + tile_start..tile_end]
                    let mut best_1t = f64::MAX;
                    for _ in 0..trials {
                        let t0 = Instant::now();
                        for j0 in (0..k_crt).step_by(g) {
                            let j1 = (j0 + g).min(k_crt);
                            for i0 in (0..n_elems).step_by(tile) {
                                let cnt = (n_elems - i0).min(tile);
                                for j in j0..j1 {
                                    reduce_slice_to_f64(
                                        &mut res_mat_f64[j * n_elems + i0..j * n_elems + i0 + cnt],
                                        &x[i0 * w..],
                                        w,
                                        &ctx.limb_wts[j],
                                        &ctx.split25_wts[j],
                                        ctx.primes[j],
                                        ctx.r_neg_50[j],
                                        ctx.r2_mod_q[j],
                                    );
                                }
                            }
                        }
                        best_1t = best_1t.min(t0.elapsed().as_secs_f64());
                    }

                    // 8-thread tiled: workers take disjoint coefficient super-tiles `(i0..i0+tile)`!
                    // Using split rows by prime or atomic `(j0, i0)` pairs -> safe disjoint slices via raw wrapper or chunked tiles:
                    // Even simpler: each worker handles a disjoint slice of `x` (`n_elems / 8`), stepping by `tile` inside its slice,
                    // writing into a per-worker `u64`/`f64` group buffer OR directly into disjoint column windows!
                    // Actually test exact 8-worker disjoint-input cache-tiled into worker-local `[g][tile]` scratch (which mirrors a real tiled Pass 1!)
                    let mut best_8t = f64::MAX;
                    for _ in 0..trials {
                        let t0 = Instant::now();
                        let chunk = n_elems.div_ceil(8);
                        std::thread::scope(|s| {
                            for wid in 0..8 {
                                let start = wid * chunk;
                                let end = (start + chunk).min(n_elems);
                                let x_ref = &x;
                                let ctx_ref = &ctx;
                                s.spawn(move || {
                                    let mut local = vec![0.0_f64; g * tile];
                                    for j0 in (0..k_crt).step_by(g) {
                                        let j1 = (j0 + g).min(k_crt);
                                        for i0 in (start..end).step_by(tile) {
                                            let cnt = (end - i0).min(tile);
                                            for (dj, j) in (j0..j1).enumerate() {
                                                reduce_slice_to_f64(
                                                    &mut local[dj * tile..dj * tile + cnt],
                                                    &x_ref[i0 * w..],
                                                    w,
                                                    &ctx_ref.limb_wts[j],
                                                    &ctx_ref.split25_wts[j],
                                                    ctx_ref.primes[j],
                                                    ctx_ref.r_neg_50[j],
                                                    ctx_ref.r2_mod_q[j],
                                                );
                                            }
                                            std::hint::black_box(&local[0]);
                                        }
                                    }
                                });
                            }
                        });
                        best_8t = best_8t.min(t0.elapsed().as_secs_f64());
                    }
                    eprintln!(
                        "[p3d-p1] {label} VariantB_C3_Tiled T={tile:<5} G={g:<2}: 1T={:.2}ms ({:.2}ns/red) 8T_local={:.2}ms ({:.2}ns/red)",
                        best_1t * 1e3,
                        best_1t * 1e9 / total_reds,
                        best_8t * 1e3,
                        best_8t * 1e9 / total_reds,
                    );
                }
            }

            // Variant C: FLINT multi_mod_vec all-67 primes per tile (+ u64->f64 cast)
            for &tile in &[256usize, 1024, 4096, 16384, 65536] {
                if tile > n_elems {
                    continue;
                }
                let mut best_c = f64::MAX;
                for _ in 0..trials {
                    let t0 = Instant::now();
                    for i0 in (0..n_elems).step_by(tile) {
                        let cnt = (n_elems - i0).min(tile);
                        flint_all.multi_mod_vec(
                            &mut res_mat_u64[i0..],
                            n_elems,
                            &x[i0 * w..],
                            w,
                            cnt,
                            Some(&mut tmp),
                        );
                        for j in 0..k_crt {
                            let src_row = &res_mat_u64[j * n_elems + i0..j * n_elems + i0 + cnt];
                            let dst_row = &mut res_mat_f64[j * n_elems + i0..j * n_elems + i0 + cnt];
                            for (d, &v) in dst_row.iter_mut().zip(src_row.iter()) {
                                *d = v as f64;
                            }
                        }
                    }
                    best_c = best_c.min(t0.elapsed().as_secs_f64());
                }
                eprintln!(
                    "[p3d-p1] {label} VariantC_FLINT_All67 T={tile:<5} (1T): {:.2}ms ({:.2}ns/red)",
                    best_c * 1e3,
                    best_c * 1e9 / total_reds
                );
            }

            // Variant D: FLINT multi_mod_vec in groups G = 8, 16 per tile (1T and 8T)
            for &tile in &[1024usize, 4096, 16384] {
                if tile > n_elems {
                    continue;
                }
                for (g_name, groups, g) in &[("G8", &crt_g8[..], 8usize), ("G16", &crt_g16[..], 16usize)] {
                    let mut best_1t = f64::MAX;
                    for _ in 0..trials {
                        let t0 = Instant::now();
                        for (gi, gc) in groups.iter().enumerate() {
                            let j0 = gi * g;
                            for i0 in (0..n_elems).step_by(tile) {
                                let cnt = (n_elems - i0).min(tile);
                                gc.multi_mod_vec(
                                    &mut res_mat_u64[j0 * n_elems + i0..],
                                    n_elems,
                                    &x[i0 * w..],
                                    w,
                                    cnt,
                                    Some(&mut tmp),
                                );
                                for dj in 0..gc.num_primes() {
                                    let j = j0 + dj;
                                    let src_row = &res_mat_u64[j * n_elems + i0..j * n_elems + i0 + cnt];
                                    let dst_row = &mut res_mat_f64[j * n_elems + i0..j * n_elems + i0 + cnt];
                                    for (d, &v) in dst_row.iter_mut().zip(src_row.iter()) {
                                        *d = v as f64;
                                    }
                                }
                            }
                        }
                        best_1t = best_1t.min(t0.elapsed().as_secs_f64());
                    }
                    let mut best_8t = f64::MAX;
                    for _ in 0..trials {
                        let t0 = Instant::now();
                        let chunk = n_elems.div_ceil(8);
                        std::thread::scope(|s| {
                            for wid in 0..8 {
                                let start = wid * chunk;
                                let end = (start + chunk).min(n_elems);
                                let x_ref = &x;
                                s.spawn(move || {
                                    let mut local_u = vec![0_u64; g * tile];
                                    let mut local_f = vec![0.0_f64; g * tile];
                                    let mut t_loc = vec![0_u64; 4096];
                                    for gc in groups.iter() {
                                        let gp = gc.num_primes();
                                        for i0 in (start..end).step_by(tile) {
                                            let cnt = (end - i0).min(tile);
                                            gc.multi_mod_vec(
                                                &mut local_u,
                                                tile,
                                                &x_ref[i0 * w..],
                                                w,
                                                cnt,
                                                Some(&mut t_loc),
                                            );
                                            for dj in 0..gp {
                                                for k in 0..cnt {
                                                    local_f[dj * tile + k] = local_u[dj * tile + k] as f64;
                                                }
                                            }
                                            std::hint::black_box(&local_f[0]);
                                        }
                                    }
                                });
                            }
                        });
                        best_8t = best_8t.min(t0.elapsed().as_secs_f64());
                    }
                    eprintln!(
                        "[p3d-p1] {label} VariantD_FLINT_{g_name} T={tile:<5}: 1T={:.2}ms ({:.2}ns/red) 8T_local={:.2}ms ({:.2}ns/red)",
                        best_1t * 1e3,
                        best_1t * 1e9 / total_reds,
                        best_8t * 1e3,
                        best_8t * 1e9 / total_reds,
                    );
                }
            }

            // Pass 2 Reconstruction Comparison: Current Additive Mersenne CRT vs FLINT multi_crt_vec + Mersenne fold
            eprintln!("=== P3d Pass 2 ({label}, N={n_elems}, K={k_crt}) ===");
            // Re-generate 51-limb realistic convolution sums (c_i < n_u * M_p^2 ~ 2^3260 < Q_prod/2^90)
            // so FLINT multi_crt_vec returns full ~51-limb integers cleanly reduced mod M_p.
            let conv_w = 51usize;
            let mut conv_x = vec![0_u64; n_elems * conv_w];
            for i in 0..n_elems {
                for t in 0..conv_w {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    conv_x[i * conv_w + t] = rng;
                }
                conv_x[i * conv_w + conv_w - 1] &= (1u64 << 52) - 1;
            }
            flint_all.multi_mod_vec(&mut res_mat_u64, n_elems, &conv_x, conv_w, n_elems, Some(&mut tmp));
            let mut res_scaled_u64 = vec![0_u64; k_crt * n_elems];
            for j in 0..k_crt {
                let q = ctx.primes[j] as u128;
                let wi = ctx.w_inv_crt[j] as u128;
                let src = &res_mat_u64[j * n_elems..(j + 1) * n_elems];
                let dst = &mut res_scaled_u64[j * n_elems..(j + 1) * n_elems];
                for i in 0..n_elems {
                    dst[i] = ((src[i] as u128 * wi) % q) as u64;
                }
            }

            let out_stride = k_crt;
            let mut y_ours = vec![0_u64; n_elems * w];
            let mut y_flint = vec![0_u64; n_elems * w];

            for &threads in &[1usize, 8usize] {
                let mut best_ours = f64::MAX;
                for _ in 0..trials {
                    let t0 = Instant::now();
                    let chunk = n_elems.div_ceil(threads);
                    std::thread::scope(|s| {
                        for (wid, y_slice) in y_ours.chunks_mut(chunk * w).enumerate() {
                            let my_base = wid * chunk;
                            let cnt = y_slice.len() / w;
                            let res_ref = &res_scaled_u64;
                            let ctx_ref = &ctx;
                            s.spawn(move || {
                                const TILE: usize = 64;
                                let mut tile_t = vec![0_u64; TILE * k_crt];
                                let mut wide = vec![0_u64; 2 * w];
                                let mut folded = vec![0_u64; w];
                                let mut q_term = vec![0_u64; w];
                                for off in (0..cnt).step_by(TILE) {
                                    let t_len = (cnt - off).min(TILE);
                                    for j in 0..k_crt {
                                        let src = &res_ref[j * n_elems + my_base + off..j * n_elems + my_base + off + t_len];
                                        for (l, &v) in src.iter().enumerate() {
                                            tile_t[l * k_crt + j] = v;
                                        }
                                    }
                                    for l in 0..t_len {
                                        let u_row = &tile_t[l * k_crt..(l + 1) * k_crt];
                                        let mut q_est = 0.0f64;
                                        let mut acc26 = [0_u128; 26];
                                        for j in 0..k_crt {
                                            let uj = u_row[j];
                                            q_est += (uj as f64) * ctx_ref.inv_q_f64[j];
                                            if uj == 0 {
                                                continue;
                                            }
                                            let uj128 = uj as u128;
                                            let qh: &[u64; 26] = ctx_ref.q_hat_mod_mp[j * 26..(j + 1) * 26]
                                                .try_into()
                                                .unwrap();
                                            for t in 0..26 {
                                                acc26[t] += uj128 * (qh[t] as u128);
                                            }
                                        }
                                        wide[27..52].fill(0);
                                        let mut carry = 0u128;
                                        for t in 0..26 {
                                            let v = acc26[t] + carry;
                                            wide[t] = v as u64;
                                            carry = v >> 64;
                                        }
                                        wide[26] = carry as u64;
                                        finalize_crt_elem(
                                            spec_ref,
                                            ctx_ref,
                                            &wide,
                                            q_est,
                                            &mut folded,
                                            &mut q_term,
                                            &mut y_slice[(off + l) * w..(off + l + 1) * w],
                                        );
                                    }
                                }
                            });
                        }
                    });
                    best_ours = best_ours.min(t0.elapsed().as_secs_f64());
                }

                let mut best_flint = f64::MAX;
                for _ in 0..trials {
                    let t0 = Instant::now();
                    let chunk = n_elems.div_ceil(threads);
                    std::thread::scope(|s| {
                        for (wid, y_slice) in y_flint.chunks_mut(chunk * w).enumerate() {
                            let my_base = wid * chunk;
                            let cnt = y_slice.len() / w;
                            let res_ref = &res_mat_u64;
                            let flint_ref = &flint_all;
                            s.spawn(move || {
                                const TILE: usize = 256;
                                let mut raw = vec![0_u64; TILE * out_stride];
                                let mut t_loc = vec![0_u64; 16384];
                                for off in (0..cnt).step_by(TILE) {
                                    let t_cnt = (cnt - off).min(TILE);
                                    flint_ref.multi_crt_vec(
                                        &mut raw,
                                        out_stride,
                                        &res_ref[my_base + off..],
                                        n_elems,
                                        t_cnt,
                                        Some(&mut t_loc),
                                    );
                                    for l in 0..t_cnt {
                                        fold_multi_limb_mod_mp(
                                            spec_ref,
                                            &raw[l * out_stride..(l + 1) * out_stride],
                                            &mut y_slice[(off + l) * w..(off + l + 1) * w],
                                        );
                                    }
                                }
                            });
                        }
                    });
                    best_flint = best_flint.min(t0.elapsed().as_secs_f64());
                }
                assert_eq!(y_ours, y_flint, "P3d Pass 2 mismatch {label} {threads}T");
                eprintln!(
                    "[p3d-p2] {label} ({threads}T): Additive_Mersenne={:.2}ms ({:.1}ns/out) vs FLINT_multi_crt+Fold={:.2}ms ({:.1}ns/out)",
                    best_ours * 1e3,
                    best_ours * 1e9 / (n_elems as f64),
                    best_flint * 1e3,
                    best_flint * 1e9 / (n_elems as f64),
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // P5a-K: Guard-limb Kronecker middle product via _mpn_ctx_mpn_mul_range
    // ------------------------------------------------------------------------

    fn kronecker_slot_limbs(spec: &MpSpec, n_u: usize) -> usize {
        let log2_nu = if n_u <= 1 {
            0usize
        } else {
            64 - (n_u as u64 - 1).leading_zeros() as usize
        };
        let max_sum_bits = 2 * spec.p + log2_nu;
        // One extra empty guard limb above max coefficient sum (so true limb `s - 1` is always 0).
        max_sum_bits.div_ceil(64) + 1
    }

    struct KroneckerMiddleProduct {
        w: usize,
        slot_limbs: usize,
        n_u: usize,
        a_packed: Vec<u64>,
    }

    impl KroneckerMiddleProduct {
        fn pack_filter(spec: &MpSpec, u: &[u64], n_u: usize) -> Self {
            let w = spec.limbs;
            assert_eq!(u.len(), n_u * w);
            let slot_limbs = kronecker_slot_limbs(spec, n_u);
            let mut a_packed = vec![0_u64; n_u * slot_limbs];
            for j in 0..n_u {
                let src = &u[j * w..(j + 1) * w];
                a_packed[j * slot_limbs..j * slot_limbs + w].copy_from_slice(src);
            }
            Self {
                w,
                slot_limbs,
                n_u,
                a_packed,
            }
        }

        fn pack_window(spec: &MpSpec, r: &[u64], n_r: usize, slot_limbs: usize) -> Vec<u64> {
            let w = spec.limbs;
            assert!(r.len() >= n_r * w);
            let mut b_packed = vec![0_u64; n_r * slot_limbs];
            for i in 0..n_r {
                b_packed[i * slot_limbs..i * slot_limbs + w].copy_from_slice(&r[i * w..(i + 1) * w]);
            }
            b_packed
        }

        #[allow(clippy::too_many_arguments)]
        fn middle_product_range(
            &self,
            ctx: &mut crate::stage2::eds_bgs::flint_ffi::FlintMpnCtx,
            spec: &MpSpec,
            r_packed: &[u64],
            n_r: usize,
            k_start: usize,
            k_end: usize,
            y_out: &mut [u64],
        ) {
            let out_cnt = k_end - k_start;
            assert!(out_cnt > 0);
            assert!(k_end + self.n_u - 1 <= n_r);
            assert!(y_out.len() >= out_cnt * self.w);
            let s = self.slot_limbs;
            let t_start = self.n_u - 1 + k_start;
            let t_end = self.n_u - 1 + k_end;

            let (lo, guard_limbs) = if t_start == 0 {
                (0usize, 0usize)
            } else {
                (s * t_start - 1, 1usize)
            };
            let hi = s * t_end;
            let z_len = hi - lo;
            let mut z = vec![0_u64; z_len];
            ctx.mul_range(&mut z, lo, hi, &self.a_packed, &r_packed[..n_r * s]);

            if guard_limbs == 1 && z[0] != 0 {
                // Propagate exact +1 carry from low guard limb across full window (handles multi-slot zero chains).
                let mut carry = 1u64;
                for limb in &mut z[1..] {
                    let (sum, ov) = limb.overflowing_add(carry);
                    *limb = sum;
                    if !ov {
                        carry = 0;
                        break;
                    }
                    carry = 1;
                }
                debug_assert_eq!(carry, 0, "unexpected overflow past window top");
            }

            let base = guard_limbs;
            if s == 2 * self.w {
                for k in 0..out_cnt {
                    let slot = &z[base + k * s..base + (k + 1) * s];
                    debug_assert_eq!(
                        slot[s - 1],
                        0,
                        "Kronecker top guard limb non-zero at k={} (val={:#x})",
                        k_start + k,
                        slot[s - 1]
                    );
                    spec.fold_wide_2w(slot, &mut y_out[k * self.w..(k + 1) * self.w]);
                }
            } else {
                for k in 0..out_cnt {
                    let slot = &z[base + k * s..base + (k + 1) * s];
                    debug_assert_eq!(slot[s - 1], 0);
                    fold_multi_limb_mod_mp(spec, slot, &mut y_out[k * self.w..(k + 1) * self.w]);
                }
            }
        }
    }

    #[test]
    fn p5a_kronecker_matches_schoolbook() {
        use crate::stage2::eds_bgs::flint_ffi::{FlintMpnCtx, set_flint_num_threads};
        let prev_threads = set_flint_num_threads(4);
        let mut ctx = FlintMpnCtx::new();

        // 1. Small Mersenne field p=127 (`s` != `2w`) + M1619 (`s == 2w == 52`) edge cases:
        // all zeros, all max (M_p - 1), alternating zeros triggering long borrow chains, non-zero k_start.
        for &p in &[127usize, 1619usize] {
            let spec = MpSpec::new(p);
            let w = spec.limbs;
            let m_minus_1 = {
                let mut v = vec![u64::MAX; w];
                v[w - 1] = spec.top_mask;
                v[0] -= 1; // M_p - 1 = 2^p - 2
                v
            };

            let n_u = 19usize;
            let n_r = 45usize;
            let total_out = n_r - n_u + 1;

            // Case A: all zeros
            let u_zero = vec![0_u64; n_u * w];
            let r_zero = vec![0_u64; n_r * w];
            let eng0 = KroneckerMiddleProduct::pack_filter(&spec, &u_zero, n_u);
            let rp0 = KroneckerMiddleProduct::pack_window(&spec, &r_zero, n_r, eng0.slot_limbs);
            let mut y0 = vec![123_u64; total_out * w];
            eng0.middle_product_range(&mut ctx, &spec, &rp0, n_r, 0, total_out, &mut y0);
            assert!(y0.iter().all(|&x| x == 0), "all-zero failure p={p}");

            // Case B: all M_p - 1 (maximum sums) and sub-window slices
            let mut u_max = vec![0_u64; n_u * w];
            let mut r_max = vec![0_u64; n_r * w];
            for i in 0..n_u {
                u_max[i * w..(i + 1) * w].copy_from_slice(&m_minus_1);
            }
            for i in 0..n_r {
                r_max[i * w..(i + 1) * w].copy_from_slice(&m_minus_1);
            }
            let ref_max = schoolbook_middle_product(&spec, &u_max, &r_max, n_u, total_out);
            let engm = KroneckerMiddleProduct::pack_filter(&spec, &u_max, n_u);
            let rpm = KroneckerMiddleProduct::pack_window(&spec, &r_max, n_r, engm.slot_limbs);
            let mut ym = vec![0_u64; total_out * w];
            engm.middle_product_range(&mut ctx, &spec, &rpm, n_r, 0, total_out, &mut ym);
            assert_eq!(ym, ref_max, "M_p-1 full mismatch p={p}");
            let mut ym_sub = vec![0_u64; (total_out - 5) * w];
            engm.middle_product_range(&mut ctx, &spec, &rpm, n_r, 5, total_out, &mut ym_sub);
            assert_eq!(ym_sub, ref_max[5 * w..], "M_p-1 k_start=5 mismatch p={p}");

            // Case C: long borrow chain across multiple zero outputs + k_start=0 with n_u=1 (`lo=0`)
            let mut u_chain = vec![0_u64; n_u * w];
            u_chain[..w].copy_from_slice(&m_minus_1);
            let mut r_chain = vec![0_u64; n_r * w];
            // Put M_p - 1 at indices 3, 11 so outputs around k=4..10 are zero before nonzero k=11!
            r_chain[3 * w..4 * w].copy_from_slice(&m_minus_1);
            r_chain[11 * w..12 * w].copy_from_slice(&m_minus_1);
            let ref_chain = schoolbook_middle_product(&spec, &u_chain, &r_chain, n_u, total_out);
            let engc = KroneckerMiddleProduct::pack_filter(&spec, &u_chain, n_u);
            let rpc = KroneckerMiddleProduct::pack_window(&spec, &r_chain, n_r, engc.slot_limbs);
            for &ks in &[0usize, 1, 4, 7] {
                let mut yc = vec![0_u64; (total_out - ks) * w];
                engc.middle_product_range(&mut ctx, &spec, &rpc, n_r, ks, total_out, &mut yc);
                assert_eq!(yc, ref_chain[ks * w..], "borrow chain mismatch p={p} ks={ks}");
            }

            // Single-element filter (t_start == 0 when k_start == 0)
            let eng1 = KroneckerMiddleProduct::pack_filter(&spec, &m_minus_1, 1);
            let ref1 = schoolbook_middle_product(&spec, &m_minus_1, &r_chain, 1, n_r);
            let rp1 = KroneckerMiddleProduct::pack_window(&spec, &r_chain, n_r, eng1.slot_limbs);
            let mut y1 = vec![0_u64; n_r * w];
            eng1.middle_product_range(&mut ctx, &spec, &rp1, n_r, 0, n_r, &mut y1);
            assert_eq!(y1, ref1, "n_u=1 mismatch p={p}");
        }

        // 2. Large M1619 multi-prime FLINT path: an = 52 * 1000 = 52_000 > FLINT_MPN_MUL_NP2_MAX_AN (40_000),
        // exercising np >= 4 multi-prime FFT + windowed wrap/transposed paths against FlintMiddleProduct!
        let spec = MpSpec::new(1619);
        let w = spec.limbs;
        let n_u = 1000usize;
        let n_r = 2200usize;
        let total_out = n_r - n_u + 1;
        let mut rng = 0x517c_c1b7_2722_0a95u64;
        let mut u = vec![0_u64; n_u * w];
        let mut r = vec![0_u64; n_r * w];
        for c in u.chunks_exact_mut(w) {
            for limb in c.iter_mut() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *limb = rng;
            }
            c[w - 1] &= spec.top_mask;
            spec.canonicalize_in_place(c);
        }
        for c in r.chunks_exact_mut(w) {
            for limb in c.iter_mut() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *limb = rng;
            }
            c[w - 1] &= spec.top_mask;
            spec.canonicalize_in_place(c);
        }
        // Inject a zero middle-product island (`k = 200..208`) surrounded by M_p - 1 to stress borrow across blocks!
        for t in 1190..1210 {
            if t < n_r {
                r[t * w..(t + 1) * w].fill(0);
            }
        }
        let shared = Arc::new(FlintCrtSharedCtx::new(&spec, 13, n_u, 0).unwrap());
        let k_primes = shared.primes.len();
        let prod_eng =
            MiddleProductEngine::build_with_shared(Some(shared), &spec, &u, n_u, 13, k_primes, 8)
                .unwrap();
        let mut y_ref = vec![0_u64; total_out * w];
        prod_eng
            .middle_product_blocks(&spec, &r, n_r, total_out, &mut y_ref)
            .unwrap();

        let kr = KroneckerMiddleProduct::pack_filter(&spec, &u, n_u);
        assert_eq!(kr.slot_limbs, 52);
        let rp = KroneckerMiddleProduct::pack_window(&spec, &r, n_r, kr.slot_limbs);
        let mut y_kr = vec![0_u64; total_out * w];
        kr.middle_product_range(&mut ctx, &spec, &rp, n_r, 0, total_out, &mut y_kr);
        assert_eq!(y_kr, y_ref, "M1619 large multi-prime Kronecker full mismatch");

        let mut y_kr_sub = vec![0_u64; (total_out - 333) * w];
        kr.middle_product_range(&mut ctx, &spec, &rp, n_r, 333, total_out, &mut y_kr_sub);
        assert_eq!(y_kr_sub, y_ref[333 * w..], "M1619 large multi-prime Kronecker sub-window mismatch");

        set_flint_num_threads(prev_threads);
    }

    // ------------------------------------------------------------------------
    // P5a-W: Exact Mersenne-Weighted Finite-Field 2D Convolution (d = 4, 8, 16)
    // ------------------------------------------------------------------------

    fn flint_mulmod_ok(p: u64) -> bool {
        crate::stage2::eds_bgs::flint_ffi::flint_mulmod_satisfies_bounds(p)
    }

    /// Find `(gamma, zeta_d)` in F_q for exact weighted cyclic convolution mod `2^p - 1`:
    /// `gamma^d == 2^p mod q`, `ord(zeta_d) == d`.
    fn find_weighted_roots(q: u64, p: usize, d: usize) -> Option<(u64, u64)> {
        use crate::stage2::eds_bgs::flint_ffi::{inv_mod_u64, mul_mod_u64, pow_mod_u64};
        assert!(d.is_power_of_two() && d >= 2);
        if !(q - 1).is_multiple_of(d as u64) {
            return None;
        }
        if pow_mod_u64(2, (q - 1) / (d as u64), q) != 1 {
            return None;
        }
        let s = (q - 1).trailing_zeros() as usize;
        let lg_d = d.trailing_zeros() as usize;
        if s < lg_d {
            return None;
        }
        let m = (q - 1) >> s; // odd
        // Find smallest quadratic non-residue c to build primitive 2^s-th root g2 = c^m.
        let mut g2 = 0u64;
        for c in 2..q {
            if pow_mod_u64(c, (q - 1) / 2, q) == q - 1 {
                g2 = pow_mod_u64(c, m, q);
                break;
            }
        }
        if g2 == 0 {
            return None;
        }
        let zeta_d = pow_mod_u64(g2, 1u64 << (s - lg_d), q);
        debug_assert_eq!(pow_mod_u64(zeta_d, d as u64, q), 1);
        debug_assert_eq!(pow_mod_u64(zeta_d, (d / 2) as u64, q), q - 1);

        // Solve alpha^d == T^m in the 2-Sylow subgroup <g2>, then lift via Bezout identity.
        let t = pow_mod_u64(2, p as u64, q);
        let k = s - lg_d;
        let h = pow_mod_u64(g2, d as u64, q);
        let mut e = 0u64;
        let mut cur = pow_mod_u64(t, m, q);
        for b in 0..k {
            let exp_rem = 1u64 << (k - 1 - b);
            if pow_mod_u64(cur, exp_rem, q) != 1 {
                e |= 1u64 << b;
                let step = pow_mod_u64(h, 1u64 << b, q);
                let step_inv = inv_mod_u64(step, q)?;
                cur = mul_mod_u64(cur, step_inv, q);
            }
        }
        if cur != 1 {
            return None;
        }
        let alpha = pow_mod_u64(g2, e, q);
        let u2 = inv_mod_u64(m % (d as u64), d as u64)?;
        let q1 = ((u2 as u128 * m as u128 - 1) / (d as u128)) as u64;
        let t_inv = inv_mod_u64(t, q)?;
        let gamma = mul_mod_u64(
            pow_mod_u64(alpha, u2, q),
            pow_mod_u64(t_inv, q1 % (q - 1), q),
            q,
        );
        if pow_mod_u64(gamma, d as u64, q) != t {
            return None;
        }
        Some((gamma, zeta_d))
    }

    fn generate_weighted_primes(
        p: usize,
        d: usize,
        n_u: usize,
        min_depth: usize,
    ) -> Result<Vec<(u64, u64, u64)>, String> {
        use crate::stage2::eds_bgs::flint_ffi::is_prime_u64;
        let b = p.div_ceil(d);
        let log2_extra = 64 - ((2 * d * n_u.max(1)) as u64).leading_zeros() as usize;
        // Require prime product >= 2^(2*b + ceil(log2(2*d*n_u)) + 10) for wide margin above max digit sum.
        let need_bits = 2 * b + log2_extra + 10;
        let depth = min_depth.max(d.trailing_zeros() as usize + 1).clamp(20, 26);
        let step = 1u64 << depth;
        let limit = 1u64 << 50;
        let mut out = Vec::new();
        let mut prod = Integer::from(1);
        let target = Integer::from(1) << need_bits;
        let mut k = 1u64;
        while prod <= target {
            let sub = k.checked_mul(step).ok_or("Ran out of weighted primes")?;
            if sub >= limit {
                return Err(format!("Ran out of 50-bit weighted primes for d={d} depth={depth}"));
            }
            let q = limit - sub + 1;
            if is_prime_u64(q) && flint_mulmod_ok(q)
                && let Some((gamma, zeta_d)) = find_weighted_roots(q, p, d)
            {
                prod *= q;
                out.push((q, gamma, zeta_d));
            }
            k += 1;
        }
        Ok(out)
    }

    struct WeightedPrimeData {
        fft: FlintPrimeFft,
        q: u64,
        inv_d: u64,
        /// Weight constants w_i = 2^{e_i} * gamma^{-i} mod q (`len == d`).
        w_fwd: Vec<u64>,
        /// Inverse weight constants `w_i^{-1} * w_inv_crt[j] mod q` (`len == d`).
        w_inv_crt_combined: Vec<u64>,
        /// 2^{64 * t} mod q for fast small-limb digit reduction (`len == max_digit_limbs`).
        pow64_mod_q: Vec<u64>,
        /// Forward NTT twiddles in bit-reversed-free DIF stages (`total == d - 1`).
        ntt_fwd_tw: Vec<u64>,
        /// Inverse NTT twiddles in DIT stages (`total == d - 1`, without `1/d`).
        ntt_inv_tw: Vec<u64>,
    }

    #[derive(Default, Clone, Copy)]
    struct WeightedTiming {
        alloc_sec: f64,
        p1_encode_sec: f64,
        p1_fft_sec: f64,
        p2_wall_sec: f64,
    }

    struct WeightedDigitMiddleProduct {
        w_spec: usize,
        d: usize,
        n_u: usize,
        l_len: usize,
        conv_depth: usize,
        m_blk: usize,
        max_digit_limbs: usize,
        e: Vec<usize>,
        digits_per_prime: Vec<WeightedPrimeData>,
        /// Exact CRT constants for digit CRT: `q_hat_j = (P / q_j) * ((P/q_j)^{-1} mod q_j)` (`k_crt * k_crt` limbs).
        p_prod_limbs: Vec<u64>,
        q_hat_limbs: Vec<u64>,
        crt_limbs: usize,
        inv_q_f64: Vec<f64>,
        /// Precomputed outer FFT filter spectra: `[prime_idx][freq_r]` of length `l_len`.
        filter_fft: Vec<Vec<AlignedF64Buf>>,
    }

    impl WeightedDigitMiddleProduct {
        fn build(
            spec: &MpSpec,
            d: usize,
            u_hat: &[u64],
            n_u: usize,
            conv_depth: usize,
            workers: usize,
        ) -> Result<Self, String> {
            use crate::stage2::eds_bgs::flint_ffi::{inv_mod_u64, mul_mod_u64, pow_mod_u64};
            assert!(d == 4 || d == 8 || d == 16);
            let l_len = 1usize << conv_depth;
            assert!(n_u > 0 && n_u <= l_len);
            let m_blk = l_len - n_u + 1;
            let w_spec = spec.limbs;
            assert_eq!(u_hat.len(), n_u * w_spec);

            let mut e = Vec::with_capacity(d + 1);
            for i in 0..=d {
                e.push((spec.p * i).div_ceil(d));
            }
            let max_digit_bits = (0..d).map(|i| e[i + 1] - e[i]).max().unwrap();
            let max_digit_limbs = max_digit_bits.div_ceil(64);

            let primes_info = generate_weighted_primes(spec.p, d, n_u, conv_depth.max(20))?;
            let k_crt = primes_info.len();
            let lg_d = d.trailing_zeros() as usize;

            let mut digits_per_prime = Vec::with_capacity(k_crt);
            for &(q, gamma, zeta_d) in &primes_info {
                let fft = FlintPrimeFft::new(q, conv_depth)?;
                let gamma_inv = inv_mod_u64(gamma, q).unwrap();
                let zeta_inv = inv_mod_u64(zeta_d, q).unwrap();
                let inv_d = inv_mod_u64(d as u64, q).unwrap();

                let mut w_fwd = Vec::with_capacity(d);
                let mut w_inv_crt_combined = Vec::with_capacity(d);
                let mut gamma_neg_i = 1u64;
                for &ei in &e[..d] {
                    let pow2 = pow_mod_u64(2, ei as u64, q);
                    let wi = mul_mod_u64(pow2, gamma_neg_i, q);
                    w_fwd.push(wi);
                    w_inv_crt_combined.push(inv_mod_u64(wi, q).unwrap());
                    gamma_neg_i = mul_mod_u64(gamma_neg_i, gamma_inv, q);
                }

                let mut pow64_mod_q = Vec::with_capacity(max_digit_limbs);
                let base64 = pow_mod_u64(2, 64, q);
                let mut cur64 = 1u64;
                for _ in 0..max_digit_limbs {
                    pow64_mod_q.push(cur64);
                    cur64 = mul_mod_u64(cur64, base64, q);
                }

                // Build iterative DIF forward & DIT inverse twiddles of length d (halves `half = d/2, ..., 1`).
                let mut ntt_fwd_tw = Vec::with_capacity(d - 1);
                let mut ntt_inv_tw = Vec::with_capacity(d - 1);
                for st in 0..lg_d {
                    let half = d >> (st + 1);
                    let root = pow_mod_u64(zeta_d, 1u64 << st, q);
                    let mut tw = 1u64;
                    for _ in 0..half {
                        ntt_fwd_tw.push(tw);
                        tw = mul_mod_u64(tw, root, q);
                    }
                }
                for st in (0..lg_d).rev() {
                    let half = d >> (st + 1);
                    let root = pow_mod_u64(zeta_inv, 1u64 << st, q);
                    let mut tw = 1u64;
                    for _ in 0..half {
                        ntt_inv_tw.push(tw);
                        tw = mul_mod_u64(tw, root, q);
                    }
                }

                digits_per_prime.push(WeightedPrimeData {
                    fft,
                    q,
                    inv_d,
                    w_fwd,
                    w_inv_crt_combined,
                    pow64_mod_q,
                    ntt_fwd_tw,
                    ntt_inv_tw,
                });
            }

            // Build integer CRT constants modulo P = prod_{j=0}^{k_crt-1} q_j:
            // store cofac = P/q_j in q_hat_limbs and bake (P/q_j)^-1 mod q_j into w_inv_crt_combined.
            let integer_to_fixed_limbs = |val: &Integer, len: usize| -> Vec<u64> {
                let mut limbs = val.to_digits::<u64>(rug::integer::Order::Lsf);
                limbs.resize(len, 0);
                limbs
            };
            let mut p_prod = Integer::from(1);
            for pd in &digits_per_prime {
                p_prod *= pd.q;
            }
            let crt_limbs = (p_prod.significant_bits() as usize + 16).div_ceil(64).max(1);
            let p_prod_limbs = integer_to_fixed_limbs(&p_prod, crt_limbs);
            let mut q_hat_limbs = Vec::with_capacity(k_crt * crt_limbs);
            let mut inv_q_f64 = Vec::with_capacity(k_crt);
            for pd in &mut digits_per_prime {
                let qj = pd.q;
                let cofac = Integer::from(&p_prod / qj);
                let cofac_mod_q = Integer::from(&cofac % qj).to_u64().unwrap();
                let w_inv_crt = inv_mod_u64(cofac_mod_q, qj).unwrap();
                for wi in &mut pd.w_inv_crt_combined {
                    *wi = mul_mod_u64(*wi, w_inv_crt, qj);
                }
                q_hat_limbs.extend_from_slice(&integer_to_fixed_limbs(&cofac, crt_limbs));
                inv_q_f64.push(1.0 / (qj as f64));
            }

            // Precompute outer FFTs of filter `u_hat` (`d * k_crt` transforms of length `l_len`).
            let filter_trunc = n_u.next_multiple_of(256).min(l_len);
            let mut filter_fft: Vec<Vec<AlignedF64Buf>> = (0..k_crt)
                .map(|_| (0..d).map(|_| AlignedF64Buf::zeroed(l_len)).collect())
                .collect();

            let next_j = AtomicUsize::new(0);
            let nw = workers.clamp(1, k_crt);
            let refs: Vec<std::sync::Mutex<&mut [AlignedF64Buf]>> =
                filter_fft.iter_mut().map(|v| std::sync::Mutex::new(v.as_mut_slice())).collect();
            let dp_ref = &digits_per_prime;
            let e_ref = &e;
            std::thread::scope(|s| {
                for _ in 0..nw {
                    s.spawn(|| {
                        let mut tmp_d = vec![0_u64; d];
                        loop {
                            let j = next_j.fetch_add(1, Ordering::Relaxed);
                            if j >= k_crt {
                                break;
                            }
                            let pd = &dp_ref[j];
                            let mut rows = refs[j].lock().unwrap();
                            Self::encode_slice_to_rows(
                                u_hat,
                                n_u,
                                w_spec,
                                d,
                                e_ref,
                                max_digit_limbs,
                                pd,
                                &mut tmp_d,
                                &mut rows,
                            );
                            for row in rows.iter_mut() {
                                pd.fft.fft_forward(row, filter_trunc, l_len);
                            }
                        }
                    });
                }
            });

            Ok(Self {
                w_spec,
                d,
                n_u,
                l_len,
                conv_depth,
                m_blk,
                max_digit_limbs,
                e,
                digits_per_prime,
                p_prod_limbs,
                q_hat_limbs,
                crt_limbs,
                inv_q_f64,
                filter_fft,
            })
        }

        #[inline(always)]
        fn ntt_dif_forward(d: usize, q: u64, tws: &[u64], a: &mut [u64]) {
            use crate::stage2::eds_bgs::flint_ffi::mul_mod_u64;
            let lg_d = d.trailing_zeros() as usize;
            let mut tw_off = 0usize;
            for st in 0..lg_d {
                let len = d >> st;
                let half = len >> 1;
                let st_tw = &tws[tw_off..tw_off + half];
                tw_off += half;
                for blk in (0..d).step_by(len) {
                    for j in 0..half {
                        let u = a[blk + j];
                        let v = a[blk + j + half];
                        let sum = u + v;
                        a[blk + j] = if sum >= q { sum - q } else { sum };
                        let diff = if u >= v { u - v } else { u + q - v };
                        a[blk + j + half] = mul_mod_u64(diff, st_tw[j], q);
                    }
                }
            }
        }

        #[inline(always)]
        fn ntt_dit_inverse(d: usize, q: u64, tws: &[u64], a: &mut [u64]) {
            use crate::stage2::eds_bgs::flint_ffi::mul_mod_u64;
            let lg_d = d.trailing_zeros() as usize;
            let mut tw_off = 0usize;
            for st in (0..lg_d).rev() {
                let len = d >> st;
                let half = len >> 1;
                let st_tw = &tws[tw_off..tw_off + half];
                tw_off += half;
                for blk in (0..d).step_by(len) {
                    for j in 0..half {
                        let u = a[blk + j];
                        let v = mul_mod_u64(a[blk + j + half], st_tw[j], q);
                        let sum = u + v;
                        a[blk + j] = if sum >= q { sum - q } else { sum };
                        a[blk + j + half] = if u >= v { u - v } else { u + q - v };
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_slice_to_rows(
            coeffs: &[u64],
            count: usize,
            w_spec: usize,
            d: usize,
            e: &[usize],
            _max_digit_limbs: usize,
            pd: &WeightedPrimeData,
            tmp_d: &mut [u64],
            rows: &mut [AlignedF64Buf],
        ) {
            use crate::stage2::eds_bgs::flint_ffi::mul_mod_u64;
            let q = pd.q;
            let q128 = q as u128;
            for idx in 0..count {
                let src = &coeffs[idx * w_spec..(idx + 1) * w_spec];
                for di in 0..d {
                    let bit_start = e[di];
                    let width = e[di + 1] - bit_start;
                    let n_limbs = width.div_ceil(64);
                    let mut acc = 0u128;
                    for (t, &wt64) in pd.pow64_mod_q.iter().enumerate().take(n_limbs) {
                        let bit_pos = bit_start + (t << 6);
                        let li = bit_pos >> 6;
                        let bo = bit_pos & 63;
                        let mut limb = src[li] >> bo;
                        if bo != 0 && li + 1 < w_spec {
                            limb |= src[li + 1] << (64 - bo);
                        }
                        let rem = width - (t << 6);
                        if rem < 64 {
                            limb &= (1u64 << rem) - 1;
                        }
                        acc += (limb as u128) * (wt64 as u128);
                    }
                    let red = (acc % q128) as u64;
                    tmp_d[di] = mul_mod_u64(red, pd.w_fwd[di], q);
                }
                Self::ntt_dif_forward(d, q, &pd.ntt_fwd_tw, tmp_d);
                for (r, &val) in tmp_d.iter().enumerate() {
                    rows[r].as_mut_slice()[idx] = val as f64;
                }
            }
        }

        fn reconstruct_digit_exact(&self, res_j: &[u64], out_limbs: &mut [u64]) {
            let cl = self.crt_limbs;
            let mut q_est = 0.0f64;
            out_limbs.fill(0);
            for (j, &rj) in res_j.iter().enumerate() {
                q_est += (rj as f64) * self.inv_q_f64[j];
                if rj == 0 {
                    continue;
                }
                let qh = &self.q_hat_limbs[j * cl..(j + 1) * cl];
                let r128 = rj as u128;
                let mut carry = 0u128;
                for (t, dst) in out_limbs.iter_mut().enumerate() {
                    let v = (*dst as u128) + r128 * (qh[t] as u128) + carry;
                    *dst = v as u64;
                    carry = v >> 64;
                }
                debug_assert_eq!(carry, 0, "weighted CRT sum overflowed crt_limbs");
            }
            let q_int = (q_est + 0.25).floor() as u128;
            if q_int != 0 {
                // Subtract q_int * P_prod from out_limbs.
                let mut borrow = 0u128;
                for (t, dst) in out_limbs.iter_mut().enumerate() {
                    let prod = q_int * (self.p_prod_limbs[t] as u128) + borrow;
                    let sub_lo = prod as u64;
                    borrow = prod >> 64;
                    let (d1, b1) = (*dst).overflowing_sub(sub_lo);
                    *dst = d1;
                    if b1 {
                        borrow += 1;
                    }
                }
                debug_assert_eq!(borrow, 0, "weighted CRT q_int subtraction underflowed");
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn middle_product_block_ws(
            &self,
            spec: &MpSpec,
            r_slice: &[u64],
            avail: usize,
            out_cnt: usize,
            y_blk: &mut [u64],
            seq_mats: &mut Vec<Vec<AlignedF64Buf>>,
            workers: usize,
        ) -> WeightedTiming {
            use crate::stage2::eds_bgs::flint_ffi::mul_mod_u64;
            let k_crt = self.digits_per_prime.len();
            let d = self.d;
            let w_spec = self.w_spec;
            let nw = workers.clamp(1, k_crt);
            assert_eq!(avail, out_cnt + self.n_u - 1);
            assert!(r_slice.len() >= avail * w_spec);
            assert!(y_blk.len() >= out_cnt * w_spec);

            let mut wt = WeightedTiming::default();
            if seq_mats.is_empty() {
                let t_alloc = Instant::now();
                *seq_mats = (0..k_crt)
                    .map(|_| (0..d).map(|_| AlignedF64Buf::zeroed(self.l_len)).collect())
                    .collect();
                wt.alloc_sec = t_alloc.elapsed().as_secs_f64();
            }

            let seq_trunc = avail.next_multiple_of(256).min(self.l_len);

            // Pass 1: reduce + weight + inner forward NTT + outer forward FFT + mul + outer IFFT.
            let next_j = AtomicUsize::new(0);
            let mat_refs: Vec<std::sync::Mutex<&mut [AlignedF64Buf]>> =
                seq_mats.iter_mut().map(|v| std::sync::Mutex::new(v.as_mut_slice())).collect();
            let dp_ref = &self.digits_per_prime;
            let ffft_ref = &self.filter_fft;
            let e_ref = &self.e;
            let enc_ns = AtomicU64::new(0);
            let fft_ns = AtomicU64::new(0);
            std::thread::scope(|s| {
                for _ in 0..nw {
                    s.spawn(|| {
                        let mut tmp_d = vec![0_u64; d];
                        let mut local_enc = 0u64;
                        let mut local_fft = 0u64;
                        loop {
                            let j = next_j.fetch_add(1, Ordering::Relaxed);
                            if j >= k_crt {
                                break;
                            }
                            let pd = &dp_ref[j];
                            let mut rows = mat_refs[j].lock().unwrap();
                            let te = Instant::now();
                            Self::encode_slice_to_rows(
                                r_slice,
                                avail,
                                w_spec,
                                d,
                                e_ref,
                                self.max_digit_limbs,
                                pd,
                                &mut tmp_d,
                                &mut rows,
                            );
                            local_enc += te.elapsed().as_nanos() as u64;
                            let tf = Instant::now();
                            for r in 0..d {
                                if avail < seq_trunc {
                                    rows[r].as_mut_slice()[avail..seq_trunc].fill(0.0);
                                }
                                let scale = mul_mod_u64(pd.fft.l_inv_at(self.conv_depth), pd.inv_d, pd.q);
                                pd.fft.fft_forward(&mut rows[r], seq_trunc, self.l_len);
                                pd.fft.point_mul_scaled_at(
                                    self.conv_depth,
                                    &mut rows[r],
                                    &ffft_ref[j][r],
                                    scale,
                                );
                                pd.fft.fft_inverse(&mut rows[r], self.l_len);
                            }
                            local_fft += tf.elapsed().as_nanos() as u64;
                        }
                        enc_ns.fetch_add(local_enc, Ordering::Relaxed);
                        fft_ns.fetch_add(local_fft, Ordering::Relaxed);
                    });
                }
            });
            wt.p1_encode_sec = (enc_ns.load(Ordering::Relaxed) as f64) * 1e-9 / (workers.max(1) as f64);
            wt.p1_fft_sec = (fft_ns.load(Ordering::Relaxed) as f64) * 1e-9 / (workers.max(1) as f64);

            // Pass 2: tiled sequential gather + inner inverse NTT + unweight + digit CRT + uneven bit carry mod M_p.
            let tp2 = Instant::now();
            let chunk = out_cnt.div_ceil(workers.max(1));
            let seq_ref = &*seq_mats;
            std::thread::scope(|s| {
                for (wid, y_slice) in y_blk.chunks_mut(chunk * w_spec).enumerate() {
                    let base = wid * chunk;
                    let cnt = y_slice.len() / w_spec;
                    s.spawn(move || {
                        const TILE: usize = 64;
                        let mut tile_norm = vec![0_u64; TILE * k_crt * d];
                        let mut freq_buf = vec![0_u64; d];
                        let mut digit_res = vec![0_u64; TILE * d * k_crt];
                        let mut digit_limbs = vec![0_u64; self.crt_limbs];
                        let mut acc = vec![0_u128; 2 * w_spec];
                        let mut wide = vec![0_u64; 2 * w_spec];
                        for off in (0..cnt).step_by(TILE) {
                            let t_len = (cnt - off).min(TILE);
                            let pos0 = self.n_u - 1 + base + off;
                            for (j, pd) in dp_ref.iter().enumerate() {
                                for r in 0..d {
                                    let src = &seq_ref[j][r].as_slice()[pos0..pos0 + t_len];
                                    for (tk, &v) in src.iter().enumerate() {
                                        tile_norm[((tk * k_crt + j) * d) + r] =
                                            pd.fft.normalize_coeff(v);
                                    }
                                }
                            }
                            for tk in 0..t_len {
                                for (j, pd) in dp_ref.iter().enumerate() {
                                    let row = &tile_norm[((tk * k_crt + j) * d)..((tk * k_crt + j + 1) * d)];
                                    freq_buf.copy_from_slice(row);
                                    Self::ntt_dit_inverse(d, pd.q, &pd.ntt_inv_tw, &mut freq_buf);
                                    for (di, &val) in freq_buf.iter().enumerate() {
                                        digit_res[(tk * d + di) * k_crt + j] =
                                            mul_mod_u64(val, pd.w_inv_crt_combined[di], pd.q);
                                    }
                                }
                                acc.fill(0);
                                for di in 0..d {
                                    self.reconstruct_digit_exact(
                                        &digit_res[(tk * d + di) * k_crt..(tk * d + di + 1) * k_crt],
                                        &mut digit_limbs,
                                    );
                                    let bit_sh = e_ref[di];
                                    let li0 = bit_sh >> 6;
                                    let bo = bit_sh & 63;
                                    for (t, &dl) in digit_limbs.iter().enumerate() {
                                        if dl == 0 {
                                            continue;
                                        }
                                        let idx = li0 + t;
                                        acc[idx] += (dl << bo) as u128;
                                        if bo != 0 {
                                            acc[idx + 1] += (dl >> (64 - bo)) as u128;
                                        }
                                    }
                                }
                                let mut carry = 0u128;
                                for t in 0..2 * w_spec {
                                    let v = acc[t] + carry;
                                    wide[t] = v as u64;
                                    carry = v >> 64;
                                }
                                debug_assert_eq!(carry, 0);
                                spec.fold_wide_2w(
                                    &wide,
                                    &mut y_slice[(off + tk) * w_spec..(off + tk + 1) * w_spec],
                                );
                            }
                        }
                    });
                }
            });
            wt.p2_wall_sec = tp2.elapsed().as_secs_f64();
            wt
        }

        fn middle_product_blocks(
            &self,
            spec: &MpSpec,
            r_window: &[u64],
            n_r: usize,
            total_out: usize,
            y_out: &mut [u64],
            workers: usize,
        ) -> WeightedTiming {
            let w_spec = self.w_spec;
            assert!(n_r >= total_out + self.n_u - 1);
            assert!(y_out.len() >= total_out * w_spec);
            let num_blocks = total_out.div_ceil(self.m_blk);
            let mut seq_mats = Vec::new();
            let mut total_wt = WeightedTiming::default();
            for blk in 0..num_blocks {
                let y_start = blk * self.m_blk;
                let out_cnt = (total_out - y_start).min(self.m_blk);
                let avail = out_cnt + self.n_u - 1;
                let bt = self.middle_product_block_ws(
                    spec,
                    &r_window[y_start * w_spec..(y_start + avail) * w_spec],
                    avail,
                    out_cnt,
                    &mut y_out[y_start * w_spec..(y_start + out_cnt) * w_spec],
                    &mut seq_mats,
                    workers,
                );
                total_wt.alloc_sec += bt.alloc_sec;
                total_wt.p1_encode_sec += bt.p1_encode_sec;
                total_wt.p1_fft_sec += bt.p1_fft_sec;
                total_wt.p2_wall_sec += bt.p2_wall_sec;
            }
            total_wt
        }
    }

    #[test]
    fn p5a_weighted_matches_schoolbook() {
        // Verify primes, modular roots (gamma^d == 2^p, ord(zeta_d) == d), all-zero, all-(M_p-1),
        // uneven digit widths, wrap boundaries, and multi-block M1619 middle products for d in {4, 8, 16}.
        for &(p, d, n_u, depth, total_out) in &[
            (127usize, 4usize, 17usize, 8usize, 40usize),
            (127, 8, 17, 8, 40),
            (127, 16, 17, 8, 40),
            (1619, 4, 150, 8, 220),
            (1619, 8, 150, 8, 220),
            (1619, 16, 150, 8, 220),
        ] {
            let spec = MpSpec::new(p);
            let w = spec.limbs;
            let n_r = total_out + n_u - 1;
            let m_minus_1 = {
                let mut v = vec![u64::MAX; w];
                v[w - 1] = spec.top_mask;
                v[0] -= 1;
                v
            };

            let mut rng = 0x1234_5678_9abc_def0u64 ^ (p as u64) ^ (d as u64);
            let mut u = vec![0_u64; n_u * w];
            let mut r = vec![0_u64; n_r * w];
            for c in u.chunks_exact_mut(w) {
                for limb in c.iter_mut() {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *limb = rng;
                }
                c[w - 1] &= spec.top_mask;
                spec.canonicalize_in_place(c);
            }
            for c in r.chunks_exact_mut(w) {
                for limb in c.iter_mut() {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *limb = rng;
                }
                c[w - 1] &= spec.top_mask;
                spec.canonicalize_in_place(c);
            }
            // Exercise M_p-1 & zero edge values at boundaries
            u[0..w].copy_from_slice(&m_minus_1);
            u[(n_u - 1) * w..n_u * w].fill(0);
            r[0..w].copy_from_slice(&m_minus_1);
            r[(n_r - 1) * w..n_r * w].copy_from_slice(&m_minus_1);

            let ref_y = schoolbook_middle_product(&spec, &u, &r, n_u, total_out);
            let w_eng = WeightedDigitMiddleProduct::build(&spec, d, &u, n_u, depth, 4).unwrap();
            let mut w_y = vec![0_u64; total_out * w];
            w_eng.middle_product_blocks(&spec, &r, n_r, total_out, &mut w_y, 4);
            assert_eq!(w_y, ref_y, "Weighted d={d} p={p} mismatch!");
            eprintln!(
                "[p5a-w-test] p={p} d={d}: K={} (d*K={}) exact match ({total_out} outputs)",
                w_eng.digits_per_prime.len(),
                d * w_eng.digits_per_prime.len()
            );
        }
    }

    fn proc_status_rss_mib() -> (f64, f64) {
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

    #[test]
    #[ignore = "manual middle-product comparison benchmark"]
    fn p5a_middle_product_comparison_bench() {
        use crate::stage2::eds_bgs::flint_ffi::{FlintMpnCtx, set_flint_num_threads};
        let spec = MpSpec::new(1619);
        let w = spec.limbs;
        let workers = 8usize;
        let prev_flint_threads = set_flint_num_threads(workers);

        // Two realistic M1619 shapes:
        // - Tool3_L20: n_u = 368_642, L = 1_048_576 (M_blk = 679_935), 2 blocks => total_out = 1_359_870
        // - Step5_L22: n_u = 1_658_882, L = 4_194_304 (M_blk = 2_535_423), 2 blocks => total_out = 5_070_846
        for &(label, n_u, depth, n_blocks) in &[
            ("M1619_Tool3_L20", 368_642usize, 20usize, 2usize),
            ("M1619_Step5_L22", 1_658_882usize, 22usize, 2usize),
        ] {
            let l_len = 1usize << depth;
            let m_blk = l_len - n_u + 1;
            let total_out = n_blocks * m_blk;
            let n_r = total_out + n_u - 1;
            let coeff_bytes = (w * 8) as f64;
            let logical_bytes_per_out = coeff_bytes * (1.0 + (n_r as f64) / (total_out as f64));

            let mut rng = 0x7369_6d64_6666_7433u64 ^ (n_u as u64);
            let mut u = vec![0_u64; n_u * w];
            let mut r = vec![0_u64; n_r * w];
            for c in u.chunks_exact_mut(w) {
                for limb in c.iter_mut() {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *limb = rng;
                }
                c[w - 1] &= spec.top_mask;
                spec.canonicalize_in_place(c);
            }
            for c in r.chunks_exact_mut(w) {
                for limb in c.iter_mut() {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *limb = rng;
                }
                c[w - 1] &= spec.top_mask;
                spec.canonicalize_in_place(c);
            }
            let (base_rss, _) = proc_status_rss_mib();
            eprintln!(
                "\n=== P5a Comparison: {label} (n_u={n_u}, L={l_len}, m_blk={m_blk}, blocks={n_blocks}, total_out={total_out}, base_rss={base_rss:.1} MiB) ==="
            );

            // 1. Production (FlintMiddleProduct, cached + P3c transposed auto-select)
            let mut y_ref = vec![0_u64; total_out * w];
            {
                let t_ctx = Instant::now();
                let shared = Arc::new(FlintCrtSharedCtx::new(&spec, depth, n_u, workers).unwrap());
                let ctx_sec = t_ctx.elapsed().as_secs_f64();
                let k_crt = shared.primes.len();
                let u_arc = Arc::new(u.clone());
                let t_pre = Instant::now();
                let eng = MiddleProductEngine::build_with_shared_owned_wave_opts(
                    Some(shared),
                    &spec,
                    u_arc,
                    n_u,
                    depth,
                    k_crt,
                    false,
                    workers,
                    workers,
                    Some(m_blk),
                )
                .unwrap();
                let pre_sec = t_pre.elapsed().as_secs_f64();

                // Measure Block 0 (first call) & Block 1 (repeated call) separately
                let mut call_secs = Vec::with_capacity(n_blocks);
                for b in 0..n_blocks {
                    let ys = b * m_blk;
                    let cnt = (total_out - ys).min(m_blk);
                    let nr_blk = cnt + n_u - 1;
                    let t_blk = Instant::now();
                    eng.middle_product_blocks(
                        &spec,
                        &r[ys * w..(ys + nr_blk) * w],
                        nr_blk,
                        cnt,
                        &mut y_ref[ys * w..(ys + cnt) * w],
                    )
                    .unwrap();
                    call_secs.push(t_blk.elapsed().as_secs_f64());
                }
                let (rss_after, hwm) = proc_status_rss_mib();
                let first_s = call_secs[0];
                let rep_s = *call_secs.last().unwrap();
                let rep_rate = (m_blk as f64) / rep_s;
                // DRAM estimate: cached filter spectra (K*L*8) + output FFTs (K*L*8) + window I/O
                let est_bytes_moved = (k_crt * l_len * 8 * 4) as f64 + logical_bytes_per_out * (m_blk as f64);
                eprintln!(
                    "[p5a] Prod_Flint (K={k_crt}): ctx={ctx_sec:.3}s pre={pre_sec:.3}s call0={first_s:.3}s rep={rep_s:.3}s ({:.2} Mout/s) rss_delta={:.1}MiB hwm={hwm:.1}MiB bytes/out~{:.0}",
                    rep_rate / 1e6,
                    (rss_after - base_rss).max(0.0),
                    est_bytes_moved / (m_blk as f64),
                );
            }

            // 2. P5a-W: Mersenne-Weighted Finite-Field 2D Convolution (d in {4, 8, 16})
            for &d in &[4usize, 8, 16] {
                let (rss0, _) = proc_status_rss_mib();
                let t_pre = Instant::now();
                let w_eng = WeightedDigitMiddleProduct::build(&spec, d, &u, n_u, depth, workers).unwrap();
                let pre_sec = t_pre.elapsed().as_secs_f64();
                let k_crt = w_eng.digits_per_prime.len();
                let mut y_w = vec![0_u64; total_out * w];
                let mut seq_mats = Vec::new();
                let mut call_secs = Vec::with_capacity(n_blocks);
                let mut last_wt = WeightedTiming::default();
                for b in 0..n_blocks {
                    let ys = b * m_blk;
                    let cnt = (total_out - ys).min(m_blk);
                    let nr_blk = cnt + n_u - 1;
                    let t_blk = Instant::now();
                    last_wt = w_eng.middle_product_block_ws(
                        &spec,
                        &r[ys * w..(ys + nr_blk) * w],
                        nr_blk,
                        cnt,
                        &mut y_w[ys * w..(ys + cnt) * w],
                        &mut seq_mats,
                        workers,
                    );
                    call_secs.push(t_blk.elapsed().as_secs_f64());
                }
                assert_eq!(y_w, y_ref, "P5a-W d={d} mismatch on {label}");
                let (rss_after, hwm) = proc_status_rss_mib();
                let first_s = call_secs[0];
                let rep_s = *call_secs.last().unwrap();
                let rep_rate = (m_blk as f64) / rep_s;
                let filter_mib = (k_crt * d * l_len * 8) as f64 / (1024.0 * 1024.0);
                // Traffic: read window + read d*K filter + read/write d*K seq + write output
                let w_bytes_out = ((k_crt * d * l_len * 8 * 4) as f64 + logical_bytes_per_out * (m_blk as f64))
                    / (m_blk as f64);
                eprintln!(
                    "[p5a] Weighted_d{d:<2} (K={k_crt}, dK={}): pre={pre_sec:.3}s call0={first_s:.3}s rep={rep_s:.3}s ({:.2} Mout/s) [alloc={:.3}s p1_enc={:.3}s p1_fft={:.3}s p2={:.3}s] filt={filter_mib:.1}MiB rss_delta={:.1}MiB hwm={hwm:.1}MiB bytes/out~{w_bytes_out:.0} EXACT=OK",
                    d * k_crt,
                    rep_rate / 1e6,
                    last_wt.alloc_sec,
                    last_wt.p1_encode_sec,
                    last_wt.p1_fft_sec,
                    last_wt.p2_wall_sec,
                    (rss_after - rss0).max(0.0),
                );
            }

            // 3. P5a-K: Guard-limb Kronecker Middle Product (_mpn_ctx_mpn_mul_range)
            {
                let (rss0, _) = proc_status_rss_mib();
                let t_pre = Instant::now();
                let kr = KroneckerMiddleProduct::pack_filter(&spec, &u, n_u);
                let mut kr_ctx = FlintMpnCtx::new();
                let pre_sec = t_pre.elapsed().as_secs_f64();

                let t_pack_r = Instant::now();
                let r_packed = KroneckerMiddleProduct::pack_window(&spec, &r, n_r, kr.slot_limbs);
                let pack_r_sec = t_pack_r.elapsed().as_secs_f64();

                let mut y_k = vec![0_u64; total_out * w];
                let mut call_secs = Vec::with_capacity(n_blocks);
                for b in 0..n_blocks {
                    let ys = b * m_blk;
                    let cnt = (total_out - ys).min(m_blk);
                    let t_blk = Instant::now();
                    kr.middle_product_range(
                        &mut kr_ctx,
                        &spec,
                        &r_packed,
                        n_r,
                        ys,
                        ys + cnt,
                        &mut y_k[ys * w..(ys + cnt) * w],
                    );
                    call_secs.push(t_blk.elapsed().as_secs_f64());
                }
                assert_eq!(y_k, y_ref, "P5a-K Kronecker mismatch on {label}");
                let (rss_after, hwm) = proc_status_rss_mib();
                let first_s = call_secs[0];
                let rep_s = *call_secs.last().unwrap();
                let rep_rate = (m_blk as f64) / rep_s;
                let kr_bytes_out = (((n_u + m_blk + n_u) * kr.slot_limbs * 8) as f64
                    + (w * 8 * m_blk) as f64)
                    / (m_blk as f64);
                eprintln!(
                    "[p5a] Kronecker (s={}): pre={pre_sec:.3}s pack_r={pack_r_sec:.3}s call0={first_s:.3}s rep={rep_s:.3}s ({:.2} Mout/s) rss_delta={:.1}MiB hwm={hwm:.1}MiB bytes/out~{kr_bytes_out:.0} EXACT=OK",
                    kr.slot_limbs,
                    rep_rate / 1e6,
                    (rss_after - rss0).max(0.0),
                );
            }
        }

        set_flint_num_threads(prev_flint_threads);
    }
}
