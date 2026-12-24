//! Safe Rust wrapper around FLINT 3's 50-bit `f64` `sd_fft` (`fft_small.h`) routines.

use fearless_simd::{Level, Simd, SimdBase, SimdFloat, dispatch};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;

/// Opaque storage for FLINT's `sd_fft_ctx_struct` (`sizeof == 416`, `alignof == 8`).
/// Over-allocated to 512 bytes and 64-byte aligned for safety across minor FLINT 3.x revisions.
#[repr(C, align(64))]
struct RawSdFftCtx([u8; 512]);

/// Opaque storage for FLINT's `flint_mpn_crt_struct` (over-allocated to 512 bytes, 64-byte aligned).
#[repr(C, align(64))]
struct RawMpnCrt([u8; 512]);

/// Opaque storage for FLINT's `mpn_ctx_struct` (`fft_small.h`; over-allocated to 8192 bytes, 64-byte aligned).
#[repr(C, align(64))]
struct RawMpnCtx([u8; 8192]);

const FLINT_DEFAULT_MPN_PRIME: u64 = 1_108_307_720_798_209;

pub const FLINT_MPN_CRT_MOD: std::ffi::c_int = 1;
pub const FLINT_MPN_CRT_CRT: std::ffi::c_int = 2;

#[link(name = "flint")]
unsafe extern "C" {
    fn sd_fft_ctx_init_prime(q: *mut RawSdFftCtx, pp: u64);
    fn sd_fft_ctx_clear(q: *mut RawSdFftCtx);
    fn sd_fft_ctx_fit_depth_with_lock(q: *mut RawSdFftCtx, k: u64);
    fn sd_fft_trunc(q: *mut RawSdFftCtx, d: *mut f64, l: u64, itrunc: u64, otrunc: u64);
    fn sd_ifft_trunc(q: *mut RawSdFftCtx, d: *mut f64, l: u64, trunc: u64);
    fn sd_fft_trunc_tr(q: *mut RawSdFftCtx, d: *mut f64, l: u64, itrunc: u64, otrunc: u64);
    fn sd_ifft_trunc_tr(q: *mut RawSdFftCtx, d: *mut f64, l: u64, trunc: u64);
    fn sd_fft_ctx_point_mul(
        q: *const RawSdFftCtx,
        a: *mut f64,
        b: *const f64,
        m_: u64,
        depth: u64,
    );
    fn fft_small_mulmod_satisfies_bounds(n: u64) -> std::ffi::c_int;
    fn flint_mpn_crt_init2(
        c: *mut RawMpnCrt,
        primes: *const u64,
        num_primes: isize,
        flags: std::ffi::c_int,
    );
    fn flint_mpn_crt_init_tuned(
        c: *mut RawMpnCrt,
        primes: *const u64,
        num_primes: isize,
        flags: std::ffi::c_int,
        crt_chunk_bits: isize,
        mod_base_bits: isize,
        preinv_cutoff: isize,
    );
    fn flint_mpn_crt_clear(c: *mut RawMpnCrt);
    fn flint_mpn_multi_mod_vec(
        out: *mut u64,
        out_stride: isize,
        x: *const u64,
        xn: isize,
        len: isize,
        c: *const RawMpnCrt,
        tmp: *mut u64,
    );
    fn flint_mpn_multi_crt_vec(
        out: *mut u64,
        out_stride: isize,
        negative: *mut std::ffi::c_int,
        res: *const u64,
        res_stride: isize,
        len: isize,
        c: *const RawMpnCrt,
        sign: std::ffi::c_int,
        tmp: *mut u64,
    );
    pub fn flint_mpz_gcd(
        g: gmp_mpfr_sys::gmp::mpz_ptr,
        a: gmp_mpfr_sys::gmp::mpz_srcptr,
        b: gmp_mpfr_sys::gmp::mpz_srcptr,
    );
    pub fn flint_mpz_invert(
        r: gmp_mpfr_sys::gmp::mpz_ptr,
        x: gmp_mpfr_sys::gmp::mpz_srcptr,
        n: gmp_mpfr_sys::gmp::mpz_srcptr,
    ) -> std::ffi::c_int;
    pub fn _flint_mpn_mul(
        r: *mut u64,
        x: *const u64,
        xn: isize,
        y: *const u64,
        yn: isize,
    ) -> u64;
    pub fn _flint_mpn_mul_n(r: *mut u64, x: *const u64, y: *const u64, n: isize);
    pub fn _flint_mpn_sqr(r: *mut u64, x: *const u64, n: isize) -> u64;
    fn mpn_ctx_init(r: *mut RawMpnCtx, p: u64);
    fn mpn_ctx_clear(r: *mut RawMpnCtx);
    fn _mpn_ctx_mpn_mul_range(
        r: *mut RawMpnCtx,
        z: *mut u64,
        lo: u64,
        hi: u64,
        a: *const u64,
        an: u64,
        b: *const u64,
        bn: u64,
    );
    fn flint_get_num_threads() -> std::ffi::c_int;
    fn flint_set_num_threads(num_threads: std::ffi::c_int);
    fn flint_cleanup();
}

struct FlintThreadCleanupGuard;

impl Drop for FlintThreadCleanupGuard {
    fn drop(&mut self) {
        unsafe {
            flint_cleanup();
        }
    }
}

thread_local! {
    static FLINT_THREAD_CLEANUP_REGISTERED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    static FLINT_THREAD_CLEANUP_GUARD: std::cell::OnceCell<FlintThreadCleanupGuard> =
        const { std::cell::OnceCell::new() };
}

/// Registers a per-thread `flint_cleanup()` destructor once per OS thread so FLINT frees
/// thread-local caches (such as `fft_small` scratch tables allocated inside `_flint_mpn_mul_n`
/// for large Mersenne exponents) whenever worker threads exit.
#[inline(always)]
pub fn ensure_flint_thread_cleanup() {
    FLINT_THREAD_CLEANUP_REGISTERED.with(|flag| {
        if !flag.get() {
            flag.set(true);
            FLINT_THREAD_CLEANUP_GUARD.with(|guard| {
                let _ = guard.set(FlintThreadCleanupGuard);
            });
        }
    });
}

/// 64-byte aligned `f64` vector suitable for AVX2 / AVX-512 FLINT `sd_fft` buffers.
/// Supports optional 64-byte-aligned base-address staggering to prevent L1d/L2 64-KiB set
/// conflicts across parallel prime buffers of power-of-two lengths.
pub struct AlignedF64Buf {
    base_ptr: NonNull<f64>,
    ptr: NonNull<f64>,
    len: usize,
    layout: Layout,
}

unsafe impl Send for AlignedF64Buf {}
unsafe impl Sync for AlignedF64Buf {}

impl AlignedF64Buf {
    pub fn zeroed(len: usize) -> Self {
        Self::zeroed_staggered(len, 0)
    }

    /// Allocate a zeroed 64-byte-aligned buffer of `len` doubles whose data pointer is offset by
    /// `stagger_elems` (rounded up to a multiple of 8 doubles = 64 bytes) from the raw allocation.
    pub fn zeroed_staggered(len: usize, stagger_elems: usize) -> Self {
        let stagger = stagger_elems.next_multiple_of(8);
        let cap = len.max(1).checked_add(stagger).expect("AlignedF64Buf cap overflow");
        let bytes = cap
            .checked_mul(std::mem::size_of::<f64>())
            .expect("AlignedF64Buf byte length overflow");
        let layout = Layout::from_size_align(bytes, 64).expect("valid 64-byte layout");
        let raw = unsafe { alloc_zeroed(layout) } as *mut f64;
        let base_ptr = NonNull::new(raw).expect("AlignedF64Buf allocation failed");
        let ptr = unsafe { NonNull::new_unchecked(raw.add(stagger)) };
        Self {
            base_ptr,
            ptr,
            len,
            layout,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const f64 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut f64 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn zero_fill(&mut self) {
        self.as_mut_slice().fill(0.0);
    }
}

impl Drop for AlignedF64Buf {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.base_ptr.as_ptr() as *mut u8, self.layout);
        }
    }
}

/// Pre-initialized FLINT `sd_fft` context for one 50-bit NTT prime `q_j` at fixed depth.
///
/// After `new` calls `sd_fft_ctx_fit_depth_with_lock`, all `w2tab` tables up to `depth` are
/// immutable and read-only during transforms, so `FlintPrimeFft` is safe to share across threads.
pub struct FlintPrimeFft {
    ctx: Box<RawSdFftCtx>,
    pub prime: u64,
    pub depth: usize,
    pub len: usize,
    pub l_inv: u64,
    l_invs: Vec<u64>,
}

// SAFETY: `ctx` owns heap allocations initialized once in `new()` via `fit_depth_with_lock`.
// Subsequent calls (`sd_fft_trunc`, `sd_ifft_trunc`, `sd_fft_ctx_point_mul`) only read
// `ctx` twiddle tables when `depth <= self.depth` and mutate only caller-owned `d`/`a` buffers.
unsafe impl Send for FlintPrimeFft {}
unsafe impl Sync for FlintPrimeFft {}

impl FlintPrimeFft {
    pub fn new(prime: u64, max_depth: usize) -> Result<Self, String> {
        if max_depth < 8 {
            return Err(format!(
                "FLINT sd_fft requires depth >= 8 (L >= 256), got depth={max_depth}"
            ));
        }
        if !(257..(1u64 << 50)).contains(&prime) {
            return Err(format!("FLINT sd_fft prime must be < 2^50, got {prime}"));
        }
        let len = 1usize
            .checked_shl(max_depth as u32)
            .ok_or_else(|| format!("FFT depth {max_depth} overflows usize"))?;
        if !(prime - 1).is_multiple_of(len as u64) {
            return Err(format!(
                "Prime {prime} is not congruent to 1 mod 2^{max_depth}"
            ));
        }
        if unsafe { fft_small_mulmod_satisfies_bounds(prime) == 0 } {
            return Err(format!(
                "Prime {prime} fails FLINT fft_small_mulmod_satisfies_bounds"
            ));
        }

        ensure_flint_thread_cleanup();
        let mut ctx = Box::new(RawSdFftCtx([0u8; 512]));
        unsafe {
            sd_fft_ctx_init_prime(ctx.as_mut() as *mut RawSdFftCtx, prime);
            sd_fft_ctx_fit_depth_with_lock(ctx.as_mut() as *mut RawSdFftCtx, max_depth as u64);
        }
        let mut l_invs = vec![0u64; max_depth + 1];
        for (d, slot) in l_invs.iter_mut().enumerate().skip(8) {
            let ld = 1u64 << d;
            *slot = inv_mod_u64(ld % prime, prime)
                .ok_or_else(|| format!("Failed to invert 2^{d} mod {prime}"))?;
        }
        let l_inv = l_invs[max_depth];

        Ok(Self {
            ctx,
            prime,
            depth: max_depth,
            len,
            l_inv,
            l_invs,
        })
    }

    #[inline]
    pub fn fft_forward(&self, buf: &mut AlignedF64Buf, itrunc: usize, otrunc: usize) {
        self.fft_forward_at(self.depth, buf, itrunc, otrunc);
    }

    #[inline]
    pub fn fft_forward_at(&self, depth: usize, buf: &mut AlignedF64Buf, itrunc: usize, otrunc: usize) {
        let len_d = 1usize << depth;
        debug_assert!((8..=self.depth).contains(&depth));
        debug_assert!(buf.len() >= len_d && itrunc <= len_d && otrunc <= len_d);
        unsafe {
            sd_fft_trunc(
                self.ctx.as_ref() as *const RawSdFftCtx as *mut RawSdFftCtx,
                buf.as_mut_ptr(),
                depth as u64,
                itrunc as u64,
                otrunc as u64,
            );
        }
    }

    #[inline]
    pub fn fft_inverse(&self, buf: &mut AlignedF64Buf, trunc: usize) {
        self.fft_inverse_at(self.depth, buf, trunc);
    }

    #[inline]
    pub fn fft_inverse_at(&self, depth: usize, buf: &mut AlignedF64Buf, trunc: usize) {
        let len_d = 1usize << depth;
        debug_assert!((8..=self.depth).contains(&depth));
        debug_assert!(buf.len() >= len_d && trunc <= len_d);
        unsafe {
            sd_ifft_trunc(
                self.ctx.as_ref() as *const RawSdFftCtx as *mut RawSdFftCtx,
                buf.as_mut_ptr(),
                depth as u64,
                trunc as u64,
            );
        }
    }

    /// Transpose of `sd_fft_trunc`: reads `otrunc` entries in evaluation layout and writes `itrunc` primal entries.
    #[inline]
    pub fn fft_tr_at(&self, depth: usize, buf: &mut AlignedF64Buf, itrunc: usize, otrunc: usize) {
        let len_d = 1usize << depth;
        debug_assert!((8..=self.depth).contains(&depth));
        debug_assert!(buf.len() >= len_d && itrunc <= len_d && otrunc <= len_d);
        unsafe {
            sd_fft_trunc_tr(
                self.ctx.as_ref() as *const RawSdFftCtx as *mut RawSdFftCtx,
                buf.as_mut_ptr(),
                depth as u64,
                itrunc as u64,
                otrunc as u64,
            );
        }
    }

    /// Transpose of `sd_ifft_trunc`: reads `trunc` primal entries and writes `trunc` evaluation entries.
    #[inline]
    pub fn ifft_tr_at(&self, depth: usize, buf: &mut AlignedF64Buf, trunc: usize) {
        let len_d = 1usize << depth;
        debug_assert!((8..=self.depth).contains(&depth));
        debug_assert!(buf.len() >= len_d && trunc <= len_d);
        unsafe {
            sd_ifft_trunc_tr(
                self.ctx.as_ref() as *const RawSdFftCtx as *mut RawSdFftCtx,
                buf.as_mut_ptr(),
                depth as u64,
                trunc as u64,
            );
        }
    }

    #[inline]
    pub fn l_inv_at(&self, depth: usize) -> u64 {
        self.l_invs[depth]
    }

    #[inline]
    pub fn point_mul_into(&self, a: &mut AlignedF64Buf, b: &AlignedF64Buf) {
        self.point_mul_into_at(self.depth, a, b);
    }

    #[inline]
    pub fn point_mul_into_at(&self, depth: usize, a: &mut AlignedF64Buf, b: &AlignedF64Buf) {
        self.point_mul_scaled_at(depth, a, b, self.l_invs[depth]);
    }

    /// Pointwise modular multiply `a[i] = (a[i] * b[i] * scale_mod_p) mod q` via FLINT `sd_fft_ctx_point_mul`.
    #[inline]
    pub fn point_mul_scaled_at(
        &self,
        depth: usize,
        a: &mut AlignedF64Buf,
        b: &AlignedF64Buf,
        scale_mod_p: u64,
    ) {
        let len_d = 1usize << depth;
        debug_assert!((8..=self.depth).contains(&depth));
        debug_assert!(a.len() >= len_d && b.len() >= len_d);
        unsafe {
            sd_fft_ctx_point_mul(
                self.ctx.as_ref() as *const RawSdFftCtx,
                a.as_mut_ptr(),
                b.as_ptr(),
                scale_mod_p,
                depth as u64,
            );
        }
    }

    /// Pointwise modular multiply over the active prefix `[0..npts]` (`npts` multiple of 16, `<= 2^depth`):
    /// `a[i] = (a[i] * b[i] * scale_mod_p) mod q` in `(-2p, 2p)`.
    /// Runs natively across AVX-512 (8-wide), AVX2+FMA (4-wide), and NEON/SSE/WASM (2-wide).
    #[inline]
    pub fn point_mul_scaled_trunc_at(
        &self,
        depth: usize,
        a: &mut AlignedF64Buf,
        b: &AlignedF64Buf,
        scale_mod_p: u64,
        npts: usize,
    ) {
        let len_d = 1usize << depth;
        debug_assert!((8..=self.depth).contains(&depth));
        debug_assert!(a.len() >= len_d && b.len() >= len_d && npts <= len_d);
        if npts >= len_d {
            self.point_mul_scaled_at(depth, a, b, scale_mod_p);
            return;
        }
        let npts_aligned = npts.next_multiple_of(16).min(len_d);
        if npts_aligned >= len_d {
            self.point_mul_scaled_at(depth, a, b, scale_mod_p);
            return;
        }
        let a_sl = &mut a.as_mut_slice()[..npts_aligned];
        let b_sl = &b.as_slice()[..npts_aligned];
        dispatch!(Level::new(), simd => point_mul_trunc_simd(simd, a_sl, b_sl, self.prime, scale_mod_p));
    }

    /// Branchless normalize of a balanced FLINT `sd_ifft_trunc` coefficient in `(-2p, 2p)` to `[0, p)`.
    #[inline(always)]
    pub fn normalize_coeff(&self, v: f64) -> u64 {
        normalize_flint_coeff(v, self.prime)
    }

    /// Reduce spectrum entries `buf[0..npts]` modulo `prime` into `[-p/2 - 2, p/2 + 2]`
    /// so subsequent 1-multiply `point_mul_unit_trunc_at` satisfies `|a * b| < 2 p^2` and outputs in `(-p, p)`.
    #[inline]
    pub fn reduce_spectrum_half_at(&self, depth: usize, buf: &mut AlignedF64Buf, npts: usize) {
        let len_d = 1usize << depth;
        debug_assert!((8..=self.depth).contains(&depth));
        debug_assert!(buf.len() >= len_d && npts <= len_d);
        let npts_aligned = npts.next_multiple_of(16).min(len_d);
        let sl = &mut buf.as_mut_slice()[..npts_aligned];
        dispatch!(Level::new(), simd => reduce_spectrum_half_simd(simd, sl, self.prime));
    }

    /// 1-multiply pointwise modular product `a[i] = (a[i] * b[i]) mod q` over `[0..npts]`.
    /// Requires `|a[i]| < 2q` and `|b[i]| <= q/2 + 2` (ensured by calling `reduce_spectrum_half_at` on `b`),
    /// which guarantees `|a[i] * b[i]| < 2 q^2` and output in `(-q, q)`.
    #[inline]
    pub fn point_mul_unit_trunc_at(
        &self,
        depth: usize,
        a: &mut AlignedF64Buf,
        b: &AlignedF64Buf,
        npts: usize,
    ) {
        let len_d = 1usize << depth;
        debug_assert!((8..=self.depth).contains(&depth));
        debug_assert!(a.len() >= len_d && b.len() >= len_d && npts <= len_d);
        let npts_aligned = npts.next_multiple_of(16).min(len_d);
        let a_sl = &mut a.as_mut_slice()[..npts_aligned];
        let b_sl = &b.as_slice()[..npts_aligned];
        dispatch!(Level::new(), simd => point_mul_unit_simd(simd, a_sl, b_sl, self.prime));
    }

    /// 1-multiply pointwise modular product `a[i] = (a[i] * b[i]) mod q` over `[0..npts]`
    /// with in-register reduction to `[-q/2 - 2, q/2 + 2]`.
    /// Safe directly on unreduced FLINT FFT spectra `|a[i]| < 2q` and `|b[i]| < 2q`.
    #[inline]
    pub fn point_mul_unit_safe_trunc_at(
        &self,
        depth: usize,
        a: &mut AlignedF64Buf,
        b: &AlignedF64Buf,
        npts: usize,
    ) {
        let len_d = 1usize << depth;
        debug_assert!((8..=self.depth).contains(&depth));
        debug_assert!(a.len() >= len_d && b.len() >= len_d && npts <= len_d);
        let npts_aligned = npts.next_multiple_of(16).min(len_d);
        let a_sl = &mut a.as_mut_slice()[..npts_aligned];
        let b_sl = &b.as_slice()[..npts_aligned];
        dispatch!(Level::new(), simd => point_mul_unit_safe_simd(simd, a_sl, b_sl, self.prime));
    }

    /// Exact modular pointwise multiply-accumulate across `pairs.len()` spectrum pairs:
    /// `dst[i] = sum_{(h, x) in pairs} (h[i] * x[i]) mod q`, reduced to `[-q/2 - 2, q/2 + 2]`.
    /// Requires `|h[i]| <= q/2 + 2` (from `reduce_spectrum_half_at`) and `|x[i]| < 2q`
    /// so every term `mulmod(x, h)` lies strictly in `(-q, q)`.
    pub fn point_mac_list_at(
        &self,
        depth: usize,
        dst: &mut AlignedF64Buf,
        h_bufs: &[&AlignedF64Buf],
        x_bufs: &[&AlignedF64Buf],
    ) {
        let len_d = 1usize << depth;
        let k = h_bufs.len();
        debug_assert_eq!(k, x_bufs.len());
        debug_assert!((8..=self.depth).contains(&depth));
        debug_assert!(dst.len() >= len_d);
        let out = &mut dst.as_mut_slice()[..len_d];
        if k == 0 {
            out.fill(0.0);
            return;
        }
        let h_slices: Vec<&[f64]> = h_bufs.iter().map(|b| &b.as_slice()[..len_d]).collect();
        let x_slices: Vec<&[f64]> = x_bufs.iter().map(|b| &b.as_slice()[..len_d]).collect();
        dispatch!(Level::new(), simd => point_mac_list_simd(simd, out, &h_slices, &x_slices, self.prime));
    }
}

/// Pure prime-only branchless normalization of a balanced FLINT `sd_ifft_trunc` / `sd_fft_trunc_tr`
/// coefficient in `(-2p, 2p)` to `[0, p)`. Used for zero-copy CRT extraction directly from `r_buf`.
#[inline(always)]
pub fn normalize_flint_coeff(v: f64, prime: u64) -> u64 {
    let mut iv = v.round() as i64;
    let p = prime as i64;
    if iv >= p {
        iv -= p;
    }
    if iv >= p {
        iv -= p;
    }
    if iv < 0 {
        iv += p;
    }
    if iv < 0 {
        iv += p;
    }
    debug_assert!(
        (0..p).contains(&iv),
        "sd_ifft_trunc coeff out of (-2p, 2p): {v} (prime={prime})"
    );
    iv as u64
}

impl Drop for FlintPrimeFft {
    fn drop(&mut self) {
        unsafe {
            sd_fft_ctx_clear(self.ctx.as_mut() as *mut RawSdFftCtx);
        }
    }
}

#[inline(always)]
fn simd_mulmod<S: Simd>(a: S::f64s, b: S::f64s, n: S::f64s, ninv: S::f64s) -> S::f64s {
    let h = a * b;
    let q = (h * ninv).round_ties_even();
    let l = a.mul_sub_precise(b, h);
    (-q).mul_add_precise(n, h) + l
}

#[inline(always)]
fn simd_reduce_half<S: Simd>(x: S::f64s, n: S::f64s, ninv: S::f64s) -> S::f64s {
    let q = (x * ninv).round_ties_even();
    (-q).mul_add_precise(n, x)
}

/// Portable SIMD translation of FLINT `fft_small/op.c` `_point_mul_impl`
/// (`a[j] = mulmod(mulmod(a[j], scale, p), b[j], p)`).
/// Scales natively across AVX-512 (`f64x8`), AVX2+FMA (`f64x4`), and NEON/SSE/WASM (`f64x2`).
#[fearless_simd_macros::simd]
fn point_mul_trunc_simd<S: Simd>(
    simd: S,
    a: &mut [f64],
    b: &[f64],
    prime: u64,
    scale_mod_p: u64,
) {
    let npts = a.len();
    let vlen = S::f64s::LEN;
    let m_u = scale_mod_p % prime;
    let m_sym = if m_u > prime / 2 {
        (m_u as i64 - prime as i64) as f64
    } else {
        m_u as f64
    };
    let n_v = S::f64s::splat(simd, prime as f64);
    let ninv_v = S::f64s::splat(simd, 1.0 / (prime as f64));
    let m_v = S::f64s::splat(simd, m_sym);

    let mut j = 0usize;
    let step4 = 4 * vlen;
    while j + step4 <= npts {
        let x0 = S::f64s::from_slice(simd, &a[j..j + vlen]);
        let x1 = S::f64s::from_slice(simd, &a[j + vlen..j + 2 * vlen]);
        let x2 = S::f64s::from_slice(simd, &a[j + 2 * vlen..j + 3 * vlen]);
        let x3 = S::f64s::from_slice(simd, &a[j + 3 * vlen..j + step4]);

        let b0 = S::f64s::from_slice(simd, &b[j..j + vlen]);
        let b1 = S::f64s::from_slice(simd, &b[j + vlen..j + 2 * vlen]);
        let b2 = S::f64s::from_slice(simd, &b[j + 2 * vlen..j + 3 * vlen]);
        let b3 = S::f64s::from_slice(simd, &b[j + 3 * vlen..j + step4]);

        let t0 = simd_mulmod::<S>(x0, m_v, n_v, ninv_v);
        let t1 = simd_mulmod::<S>(x1, m_v, n_v, ninv_v);
        let t2 = simd_mulmod::<S>(x2, m_v, n_v, ninv_v);
        let t3 = simd_mulmod::<S>(x3, m_v, n_v, ninv_v);

        simd_mulmod::<S>(t0, b0, n_v, ninv_v).store_slice(&mut a[j..j + vlen]);
        simd_mulmod::<S>(t1, b1, n_v, ninv_v).store_slice(&mut a[j + vlen..j + 2 * vlen]);
        simd_mulmod::<S>(t2, b2, n_v, ninv_v).store_slice(&mut a[j + 2 * vlen..j + 3 * vlen]);
        simd_mulmod::<S>(t3, b3, n_v, ninv_v).store_slice(&mut a[j + 3 * vlen..j + step4]);
        j += step4;
    }
    while j + vlen <= npts {
        let x0 = S::f64s::from_slice(simd, &a[j..j + vlen]);
        let b0 = S::f64s::from_slice(simd, &b[j..j + vlen]);
        let t0 = simd_mulmod::<S>(x0, m_v, n_v, ninv_v);
        simd_mulmod::<S>(t0, b0, n_v, ninv_v).store_slice(&mut a[j..j + vlen]);
        j += vlen;
    }
}

/// Portable SIMD in-place reduction of spectrum values to `[-p/2 - 2, p/2 + 2]`.
#[fearless_simd_macros::simd]
fn reduce_spectrum_half_simd<S: Simd>(simd: S, a: &mut [f64], prime: u64) {
    let npts = a.len();
    let vlen = S::f64s::LEN;
    let n_v = S::f64s::splat(simd, prime as f64);
    let ninv_v = S::f64s::splat(simd, 1.0 / (prime as f64));

    let mut j = 0usize;
    let step4 = 4 * vlen;
    while j + step4 <= npts {
        let x0 = S::f64s::from_slice(simd, &a[j..j + vlen]);
        let x1 = S::f64s::from_slice(simd, &a[j + vlen..j + 2 * vlen]);
        let x2 = S::f64s::from_slice(simd, &a[j + 2 * vlen..j + 3 * vlen]);
        let x3 = S::f64s::from_slice(simd, &a[j + 3 * vlen..j + step4]);

        simd_reduce_half::<S>(x0, n_v, ninv_v).store_slice(&mut a[j..j + vlen]);
        simd_reduce_half::<S>(x1, n_v, ninv_v).store_slice(&mut a[j + vlen..j + 2 * vlen]);
        simd_reduce_half::<S>(x2, n_v, ninv_v).store_slice(&mut a[j + 2 * vlen..j + 3 * vlen]);
        simd_reduce_half::<S>(x3, n_v, ninv_v).store_slice(&mut a[j + 3 * vlen..j + step4]);
        j += step4;
    }
    while j + vlen <= npts {
        let x0 = S::f64s::from_slice(simd, &a[j..j + vlen]);
        simd_reduce_half::<S>(x0, n_v, ninv_v).store_slice(&mut a[j..j + vlen]);
        j += vlen;
    }
}

/// Portable SIMD 1-multiply pointwise modular product `a[j] = mulmod(a[j], b[j], p)`.
#[fearless_simd_macros::simd]
fn point_mul_unit_simd<S: Simd>(simd: S, a: &mut [f64], b: &[f64], prime: u64) {
    let npts = a.len();
    let vlen = S::f64s::LEN;
    let n_v = S::f64s::splat(simd, prime as f64);
    let ninv_v = S::f64s::splat(simd, 1.0 / (prime as f64));

    let mut j = 0usize;
    let step4 = 4 * vlen;
    while j + step4 <= npts {
        let x0 = S::f64s::from_slice(simd, &a[j..j + vlen]);
        let x1 = S::f64s::from_slice(simd, &a[j + vlen..j + 2 * vlen]);
        let x2 = S::f64s::from_slice(simd, &a[j + 2 * vlen..j + 3 * vlen]);
        let x3 = S::f64s::from_slice(simd, &a[j + 3 * vlen..j + step4]);

        let b0 = S::f64s::from_slice(simd, &b[j..j + vlen]);
        let b1 = S::f64s::from_slice(simd, &b[j + vlen..j + 2 * vlen]);
        let b2 = S::f64s::from_slice(simd, &b[j + 2 * vlen..j + 3 * vlen]);
        let b3 = S::f64s::from_slice(simd, &b[j + 3 * vlen..j + step4]);

        simd_mulmod::<S>(x0, b0, n_v, ninv_v).store_slice(&mut a[j..j + vlen]);
        simd_mulmod::<S>(x1, b1, n_v, ninv_v).store_slice(&mut a[j + vlen..j + 2 * vlen]);
        simd_mulmod::<S>(x2, b2, n_v, ninv_v).store_slice(&mut a[j + 2 * vlen..j + 3 * vlen]);
        simd_mulmod::<S>(x3, b3, n_v, ninv_v).store_slice(&mut a[j + 3 * vlen..j + step4]);
        j += step4;
    }
    while j + vlen <= npts {
        let x0 = S::f64s::from_slice(simd, &a[j..j + vlen]);
        let b0 = S::f64s::from_slice(simd, &b[j..j + vlen]);
        simd_mulmod::<S>(x0, b0, n_v, ninv_v).store_slice(&mut a[j..j + vlen]);
        j += vlen;
    }
}

/// Portable SIMD 1-multiply pointwise modular product + in-register reduction to `[-p/2 - 2, p/2 + 2]`.
#[fearless_simd_macros::simd]
fn point_mul_unit_safe_simd<S: Simd>(simd: S, a: &mut [f64], b: &[f64], prime: u64) {
    let npts = a.len();
    let vlen = S::f64s::LEN;
    let n_v = S::f64s::splat(simd, prime as f64);
    let ninv_v = S::f64s::splat(simd, 1.0 / (prime as f64));

    let mut j = 0usize;
    let step4 = 4 * vlen;
    while j + step4 <= npts {
        let x0 = S::f64s::from_slice(simd, &a[j..j + vlen]);
        let x1 = S::f64s::from_slice(simd, &a[j + vlen..j + 2 * vlen]);
        let x2 = S::f64s::from_slice(simd, &a[j + 2 * vlen..j + 3 * vlen]);
        let x3 = S::f64s::from_slice(simd, &a[j + 3 * vlen..j + step4]);

        let b0 = S::f64s::from_slice(simd, &b[j..j + vlen]);
        let b1 = S::f64s::from_slice(simd, &b[j + vlen..j + 2 * vlen]);
        let b2 = S::f64s::from_slice(simd, &b[j + 2 * vlen..j + 3 * vlen]);
        let b3 = S::f64s::from_slice(simd, &b[j + 3 * vlen..j + step4]);

        let r0 = simd_reduce_half::<S>(simd_mulmod::<S>(x0, b0, n_v, ninv_v), n_v, ninv_v);
        let r1 = simd_reduce_half::<S>(simd_mulmod::<S>(x1, b1, n_v, ninv_v), n_v, ninv_v);
        let r2 = simd_reduce_half::<S>(simd_mulmod::<S>(x2, b2, n_v, ninv_v), n_v, ninv_v);
        let r3 = simd_reduce_half::<S>(simd_mulmod::<S>(x3, b3, n_v, ninv_v), n_v, ninv_v);

        r0.store_slice(&mut a[j..j + vlen]);
        r1.store_slice(&mut a[j + vlen..j + 2 * vlen]);
        r2.store_slice(&mut a[j + 2 * vlen..j + 3 * vlen]);
        r3.store_slice(&mut a[j + 3 * vlen..j + step4]);
        j += step4;
    }
    while j + vlen <= npts {
        let x0 = S::f64s::from_slice(simd, &a[j..j + vlen]);
        let b0 = S::f64s::from_slice(simd, &b[j..j + vlen]);
        let r0 = simd_reduce_half::<S>(simd_mulmod::<S>(x0, b0, n_v, ninv_v), n_v, ninv_v);
        r0.store_slice(&mut a[j..j + vlen]);
        j += vlen;
    }
}

/// Portable SIMD fused pointwise modular MAC over `k` spectrum pairs:
/// `dst[j] = reduce_half(sum_{t=0}^{k-1} mulmod(x_t[j], h_t[j], p))`.
/// Reduces intermediate sums every 4 terms so `|acc| < 5p < 2^53` for arbitrary `k`.
#[fearless_simd_macros::simd]
fn point_mac_list_simd<S: Simd>(
    simd: S,
    dst: &mut [f64],
    h_slices: &[&[f64]],
    x_slices: &[&[f64]],
    prime: u64,
) {
    let npts = dst.len();
    let k = h_slices.len();
    let vlen = S::f64s::LEN;
    let n_v = S::f64s::splat(simd, prime as f64);
    let ninv_v = S::f64s::splat(simd, 1.0 / (prime as f64));

    let mut j = 0usize;
    let step4 = 4 * vlen;
    while j + step4 <= npts {
        let hp0 = h_slices[0];
        let xp0 = x_slices[0];
        let mut s0 = simd_mulmod::<S>(
            S::f64s::from_slice(simd, &xp0[j..j + vlen]),
            S::f64s::from_slice(simd, &hp0[j..j + vlen]),
            n_v,
            ninv_v,
        );
        let mut s1 = simd_mulmod::<S>(
            S::f64s::from_slice(simd, &xp0[j + vlen..j + 2 * vlen]),
            S::f64s::from_slice(simd, &hp0[j + vlen..j + 2 * vlen]),
            n_v,
            ninv_v,
        );
        let mut s2 = simd_mulmod::<S>(
            S::f64s::from_slice(simd, &xp0[j + 2 * vlen..j + 3 * vlen]),
            S::f64s::from_slice(simd, &hp0[j + 2 * vlen..j + 3 * vlen]),
            n_v,
            ninv_v,
        );
        let mut s3 = simd_mulmod::<S>(
            S::f64s::from_slice(simd, &xp0[j + 3 * vlen..j + step4]),
            S::f64s::from_slice(simd, &hp0[j + 3 * vlen..j + step4]),
            n_v,
            ninv_v,
        );

        for t in 1..k {
            let hp = h_slices[t];
            let xp = x_slices[t];
            s0 += simd_mulmod::<S>(
                S::f64s::from_slice(simd, &xp[j..j + vlen]),
                S::f64s::from_slice(simd, &hp[j..j + vlen]),
                n_v,
                ninv_v,
            );
            s1 += simd_mulmod::<S>(
                S::f64s::from_slice(simd, &xp[j + vlen..j + 2 * vlen]),
                S::f64s::from_slice(simd, &hp[j + vlen..j + 2 * vlen]),
                n_v,
                ninv_v,
            );
            s2 += simd_mulmod::<S>(
                S::f64s::from_slice(simd, &xp[j + 2 * vlen..j + 3 * vlen]),
                S::f64s::from_slice(simd, &hp[j + 2 * vlen..j + 3 * vlen]),
                n_v,
                ninv_v,
            );
            s3 += simd_mulmod::<S>(
                S::f64s::from_slice(simd, &xp[j + 3 * vlen..j + step4]),
                S::f64s::from_slice(simd, &hp[j + 3 * vlen..j + step4]),
                n_v,
                ninv_v,
            );
            if (t & 3) == 3 && t + 1 < k {
                s0 = simd_reduce_half::<S>(s0, n_v, ninv_v);
                s1 = simd_reduce_half::<S>(s1, n_v, ninv_v);
                s2 = simd_reduce_half::<S>(s2, n_v, ninv_v);
                s3 = simd_reduce_half::<S>(s3, n_v, ninv_v);
            }
        }

        simd_reduce_half::<S>(s0, n_v, ninv_v).store_slice(&mut dst[j..j + vlen]);
        simd_reduce_half::<S>(s1, n_v, ninv_v).store_slice(&mut dst[j + vlen..j + 2 * vlen]);
        simd_reduce_half::<S>(s2, n_v, ninv_v).store_slice(&mut dst[j + 2 * vlen..j + 3 * vlen]);
        simd_reduce_half::<S>(s3, n_v, ninv_v).store_slice(&mut dst[j + 3 * vlen..j + step4]);
        j += step4;
    }
    while j + vlen <= npts {
        let mut s0 = simd_mulmod::<S>(
            S::f64s::from_slice(simd, &x_slices[0][j..j + vlen]),
            S::f64s::from_slice(simd, &h_slices[0][j..j + vlen]),
            n_v,
            ninv_v,
        );
        for t in 1..k {
            s0 += simd_mulmod::<S>(
                S::f64s::from_slice(simd, &x_slices[t][j..j + vlen]),
                S::f64s::from_slice(simd, &h_slices[t][j..j + vlen]),
                n_v,
                ninv_v,
            );
            if (t & 3) == 3 && t + 1 < k {
                s0 = simd_reduce_half::<S>(s0, n_v, ninv_v);
            }
        }
        simd_reduce_half::<S>(s0, n_v, ninv_v).store_slice(&mut dst[j..j + vlen]);
        j += vlen;
    }
}

#[inline]
pub fn mul_mod_u64(a: u64, b: u64, m: u64) -> u64 {
    (((a as u128) * (b as u128)) % (m as u128)) as u64
}

#[inline]
pub fn pow_mod_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1u64 % m;
    base %= m;
    while exp > 0 {
        if (exp & 1) != 0 {
            res = mul_mod_u64(res, base, m);
        }
        exp >>= 1;
        if exp > 0 {
            base = mul_mod_u64(base, base, m);
        }
    }
    res
}

pub fn inv_mod_u64(a: u64, m: u64) -> Option<u64> {
    let mut t: i128 = 0;
    let mut new_t: i128 = 1;
    let mut r: i128 = m as i128;
    let mut new_r: i128 = (a % m) as i128;
    while new_r != 0 {
        let q = r / new_r;
        let tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;
        let tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }
    if r != 1 {
        return None;
    }
    if t < 0 {
        t += m as i128;
    }
    Some(t as u64)
}

/// Safe wrapper around FLINT 3.7 `flint_mpn_crt_t` for batch multi-prime modular reduction & CRT reconstruction.
pub struct FlintMpnCrtCtx {
    raw: Box<RawMpnCrt>,
    num_primes: usize,
    flags: std::ffi::c_int,
}

unsafe impl Send for FlintMpnCrtCtx {}
unsafe impl Sync for FlintMpnCrtCtx {}

impl FlintMpnCrtCtx {
    pub fn new(primes: &[u64], flags: std::ffi::c_int) -> Self {
        assert!(!primes.is_empty());
        let mut raw = Box::new(RawMpnCrt([0u8; 512]));
        unsafe {
            flint_mpn_crt_init2(
                raw.as_mut() as *mut RawMpnCrt,
                primes.as_ptr(),
                primes.len() as isize,
                flags,
            );
        }
        Self {
            raw,
            num_primes: primes.len(),
            flags,
        }
    }

    pub fn new_tuned(
        primes: &[u64],
        flags: std::ffi::c_int,
        crt_chunk_bits: isize,
        mod_base_bits: isize,
        preinv_cutoff: isize,
    ) -> Self {
        assert!(!primes.is_empty());
        let mut raw = Box::new(RawMpnCrt([0u8; 512]));
        unsafe {
            flint_mpn_crt_init_tuned(
                raw.as_mut() as *mut RawMpnCrt,
                primes.as_ptr(),
                primes.len() as isize,
                flags,
                crt_chunk_bits,
                mod_base_bits,
                preinv_cutoff,
            );
        }
        Self {
            raw,
            num_primes: primes.len(),
            flags,
        }
    }

    #[inline]
    pub fn num_primes(&self) -> usize {
        self.num_primes
    }

    /// Reduce `len` packed `xn`-limb integers `x[i*xn..(i+1)*xn]` into `out[p*out_stride + i]`.
    pub fn multi_mod_vec(
        &self,
        out: &mut [u64],
        out_stride: usize,
        x: &[u64],
        xn: usize,
        len: usize,
        tmp: Option<&mut [u64]>,
    ) {
        debug_assert!((self.flags & FLINT_MPN_CRT_MOD) != 0);
        debug_assert!(out_stride >= len);
        debug_assert!(out.len() >= (self.num_primes - 1) * out_stride + len);
        debug_assert!(x.len() >= len * xn);
        let tmp_ptr = tmp.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        unsafe {
            flint_mpn_multi_mod_vec(
                out.as_mut_ptr(),
                out_stride as isize,
                x.as_ptr(),
                xn as isize,
                len as isize,
                self.raw.as_ref() as *const RawMpnCrt,
                tmp_ptr,
            );
        }
    }

    /// Reconstruct `len` integers from `res[p*res_stride + i]` into `out[i*out_stride..(i+1)*out_stride]`.
    /// Caller must ensure `out_stride >= num_primes` (since 64-bit primes product <= `num_primes` limbs).
    pub fn multi_crt_vec(
        &self,
        out: &mut [u64],
        out_stride: usize,
        res: &[u64],
        res_stride: usize,
        len: usize,
        tmp: Option<&mut [u64]>,
    ) {
        debug_assert!((self.flags & FLINT_MPN_CRT_CRT) != 0);
        debug_assert!(out_stride >= self.num_primes && res_stride >= len);
        debug_assert!(out.len() >= len * out_stride);
        debug_assert!(res.len() >= (self.num_primes - 1) * res_stride + len);
        let tmp_ptr = tmp.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        unsafe {
            flint_mpn_multi_crt_vec(
                out.as_mut_ptr(),
                out_stride as isize,
                std::ptr::null_mut(),
                res.as_ptr(),
                res_stride as isize,
                len as isize,
                self.raw.as_ref() as *const RawMpnCrt,
                0,
                tmp_ptr,
            );
        }
    }
}

impl Drop for FlintMpnCrtCtx {
    fn drop(&mut self) {
        unsafe {
            flint_mpn_crt_clear(self.raw.as_mut() as *mut RawMpnCrt);
        }
    }
}

/// Set FLINT's internal thread-pool size and return the previous value.
pub fn set_flint_num_threads(threads: usize) -> usize {
    let prev = unsafe { flint_get_num_threads() }.max(1) as usize;
    unsafe { flint_set_num_threads(threads.max(1) as std::ffi::c_int) };
    prev
}

/// Multiplies two `rug::Integer`s zero-copy via FLINT 3.7's `_flint_mpn_mul` / `_flint_mpn_sqr`
/// (`fft_small`) when both operands have `>= 512` limbs, falling back to GMP for smaller values.
pub fn flint_mul_integers(a: &rug::Integer, b: &rug::Integer) -> rug::Integer {
    let raw_a = a.as_raw();
    let raw_b = b.as_raw();
    let sa = unsafe { (*raw_a).size };
    let sb = unsafe { (*raw_b).size };
    if sa == 0 || sb == 0 {
        return rug::Integer::from(0);
    }
    let na = sa.unsigned_abs() as usize;
    let nb = sb.unsigned_abs() as usize;
    if na.min(nb) < 512 {
        return rug::Integer::from(a * b);
    }
    ensure_flint_thread_cleanup();
    let neg = (sa < 0) ^ (sb < 0);
    let total = na + nb;
    let mut out = rug::Integer::new();
    unsafe {
        let dst = gmp_mpfr_sys::gmp::mpz_limbs_write(
            out.as_raw_mut(),
            total as gmp_mpfr_sys::gmp::size_t,
        );
        let pa = gmp_mpfr_sys::gmp::mpz_limbs_read(raw_a);
        let pb = gmp_mpfr_sys::gmp::mpz_limbs_read(raw_b);
        let top = if std::ptr::eq(pa, pb) && na == nb {
            _flint_mpn_sqr(dst, pa, na as isize)
        } else if na >= nb {
            _flint_mpn_mul(dst, pa, na as isize, pb, nb as isize)
        } else {
            _flint_mpn_mul(dst, pb, nb as isize, pa, na as isize)
        };
        let used = if top != 0 { total } else { total - 1 };
        let signed = if neg {
            -(used as gmp_mpfr_sys::gmp::size_t)
        } else {
            used as gmp_mpfr_sys::gmp::size_t
        };
        gmp_mpfr_sys::gmp::mpz_limbs_finish(out.as_raw_mut(), signed);
    }
    out
}

/// Runs `f` with FLINT's internal thread pool temporarily set to `threads` (serialized cleanly
/// across concurrent callers and restored on exit/panic).
pub fn with_flint_threads<T>(threads: usize, f: impl FnOnce() -> T) -> T {
    if threads <= 1 {
        return f();
    }
    static FLINT_THREAD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    struct ResetGuard(usize);
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            set_flint_num_threads(self.0);
        }
    }
    let _lock = FLINT_THREAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = set_flint_num_threads(threads);
    let _guard = ResetGuard(prev);
    f()
}

/// Safe owned wrapper around FLINT 3.7 `mpn_ctx_t` for windowed `fft_small` integer products.
#[allow(dead_code)]
pub struct FlintMpnCtx {
    raw: Box<RawMpnCtx>,
}

unsafe impl Send for FlintMpnCtx {}

impl FlintMpnCtx {
    pub fn new() -> Self {
        let mut raw = Box::new(RawMpnCtx([0u8; 8192]));
        unsafe {
            mpn_ctx_init(raw.as_mut() as *mut RawMpnCtx, FLINT_DEFAULT_MPN_PRIME);
        }
        Self { raw }
    }

    /// Compute limbs `[lo, hi)` of `a * b` (`z.len() >= hi - lo`) as a lower approximation.
    pub fn mul_range(&mut self, z: &mut [u64], lo: usize, hi: usize, a: &[u64], b: &[u64]) {
        assert!(!a.is_empty() && !b.is_empty());
        assert!(lo <= hi);
        let len = hi - lo;
        assert!(z.len() >= len);
        if len == 0 {
            return;
        }
        unsafe {
            _mpn_ctx_mpn_mul_range(
                self.raw.as_mut() as *mut RawMpnCtx,
                z.as_mut_ptr(),
                lo as u64,
                hi as u64,
                a.as_ptr(),
                a.len() as u64,
                b.as_ptr(),
                b.len() as u64,
            );
        }
    }
}

impl Default for FlintMpnCtx {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for FlintMpnCtx {
    fn drop(&mut self) {
        unsafe {
            mpn_ctx_clear(self.raw.as_mut() as *mut RawMpnCtx);
        }
    }
}

/// Deterministic Miller-Rabin primality test for all 64-bit unsigned integers.
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL_PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &p in &SMALL_PRIMES {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    let d = (n - 1) >> (n - 1).trailing_zeros();
    let s = (n - 1).trailing_zeros();
    // Valid for all n < 2^64.
    const BASES: [u64; 7] = [2, 325, 9375, 28178, 450775, 9780504, 1795265022];
    'witness: for &a in &BASES {
        if a % n == 0 {
            continue;
        }
        let mut x = pow_mod_u64(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul_mod_u64(x, x, n);
            if x == n - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

/// Return true iff `n` satisfies FLINT `fft_small` 50-bit double mulmod bounds.
#[allow(dead_code)]
pub fn flint_mulmod_satisfies_bounds(n: u64) -> bool {
    unsafe { fft_small_mulmod_satisfies_bounds(n) != 0 }
}

/// Generate `count` distinct 50-bit NTT primes `q_j < 2^50` satisfying `2^min_depth | (q_j - 1)`.
pub fn generate_50bit_fft_primes(count: usize, min_depth: usize) -> Result<Vec<u64>, String> {
    let d = min_depth.clamp(24, 48);
    let step = 1u64 << d;
    let limit = 1u64 << 50;
    let mut primes = Vec::with_capacity(count);
    let mut k = 1u64;
    while primes.len() < count {
        let Some(sub) = k.checked_mul(step) else {
            return Err("Ran out of 50-bit NTT prime candidates".to_string());
        };
        if sub >= limit {
            return Err(format!(
                "Exhausted 50-bit NTT primes divisible by 2^{d} after finding {} primes",
                primes.len()
            ));
        }
        let cand = limit - sub + 1;
        if unsafe { fft_small_mulmod_satisfies_bounds(cand) != 0 } && is_prime_u64(cand) {
            primes.push(cand);
        }
        k += 1;
    }
    Ok(primes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schoolbook_conv_mod(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
        let mut out = vec![0u64; a.len() + b.len() - 1];
        for (i, &ai) in a.iter().enumerate() {
            for (j, &bj) in b.iter().enumerate() {
                let prod = ((ai as u128) * (bj as u128)) % (p as u128);
                out[i + j] = ((out[i + j] as u128 + prod) % (p as u128)) as u64;
            }
        }
        out
    }

    #[test]
    fn flint_sd_fft_matches_schoolbook_mod_50bit_prime() {
        let primes = generate_50bit_fft_primes(4, 10).unwrap();
        assert_eq!(primes.len(), 4);
        for &p in &primes {
            assert!(p < (1u64 << 50));
            assert!(is_prime_u64(p));
        }
        // Verify depth=25 generates >= 67 valid primes accepted by FLINT's fft_small bounds.
        let p25 = generate_50bit_fft_primes(67, 25).unwrap();
        assert_eq!(p25.len(), 67);
        for &p in &p25 {
            assert_eq!((p - 1) & ((1u64 << 25) - 1), 0);
            assert_ne!(unsafe { fft_small_mulmod_satisfies_bounds(p) }, 0);
        }

        for &(depth, na, nb) in &[
            (8usize, 100usize, 120usize),
            (8usize, 110usize, 256usize),
            (10usize, 400usize, 500usize),
        ] {
            let l_len = 1usize << depth;
            let p = primes[0];
            let fft = FlintPrimeFft::new(p, depth).unwrap();

            let mut a_int = vec![0u64; na];
            let mut b_int = vec![0u64; nb];
            for (i, slot) in a_int.iter_mut().enumerate() {
                *slot = ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678_9abc) % p;
            }
            for (j, slot) in b_int.iter_mut().enumerate() {
                *slot = ((j as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0xdead_beef_cafe) % p;
            }

            let mut a_buf = AlignedF64Buf::zeroed(l_len);
            let mut b_buf = AlignedF64Buf::zeroed(l_len);
            for (i, &v) in a_int.iter().enumerate() {
                a_buf.as_mut_slice()[i] = v as f64;
            }
            for (j, &v) in b_int.iter().enumerate() {
                b_buf.as_mut_slice()[j] = v as f64;
            }

            let trunc = (na + nb - 1).min(l_len);
            fft.fft_forward(&mut a_buf, na, l_len);
            fft.fft_forward(&mut b_buf, nb, l_len);
            fft.point_mul_into(&mut a_buf, &b_buf);
            fft.fft_inverse(&mut a_buf, trunc);

            let got: Vec<u64> = a_buf.as_slice()[..trunc]
                .iter()
                .map(|&v| fft.normalize_coeff(v))
                .collect();
            let raw_conv = schoolbook_conv_mod(&a_int, &b_int, p);
            let mut cyclic = vec![0u64; l_len];
            for (idx, &v) in raw_conv.iter().enumerate() {
                cyclic[idx % l_len] = (cyclic[idx % l_len] + v) % p;
            }
            assert_eq!(got, cyclic[..trunc], "FLINT sd_fft mismatch at depth={depth} na={na} nb={nb}");
        }
    }

    #[test]
    fn flint_sd_fft_transposed_truncated_matches_middle_product() {
        let primes = generate_50bit_fft_primes(2, 10).unwrap();
        let p = primes[0];
        // Test both L <= 8 (basecase) and L > 8 (block-truncated T = 256 * k < 2^L)
        for &(depth, n_u, out_cnt, extra_zeros) in &[
            (8usize, 60usize, 80usize, 0usize),
            (10usize, 220usize, 370usize, 0usize),
            (10usize, 220usize, 370usize, 45usize),
            (11usize, 500usize, 700usize, 0usize),
        ] {
            let l_len = 1usize << depth;
            let fft = FlintPrimeFft::new(p, depth).unwrap();
            let avail = (n_u + out_cnt - 1).saturating_sub(extra_zeros);
            let t_blk = if depth <= 8 {
                l_len
            } else {
                (n_u + out_cnt - 1).next_multiple_of(256).min(l_len)
            };

            let mut u_rev = vec![0u64; n_u];
            let mut r_seq = vec![0u64; n_u + out_cnt - 1];
            for (i, slot) in u_rev.iter_mut().enumerate() {
                *slot = ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5555_1234) % p;
            }
            for (i, slot) in r_seq[..avail].iter_mut().enumerate() {
                *slot = ((i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0xfeed_cafe) % p;
            }

            let mut u_buf = AlignedF64Buf::zeroed(l_len);
            let mut r_buf = AlignedF64Buf::zeroed(l_len);
            // Dirty [t_blk..l_len] with NaN/garbage to prove transposed truncated kernels never touch beyond t_blk!
            if t_blk < l_len {
                u_buf.as_mut_slice()[t_blk..].fill(f64::NAN);
                r_buf.as_mut_slice()[t_blk..].fill(f64::NAN);
            }
            for (i, &v) in u_rev.iter().enumerate() {
                u_buf.as_mut_slice()[i] = v as f64;
            }
            for (i, &v) in r_seq[..avail].iter().enumerate() {
                r_buf.as_mut_slice()[i] = v as f64;
            }
            r_buf.as_mut_slice()[avail..t_blk].fill(0.0);

            fft.fft_forward_at(depth, &mut u_buf, n_u, t_blk);
            fft.ifft_tr_at(depth, &mut r_buf, t_blk);
            fft.point_mul_scaled_trunc_at(depth, &mut r_buf, &u_buf, fft.l_inv_at(depth), t_blk);
            fft.fft_tr_at(depth, &mut r_buf, out_cnt, t_blk);

            let got: Vec<u64> = r_buf.as_slice()[..out_cnt]
                .iter()
                .map(|&v| fft.normalize_coeff(v))
                .collect();
            let mut expected = vec![0u64; out_cnt];
            for s in 0..out_cnt {
                let mut acc = 0u128;
                for j in 0..n_u {
                    acc += (u_rev[j] as u128) * (r_seq[s + j] as u128);
                }
                expected[s] = (acc % (p as u128)) as u64;
            }
            assert_eq!(got, expected, "transposed trunc mismatch depth={depth} n_u={n_u} out={out_cnt}");
        }
    }

    #[test]
    fn d1_point_mul_unit_and_safe_match_exact_adversarial() {
        let primes = generate_50bit_fft_primes(3, 12).unwrap();
        for &p in &primes {
            for &(depth, n_u, out_cnt, adversarial) in &[
                (8usize, 80usize, 100usize, false),
                (8usize, 80usize, 100usize, true),
                (10usize, 300usize, 450usize, true),
                (11usize, 600usize, 900usize, true),
            ] {
                let l_len = 1usize << depth;
                let fft = FlintPrimeFft::new(p, depth).unwrap();
                let extra_scale = 0x1234_5678_9abc % p;
                let scale = mul_mod_u64(fft.l_inv_at(depth), extra_scale, p);
                let t_blk = if depth <= 8 {
                    l_len
                } else {
                    (n_u + out_cnt - 1).next_multiple_of(256).min(l_len)
                };

                let mut u_rev = vec![0u64; n_u];
                let mut r_seq = vec![0u64; n_u + out_cnt - 1];
                for (i, slot) in u_rev.iter_mut().enumerate() {
                    *slot = if adversarial {
                        if i % 3 == 0 { p - 1 } else if i % 3 == 1 { p - 2 } else { 1 }
                    } else {
                        ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5555_1234) % p
                    };
                }
                for (i, slot) in r_seq.iter_mut().enumerate() {
                    *slot = if adversarial {
                        if i % 2 == 0 { p - 1 } else { p - 3 }
                    } else {
                        ((i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0xfeed_cafe) % p
                    };
                }

                // Exact expected: extra_scale * sum_j u_rev[j] * r_seq[s + j] mod p
                // (since `scale = L^{-1} * extra_scale` cancels the unnormalized FFT factor `L`).
                let mut expected = vec![0u64; out_cnt];
                for s in 0..out_cnt {
                    let mut acc = 0u128;
                    for j in 0..n_u {
                        acc += (u_rev[j] as u128) * (r_seq[s + j] as u128);
                    }
                    expected[s] = mul_mod_u64((acc % (p as u128)) as u64, extra_scale, p);
                }

                // Test 1: unreduced u_scaled + point_mul_unit_safe_trunc_at
                let mut u_buf = AlignedF64Buf::zeroed(l_len);
                let mut r_buf = AlignedF64Buf::zeroed(l_len);
                for (i, &v) in u_rev.iter().enumerate() {
                    u_buf.as_mut_slice()[i] = mul_mod_u64(v, scale, p) as f64;
                }
                for (i, &v) in r_seq.iter().enumerate() {
                    r_buf.as_mut_slice()[i] = v as f64;
                }
                fft.fft_forward_at(depth, &mut u_buf, n_u, t_blk);
                fft.ifft_tr_at(depth, &mut r_buf, t_blk);
                fft.point_mul_unit_safe_trunc_at(depth, &mut r_buf, &u_buf, t_blk);
                fft.fft_tr_at(depth, &mut r_buf, out_cnt, t_blk);
                let got_safe: Vec<u64> = r_buf.as_slice()[..out_cnt]
                    .iter()
                    .map(|&v| normalize_flint_coeff(v, p))
                    .collect();
                assert_eq!(got_safe, expected, "unit_safe mismatch depth={depth} adv={adversarial}");

                // Test 2: pre-reduced u_scaled + pure 1-mul point_mul_unit_trunc_at
                fft.reduce_spectrum_half_at(depth, &mut u_buf, t_blk);
                for (i, &v) in r_seq.iter().enumerate() {
                    r_buf.as_mut_slice()[i] = v as f64;
                }
                r_buf.as_mut_slice()[r_seq.len()..t_blk].fill(0.0);
                fft.ifft_tr_at(depth, &mut r_buf, t_blk);
                fft.point_mul_unit_trunc_at(depth, &mut r_buf, &u_buf, t_blk);
                fft.fft_tr_at(depth, &mut r_buf, out_cnt, t_blk);
                let got_unit: Vec<u64> = r_buf.as_slice()[..out_cnt]
                    .iter()
                    .map(|&v| normalize_flint_coeff(v, p))
                    .collect();
                assert_eq!(got_unit, expected, "unit mismatch depth={depth} adv={adversarial}");
            }
        }
    }

    #[test]
    fn flint_mul_integers_matches_gmp_exact() {
        use rug::Integer;
        use rug::integer::Order;

        let make_int = |limbs: usize, seed: u64, neg: bool| -> Integer {
            let mut rng = seed;
            let words: Vec<u64> = (0..limbs)
                .map(|_| {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    rng | 1
                })
                .collect();
            let v = Integer::from_digits(&words, Order::LsfLe);
            if neg { -v } else { v }
        };

        let a = make_int(1024, 0x1111, false);
        let b = make_int(777, 0x2222, false);
        let c = make_int(1500, 0x3333, true);
        assert_eq!(flint_mul_integers(&a, &b), Integer::from(&a * &b));
        assert_eq!(flint_mul_integers(&b, &a), Integer::from(&b * &a));
        assert_eq!(flint_mul_integers(&a, &a), Integer::from(&a * &a));
        assert_eq!(flint_mul_integers(&a, &c), Integer::from(&a * &c));
        assert_eq!(flint_mul_integers(&c, &c), Integer::from(&c * &c));
        assert_eq!(flint_mul_integers(&a, &Integer::from(0)), Integer::from(0));
    }
}
