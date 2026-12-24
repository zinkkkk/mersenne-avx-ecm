//! Portable, native-width SIMD batched Stage 1 untwisted Edwards (`a = +1`) `w`-NAF evaluator
//! for general Mersenne prime exponents `M_p = 2^p - 1`.
//!
//! Architecture:
//! - Single portable `fearless_simd` implementation generic over `<S: Simd>`, compiled via
//!   `#[fearless_simd_macros::simd]` + `dispatch!` for every supported ISA with zero duplicated
//!   kernels:
//!   - AVX-512 (`f64x8`): 8 independent ECM curves per worker
//!   - AVX2+FMA (`f64x4`): 4 independent ECM curves per worker
//!   - AArch64 NEON / x86 SSE4.2 / SSE2 / WASM128 (`f64x2`): 2 independent ECM curves per worker
//! - Smooth, zero-spill real IBDWT length ladder `N = 2 * H` with `H = m * 2^a`, `m in {1, 3, 5}`
//!   and `2^a >= 4` (`N = 8 ..= 262_144`, using a smooth `{1, 3, 5}` radix set
//!   where every kernel fits inside 16 AVX2 YMM registers with zero stack spills).
//! - Flat, single-allocation 64-byte-aligned contiguous arenas for both `ExecState` (27 KiB
//!   L1d-resident at `M1619`) and the `w`-NAF `TableArena` (1 contiguous slab per worker instead
//!   of per-entry heap allocations), flat `&[ComplexV<S>]` spectra, interleaved pre-scaled
//!   `BinPair` tables, compile-time specialized `ODD_M in {1, 3, 5}` Good-Thomas PFA passes fused
//!   into `prepare_into` and `inverse_and_normalize`, zero-copy `ODD_M == 1` weighted forward and
//!   inverse+normalize fusion, and SIMD-native roundoff/carry checks.

use crate::config::{
    FactorResult, Point, TargetSpec, gcd_val, invert_mod_n, mod_pos, should_stop,
    verify_proper_divisor,
};
use crate::curve_e16::CurveE16;
use crate::stage1::cache::Stage1Plan;
use crate::stage1::{Stage1Options, Stage1Report};
use fearless_simd::{Level, Simd, dispatch, prelude::*};
use fearless_simd_macros::simd;
use rug::Integer;
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::LazyLock;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

/// Maximum real DWT length supported by the generalized SIMD Stage 1 engine (`N = 262,144`).
pub const MAX_SIMD_DWT_LEN: usize = 262_144;

/// Minimum Mersenne exponent eligible for SIMD Stage 1 batching.
pub const MIN_SIMD_EXPONENT: u64 = 13;

/// Maximum Mersenne exponent supported by the SIMD DWT ladder.
pub const MAX_SIMD_EXPONENT: u64 = 3_500_000;

#[inline]
fn lanes_of<S: Simd>(_: S) -> usize {
    S::f64s::LEN
}

/// Returns the native hardware `f64` SIMD lane count (`8` on AVX-512, `4` on AVX2, `2` on
/// NEON/SSE/WASM/fallback).
#[inline]
pub fn native_simd_lanes() -> usize {
    static LANES: LazyLock<usize> = LazyLock::new(|| {
        let level = Level::new();
        dispatch!(level, simd => lanes_of(simd))
    });
    *LANES
}

/// Human-readable backend descriptor and real DWT length for `(p, safety_margin, larger_fft)`.
pub fn simd_batch_fft_desc_and_len(
    p: u64,
    safety_margin: f32,
    larger_fft: i32,
) -> Option<(String, usize)> {
    let shape = select_simd_dwt_shape(p, safety_margin, larger_fft.max(0) as usize)?;
    let lanes = native_simd_lanes();
    let isa = native_simd_name();
    Some((format!("CurveBatch-M{p}-{}-{lanes}x({isa})", shape.n), shape.n))
}

/// Returns true iff the CPU has real hardware SIMD support (not pure scalar fallback).
#[inline]
pub fn has_hardware_simd() -> bool {
    !Level::new().is_fallback()
}

/// Short human-readable label for the active runtime `fearless_simd` backend.
pub fn native_simd_name() -> &'static str {
    static NAME: LazyLock<&'static str> = LazyLock::new(|| {
        let level = Level::new();
        if level.is_fallback() {
            return "Scalar";
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if level.as_avx512().is_some() {
                return "AVX-512";
            }
            if level.as_avx2().is_some() {
                return "AVX2+FMA";
            }
            if level.as_sse4_2().is_some() {
                return "SSE4.2";
            }
            if level.as_sse2().is_some() {
                return "SSE2";
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if level.as_neon().is_some() {
                return "NEON";
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if level.as_wasm_simd128().is_some() {
                return "WASM128";
            }
        }
        "SIMD"
    });
    *NAME
}

/// One smooth real DWT shape `N = 2 * odd_m * pow2_m`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimdDwtShape {
    pub n: usize,
    pub half: usize,
    pub odd_m: usize,
    pub pow2_m: usize,
}

/// Ordered catalog of all zero-spill smooth DWT lengths `N = 2 * m * 2^a` with `m in {1, 3, 5}`
/// and `2^a >= 4`, up to `MAX_SIMD_DWT_LEN`.
pub fn simd_dwt_ladder() -> &'static [SimdDwtShape] {
    static LADDER: LazyLock<Vec<SimdDwtShape>> = LazyLock::new(|| {
        let mut out = Vec::new();
        for &odd_m in &[1_usize, 3, 5] {
            let mut pow2_m = 4_usize;
            while let Some(half) = odd_m.checked_mul(pow2_m) {
                let n = half.saturating_mul(2);
                if n > MAX_SIMD_DWT_LEN {
                    break;
                }
                out.push(SimdDwtShape {
                    n,
                    half,
                    odd_m,
                    pow2_m,
                });
                pow2_m <<= 1;
            }
        }
        out.sort_by_key(|s| (s.n, s.odd_m));
        out.dedup_by_key(|s| s.n);
        out
    });
    &LADDER
}

#[inline]
fn balanced_cyclic_bound(p: usize, n: usize) -> u128 {
    let (mut g, mut rem) = (p, n);
    while rem != 0 {
        (g, rem) = (rem, g % rem);
    }
    let exp = 2 * p / n;
    let res = 2 * p % n;
    if exp < 2 {
        return (2 * n) as u128;
    }
    if res == 0 {
        ((2 * n - g) as u128) << (exp - 2)
    } else {
        ((n + res - g) as u128) << (exp - 1)
    }
}

#[inline]
fn simd_max_bits_per_word(n: usize, safety_margin: f32) -> f64 {
    let margin = f64::from(safety_margin.max(0.0));
    (22.55 - 0.30 * (n as f64).log2() - margin).clamp(13.5, 20.0)
}

#[inline]
fn shape_eligible(p: usize, n: usize, safety_margin: f32) -> bool {
    if p < MIN_SIMD_EXPONENT as usize || n < 8 || n > p || n > MAX_SIMD_DWT_LEN {
        return false;
    }
    let max_w = p.div_ceil(n);
    if max_w > 20 {
        return false;
    }
    let bpw = (p as f64) / (n as f64);
    if bpw > simd_max_bits_per_word(n, safety_margin) {
        return false;
    }
    let bound = balanced_cyclic_bound(p, n);
    bound < (1_u128 << 51)
}

/// Selects the smallest eligible smooth SIMD DWT shape for Mersenne exponent `p`,
/// optionally stepping `larger_fft_steps` slots higher up the ladder.
pub fn select_simd_dwt_shape(
    p: u64,
    safety_margin: f32,
    larger_fft_steps: usize,
) -> Option<SimdDwtShape> {
    if !(MIN_SIMD_EXPONENT..=MAX_SIMD_EXPONENT).contains(&p) {
        return None;
    }
    let p_usize = usize::try_from(p).ok()?;
    simd_dwt_ladder()
        .iter()
        .copied()
        .filter(|s| shape_eligible(p_usize, s.n, safety_margin))
        .nth(larger_fft_steps)
}

/// Returns `true` if `M_p` has an eligible smooth SIMD DWT plan.
#[inline]
pub fn supports_simd_mersenne(p: u64, safety_margin: f32, larger_fft: i32) -> bool {
    select_simd_dwt_shape(p, safety_margin, larger_fft.max(0) as usize).is_some()
}

/// Byte footprint of one spectral slot across all native SIMD lanes (for cache-aware `w`-NAF sizing).
pub fn simd_batch_slot_bytes(p: u64, safety_margin: f32, larger_fft: i32) -> Option<u64> {
    let shape = select_simd_dwt_shape(p, safety_margin, larger_fft.max(0) as usize)?;
    let lanes = native_simd_lanes() as u64;
    Some((shape.n as u64) * lanes * 8)
}

#[inline]
fn edge(i: usize, p: usize, n: usize) -> usize {
    (i * p).div_ceil(n)
}

fn dif_row_slot(k: usize, m: usize) -> usize {
    match m {
        4 | 8 | 16 => k,
        _ => {
            debug_assert!(m.is_power_of_two() && m >= 32);
            let q = m >> 2;
            (k & 3) * q + dif_row_slot(k >> 2, q)
        }
    }
}

#[inline]
fn frequency_slot(k: usize, odd_m: usize, pow2_m: usize) -> usize {
    (k % odd_m) * pow2_m + dif_row_slot(k % pow2_m, pow2_m)
}

// ================================================================================================
// 64-byte cache-line aligned contiguous slab buffer (zero padding overhead on 128-bit NEON/SSE)
// ================================================================================================

const CACHE_LINE_ALIGN: usize = 64;

struct AlignedBuf<T: Copy> {
    data: NonNull<T>,
    layout: Layout,
    len: usize,
}

unsafe impl<T: Copy + Send> Send for AlignedBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for AlignedBuf<T> {}

impl<T: Copy> AlignedBuf<T> {
    fn new_filled(len: usize, val: T) -> Self {
        let elem_size = std::mem::size_of::<T>();
        let align = CACHE_LINE_ALIGN.max(std::mem::align_of::<T>());
        if len == 0 || elem_size == 0 {
            return Self {
                data: NonNull::dangling(),
                layout: Layout::from_size_align(0, align).unwrap(),
                len,
            };
        }
        let total_bytes = len.checked_mul(elem_size).expect("AlignedBuf size overflow");
        let layout = Layout::from_size_align(total_bytes, align).expect("AlignedBuf layout");
        let ptr = unsafe { alloc_zeroed(layout) };
        let Some(raw) = NonNull::new(ptr) else {
            handle_alloc_error(layout);
        };
        let data = raw.cast::<T>();
        for i in 0..len {
            unsafe {
                data.as_ptr().add(i).write(val);
            }
        }
        Self { data, layout, len }
    }
}

impl<T: Copy> Deref for AlignedBuf<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.data.as_ptr(), self.len) }
    }
}

impl<T: Copy> DerefMut for AlignedBuf<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.data.as_ptr(), self.len) }
    }
}

impl<T: Copy> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        if self.layout.size() > 0 {
            unsafe {
                dealloc(self.data.as_ptr() as *mut u8, self.layout);
            }
        }
    }
}

// ================================================================================================
// Portable complex vector arithmetic and flat arena layouts generic over `<S: Simd>`
// ================================================================================================

/// Complex SIMD register holding `S::f64s::LEN` independent curves in split real/imaginary layout.
/// 32-byte alignment adds ZERO padding on NEON/SSE (32B), AVX2 (64B), and AVX-512 (128B) while
/// guaranteeing aligned stack spills (`vmovapd`) with zero 64-byte cache-line splits in `fft16`.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct ComplexV<S: Simd> {
    re: S::f64s,
    im: S::f64s,
}

#[inline(always)]
unsafe fn load_off<S: Simd>(base: *const ComplexV<S>, byte_off: usize) -> ComplexV<S> {
    unsafe { *((base as *const u8).add(byte_off) as *const ComplexV<S>) }
}

#[inline(always)]
unsafe fn store_off<S: Simd>(base: *mut ComplexV<S>, byte_off: usize, val: ComplexV<S>) {
    unsafe {
        *((base as *mut u8).add(byte_off) as *mut ComplexV<S>) = val;
    }
}

#[inline(always)]
unsafe fn load_f64s_off<S: Simd>(base: *const S::f64s, byte_off: usize) -> S::f64s {
    unsafe { *((base as *const u8).add(byte_off) as *const S::f64s) }
}

impl<S: Simd> ComplexV<S> {
    #[inline(always)]
    fn zero(simd: S) -> Self {
        let z = S::f64s::splat(simd, 0.0);
        Self { re: z, im: z }
    }

    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self {
            re: self.re + b.re,
            im: self.im + b.im,
        }
    }

    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Self {
            re: self.re - b.re,
            im: self.im - b.im,
        }
    }

    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        let ii = self.im * b.im;
        let ir = self.im * b.re;
        Self {
            re: self.re.mul_sub(b.re, ii),
            im: self.re.mul_add(b.im, ir),
        }
    }

    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        let r = self.re.mul_add(b.re, c.re);
        let i = self.re.mul_add(b.im, c.im);
        Self {
            re: (-self.im).mul_add(b.im, r),
            im: self.im.mul_add(b.re, i),
        }
    }

    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        let r = (-self.re).mul_add(b.re, c.re);
        let i = (-self.re).mul_add(b.im, c.im);
        Self {
            re: self.im.mul_add(b.im, r),
            im: (-self.im).mul_add(b.re, i),
        }
    }

    #[inline(always)]
    fn square(self) -> Self {
        Self {
            re: self.re.mul_sub(self.re, self.im * self.im),
            im: (self.re + self.re) * self.im,
        }
    }

    #[inline(always)]
    fn scale(self, s: S::f64s) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline(always)]
    fn mul_tw<const INVERSE: bool>(self, simd: S, tw: (f64, f64)) -> Self {
        let wr = S::f64s::splat(simd, tw.0);
        let wi = S::f64s::splat(simd, tw.1);
        if INVERSE {
            Self {
                re: self.re.mul_add(wr, self.im * wi),
                im: self.im.mul_sub(wr, self.re * wi),
            }
        } else {
            Self {
                re: self.re.mul_sub(wr, self.im * wi),
                im: self.re.mul_add(wi, self.im * wr),
            }
        }
    }

    #[inline(always)]
    fn fmadd_scalar(self, simd: S, tw_re: f64, tw_im: f64, c: Self) -> Self {
        let wr = S::f64s::splat(simd, tw_re);
        let wi = S::f64s::splat(simd, tw_im);
        let r = self.re.mul_add(wr, c.re);
        let i = self.re.mul_add(wi, c.im);
        Self {
            re: (-self.im).mul_add(wi, r),
            im: self.im.mul_add(wr, i),
        }
    }
}

/// Single-cache-line (64B, power-of-2) PFA radix-3 column tap: 3 byte offsets + 6 DWT weights.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct ColTap3 {
    offs: [u32; 3],
    _pad: u32,
    w: [(f64, f64); 3],
}

/// Contiguous PFA radix-5 column tap: 5 byte offsets + 10 DWT weights.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct ColTap5 {
    offs: [u32; 5],
    _pad: u32,
    w: [(f64, f64); 5],
}

/// Precomputed DWT & FFT plan for `(p, shape)` on native SIMD backend `S`.
struct DwtPlan<S: Simd> {
    shape: SimdDwtShape,
    base_w: usize,
    widths_flag: Vec<u8>,
    inv_bases: [S::f64s; 2],
    neg_bases: [S::f64s; 2],
    weights_col: Vec<(f64, f64)>,
    /// Pre-scaled byte offsets `idx * size_of::<ComplexV<S>>()` for PFA column gather/scatter.
    col_input_off: Vec<u32>,
    /// Packed 64-byte-aligned radix-3 column taps (`offs + weights` in 1 cache line per column).
    col_taps3: Vec<ColTap3>,
    /// Packed 64-byte-aligned radix-5 column taps (`offs + weights` sequentially per column).
    col_taps5: Vec<ColTap5>,
    norm_scales: Vec<f64>,
    norm_scales_x2: Vec<f64>,
    /// Interleaved `(inv_base, neg_base)` pairs matching `norm_scales` order (eliminates `movzbl` + indexed base loads).
    norm_inv_neg: Vec<(f64, f64)>,
    bnd_wide_off: [(u8, u8); 4],
    mid_idx: usize,
    /// Power-of-2 (8B) pre-scaled byte-offset pairs `(lo_off, hi_off)` for spectral folding.
    bin_offs: Vec<[u32; 2]>,
    /// Power-of-2 (16B) spectral folding twiddles `(-cos, -sin)` aligned with `bin_offs`.
    bin_tws: Vec<(f64, f64)>,
    tw_r4_32: [[(f64, f64); 3]; 8],
    tw_r4_stages: Vec<Vec<[(f64, f64); 3]>>,
}

impl<S: Simd> DwtPlan<S> {
    fn new(simd: S, p: usize, shape: SimdDwtShape) -> Self {
        let n = shape.n;
        let half = shape.half;
        let odd_m = shape.odd_m;
        let pow2_m = shape.pow2_m;
        debug_assert_eq!(half, odd_m * pow2_m);
        debug_assert!(half.is_multiple_of(4));

        let cv_bytes = std::mem::size_of::<ComplexV<S>>();
        let vec_bytes = std::mem::size_of::<S::f64s>() as u8;

        let base_w = p / n;
        let widths_flag: Vec<u8> = (0..n)
            .map(|i| {
                let w = edge(i + 1, p, n) - edge(i, p, n);
                debug_assert!(w == base_w || w == base_w + 1);
                (w - base_w) as u8
            })
            .collect();

        let b0 = (1_u64 << base_w) as f64;
        let b1 = (1_u64 << (base_w + 1)) as f64;
        let inv_bases = [S::f64s::splat(simd, 1.0 / b0), S::f64s::splat(simd, 1.0 / b1)];
        let neg_bases = [S::f64s::splat(simd, -b0), S::f64s::splat(simd, -b1)];

        let weights: Vec<f64> = (0..n)
            .map(|i| 2_f64.powf((edge(i, p, n) * n - i * p) as f64 / (n as f64)))
            .collect();
        let scales: Vec<f64> = weights
            .iter()
            .map(|&w| 1.0 / (4.0 * (half as f64) * w))
            .collect();
        let scales_x2: Vec<f64> = weights
            .iter()
            .map(|&w| 2.0 / (4.0 * (half as f64) * w))
            .collect();

        let mut weights_col = Vec::with_capacity(half);
        let mut col_input_off = if odd_m > 1 {
            Vec::with_capacity(half)
        } else {
            Vec::new()
        };
        let mut col_taps3 = if odd_m == 3 {
            Vec::with_capacity(pow2_m)
        } else {
            Vec::new()
        };
        let mut col_taps5 = if odd_m == 5 {
            Vec::with_capacity(pow2_m)
        } else {
            Vec::new()
        };
        if odd_m == 1 {
            for i in 0..half {
                weights_col.push((weights[2 * i], weights[2 * i + 1]));
            }
        } else {
            for col in 0..pow2_m {
                for row in 0..odd_m {
                    let idx = (pow2_m * row + odd_m * col) % half;
                    col_input_off.push((idx * cv_bytes) as u32);
                    weights_col.push((weights[2 * idx], weights[2 * idx + 1]));
                }
                if odd_m == 3 {
                    let base = col * 3;
                    col_taps3.push(ColTap3 {
                        offs: [
                            col_input_off[base],
                            col_input_off[base + 1],
                            col_input_off[base + 2],
                        ],
                        _pad: 0,
                        w: [weights_col[base], weights_col[base + 1], weights_col[base + 2]],
                    });
                } else if odd_m == 5 {
                    let base = col * 5;
                    col_taps5.push(ColTap5 {
                        offs: [
                            col_input_off[base],
                            col_input_off[base + 1],
                            col_input_off[base + 2],
                            col_input_off[base + 3],
                            col_input_off[base + 4],
                        ],
                        _pad: 0,
                        w: [
                            weights_col[base],
                            weights_col[base + 1],
                            weights_col[base + 2],
                            weights_col[base + 3],
                            weights_col[base + 4],
                        ],
                    });
                }
            }
        }

        let pairs_per_band = half / 4;
        let inv_b_scalar = [1.0 / b0, 1.0 / b1];
        let neg_b_scalar = [-b0, -b1];
        let mut norm_scales = Vec::with_capacity(n);
        let mut norm_scales_x2 = Vec::with_capacity(n);
        let mut norm_inv_neg = Vec::with_capacity(n);
        for pair in 0..pairs_per_band {
            for band in 0..4 {
                let i = pairs_per_band * band + pair;
                norm_scales.push(scales[2 * i]);
                norm_scales.push(scales[2 * i + 1]);
                norm_scales_x2.push(scales_x2[2 * i]);
                norm_scales_x2.push(scales_x2[2 * i + 1]);
                let f0 = widths_flag[2 * i] as usize;
                let f1 = widths_flag[2 * i + 1] as usize;
                norm_inv_neg.push((inv_b_scalar[f0], neg_b_scalar[f0]));
                norm_inv_neg.push((inv_b_scalar[f1], neg_b_scalar[f1]));
            }
        }
        let bnd_wide_off = std::array::from_fn(|band| {
            let i = ((band + 1) * pairs_per_band) % half;
            (widths_flag[2 * i] * vec_bytes, widths_flag[2 * i + 1] * vec_bytes)
        });

        let mid_idx = frequency_slot(half / 2, odd_m, pow2_m);
        let pair_count = half / 2 - 1;
        let mut raw_pairs: Vec<([u32; 2], (f64, f64))> = Vec::with_capacity(pair_count);
        for k in 1..(half / 2) {
            let lo = frequency_slot(k, odd_m, pow2_m);
            let hi = frequency_slot(half - k, odd_m, pow2_m);
            let angle = -std::f64::consts::TAU * (k as f64) / (half as f64);
            let (sin_a, cos_a) = angle.sin_cos();
            raw_pairs.push((
                [(lo * cv_bytes) as u32, (hi * cv_bytes) as u32],
                (-cos_a, -sin_a),
            ));
        }
        if half > 64 {
            raw_pairs.sort_unstable_by_key(|p| p.0[0]);
        }
        let bin_offs: Vec<[u32; 2]> = raw_pairs.iter().map(|p| p.0).collect();
        let bin_tws: Vec<(f64, f64)> = raw_pairs.iter().map(|p| p.1).collect();

        let tw_r4_32 = std::array::from_fn(|j| {
            let a1 = -std::f64::consts::TAU * (j as f64) / 32.0;
            let (s1, c1) = a1.sin_cos();
            let (s2, c2) = (2.0 * a1).sin_cos();
            let (s3, c3) = (3.0 * a1).sin_cos();
            [(c1, s1), (c2, s2), (c3, s3)]
        });
        let mut tw_r4_stages = Vec::new();
        let mut len = pow2_m;
        while len >= 64 {
            let q = len >> 2;
            let mut stage_tw = Vec::with_capacity(q);
            for j in 0..q {
                let a1 = -std::f64::consts::TAU * (j as f64) / (len as f64);
                let (s1, c1) = a1.sin_cos();
                let (s2, c2) = (2.0 * a1).sin_cos();
                let (s3, c3) = (3.0 * a1).sin_cos();
                stage_tw.push([(c1, s1), (c2, s2), (c3, s3)]);
            }
            tw_r4_stages.push(stage_tw);
            len >>= 2;
        }

        Self {
            shape,
            base_w,
            widths_flag,
            inv_bases,
            neg_bases,
            weights_col,
            col_input_off,
            col_taps3,
            col_taps5,
            norm_scales,
            norm_scales_x2,
            norm_inv_neg,
            bnd_wide_off,
            mid_idx,
            bin_offs,
            bin_tws,
            tw_r4_32,
            tw_r4_stages,
        }
    }

    fn import_into(
        &self,
        simd: S,
        values: &[&Integer],
        ring_mod: &Integer,
        dst: &mut [ComplexV<S>],
    ) {
        let lanes = S::f64s::LEN;
        debug_assert_eq!(values.len(), lanes);
        let n = self.shape.n;
        debug_assert_eq!(dst.len(), self.shape.half);
        let mut digits = vec![0_i64; lanes * n];
        for (lane, val) in values.iter().enumerate() {
            let mut v = mod_pos(val, ring_mod);
            let mut carry = 0_i64;
            let row = &mut digits[lane * n..(lane + 1) * n];
            for (d_slot, &wf) in row.iter_mut().zip(&self.widths_flag) {
                let width = self.base_w + (wf as usize);
                let base = 1_i64 << width;
                let mask = (base - 1) as u64;
                let low = v.to_u64_wrapping() & mask;
                v >>= width as u32;
                let total = (low as i64) + carry;
                carry = (total + base / 2) >> width;
                *d_slot = total - carry * base;
            }
            while carry != 0 {
                for (d_slot, &wf) in row.iter_mut().zip(&self.widths_flag) {
                    let width = self.base_w + (wf as usize);
                    let base = 1_i64 << width;
                    let total = *d_slot + carry;
                    carry = (total + base / 2) >> width;
                    *d_slot = total - carry * base;
                }
            }
        }
        let mut re_tmp = vec![0.0_f64; lanes];
        let mut im_tmp = vec![0.0_f64; lanes];
        for (pair, slot) in dst.iter_mut().enumerate() {
            for lane in 0..lanes {
                re_tmp[lane] = digits[lane * n + 2 * pair] as f64;
                im_tmp[lane] = digits[lane * n + 2 * pair + 1] as f64;
            }
            *slot = ComplexV {
                re: S::f64s::from_slice(simd, &re_tmp),
                im: S::f64s::from_slice(simd, &im_tmp),
            };
        }
    }

    fn export(&self, value: &[ComplexV<S>], ring_mod: &Integer) -> Vec<Integer> {
        let lanes = S::f64s::LEN;
        let mut out = Vec::with_capacity(lanes);
        for lane in 0..lanes {
            let mut acc = Integer::from(0);
            for (pair, blk) in value.iter().enumerate().rev() {
                let w_im = (self.base_w + self.widths_flag[2 * pair + 1] as usize) as u32;
                let w_re = (self.base_w + self.widths_flag[2 * pair] as usize) as u32;
                acc = (acc << w_im) + (blk.im.as_slice()[lane] as i64);
                acc = (acc << w_re) + (blk.re.as_slice()[lane] as i64);
            }
            out.push(mod_pos(&acc, ring_mod));
        }
        out
    }
}

/// Flat spectrum layout (`len == half`):
/// - `[0]` = `dc`
/// - `[1]` = `midpoint`
/// - `[2 + 2*slot]`, `[2 + 2*slot + 1]` = `(s, d)` folded pair for `slot in 0..pair_count`.
///
/// Single contiguous `TableArena` holding all `npts` precomputed odd-multiple entries in ONE
/// 64-byte-aligned heap slab (`entry_stride = 3 * half` `ComplexV<S>` per entry):
/// - `[0]` = `x_dc`, `[1]` = `y_dc`, `[2]` = `x_mid`, `[3]` = `y_mid`
/// - `[4 + 4*slot .. +4]` = `[x_s, x_d, y_s, y_d]` interleaved for sequential streaming in `combine_madd_eh`
/// - `[2 * half .. 3 * half]` = flat `c` spectrum `[c_dc, c_mid, c_s0, c_d0, ...]`
struct TableArena<S: Simd> {
    data: AlignedBuf<ComplexV<S>>,
    entry_stride: usize,
}

impl<S: Simd> TableArena<S> {
    fn new(simd: S, npts: usize, half: usize) -> Self {
        let entry_stride = 3 * half;
        Self {
            data: AlignedBuf::new_filled(npts * entry_stride, ComplexV::zero(simd)),
            entry_stride,
        }
    }

    #[inline(always)]
    fn write_entry(
        &mut self,
        idx: usize,
        half: usize,
        sx: &[ComplexV<S>],
        sy: &[ComplexV<S>],
        sc: &[ComplexV<S>],
    ) {
        let pair_count = half / 2 - 1;
        let dst = &mut self.data[idx * self.entry_stride..(idx + 1) * self.entry_stride];
        dst[0] = sx[0]; // x_dc
        dst[1] = sy[0]; // y_dc
        dst[2] = sx[1]; // x_mid
        dst[3] = sy[1]; // y_mid
        for slot in 0..pair_count {
            let s_off = 2 + 2 * slot;
            let d_off = 4 + 4 * slot;
            dst[d_off] = sx[s_off];
            dst[d_off + 1] = sx[s_off + 1];
            dst[d_off + 2] = sy[s_off];
            dst[d_off + 3] = sy[s_off + 1];
        }
        dst[2 * half..3 * half].copy_from_slice(sc);
    }

    #[inline(always)]
    unsafe fn entry_unchecked(&self, idx: usize) -> &[ComplexV<S>] {
        let base = idx * self.entry_stride;
        unsafe { self.data.get_unchecked(base..base + self.entry_stride) }
    }
}

/// Single contiguous 64-byte-aligned execution arena (`28 KiB` at `M1619`, 100% L1d-resident):
/// Slot map (`0..9`):
/// `0 = rx`, `1 = ry`, `2 = rz`, `3 = rt`, `4 = spec0`, `5 = spec1`, `6 = spec2`, `7 = spec3`, `8 = tmp`.
struct ExecState<S: Simd> {
    arena: AlignedBuf<ComplexV<S>>,
    half: usize,
    stride: usize,
    max_roundoff: S::f64s,
}

impl<S: Simd> ExecState<S> {
    const RX: usize = 0;
    const RY: usize = 1;
    const RZ: usize = 2;
    const RT: usize = 3;
    const SPEC0: usize = 4;
    const SPEC1: usize = 5;
    const SPEC2: usize = 6;
    const SPEC3: usize = 7;
    const TMP: usize = 8;

    fn new(simd: S, half: usize) -> Self {
        // Add +1 ComplexV anti-aliasing pad whenever `half * sizeof(ComplexV)` is a 1 KiB multiple
        // (e.g. M1619's 3072B = 3 KiB where RX=0, SPEC0=12 KiB, TMP=24 KiB would otherwise all
        // alias at offset 0 mod 4 KiB on Zen 3 STLF, and power-of-2 shapes N >= 128).
        let byte_len = half * std::mem::size_of::<ComplexV<S>>();
        let stride = if byte_len >= 1024 && byte_len.is_multiple_of(1024) {
            half + 1
        } else {
            half
        };
        Self {
            arena: AlignedBuf::new_filled(9 * stride, ComplexV::zero(simd)),
            half,
            stride,
            max_roundoff: S::f64s::splat(simd, 0.0),
        }
    }

    #[inline(always)]
    fn slot_ptr(&self, idx: usize) -> *const ComplexV<S> {
        unsafe { self.arena.as_ptr().add(idx * self.stride) }
    }

    #[inline(always)]
    fn slot_mut_ptr(&mut self, idx: usize) -> *mut ComplexV<S> {
        unsafe { self.arena.as_mut_ptr().add(idx * self.stride) }
    }

    #[inline(always)]
    fn slot(&self, idx: usize) -> &[ComplexV<S>] {
        let off = idx * self.stride;
        &self.arena[off..off + self.half]
    }

    #[inline(always)]
    fn slot_mut(&mut self, idx: usize) -> &mut [ComplexV<S>] {
        let off = idx * self.stride;
        &mut self.arena[off..off + self.half]
    }
}

enum ExecResult {
    Ok { dbls: u64, madds: u64 },
    Interrupted,
    Roundoff(usize, &'static str, f64),
    SetupNonUnit,
}

// ================================================================================================
// Portable SIMD Butterflies & Zero-Spill FFT Kernels (single source for AVX-512/AVX2/NEON/SSE/WASM)
// ================================================================================================

const C1_16: f64 = 0.9238795325112867; // cos(pi/8)
const S1_16: f64 = 0.3826834323650898; // sin(pi/8)
const SQRT1_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const SQRT3_2: f64 = 0.8660254037844386; // sqrt(3)/2

// Radix-5 Winograd constants:
const R5_C1: f64 = -0.25;
const R5_C2: f64 = 0.5590169943749475; // sqrt(5)/4
const R5_S1: f64 = 0.9510565162951535; // sin(2pi/5)
const R5_S2: f64 = 0.5877852522924731; // sin(4pi/5)

#[inline(always)]
fn real_product<S: Simd>(x: ComplexV<S>, y: ComplexV<S>, four: S::f64s) -> ComplexV<S> {
    ComplexV {
        re: x.re.mul_add(y.re, x.im * y.im) * four,
        im: x.re.mul_add(y.im, x.im * y.re) * four,
    }
}

#[inline(always)]
fn emit_folded<S: Simd>(f: ComplexV<S>, h: ComplexV<S>) -> (ComplexV<S>, ComplexV<S>) {
    (
        f.add(h),
        ComplexV {
            re: f.re - h.re,
            im: h.im - f.im,
        },
    )
}

#[inline(always)]
fn radix3<S: Simd, const INVERSE: bool>(
    x0: ComplexV<S>,
    x1: ComplexV<S>,
    x2: ComplexV<S>,
    neg_half: S::f64s,
    s3_2: S::f64s,
) -> [ComplexV<S>; 3] {
    let sum = x1.add(x2);
    let diff = x1.sub(x2).scale(s3_2);
    let mid = ComplexV::<S> {
        re: sum.re.mul_add(neg_half, x0.re),
        im: sum.im.mul_add(neg_half, x0.im),
    };
    let y0 = x0.add(sum);
    let (y1, y2) = if INVERSE {
        (
            ComplexV {
                re: mid.re - diff.im,
                im: mid.im + diff.re,
            },
            ComplexV {
                re: mid.re + diff.im,
                im: mid.im - diff.re,
            },
        )
    } else {
        (
            ComplexV {
                re: mid.re + diff.im,
                im: mid.im - diff.re,
            },
            ComplexV {
                re: mid.re - diff.im,
                im: mid.im + diff.re,
            },
        )
    };
    [y0, y1, y2]
}

#[inline(always)]
fn radix4<S: Simd, const INVERSE: bool>(
    x0: ComplexV<S>,
    x1: ComplexV<S>,
    x2: ComplexV<S>,
    x3: ComplexV<S>,
) -> [ComplexV<S>; 4] {
    let e_sum = x0.add(x2);
    let e_diff = x0.sub(x2);
    let o_sum = x1.add(x3);
    let o_diff = x1.sub(x3);
    let y0 = e_sum.add(o_sum);
    let y2 = e_sum.sub(o_sum);
    let (y1, y3) = if INVERSE {
        (
            ComplexV {
                re: e_diff.re - o_diff.im,
                im: e_diff.im + o_diff.re,
            },
            ComplexV {
                re: e_diff.re + o_diff.im,
                im: e_diff.im - o_diff.re,
            },
        )
    } else {
        (
            ComplexV {
                re: e_diff.re + o_diff.im,
                im: e_diff.im - o_diff.re,
            },
            ComplexV {
                re: e_diff.re - o_diff.im,
                im: e_diff.im + o_diff.re,
            },
        )
    };
    [y0, y1, y2, y3]
}

#[inline(always)]
fn radix4_neg3<S: Simd, const INVERSE: bool>(
    x0: ComplexV<S>,
    x1: ComplexV<S>,
    x2: ComplexV<S>,
    neg_x3: ComplexV<S>,
) -> [ComplexV<S>; 4] {
    let e_sum = x0.add(x2);
    let e_diff = x0.sub(x2);
    let o_sum = x1.sub(neg_x3);
    let o_diff = x1.add(neg_x3);
    let y0 = e_sum.add(o_sum);
    let y2 = e_sum.sub(o_sum);
    let (y1, y3) = if INVERSE {
        (
            ComplexV {
                re: e_diff.re - o_diff.im,
                im: e_diff.im + o_diff.re,
            },
            ComplexV {
                re: e_diff.re + o_diff.im,
                im: e_diff.im - o_diff.re,
            },
        )
    } else {
        (
            ComplexV {
                re: e_diff.re + o_diff.im,
                im: e_diff.im - o_diff.re,
            },
            ComplexV {
                re: e_diff.re - o_diff.im,
                im: e_diff.im + o_diff.re,
            },
        )
    };
    [y0, y1, y2, y3]
}

#[inline(always)]
fn radix5<S: Simd, const INVERSE: bool>(simd: S, x: [ComplexV<S>; 5]) -> [ComplexV<S>; 5] {
    let t1 = x[1].add(x[4]);
    let t2 = x[2].add(x[3]);
    let t3 = x[1].sub(x[4]);
    let t4 = x[2].sub(x[3]);
    let t5 = t1.add(t2);
    let y0 = x[0].add(t5);

    let c1 = S::f64s::splat(simd, R5_C1);
    let c2 = S::f64s::splat(simd, R5_C2);
    let s1 = S::f64s::splat(simd, R5_S1);
    let s2 = S::f64s::splat(simd, R5_S2);

    let m1 = ComplexV::<S> {
        re: t5.re.mul_add(c1, x[0].re),
        im: t5.im.mul_add(c1, x[0].im),
    };
    let m2 = t1.sub(t2).scale(c2);
    let r1 = m1.add(m2);
    let r2 = m1.sub(m2);

    let u1 = ComplexV::<S> {
        re: t3.re.mul_add(s1, t4.re * s2),
        im: t3.im.mul_add(s1, t4.im * s2),
    };
    let u2 = ComplexV::<S> {
        re: t3.re.mul_sub(s2, t4.re * s1),
        im: t3.im.mul_sub(s2, t4.im * s1),
    };

    let (y1, y4, y2, y3) = if INVERSE {
        (
            ComplexV {
                re: r1.re - u1.im,
                im: r1.im + u1.re,
            },
            ComplexV {
                re: r1.re + u1.im,
                im: r1.im - u1.re,
            },
            ComplexV {
                re: r2.re - u2.im,
                im: r2.im + u2.re,
            },
            ComplexV {
                re: r2.re + u2.im,
                im: r2.im - u2.re,
            },
        )
    } else {
        (
            ComplexV {
                re: r1.re + u1.im,
                im: r1.im - u1.re,
            },
            ComplexV {
                re: r1.re - u1.im,
                im: r1.im + u1.re,
            },
            ComplexV {
                re: r2.re + u2.im,
                im: r2.im - u2.re,
            },
            ComplexV {
                re: r2.re - u2.im,
                im: r2.im + u2.re,
            },
        )
    };
    [y0, y1, y2, y3, y4]
}

#[inline(always)]
fn rot1<S: Simd, const INVERSE: bool>(
    v: ComplexV<S>,
    c1: S::f64s,
    s1: S::f64s,
) -> ComplexV<S> {
    if INVERSE {
        ComplexV {
            re: v.re.mul_sub(c1, v.im * s1),
            im: v.im.mul_add(c1, v.re * s1),
        }
    } else {
        ComplexV {
            re: v.re.mul_add(c1, v.im * s1),
            im: v.im.mul_sub(c1, v.re * s1),
        }
    }
}

#[inline(always)]
fn rot2<S: Simd, const INVERSE: bool>(v: ComplexV<S>, s2: S::f64s) -> ComplexV<S> {
    if INVERSE {
        ComplexV {
            re: (v.re - v.im) * s2,
            im: (v.re + v.im) * s2,
        }
    } else {
        ComplexV {
            re: (v.re + v.im) * s2,
            im: (v.im - v.re) * s2,
        }
    }
}

#[inline(always)]
fn rot3<S: Simd, const INVERSE: bool>(
    v: ComplexV<S>,
    c1: S::f64s,
    s1: S::f64s,
) -> ComplexV<S> {
    if INVERSE {
        ComplexV {
            re: v.re.mul_sub(s1, v.im * c1),
            im: v.im.mul_add(s1, v.re * c1),
        }
    } else {
        ComplexV {
            re: v.re.mul_add(s1, v.im * c1),
            im: v.im.mul_sub(s1, v.re * c1),
        }
    }
}

#[inline(always)]
fn rot6<S: Simd, const INVERSE: bool>(
    v: ComplexV<S>,
    s2: S::f64s,
    neg_s2: S::f64s,
) -> ComplexV<S> {
    if INVERSE {
        ComplexV {
            re: (v.re + v.im) * neg_s2,
            im: (v.re - v.im) * s2,
        }
    } else {
        ComplexV {
            re: (v.re - v.im) * neg_s2,
            im: (v.re + v.im) * neg_s2,
        }
    }
}

#[inline(always)]
fn fft4<S: Simd, const INVERSE: bool>(row: &mut [ComplexV<S>]) {
    unsafe {
        let [y0, y1, y2, y3] = radix4::<S, INVERSE>(
            *row.get_unchecked(0),
            *row.get_unchecked(1),
            *row.get_unchecked(2),
            *row.get_unchecked(3),
        );
        *row.get_unchecked_mut(0) = y0;
        *row.get_unchecked_mut(1) = y1;
        *row.get_unchecked_mut(2) = y2;
        *row.get_unchecked_mut(3) = y3;
    }
}

#[inline(always)]
fn fft8<S: Simd, const INVERSE: bool>(simd: S, row: &mut [ComplexV<S>]) {
    let s2 = S::f64s::splat(simd, SQRT1_2);
    let neg_s2 = S::f64s::splat(simd, -SQRT1_2);
    unsafe {
        let e = radix4::<S, INVERSE>(
            *row.get_unchecked(0),
            *row.get_unchecked(2),
            *row.get_unchecked(4),
            *row.get_unchecked(6),
        );
        let o = radix4::<S, INVERSE>(
            *row.get_unchecked(1),
            *row.get_unchecked(3),
            *row.get_unchecked(5),
            *row.get_unchecked(7),
        );
        let o1 = rot2::<S, INVERSE>(o[1], s2);
        let o3 = rot6::<S, INVERSE>(o[3], s2, neg_s2);
        *row.get_unchecked_mut(0) = e[0].add(o[0]);
        *row.get_unchecked_mut(4) = e[0].sub(o[0]);
        *row.get_unchecked_mut(1) = e[1].add(o1);
        *row.get_unchecked_mut(5) = e[1].sub(o1);
        if INVERSE {
            *row.get_unchecked_mut(2) = ComplexV {
                re: e[2].re - o[2].im,
                im: e[2].im + o[2].re,
            };
            *row.get_unchecked_mut(6) = ComplexV {
                re: e[2].re + o[2].im,
                im: e[2].im - o[2].re,
            };
        } else {
            *row.get_unchecked_mut(2) = ComplexV {
                re: e[2].re + o[2].im,
                im: e[2].im - o[2].re,
            };
            *row.get_unchecked_mut(6) = ComplexV {
                re: e[2].re - o[2].im,
                im: e[2].im + o[2].re,
            };
        }
        *row.get_unchecked_mut(3) = e[3].add(o3);
        *row.get_unchecked_mut(7) = e[3].sub(o3);
    }
}

#[repr(C, align(64))]
struct ForceAlign64(u8);

/// Two-pass natural-order length-16 complex FFT with guaranteed 64-byte stack alignment
/// (`vmovapd`, zero `vmovupd` cache-line splits regardless of caller `%rsp`), while still
/// allowing LLVM to keep hot Pass-1 outputs in SIMD registers across Pass 2.
#[inline(never)]
#[simd]
fn fft16<S: Simd, const INVERSE: bool>(simd: S, row: &mut [ComplexV<S>; 16]) {
    // 1-byte 64B-aligned stack anchor forces LLVM to emit `and $-64, %rsp` in the prologue,
    // guaranteeing every register-allocator spill in this function is 32B/64B-aligned (zero
    // Zen 3 STLF / cache-line-split penalties) without forcing `tmp` out of SSA registers.
    let align_anchor = ForceAlign64(0);
    std::hint::black_box(&align_anchor);
    let mut tmp = [ComplexV::zero(simd); 16];

    unsafe {
        for j in 0..4 {
            let [y0, y1, y2, y3] = radix4::<S, INVERSE>(
                *row.get_unchecked(j),
                *row.get_unchecked(j + 4),
                *row.get_unchecked(j + 8),
                *row.get_unchecked(j + 12),
            );
            *tmp.get_unchecked_mut(j) = y0;
            *tmp.get_unchecked_mut(4 + j) = y1;
            *tmp.get_unchecked_mut(8 + j) = y2;
            *tmp.get_unchecked_mut(12 + j) = y3;
        }

        let c1 = S::f64s::splat(simd, C1_16);
        let s1 = S::f64s::splat(simd, S1_16);
        let s2 = S::f64s::splat(simd, SQRT1_2);
        let neg_s2 = S::f64s::splat(simd, -SQRT1_2);

        {
            let [y0, y1, y2, y3] = radix4::<S, INVERSE>(
                *tmp.get_unchecked(0),
                *tmp.get_unchecked(1),
                *tmp.get_unchecked(2),
                *tmp.get_unchecked(3),
            );
            *row.get_unchecked_mut(0) = y0;
            *row.get_unchecked_mut(4) = y1;
            *row.get_unchecked_mut(8) = y2;
            *row.get_unchecked_mut(12) = y3;
        }

        {
            let a = *tmp.get_unchecked(4);
            let b = rot1::<S, INVERSE>(*tmp.get_unchecked(5), c1, s1);
            let c = rot2::<S, INVERSE>(*tmp.get_unchecked(6), s2);
            let d = rot3::<S, INVERSE>(*tmp.get_unchecked(7), c1, s1);
            let [y0, y1, y2, y3] = radix4::<S, INVERSE>(a, b, c, d);
            *row.get_unchecked_mut(1) = y0;
            *row.get_unchecked_mut(5) = y1;
            *row.get_unchecked_mut(9) = y2;
            *row.get_unchecked_mut(13) = y3;
        }

        {
            let a = *tmp.get_unchecked(8);
            let b = rot2::<S, INVERSE>(*tmp.get_unchecked(9), s2);
            let c_raw = *tmp.get_unchecked(10);
            let d = rot6::<S, INVERSE>(*tmp.get_unchecked(11), s2, neg_s2);
            let (e_sum, e_diff): (ComplexV<S>, ComplexV<S>) = if INVERSE {
                (
                    ComplexV {
                        re: a.re - c_raw.im,
                        im: a.im + c_raw.re,
                    },
                    ComplexV {
                        re: a.re + c_raw.im,
                        im: a.im - c_raw.re,
                    },
                )
            } else {
                (
                    ComplexV {
                        re: a.re + c_raw.im,
                        im: a.im - c_raw.re,
                    },
                    ComplexV {
                        re: a.re - c_raw.im,
                        im: a.im + c_raw.re,
                    },
                )
            };
            let o_sum = b.add(d);
            let o_diff = b.sub(d);
            let y0 = e_sum.add(o_sum);
            let y2 = e_sum.sub(o_sum);
            let (y1, y3) = if INVERSE {
                (
                    ComplexV {
                        re: e_diff.re - o_diff.im,
                        im: e_diff.im + o_diff.re,
                    },
                    ComplexV {
                        re: e_diff.re + o_diff.im,
                        im: e_diff.im - o_diff.re,
                    },
                )
            } else {
                (
                    ComplexV {
                        re: e_diff.re + o_diff.im,
                        im: e_diff.im - o_diff.re,
                    },
                    ComplexV {
                        re: e_diff.re - o_diff.im,
                        im: e_diff.im + o_diff.re,
                    },
                )
            };
            *row.get_unchecked_mut(2) = y0;
            *row.get_unchecked_mut(6) = y1;
            *row.get_unchecked_mut(10) = y2;
            *row.get_unchecked_mut(14) = y3;
        }

        {
            let a = *tmp.get_unchecked(12);
            let b = rot3::<S, INVERSE>(*tmp.get_unchecked(13), c1, s1);
            let c = rot6::<S, INVERSE>(*tmp.get_unchecked(14), s2, neg_s2);
            let d = rot1::<S, INVERSE>(*tmp.get_unchecked(15), c1, s1);
            let [y0, y1, y2, y3] = radix4_neg3::<S, INVERSE>(a, b, c, d);
            *row.get_unchecked_mut(3) = y0;
            *row.get_unchecked_mut(7) = y1;
            *row.get_unchecked_mut(11) = y2;
            *row.get_unchecked_mut(15) = y3;
        }
    }
}

/// Zero-spill radix-4 + 4x `fft8` length-32 complex FFT (no `fft16` calls or stack spills).
#[inline(never)]
#[simd]
fn fft32<S: Simd, const INVERSE: bool>(
    simd: S,
    row: &mut [ComplexV<S>],
    tw32: &[[(f64, f64); 3]; 8],
) {
    debug_assert_eq!(row.len(), 32);
    unsafe {
        if INVERSE {
            fft8::<S, true>(simd, row.get_unchecked_mut(0..8));
            fft8::<S, true>(simd, row.get_unchecked_mut(8..16));
            fft8::<S, true>(simd, row.get_unchecked_mut(16..24));
            fft8::<S, true>(simd, row.get_unchecked_mut(24..32));
            // j = 0: twiddles are all (1, 0)
            {
                let [y0, y1, y2, y3] = radix4::<S, true>(
                    *row.get_unchecked(0),
                    *row.get_unchecked(8),
                    *row.get_unchecked(16),
                    *row.get_unchecked(24),
                );
                *row.get_unchecked_mut(0) = y0;
                *row.get_unchecked_mut(8) = y1;
                *row.get_unchecked_mut(16) = y2;
                *row.get_unchecked_mut(24) = y3;
            }
            for j in 1..8 {
                let tw = *tw32.get_unchecked(j);
                let a0 = *row.get_unchecked(j);
                let a1 = row.get_unchecked(j + 8).mul_tw::<true>(simd, tw[0]);
                let a2 = row.get_unchecked(j + 16).mul_tw::<true>(simd, tw[1]);
                let a3 = row.get_unchecked(j + 24).mul_tw::<true>(simd, tw[2]);
                let [y0, y1, y2, y3] = radix4::<S, true>(a0, a1, a2, a3);
                *row.get_unchecked_mut(j) = y0;
                *row.get_unchecked_mut(j + 8) = y1;
                *row.get_unchecked_mut(j + 16) = y2;
                *row.get_unchecked_mut(j + 24) = y3;
            }
        } else {
            // j = 0: twiddles are all (1, 0)
            {
                let [y0, y1, y2, y3] = radix4::<S, false>(
                    *row.get_unchecked(0),
                    *row.get_unchecked(8),
                    *row.get_unchecked(16),
                    *row.get_unchecked(24),
                );
                *row.get_unchecked_mut(0) = y0;
                *row.get_unchecked_mut(8) = y1;
                *row.get_unchecked_mut(16) = y2;
                *row.get_unchecked_mut(24) = y3;
            }
            for j in 1..8 {
                let tw = *tw32.get_unchecked(j);
                let [y0, y1, y2, y3] = radix4::<S, false>(
                    *row.get_unchecked(j),
                    *row.get_unchecked(j + 8),
                    *row.get_unchecked(j + 16),
                    *row.get_unchecked(j + 24),
                );
                *row.get_unchecked_mut(j) = y0;
                *row.get_unchecked_mut(j + 8) = y1.mul_tw::<false>(simd, tw[0]);
                *row.get_unchecked_mut(j + 16) = y2.mul_tw::<false>(simd, tw[1]);
                *row.get_unchecked_mut(j + 24) = y3.mul_tw::<false>(simd, tw[2]);
            }
            fft8::<S, false>(simd, row.get_unchecked_mut(0..8));
            fft8::<S, false>(simd, row.get_unchecked_mut(8..16));
            fft8::<S, false>(simd, row.get_unchecked_mut(16..24));
            fft8::<S, false>(simd, row.get_unchecked_mut(24..32));
        }
    }
}

#[inline(always)]
fn radix4_stage_inline<S: Simd, const INVERSE: bool>(
    simd: S,
    row: &mut [ComplexV<S>],
    stage_tw: &[[(f64, f64); 3]],
) {
    let q = stage_tw.len();
    debug_assert_eq!(row.len(), 4 * q);
    unsafe {
        if INVERSE {
            for j in 0..q {
                let tw = *stage_tw.get_unchecked(j);
                let a0 = *row.get_unchecked(j);
                let a1 = row.get_unchecked(j + q).mul_tw::<true>(simd, tw[0]);
                let a2 = row.get_unchecked(j + 2 * q).mul_tw::<true>(simd, tw[1]);
                let a3 = row.get_unchecked(j + 3 * q).mul_tw::<true>(simd, tw[2]);
                let [y0, y1, y2, y3] = radix4::<S, true>(a0, a1, a2, a3);
                *row.get_unchecked_mut(j) = y0;
                *row.get_unchecked_mut(j + q) = y1;
                *row.get_unchecked_mut(j + 2 * q) = y2;
                *row.get_unchecked_mut(j + 3 * q) = y3;
            }
        } else {
            for j in 0..q {
                let tw = *stage_tw.get_unchecked(j);
                let [y0, y1, y2, y3] = radix4::<S, false>(
                    *row.get_unchecked(j),
                    *row.get_unchecked(j + q),
                    *row.get_unchecked(j + 2 * q),
                    *row.get_unchecked(j + 3 * q),
                );
                *row.get_unchecked_mut(j) = y0;
                *row.get_unchecked_mut(j + q) = y1.mul_tw::<false>(simd, tw[0]);
                *row.get_unchecked_mut(j + 2 * q) = y2.mul_tw::<false>(simd, tw[1]);
                *row.get_unchecked_mut(j + 3 * q) = y3.mul_tw::<false>(simd, tw[2]);
            }
        }
    }
}

#[inline(never)]
#[simd]
fn fft_pow2_rec<S: Simd, const INVERSE: bool>(
    simd: S,
    row: &mut [ComplexV<S>],
    stage_idx: usize,
    plan: &DwtPlan<S>,
) {
    let len = row.len();
    match len {
        4 => fft4::<S, INVERSE>(row),
        8 => fft8::<S, INVERSE>(simd, row),
        16 => {
            let row16 = unsafe { &mut *(row.as_mut_ptr() as *mut [ComplexV<S>; 16]) };
            fft16::<S, INVERSE>(simd, row16);
        }
        32 => fft32::<S, INVERSE>(simd, row, &plan.tw_r4_32),
        64 => {
            let tw = &plan.tw_r4_stages[stage_idx];
            if !INVERSE {
                radix4_stage_inline::<S, false>(simd, row, tw);
            }
            for sub in row.as_chunks_mut::<16>().0 {
                fft16::<S, INVERSE>(simd, sub);
            }
            if INVERSE {
                radix4_stage_inline::<S, true>(simd, row, tw);
            }
        }
        128 => {
            let tw = &plan.tw_r4_stages[stage_idx];
            if !INVERSE {
                radix4_stage_inline::<S, false>(simd, row, tw);
            }
            for sub in row.as_chunks_mut::<32>().0 {
                fft32::<S, INVERSE>(simd, sub, &plan.tw_r4_32);
            }
            if INVERSE {
                radix4_stage_inline::<S, true>(simd, row, tw);
            }
        }
        _ => {
            let q = len >> 2;
            let tw = &plan.tw_r4_stages[stage_idx];
            if !INVERSE {
                radix4_stage_inline::<S, false>(simd, row, tw);
            }
            for sub in row.chunks_exact_mut(q) {
                fft_pow2_rec::<S, INVERSE>(simd, sub, stage_idx + 1, plan);
            }
            if INVERSE {
                radix4_stage_inline::<S, true>(simd, row, tw);
            }
        }
    }
}

// ================================================================================================
// Inline Good-Thomas PFA odd-radix passes (specialized over ODD_M in {1, 3, 5})
// ================================================================================================

#[inline(always)]
fn weighted_radix4_forward<S: Simd>(
    simd: S,
    input: &[ComplexV<S>],
    weights: &[(f64, f64)],
    stage_tw: &[[(f64, f64); 3]],
    spectrum: &mut [ComplexV<S>],
) {
    let q = stage_tw.len();
    debug_assert_eq!(spectrum.len(), 4 * q);
    unsafe {
        for j in 0..q {
            let tw = *stage_tw.get_unchecked(j);
            let d0 = *input.get_unchecked(j);
            let w0 = *weights.get_unchecked(j);
            let x0 = ComplexV {
                re: d0.re * S::f64s::splat(simd, w0.0),
                im: d0.im * S::f64s::splat(simd, w0.1),
            };
            let d1 = *input.get_unchecked(j + q);
            let w1 = *weights.get_unchecked(j + q);
            let x1 = ComplexV {
                re: d1.re * S::f64s::splat(simd, w1.0),
                im: d1.im * S::f64s::splat(simd, w1.1),
            };
            let d2 = *input.get_unchecked(j + 2 * q);
            let w2 = *weights.get_unchecked(j + 2 * q);
            let x2 = ComplexV {
                re: d2.re * S::f64s::splat(simd, w2.0),
                im: d2.im * S::f64s::splat(simd, w2.1),
            };
            let d3 = *input.get_unchecked(j + 3 * q);
            let w3 = *weights.get_unchecked(j + 3 * q);
            let x3 = ComplexV {
                re: d3.re * S::f64s::splat(simd, w3.0),
                im: d3.im * S::f64s::splat(simd, w3.1),
            };
            let [y0, y1, y2, y3] = radix4::<S, false>(x0, x1, x2, x3);
            *spectrum.get_unchecked_mut(j) = y0;
            *spectrum.get_unchecked_mut(j + q) = y1.mul_tw::<false>(simd, tw[0]);
            *spectrum.get_unchecked_mut(j + 2 * q) = y2.mul_tw::<false>(simd, tw[1]);
            *spectrum.get_unchecked_mut(j + 3 * q) = y3.mul_tw::<false>(simd, tw[2]);
        }
    }
}

#[inline(always)]
unsafe fn forward_inline<S: Simd, const ODD_M: usize>(
    simd: S,
    plan: &DwtPlan<S>,
    in_ptr: *const ComplexV<S>,
    sp: *mut ComplexV<S>,
) {
    let pow2_m = plan.shape.pow2_m;
    unsafe {
        if ODD_M == 1 {
            let input = std::slice::from_raw_parts(in_ptr, pow2_m);
            let spectrum = std::slice::from_raw_parts_mut(sp, pow2_m);
            match pow2_m {
                4 => {
                    let mut x = [ComplexV::zero(simd); 4];
                    for (i, slot) in x.iter_mut().enumerate() {
                        let d = *input.get_unchecked(i);
                        let w = *plan.weights_col.get_unchecked(i);
                        *slot = ComplexV {
                            re: d.re * S::f64s::splat(simd, w.0),
                            im: d.im * S::f64s::splat(simd, w.1),
                        };
                    }
                    let [y0, y1, y2, y3] = radix4::<S, false>(x[0], x[1], x[2], x[3]);
                    *spectrum.get_unchecked_mut(0) = y0;
                    *spectrum.get_unchecked_mut(1) = y1;
                    *spectrum.get_unchecked_mut(2) = y2;
                    *spectrum.get_unchecked_mut(3) = y3;
                }
                8 => {
                    for i in 0..8 {
                        let d = *input.get_unchecked(i);
                        let w = *plan.weights_col.get_unchecked(i);
                        *spectrum.get_unchecked_mut(i) = ComplexV {
                            re: d.re * S::f64s::splat(simd, w.0),
                            im: d.im * S::f64s::splat(simd, w.1),
                        };
                    }
                    fft8::<S, false>(simd, spectrum);
                }
                16 => {
                    for i in 0..16 {
                        let d = *input.get_unchecked(i);
                        let w = *plan.weights_col.get_unchecked(i);
                        *spectrum.get_unchecked_mut(i) = ComplexV {
                            re: d.re * S::f64s::splat(simd, w.0),
                            im: d.im * S::f64s::splat(simd, w.1),
                        };
                    }
                    let s16 = &mut *(sp as *mut [ComplexV<S>; 16]);
                    fft16::<S, false>(simd, s16);
                }
                32 => {
                    weighted_radix4_forward(
                        simd,
                        input,
                        &plan.weights_col,
                        &plan.tw_r4_32,
                        spectrum,
                    );
                    fft8::<S, false>(simd, spectrum.get_unchecked_mut(0..8));
                    fft8::<S, false>(simd, spectrum.get_unchecked_mut(8..16));
                    fft8::<S, false>(simd, spectrum.get_unchecked_mut(16..24));
                    fft8::<S, false>(simd, spectrum.get_unchecked_mut(24..32));
                }
                64 => {
                    weighted_radix4_forward(
                        simd,
                        input,
                        &plan.weights_col,
                        plan.tw_r4_stages.get_unchecked(0),
                        spectrum,
                    );
                    fft16::<S, false>(simd, &mut *(sp as *mut [ComplexV<S>; 16]));
                    fft16::<S, false>(simd, &mut *(sp.add(16) as *mut [ComplexV<S>; 16]));
                    fft16::<S, false>(simd, &mut *(sp.add(32) as *mut [ComplexV<S>; 16]));
                    fft16::<S, false>(simd, &mut *(sp.add(48) as *mut [ComplexV<S>; 16]));
                }
                128 => {
                    weighted_radix4_forward(
                        simd,
                        input,
                        &plan.weights_col,
                        plan.tw_r4_stages.get_unchecked(0),
                        spectrum,
                    );
                    fft32::<S, false>(simd, spectrum.get_unchecked_mut(0..32), &plan.tw_r4_32);
                    fft32::<S, false>(simd, spectrum.get_unchecked_mut(32..64), &plan.tw_r4_32);
                    fft32::<S, false>(simd, spectrum.get_unchecked_mut(64..96), &plan.tw_r4_32);
                    fft32::<S, false>(simd, spectrum.get_unchecked_mut(96..128), &plan.tw_r4_32);
                }
                _ => {
                    let q = pow2_m >> 2;
                    weighted_radix4_forward(
                        simd,
                        input,
                        &plan.weights_col,
                        plan.tw_r4_stages.get_unchecked(0),
                        spectrum,
                    );
                    fft_pow2_rec::<S, false>(simd, spectrum.get_unchecked_mut(0..q), 1, plan);
                    fft_pow2_rec::<S, false>(simd, spectrum.get_unchecked_mut(q..2 * q), 1, plan);
                    fft_pow2_rec::<S, false>(
                        simd,
                        spectrum.get_unchecked_mut(2 * q..3 * q),
                        1,
                        plan,
                    );
                    fft_pow2_rec::<S, false>(
                        simd,
                        spectrum.get_unchecked_mut(3 * q..4 * q),
                        1,
                        plan,
                    );
                }
            }
            return;
        } else if ODD_M == 3 {
            let neg_half = S::f64s::splat(simd, -0.5);
            let s3_2 = S::f64s::splat(simd, SQRT3_2);
            let r0 = sp;
            let r1 = r0.add(pow2_m);
            let r2 = r1.add(pow2_m);
            let taps = plan.col_taps3.as_ptr();
            for col in 0..pow2_m {
                let tap = &*taps.add(col);
                let d0 = load_off(in_ptr, tap.offs[0] as usize);
                let d1 = load_off(in_ptr, tap.offs[1] as usize);
                let d2 = load_off(in_ptr, tap.offs[2] as usize);
                let x0 = ComplexV {
                    re: d0.re * S::f64s::splat(simd, tap.w[0].0),
                    im: d0.im * S::f64s::splat(simd, tap.w[0].1),
                };
                let x1 = ComplexV {
                    re: d1.re * S::f64s::splat(simd, tap.w[1].0),
                    im: d1.im * S::f64s::splat(simd, tap.w[1].1),
                };
                let x2 = ComplexV {
                    re: d2.re * S::f64s::splat(simd, tap.w[2].0),
                    im: d2.im * S::f64s::splat(simd, tap.w[2].1),
                };
                let [y0, y1, y2] = radix3::<S, false>(x0, x1, x2, neg_half, s3_2);
                *r0.add(col) = y0;
                *r1.add(col) = y1;
                *r2.add(col) = y2;
            }
        } else if ODD_M == 5 {
            let taps = plan.col_taps5.as_ptr();
            let r0 = sp;
            let r1 = r0.add(pow2_m);
            let r2 = r1.add(pow2_m);
            let r3 = r2.add(pow2_m);
            let r4 = r3.add(pow2_m);
            for col in 0..pow2_m {
                let tap = &*taps.add(col);
                let x: [ComplexV<S>; 5] = std::array::from_fn(|r| {
                    let d = load_off(in_ptr, tap.offs[r] as usize);
                    let w = tap.w[r];
                    ComplexV {
                        re: d.re * S::f64s::splat(simd, w.0),
                        im: d.im * S::f64s::splat(simd, w.1),
                    }
                });
                let y = radix5::<S, false>(simd, x);
                *r0.add(col) = y[0];
                *r1.add(col) = y[1];
                *r2.add(col) = y[2];
                *r3.add(col) = y[3];
                *r4.add(col) = y[4];
            }
        } else {
            unreachable!("unsupported ODD_M={ODD_M}");
        }

        if pow2_m == 16 {
            for r in 0..ODD_M {
                fft16::<S, false>(simd, &mut *(sp.add(r * 16) as *mut [ComplexV<S>; 16]));
            }
        } else if pow2_m == 32 {
            for r in 0..ODD_M {
                let row = std::slice::from_raw_parts_mut(sp.add(r * 32), 32);
                fft32::<S, false>(simd, row, &plan.tw_r4_32);
            }
        } else {
            for r in 0..ODD_M {
                let row = std::slice::from_raw_parts_mut(sp.add(r * pow2_m), pow2_m);
                fft_pow2_rec::<S, false>(simd, row, 0, plan);
            }
        }
    }
}

#[inline(never)]
#[simd]
unsafe fn forward<S: Simd, const ODD_M: usize>(
    simd: S,
    plan: &DwtPlan<S>,
    input: *const ComplexV<S>,
    spectrum: *mut ComplexV<S>,
) {
    unsafe { forward_inline::<S, ODD_M>(simd, plan, input, spectrum) };
}

/// Forward FFT + fold into flat spectrum slice `prepared` (`[dc, mid, s0, d0, s1, d1, ...]`).
#[inline(never)]
#[simd]
unsafe fn prepare_into<S: Simd, const ODD_M: usize>(
    simd: S,
    plan: &DwtPlan<S>,
    input: *const ComplexV<S>,
    sp: *mut ComplexV<S>,
    prepared: *mut ComplexV<S>,
) {
    unsafe {
        forward_inline::<S, ODD_M>(simd, plan, input, sp);
        *prepared = *sp;
        *prepared.add(1) = *sp.add(plan.mid_idx);
        let mut dst = prepared.add(2);
        for &[lo_off, hi_off] in &plan.bin_offs {
            let left = load_off(sp, lo_off as usize);
            let right = load_off(sp, hi_off as usize);
            *dst = ComplexV {
                re: left.re + right.re,
                im: left.im - right.im,
            };
            *dst.add(1) = ComplexV {
                re: left.re - right.re,
                im: left.im + right.im,
            };
            dst = dst.add(2);
        }
    }
}

#[cold]
#[inline(never)]
#[simd]
fn repair_bands_slow<S: Simd>(
    simd: S,
    plan: &DwtPlan<S>,
    buf: &mut [ComplexV<S>],
    r0: S::f64s,
    r1: S::f64s,
    r2: S::f64s,
    r3: S::f64s,
) -> Result<(), f64> {
    let half = plan.shape.half;
    let pairs = half / 4;
    let zero = S::f64s::splat(simd, 0.0);
    for (band, mut carry) in [r0, r1, r2, r3].into_iter().enumerate() {
        let mut i = ((band + 1) * pairs + 1) % half;
        for _ in 0..=half {
            if carry.simd_eq(zero).all_true() {
                break;
            }
            unsafe {
                let old = *buf.get_unchecked(i);
                let w0 = *plan.widths_flag.get_unchecked(2 * i) as usize;
                let v0 = old.re + carry;
                let c0 = (v0 * *plan.inv_bases.get_unchecked(w0)).round_ties_even();
                let re = c0.mul_add(*plan.neg_bases.get_unchecked(w0), v0);

                let w1 = *plan.widths_flag.get_unchecked(2 * i + 1) as usize;
                let v1 = old.im + c0;
                let c1 = (v1 * *plan.inv_bases.get_unchecked(w1)).round_ties_even();
                let im = c1.mul_add(*plan.neg_bases.get_unchecked(w1), v1);

                *buf.get_unchecked_mut(i) = ComplexV { re, im };
                carry = c1;
            }
            i = (i + 1) % half;
        }
        if !carry.simd_eq(zero).all_true() {
            return Err(f64::INFINITY);
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
#[simd]
fn extract_roundoff_error<S: Simd>(_simd: S, err_vec: S::f64s, carry_sum: S::f64s) -> f64 {
    for &cs in carry_sum.as_slice() {
        if !cs.is_finite() {
            return f64::INFINITY;
        }
    }
    let mut peak = 0.0_f64;
    for &ev in err_vec.as_slice() {
        if ev.is_nan() {
            return f64::NAN;
        }
        if ev > peak {
            peak = ev;
        }
    }
    peak
}

/// Single L1i-compact 4-band parallel inverse-DWT scaling, roundoff check, and carry propagation
/// (shared for both `scales` and `scales_x2` to halve Op-Cache footprint).
///
/// - For `ODD_M == 1` and `pow2_m >= 32`, fuses the top-level inverse radix-4 pass directly with
///   the 4-band scale + round + carry loop so `[y0, y1, y2, y3]` never round-trip through `sp`.
/// - `CHECK_ERR == true` measures exact `max(|x - round(x)|)` and enforces `< 0.25`;
///   `CHECK_ERR == false` skips the per-element error delta while keeping finite/NaN and carry guards.
#[inline(never)]
#[simd]
unsafe fn inverse_and_normalize<S: Simd, const ODD_M: usize, const CHECK_ERR: bool>(
    simd: S,
    plan: &DwtPlan<S>,
    scales: *const f64,
    sp: *mut ComplexV<S>,
    out_ptr: *mut ComplexV<S>,
    max_roundoff: &mut S::f64s,
) -> Result<(), f64> {
    let pow2_m = plan.shape.pow2_m;
    let half = plan.shape.half;
    let pairs = half / 4;
    let inv_neg_ptr = plan.norm_inv_neg.as_ptr();
    let inv_ptr = plan.inv_bases.as_ptr();
    let neg_ptr = plan.neg_bases.as_ptr();
    let zero = S::f64s::splat(simd, 0.0);
    let mut c0 = zero;
    let mut c1 = zero;
    let mut c2 = zero;
    let mut c3 = zero;
    let mut err_re = zero;
    let mut err_im = zero;

    macro_rules! norm_val {
        ($band:expr, $pair:expr, $val:expr, $carry:ident, $s_off:expr) => {{
            let i = pairs * $band + $pair;
            let r = $val;
            let x = r.re * S::f64s::splat(simd, *scales.add($s_off));
            let y = r.im * S::f64s::splat(simd, *scales.add($s_off + 1));
            let rx = x.round_ties_even();
            let ry = y.round_ties_even();
            if CHECK_ERR {
                err_re = err_re.max((x - rx).abs());
                err_im = err_im.max((y - ry).abs());
            }

            let (inv0, neg0) = *inv_neg_ptr.add($s_off);
            let v0 = rx + $carry;
            let mid_c = (v0 * S::f64s::splat(simd, inv0)).round_ties_even();
            let d_re = mid_c.mul_add(S::f64s::splat(simd, neg0), v0);

            let (inv1, neg1) = *inv_neg_ptr.add($s_off + 1);
            let v1 = ry + mid_c;
            let next_c = (v1 * S::f64s::splat(simd, inv1)).round_ties_even();
            let d_im = next_c.mul_add(S::f64s::splat(simd, neg1), v1);

            $carry = next_c;
            *out_ptr.add(i) = ComplexV { re: d_re, im: d_im };
        }};
    }

    unsafe {
        if ODD_M == 1 && pow2_m >= 32 {
            let q = pow2_m >> 2;
            let tw_ptr: *const [(f64, f64); 3] = match pow2_m {
                32 => {
                    let row = std::slice::from_raw_parts_mut(sp, 32);
                    fft8::<S, true>(simd, row.get_unchecked_mut(0..8));
                    fft8::<S, true>(simd, row.get_unchecked_mut(8..16));
                    fft8::<S, true>(simd, row.get_unchecked_mut(16..24));
                    fft8::<S, true>(simd, row.get_unchecked_mut(24..32));
                    plan.tw_r4_32.as_ptr()
                }
                64 => {
                    fft16::<S, true>(simd, &mut *(sp as *mut [ComplexV<S>; 16]));
                    fft16::<S, true>(simd, &mut *(sp.add(16) as *mut [ComplexV<S>; 16]));
                    fft16::<S, true>(simd, &mut *(sp.add(32) as *mut [ComplexV<S>; 16]));
                    fft16::<S, true>(simd, &mut *(sp.add(48) as *mut [ComplexV<S>; 16]));
                    plan.tw_r4_stages.get_unchecked(0).as_ptr()
                }
                128 => {
                    let row = std::slice::from_raw_parts_mut(sp, 128);
                    fft32::<S, true>(simd, row.get_unchecked_mut(0..32), &plan.tw_r4_32);
                    fft32::<S, true>(simd, row.get_unchecked_mut(32..64), &plan.tw_r4_32);
                    fft32::<S, true>(simd, row.get_unchecked_mut(64..96), &plan.tw_r4_32);
                    fft32::<S, true>(simd, row.get_unchecked_mut(96..128), &plan.tw_r4_32);
                    plan.tw_r4_stages.get_unchecked(0).as_ptr()
                }
                _ => {
                    let row = std::slice::from_raw_parts_mut(sp, pow2_m);
                    fft_pow2_rec::<S, true>(simd, row.get_unchecked_mut(0..q), 1, plan);
                    fft_pow2_rec::<S, true>(simd, row.get_unchecked_mut(q..2 * q), 1, plan);
                    fft_pow2_rec::<S, true>(simd, row.get_unchecked_mut(2 * q..3 * q), 1, plan);
                    fft_pow2_rec::<S, true>(simd, row.get_unchecked_mut(3 * q..4 * q), 1, plan);
                    plan.tw_r4_stages.get_unchecked(0).as_ptr()
                }
            };
            let sp1 = sp.add(q);
            let sp2 = sp.add(2 * q);
            let sp3 = sp.add(3 * q);
            for pair in 0..q {
                let tw = *tw_ptr.add(pair);
                let a0 = *sp.add(pair);
                let a1 = (*sp1.add(pair)).mul_tw::<true>(simd, tw[0]);
                let a2 = (*sp2.add(pair)).mul_tw::<true>(simd, tw[1]);
                let a3 = (*sp3.add(pair)).mul_tw::<true>(simd, tw[2]);
                let [y0, y1, y2, y3] = radix4::<S, true>(a0, a1, a2, a3);
                let base_off = pair * 8;
                norm_val!(0, pair, y0, c0, base_off);
                norm_val!(1, pair, y1, c1, base_off + 2);
                norm_val!(2, pair, y2, c2, base_off + 4);
                norm_val!(3, pair, y3, c3, base_off + 6);
            }
        } else {
            if pow2_m == 16 {
                for r in 0..ODD_M {
                    fft16::<S, true>(simd, &mut *(sp.add(r * 16) as *mut [ComplexV<S>; 16]));
                }
            } else if pow2_m == 32 {
                for r in 0..ODD_M {
                    let row = std::slice::from_raw_parts_mut(sp.add(r * 32), 32);
                    fft32::<S, true>(simd, row, &plan.tw_r4_32);
                }
            } else {
                for r in 0..ODD_M {
                    let row = std::slice::from_raw_parts_mut(sp.add(r * pow2_m), pow2_m);
                    fft_pow2_rec::<S, true>(simd, row, 0, plan);
                }
            }

            if ODD_M == 3 {
                let neg_half = S::f64s::splat(simd, -0.5);
                let s3_2 = S::f64s::splat(simd, SQRT3_2);
                for col in 0..pow2_m {
                    let x0 = *sp.add(col);
                    let x1 = *sp.add(pow2_m + col);
                    let x2 = *sp.add(2 * pow2_m + col);
                    let [y0, y1, y2] = radix3::<S, true>(x0, x1, x2, neg_half, s3_2);
                    let base = col * 3;
                    store_off(out_ptr, *plan.col_input_off.get_unchecked(base) as usize, y0);
                    store_off(out_ptr, *plan.col_input_off.get_unchecked(base + 1) as usize, y1);
                    store_off(out_ptr, *plan.col_input_off.get_unchecked(base + 2) as usize, y2);
                }
            } else if ODD_M == 5 {
                for col in 0..pow2_m {
                    let x: [ComplexV<S>; 5] =
                        std::array::from_fn(|r| *sp.add(r * pow2_m + col));
                    let y = radix5::<S, true>(simd, x);
                    let base = col * 5;
                    for (r, &val) in y.iter().enumerate() {
                        store_off(out_ptr, *plan.col_input_off.get_unchecked(base + r) as usize, val);
                    }
                }
            } else if ODD_M != 1 {
                unreachable!("unsupported ODD_M={ODD_M}");
            }

            let src_ptr = if ODD_M == 1 {
                sp as *const ComplexV<S>
            } else {
                out_ptr as *const ComplexV<S>
            };
            for pair in 0..pairs {
                let base_off = pair * 8;
                norm_val!(0, pair, *src_ptr.add(pair), c0, base_off);
                norm_val!(1, pair, *src_ptr.add(pairs + pair), c1, base_off + 2);
                norm_val!(2, pair, *src_ptr.add(2 * pairs + pair), c2, base_off + 4);
                norm_val!(3, pair, *src_ptr.add(3 * pairs + pair), c3, base_off + 6);
            }
        }
    }

    let carry_sum = (c0 + c1) + (c2 + c3);
    #[allow(clippy::eq_op)]
    let finite_mask = (carry_sum - carry_sum).simd_eq(zero);
    if CHECK_ERR {
        let err_vec = err_re.max(err_im);
        let limit = S::f64s::splat(simd, 0.25);
        let ok_mask = err_vec.simd_lt(limit) & finite_mask;
        if !ok_mask.all_true() {
            return Err(extract_roundoff_error::<S>(simd, err_vec, carry_sum));
        }
        *max_roundoff = (*max_roundoff).max(err_vec);
    } else if !finite_mask.all_true() {
        return Err(f64::INFINITY);
    }

    let bnd_step = |band: usize, carry: S::f64s, idx: usize| -> S::f64s {
        unsafe {
            let old = *out_ptr.add(idx);
            let (w0, w1) = *plan.bnd_wide_off.get_unchecked(band);
            let v0 = old.re + carry;
            let m = (v0 * load_f64s_off::<S>(inv_ptr, w0 as usize)).round_ties_even();
            let d_re = m.mul_add(load_f64s_off::<S>(neg_ptr, w0 as usize), v0);
            let v1 = old.im + m;
            let next = (v1 * load_f64s_off::<S>(inv_ptr, w1 as usize)).round_ties_even();
            let d_im = next.mul_add(load_f64s_off::<S>(neg_ptr, w1 as usize), v1);
            *out_ptr.add(idx) = ComplexV { re: d_re, im: d_im };
            next
        }
    };
    let r0 = bnd_step(0, c0, pairs);
    let r1 = bnd_step(1, c1, 2 * pairs);
    let r2 = bnd_step(2, c2, 3 * pairs);
    let r3 = bnd_step(3, c3, 0);
    let rem_abs = (r0.abs() + r1.abs()) + (r2.abs() + r3.abs());

    if !rem_abs.simd_eq(zero).all_true() {
        let buf = unsafe { std::slice::from_raw_parts_mut(out_ptr, half) };
        return repair_bands_slow(simd, plan, buf, r0, r1, r2, r3);
    }
    Ok(())
}

#[inline(never)]
#[simd]
unsafe fn spectral_square<S: Simd>(simd: S, plan: &DwtPlan<S>, ap: *mut ComplexV<S>) {
    let four = S::f64s::splat(simd, 4.0);
    unsafe {
        let x0 = *ap;
        *ap = real_product(x0, x0, four);
        let pair_count = plan.bin_offs.len();
        let offs = plan.bin_offs.as_ptr();
        let tws = plan.bin_tws.as_ptr();
        for slot in 0..pair_count {
            let [lo_off, hi_off] = *offs.add(slot);
            let (tw_re, tw_im) = *tws.add(slot);
            let lo_off = lo_off as usize;
            let hi_off = hi_off as usize;
            let left = load_off(ap, lo_off);
            let right = load_off(ap, hi_off);
            let s = ComplexV {
                re: left.re + right.re,
                im: left.im - right.im,
            };
            let d = ComplexV {
                re: left.re - right.re,
                im: left.im + right.im,
            };
            let f = d.square().fmadd_scalar(simd, tw_re, tw_im, s.square());
            let s_x2 = ComplexV {
                re: s.re + s.re,
                im: s.im + s.im,
            };
            let h = s_x2.mul(d);
            let (lo, hi) = emit_folded(f, h);
            store_off(ap, lo_off, lo);
            store_off(ap, hi_off, hi);
        }
        let xm = *ap.add(plan.mid_idx);
        *ap.add(plan.mid_idx) = xm.square().scale(four);
    }
}

#[inline(never)]
#[simd]
unsafe fn spectral_mul_prepared<S: Simd>(
    simd: S,
    plan: &DwtPlan<S>,
    ap: *mut ComplexV<S>,
    b: *const ComplexV<S>,
) {
    let four = S::f64s::splat(simd, 4.0);
    unsafe {
        *ap = real_product(*ap, *b, four);
        let pair_count = plan.bin_offs.len();
        let offs = plan.bin_offs.as_ptr();
        let tws = plan.bin_tws.as_ptr();
        let mut bp_ptr = b.add(2);
        for slot in 0..pair_count {
            let [lo_off, hi_off] = *offs.add(slot);
            let (tw_re, tw_im) = *tws.add(slot);
            let lo_off = lo_off as usize;
            let hi_off = hi_off as usize;
            let left = load_off(ap, lo_off);
            let right = load_off(ap, hi_off);
            let s = ComplexV {
                re: left.re + right.re,
                im: left.im - right.im,
            };
            let d = ComplexV {
                re: left.re - right.re,
                im: left.im + right.im,
            };
            let b0 = *bp_ptr;
            let b1 = *bp_ptr.add(1);
            bp_ptr = bp_ptr.add(2);
            let f = d.mul(b1).fmadd_scalar(simd, tw_re, tw_im, s.mul(b0));
            let h = s.fmadd(b1, d.mul(b0));
            let (lo, hi) = emit_folded(f, h);
            store_off(ap, lo_off, lo);
            store_off(ap, hi_off, hi);
        }
        let xm = *ap.add(plan.mid_idx);
        *ap.add(plan.mid_idx) = xm.mul(*b.add(1)).scale(four);
    }
}

#[inline(never)]
#[simd]
unsafe fn prepared_product_into<S: Simd>(
    simd: S,
    plan: &DwtPlan<S>,
    a: *const ComplexV<S>,
    b: *const ComplexV<S>,
    dp: *mut ComplexV<S>,
) {
    let four = S::f64s::splat(simd, 4.0);
    unsafe {
        *dp = real_product(*a, *b, four);
        let pair_count = plan.bin_offs.len();
        let offs = plan.bin_offs.as_ptr();
        let tws = plan.bin_tws.as_ptr();
        let mut ap = a.add(2);
        let mut bp = b.add(2);
        for slot in 0..pair_count {
            let [lo_off, hi_off] = *offs.add(slot);
            let (tw_re, tw_im) = *tws.add(slot);
            let a0 = *ap;
            let a1 = *ap.add(1);
            let b0 = *bp;
            let b1 = *bp.add(1);
            ap = ap.add(2);
            bp = bp.add(2);
            let f = a1.mul(b1).fmadd_scalar(simd, tw_re, tw_im, a0.mul(b0));
            let h = a0.fmadd(b1, a1.mul(b0));
            let (lo, hi) = emit_folded(f, h);
            store_off(dp, lo_off as usize, lo);
            store_off(dp, hi_off as usize, hi);
        }
        *dp.add(plan.mid_idx) = (*a.add(1)).mul(*b.add(1)).scale(four);
    }
}

#[cfg(test)]
#[inline(never)]
#[simd]
unsafe fn combine_squares<S: Simd>(
    simd: S,
    plan: &DwtPlan<S>,
    spec_x: *const ComplexV<S>,
    spec_y: *const ComplexV<S>,
    sp: *mut ComplexV<S>,
    dp: *mut ComplexV<S>,
) {
    let four = S::f64s::splat(simd, 4.0);
    unsafe {
        let x0 = *spec_x;
        let y0 = *spec_y;
        let x2_dc = real_product(x0, x0, four);
        let y2_dc = real_product(y0, y0, four);
        *sp = y2_dc.add(x2_dc);
        *dp = y2_dc.sub(x2_dc);

        let pair_count = plan.bin_offs.len();
        let offs = plan.bin_offs.as_ptr();
        let tws = plan.bin_tws.as_ptr();
        let mut xp = spec_x.add(2);
        let mut yp = spec_y.add(2);
        for slot in 0..pair_count {
            let [lo_off, hi_off] = *offs.add(slot);
            let (tw_re, tw_im) = *tws.add(slot);
            let x_s = *xp;
            let x_d = *xp.add(1);
            xp = xp.add(2);
            let fx = x_d.square().fmadd_scalar(simd, tw_re, tw_im, x_s.square());
            let hx = ComplexV {
                re: x_s.re + x_s.re,
                im: x_s.im + x_s.im,
            }
            .mul(x_d);

            let y_s = *yp;
            let y_d = *yp.add(1);
            yp = yp.add(2);
            let fy = y_d.square().fmadd_scalar(simd, tw_re, tw_im, y_s.square());
            let hy = ComplexV {
                re: y_s.re + y_s.re,
                im: y_s.im + y_s.im,
            }
            .mul(y_d);

            let (s_lo, s_hi) = emit_folded(fy.add(fx), hy.add(hx));
            let (d_lo, d_hi) = emit_folded(fy.sub(fx), hy.sub(hx));
            let lo_off = lo_off as usize;
            let hi_off = hi_off as usize;
            store_off(sp, lo_off, s_lo);
            store_off(sp, hi_off, s_hi);
            store_off(dp, lo_off, d_lo);
            store_off(dp, hi_off, d_hi);
        }

        let x2_mid = (*spec_x.add(1)).square().scale(four);
        let y2_mid = (*spec_y.add(1)).square().scale(four);
        *sp.add(plan.mid_idx) = y2_mid.add(x2_mid);
        *dp.add(plan.mid_idx) = y2_mid.sub(x2_mid);
    }
}

/// Single-pass spectral computation of `(Y^2 + X^2, Y^2 - X^2, X * Y)` from prepared `(spec_x, spec_y)`.
/// Eliminates the second read pass over `spec_x`, `spec_y`, `bin_offs`, and `bin_tws` in every `ed_dbl`.
#[inline(never)]
#[simd]
unsafe fn combine_squares_and_xy<S: Simd>(
    simd: S,
    plan: &DwtPlan<S>,
    spec_x: *const ComplexV<S>,
    spec_y: *const ComplexV<S>,
    sp: *mut ComplexV<S>,
    dp: *mut ComplexV<S>,
    xyp: *mut ComplexV<S>,
) {
    let four = S::f64s::splat(simd, 4.0);
    unsafe {
        let x0 = *spec_x;
        let y0 = *spec_y;
        let x2_dc = real_product(x0, x0, four);
        let y2_dc = real_product(y0, y0, four);
        let xy_dc = real_product(x0, y0, four);
        *sp = y2_dc.add(x2_dc);
        *dp = y2_dc.sub(x2_dc);
        *xyp = xy_dc;

        let pair_count = plan.bin_offs.len();
        let offs = plan.bin_offs.as_ptr();
        let tws = plan.bin_tws.as_ptr();
        let mut xp = spec_x.add(2);
        let mut yp = spec_y.add(2);
        for slot in 0..pair_count {
            let [lo_off, hi_off] = *offs.add(slot);
            let (tw_re, tw_im) = *tws.add(slot);
            let x_s = *xp;
            let x_d = *xp.add(1);
            xp = xp.add(2);
            let y_s = *yp;
            let y_d = *yp.add(1);
            yp = yp.add(2);

            let fx = x_d.square().fmadd_scalar(simd, tw_re, tw_im, x_s.square());
            let hx = ComplexV {
                re: x_s.re + x_s.re,
                im: x_s.im + x_s.im,
            }
            .mul(x_d);

            let fy = y_d.square().fmadd_scalar(simd, tw_re, tw_im, y_s.square());
            let hy = ComplexV {
                re: y_s.re + y_s.re,
                im: y_s.im + y_s.im,
            }
            .mul(y_d);

            let fxy = x_d.mul(y_d).fmadd_scalar(simd, tw_re, tw_im, x_s.mul(y_s));
            let hxy = x_s.fmadd(y_d, x_d.mul(y_s));

            let (s_lo, s_hi) = emit_folded(fy.add(fx), hy.add(hx));
            let (d_lo, d_hi) = emit_folded(fy.sub(fx), hy.sub(hx));
            let (xy_lo, xy_hi) = emit_folded(fxy, hxy);
            let lo_off = lo_off as usize;
            let hi_off = hi_off as usize;
            store_off(sp, lo_off, s_lo);
            store_off(sp, hi_off, s_hi);
            store_off(dp, lo_off, d_lo);
            store_off(dp, hi_off, d_hi);
            store_off(xyp, lo_off, xy_lo);
            store_off(xyp, hi_off, xy_hi);
        }

        let x_m = *spec_x.add(1);
        let y_m = *spec_y.add(1);
        let x2_mid = x_m.square().scale(four);
        let y2_mid = y_m.square().scale(four);
        let xy_mid = x_m.mul(y_m).scale(four);
        *sp.add(plan.mid_idx) = y2_mid.add(x2_mid);
        *dp.add(plan.mid_idx) = y2_mid.sub(x2_mid);
        *xyp.add(plan.mid_idx) = xy_mid;
    }
}

#[inline(never)]
#[simd]
unsafe fn combine_madd_eh<S: Simd, const IS_NEG: bool>(
    simd: S,
    plan: &DwtPlan<S>,
    spec_x: *const ComplexV<S>,
    spec_y: *const ComplexV<S>,
    entry: *const ComplexV<S>,
    ep: *mut ComplexV<S>,
    hp: *mut ComplexV<S>,
) {
    let four = S::f64s::splat(simd, 4.0);
    unsafe {
        let sx_dc = *spec_x;
        let sy_dc = *spec_y;
        let ex_dc = *entry;
        let ey_dc = *entry.add(1);
        let p_xy = real_product(sx_dc, ey_dc, four);
        let p_yx = real_product(sy_dc, ex_dc, four);
        let p_yy = real_product(sy_dc, ey_dc, four);
        let p_xx = real_product(sx_dc, ex_dc, four);
        if IS_NEG {
            *ep = p_xy.sub(p_yx);
            *hp = p_yy.add(p_xx);
        } else {
            *ep = p_xy.add(p_yx);
            *hp = p_yy.sub(p_xx);
        }

        let pair_count = plan.bin_offs.len();
        let offs = plan.bin_offs.as_ptr();
        let tws = plan.bin_tws.as_ptr();
        let mut xp = spec_x.add(2);
        let mut yp = spec_y.add(2);
        let mut qp = entry.add(4);
        for slot in 0..pair_count {
            let [lo_off, hi_off] = *offs.add(slot);
            let (tw_re, tw_im) = *tws.add(slot);
            let x0 = *xp;
            let x1 = *xp.add(1);
            let y0 = *yp;
            let y1 = *yp.add(1);
            let qx0 = *qp;
            let qx1 = *qp.add(1);
            let qy0 = *qp.add(2);
            let qy1 = *qp.add(3);
            xp = xp.add(2);
            yp = yp.add(2);
            qp = qp.add(4);

            let lo_off = lo_off as usize;
            let hi_off = hi_off as usize;

            {
                let fe_s0 = x0.mul(qy0);
                let fe_d0 = x1.mul(qy1);
                let he0 = x1.fmadd(qy0, x0.mul(qy1));
                let (fe_s, fe_d, he) = if IS_NEG {
                    (
                        y0.fnmadd(qx0, fe_s0),
                        y1.fnmadd(qx1, fe_d0),
                        y1.fnmadd(qx0, y0.fnmadd(qx1, he0)),
                    )
                } else {
                    (
                        y0.fmadd(qx0, fe_s0),
                        y1.fmadd(qx1, fe_d0),
                        y1.fmadd(qx0, y0.fmadd(qx1, he0)),
                    )
                };
                let fe = fe_d.fmadd_scalar(simd, tw_re, tw_im, fe_s);
                let (e_lo, e_hi) = emit_folded(fe, he);
                store_off(ep, lo_off, e_lo);
                store_off(ep, hi_off, e_hi);
            }

            {
                let fh_s0 = y0.mul(qy0);
                let fh_d0 = y1.mul(qy1);
                let hh0 = y1.fmadd(qy0, y0.mul(qy1));
                let (fh_s, fh_d, hh) = if IS_NEG {
                    (
                        x0.fmadd(qx0, fh_s0),
                        x1.fmadd(qx1, fh_d0),
                        x1.fmadd(qx0, x0.fmadd(qx1, hh0)),
                    )
                } else {
                    (
                        x0.fnmadd(qx0, fh_s0),
                        x1.fnmadd(qx1, fh_d0),
                        x1.fnmadd(qx0, x0.fnmadd(qx1, hh0)),
                    )
                };
                let fh = fh_d.fmadd_scalar(simd, tw_re, tw_im, fh_s);
                let (h_lo, h_hi) = emit_folded(fh, hh);
                store_off(hp, lo_off, h_lo);
                store_off(hp, hi_off, h_hi);
            }
        }

        let sx_m = *spec_x.add(1);
        let sy_m = *spec_y.add(1);
        let ex_m = *entry.add(2);
        let ey_m = *entry.add(3);
        let (em, hm) = if IS_NEG {
            (
                sy_m.fnmadd(ex_m, sx_m.mul(ey_m)).scale(four),
                sx_m.fmadd(ex_m, sy_m.mul(ey_m)).scale(four),
            )
        } else {
            (
                sy_m.fmadd(ex_m, sx_m.mul(ey_m)).scale(four),
                sx_m.fnmadd(ex_m, sy_m.mul(ey_m)).scale(four),
            )
        };
        *ep.add(plan.mid_idx) = em;
        *hp.add(plan.mid_idx) = hm;
    }
}

#[inline(always)]
unsafe fn sub_spectrum_in_place<S: Simd>(
    dp: *mut ComplexV<S>,
    rp: *const ComplexV<S>,
    n: usize,
) {
    unsafe {
        for i in 0..n {
            *dp.add(i) = (*dp.add(i)).sub(*rp.add(i));
        }
    }
}

#[inline(always)]
unsafe fn butterfly_spectra<S: Simd, const IS_NEG: bool>(
    ap: *mut ComplexV<S>,
    bp: *mut ComplexV<S>,
    n: usize,
) {
    unsafe {
        for i in 0..n {
            let av = *ap.add(i);
            let bv = *bp.add(i);
            if IS_NEG {
                *ap.add(i) = av.add(bv);
                *bp.add(i) = av.sub(bv);
            } else {
                *ap.add(i) = av.sub(bv);
                *bp.add(i) = av.add(bv);
            }
        }
    }
}

#[inline(never)]
#[simd]
fn ed_dbl<S: Simd, const ODD_M: usize, const NEED_T: bool, const CHECK_ERR: bool>(
    simd: S,
    plan: &DwtPlan<S>,
    st: &mut ExecState<S>,
) -> Result<(), f64> {
    let sc1 = plan.norm_scales.as_ptr();
    let sc2 = plan.norm_scales_x2.as_ptr();
    let half = st.half;
    let rx = st.slot_mut_ptr(ExecState::<S>::RX);
    let ry = st.slot_mut_ptr(ExecState::<S>::RY);
    let rz = st.slot_mut_ptr(ExecState::<S>::RZ);
    let rt = st.slot_mut_ptr(ExecState::<S>::RT);
    let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
    let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
    let s2 = st.slot_mut_ptr(ExecState::<S>::SPEC2);
    let s3 = st.slot_mut_ptr(ExecState::<S>::SPEC3);
    let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
    let mut mr = st.max_roundoff;
    unsafe {
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s0);
        prepare_into::<S, ODD_M>(simd, plan, ry, tmp, s1);
        combine_squares_and_xy(simd, plan, s0, s1, tmp, ry, rt);

        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc1, tmp, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s2);

        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc1, ry, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s3);

        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc2, rt, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s0);

        forward::<S, ODD_M>(simd, plan, rz, tmp);
        spectral_square(simd, plan, tmp);
        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc2, tmp, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s1);
        sub_spectrum_in_place(s1, s2, half);

        prepared_product_into(simd, plan, s2, s3, tmp);
        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc1, tmp, ry, &mut mr)?;

        prepared_product_into(simd, plan, s2, s1, tmp);
        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc1, tmp, rz, &mut mr)?;

        prepared_product_into(simd, plan, s0, s1, tmp);
        inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc1, tmp, rx, &mut mr)?;

        if NEED_T {
            prepared_product_into(simd, plan, s0, s3, tmp);
            inverse_and_normalize::<S, ODD_M, CHECK_ERR>(simd, plan, sc1, tmp, rt, &mut mr)?;
        }
    }
    st.max_roundoff = mr;
    Ok(())
}

#[inline(never)]
#[simd]
fn ed_madd<S: Simd, const ODD_M: usize, const IS_NEG: bool>(
    simd: S,
    plan: &DwtPlan<S>,
    st: &mut ExecState<S>,
    entry: &[ComplexV<S>],
) -> Result<(), f64> {
    let sc1 = plan.norm_scales.as_ptr();
    let half = st.half;
    let entry_p = entry.as_ptr();
    let entry_c = unsafe { entry_p.add(2 * half) };
    let rx = st.slot_mut_ptr(ExecState::<S>::RX);
    let ry = st.slot_mut_ptr(ExecState::<S>::RY);
    let rz = st.slot_mut_ptr(ExecState::<S>::RZ);
    let rt = st.slot_mut_ptr(ExecState::<S>::RT);
    let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
    let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
    let s2 = st.slot_mut_ptr(ExecState::<S>::SPEC2);
    let s3 = st.slot_mut_ptr(ExecState::<S>::SPEC3);
    let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
    let mut mr = st.max_roundoff;
    unsafe {
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s0);
        prepare_into::<S, ODD_M>(simd, plan, ry, tmp, s1);
        combine_madd_eh::<S, IS_NEG>(simd, plan, s0, s1, entry_p, tmp, ry);

        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s0);

        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, ry, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s1);

        forward::<S, ODD_M>(simd, plan, rt, tmp);
        spectral_mul_prepared(simd, plan, tmp, entry_c);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rx, &mut mr)?;

        prepare_into::<S, ODD_M>(simd, plan, rz, tmp, s2);
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s3);
        butterfly_spectra::<S, IS_NEG>(s2, s3, half);

        prepared_product_into(simd, plan, s1, s3, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, ry, &mut mr)?;

        prepared_product_into(simd, plan, s2, s3, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rz, &mut mr)?;

        prepared_product_into(simd, plan, s0, s2, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rx, &mut mr)?;
    }
    st.max_roundoff = mr;
    Ok(())
}

#[inline(never)]
fn execute_wnaf_loop<S: Simd, const ODD_M: usize>(
    simd: S,
    plan: &DwtPlan<S>,
    st: &mut ExecState<S>,
    table: &TableArena<S>,
    ops: &[u16],
    stop_flag: Option<&AtomicBool>,
) -> ExecResult {
    let mut dbls_total = 0_u64;
    let mut madds_total = 0_u64;
    for (op_i, &op) in ops.iter().enumerate() {
        if (op_i & 31) == 0 && should_stop(stop_flag) {
            return ExecResult::Interrupted;
        }
        let check_dbl = op_i < 16 || (op_i & 63) == 0;
        let dbls = (op >> 10) as usize;
        let code = (op & 0x3FF) as usize;
        if code == 0 {
            if check_dbl {
                for _ in 0..dbls {
                    if let Err(err) = ed_dbl::<S, ODD_M, false, true>(simd, plan, st) {
                        return ExecResult::Roundoff(op_i, "dbl", err);
                    }
                }
            } else {
                for _ in 0..dbls {
                    if let Err(err) = ed_dbl::<S, ODD_M, false, false>(simd, plan, st) {
                        return ExecResult::Roundoff(op_i, "dbl", err);
                    }
                }
            }
            dbls_total += dbls as u64;
        } else {
            if check_dbl {
                for _ in 1..dbls {
                    if let Err(err) = ed_dbl::<S, ODD_M, false, true>(simd, plan, st) {
                        return ExecResult::Roundoff(op_i, "dbl", err);
                    }
                }
            } else {
                for _ in 1..dbls {
                    if let Err(err) = ed_dbl::<S, ODD_M, false, false>(simd, plan, st) {
                        return ExecResult::Roundoff(op_i, "dbl", err);
                    }
                }
            }
            if dbls > 0
                && let Err(err) = ed_dbl::<S, ODD_M, true, true>(simd, plan, st)
            {
                return ExecResult::Roundoff(op_i, "dbl_t", err);
            }
            dbls_total += dbls as u64;
            let c = code - 1;
            let tidx = c >> 1;
            let entry = unsafe { table.entry_unchecked(tidx) };
            let res = if (c & 1) != 0 {
                ed_madd::<S, ODD_M, true>(simd, plan, st, entry)
            } else {
                ed_madd::<S, ODD_M, false>(simd, plan, st, entry)
            };
            if let Err(err) = res {
                return ExecResult::Roundoff(op_i, "madd", err);
            }
            madds_total += 1;
        }
    }
    ExecResult::Ok {
        dbls: dbls_total,
        madds: madds_total,
    }
}

/// Interleave two prepared spectra `(sx, sy)` into the `[x_dc, y_dc, x_mid, y_mid, x_s, x_d, y_s, y_d, ...]`
/// layout expected by `combine_madd_eh`.
fn pack_xy_pair<S: Simd>(half: usize, sx: &[ComplexV<S>], sy: &[ComplexV<S>], dst: &mut [ComplexV<S>]) {
    let pair_count = half / 2 - 1;
    dst[0] = sx[0];
    dst[1] = sy[0];
    dst[2] = sx[1];
    dst[3] = sy[1];
    for slot in 0..pair_count {
        let s_off = 2 + 2 * slot;
        let d_off = 4 + 4 * slot;
        dst[d_off] = sx[s_off];
        dst[d_off + 1] = sx[s_off + 1];
        dst[d_off + 2] = sy[s_off];
        dst[d_off + 3] = sy[s_off + 1];
    }
}

/// Projective untwisted Edwards addition `st <- st + P2` with precomputed fixed `P2`
/// (`p2_xy` interleaved `(X2, Y2)`, `p2_z = prep(Z2)`, `p2_dt = prep(d * T2)`).
#[inline(never)]
#[simd]
#[allow(clippy::too_many_arguments)]
fn ed_add_fixed_proj<S: Simd, const ODD_M: usize, const NEED_T: bool>(
    simd: S,
    plan: &DwtPlan<S>,
    st: &mut ExecState<S>,
    p2_xy: *const ComplexV<S>,
    p2_z: *const ComplexV<S>,
    p2_dt: *const ComplexV<S>,
) -> Result<(), f64> {
    let sc1 = plan.norm_scales.as_ptr();
    let half = st.half;
    let rx = st.slot_mut_ptr(ExecState::<S>::RX);
    let ry = st.slot_mut_ptr(ExecState::<S>::RY);
    let rz = st.slot_mut_ptr(ExecState::<S>::RZ);
    let rt = st.slot_mut_ptr(ExecState::<S>::RT);
    let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
    let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
    let s2 = st.slot_mut_ptr(ExecState::<S>::SPEC2);
    let s3 = st.slot_mut_ptr(ExecState::<S>::SPEC3);
    let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
    let mut mr = st.max_roundoff;
    unsafe {
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s0);
        prepare_into::<S, ODD_M>(simd, plan, ry, tmp, s1);
        combine_madd_eh::<S, false>(simd, plan, s0, s1, p2_xy, tmp, ry);

        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s0); // s0 = prep(E)

        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, ry, rx, &mut mr)?;
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s1); // s1 = prep(H)

        forward::<S, ODD_M>(simd, plan, rt, tmp);
        spectral_mul_prepared(simd, plan, tmp, p2_dt);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rx, &mut mr)?; // rx = C = T1 * (d*T2)

        forward::<S, ODD_M>(simd, plan, rz, tmp);
        spectral_mul_prepared(simd, plan, tmp, p2_z);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, ry, &mut mr)?; // ry = D = Z1 * Z2

        prepare_into::<S, ODD_M>(simd, plan, ry, tmp, s2);
        prepare_into::<S, ODD_M>(simd, plan, rx, tmp, s3);
        butterfly_spectra::<S, false>(s2, s3, half); // s2 = prep(F = D - C), s3 = prep(G = D + C)

        prepared_product_into(simd, plan, s0, s2, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rx, &mut mr)?; // X3 = E * F

        prepared_product_into(simd, plan, s1, s3, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, ry, &mut mr)?; // Y3 = H * G

        prepared_product_into(simd, plan, s2, s3, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rz, &mut mr)?; // Z3 = F * G

        if NEED_T {
            prepared_product_into(simd, plan, s0, s1, tmp);
            inverse_and_normalize::<S, ODD_M, true>(simd, plan, sc1, tmp, rt, &mut mr)?; // T3 = E * H
        }
    }
    st.max_roundoff = mr;
    Ok(())
}

/// Builds the full `w`-NAF odd-multiples `TableArena` (`P, 3P, 5P, ..., (2*npts-1)P`) and
/// initializes `st` to `top_idx` entirely inside the native-width SIMD DWT engine using
/// projective Edwards arithmetic + 1 Montgomery batch inversion per curve mod `ring_mod`.
#[allow(clippy::too_many_arguments)]
fn build_table_simd<S: Simd, const ODD_M: usize>(
    simd: S,
    dwt: &DwtPlan<S>,
    st: &mut ExecState<S>,
    table: &mut TableArena<S>,
    p1_lanes: &[(Integer, Integer)],
    lane_active: &[bool],
    donor: usize,
    d_lanes: &[Integer],
    ring_mod: &Integer,
    npts: usize,
    top_idx: usize,
) -> Result<(), ExecResult> {
    let lanes = S::f64s::LEN;
    let half = st.half;
    let sc1 = dwt.norm_scales.as_ptr();
    let z0 = ComplexV::zero(simd);

    // Import d -> prepared d_spec
    let d_refs: Vec<&Integer> = d_lanes.iter().collect();
    let mut d_spec = AlignedBuf::new_filled(half, z0);
    dwt.import_into(simd, &d_refs, ring_mod, st.slot_mut(ExecState::<S>::RX));
    unsafe {
        prepare_into::<S, ODD_M>(
            simd,
            dwt,
            st.slot_ptr(ExecState::<S>::RX),
            st.slot_mut_ptr(ExecState::<S>::TMP),
            d_spec.as_mut_ptr(),
        );
    }

    // Import P1 = (x1, y1, 1)
    let x1_refs: Vec<&Integer> = p1_lanes.iter().map(|p| &p.0).collect();
    let y1_refs: Vec<&Integer> = p1_lanes.iter().map(|p| &p.1).collect();
    let one_int = Integer::from(1);
    let one_refs = vec![&one_int; lanes];
    dwt.import_into(simd, &x1_refs, ring_mod, st.slot_mut(ExecState::<S>::RX));
    dwt.import_into(simd, &y1_refs, ring_mod, st.slot_mut(ExecState::<S>::RY));
    dwt.import_into(simd, &one_refs, ring_mod, st.slot_mut(ExecState::<S>::RZ));

    let mut top_x = AlignedBuf::new_filled(half, z0);
    let mut top_y = AlignedBuf::new_filled(half, z0);
    if top_idx == 0 {
        top_x.copy_from_slice(st.slot(ExecState::<S>::RX));
        top_y.copy_from_slice(st.slot(ExecState::<S>::RY));
    }

    // Entry 0: (prep(x1), prep(y1), prep(d * x1 * y1)), and RT = x1 * y1
    let mut mr = st.max_roundoff;
    unsafe {
        let rx = st.slot_ptr(ExecState::<S>::RX);
        let ry = st.slot_ptr(ExecState::<S>::RY);
        let rt = st.slot_mut_ptr(ExecState::<S>::RT);
        let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
        let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
        let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
        let s2 = st.slot_mut_ptr(ExecState::<S>::SPEC2);
        let s3 = st.slot_mut_ptr(ExecState::<S>::SPEC3);
        prepare_into::<S, ODD_M>(simd, dwt, rx, tmp, s0);
        prepare_into::<S, ODD_M>(simd, dwt, ry, tmp, s1);
        prepared_product_into(simd, dwt, s0, s1, tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rt, &mut mr)
            .map_err(|e| ExecResult::Roundoff(0, "table_t1", e))?;
        prepare_into::<S, ODD_M>(simd, dwt, rt, tmp, s3);
        prepared_product_into(simd, dwt, s3, d_spec.as_ptr(), tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, s2, &mut mr)
            .map_err(|e| ExecResult::Roundoff(0, "table_c0", e))?;
        prepare_into::<S, ODD_M>(simd, dwt, s2, tmp, s3);
    }
    st.max_roundoff = mr;
    table.write_entry(
        0,
        half,
        st.slot(ExecState::<S>::SPEC0),
        st.slot(ExecState::<S>::SPEC1),
        st.slot(ExecState::<S>::SPEC3),
    );

    if npts <= 1 {
        st.slot_mut(ExecState::<S>::RX).copy_from_slice(&top_x);
        st.slot_mut(ExecState::<S>::RY).copy_from_slice(&top_y);
        dwt.import_into(simd, &one_refs, ring_mod, st.slot_mut(ExecState::<S>::RZ));
        return Ok(());
    }

    // Save P1 = (X1, Y1, Z1=1, T1=x1*y1), compute 2P, and precompute fixed spectra for 2P.
    let mut p1_x = AlignedBuf::new_filled(half, z0);
    let mut p1_y = AlignedBuf::new_filled(half, z0);
    let mut p1_z = AlignedBuf::new_filled(half, z0);
    let mut p1_t = AlignedBuf::new_filled(half, z0);
    p1_x.copy_from_slice(st.slot(ExecState::<S>::RX));
    p1_y.copy_from_slice(st.slot(ExecState::<S>::RY));
    p1_z.copy_from_slice(st.slot(ExecState::<S>::RZ));
    p1_t.copy_from_slice(st.slot(ExecState::<S>::RT));

    ed_dbl::<S, ODD_M, true, true>(simd, dwt, st)
        .map_err(|e| ExecResult::Roundoff(0, "table_2p", e))?;

    let mut p2_xy = AlignedBuf::new_filled(2 * half, z0);
    let mut p2_z = AlignedBuf::new_filled(half, z0);
    let mut p2_dt = AlignedBuf::new_filled(half, z0);
    mr = st.max_roundoff;
    unsafe {
        let rx = st.slot_mut_ptr(ExecState::<S>::RX);
        let ry = st.slot_ptr(ExecState::<S>::RY);
        let rz = st.slot_ptr(ExecState::<S>::RZ);
        let rt = st.slot_ptr(ExecState::<S>::RT);
        let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
        let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
        let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
        prepare_into::<S, ODD_M>(simd, dwt, rx, tmp, s0);
        prepare_into::<S, ODD_M>(simd, dwt, ry, tmp, s1);
        prepare_into::<S, ODD_M>(simd, dwt, rz, tmp, p2_z.as_mut_ptr());
        prepare_into::<S, ODD_M>(simd, dwt, rt, tmp, p2_dt.as_mut_ptr());
        prepared_product_into(simd, dwt, p2_dt.as_ptr(), d_spec.as_ptr(), tmp);
        inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rx, &mut mr)
            .map_err(|e| ExecResult::Roundoff(0, "table_dt2", e))?;
        prepare_into::<S, ODD_M>(simd, dwt, rx, tmp, p2_dt.as_mut_ptr());
    }
    st.max_roundoff = mr;
    pack_xy_pair(
        half,
        st.slot(ExecState::<S>::SPEC0),
        st.slot(ExecState::<S>::SPEC1),
        &mut p2_xy,
    );

    // Restore P1 into st and generate 3P, 5P, ..., (2*npts-1)P + Z prefix products in SIMD.
    st.slot_mut(ExecState::<S>::RX).copy_from_slice(&p1_x);
    st.slot_mut(ExecState::<S>::RY).copy_from_slice(&p1_y);
    st.slot_mut(ExecState::<S>::RZ).copy_from_slice(&p1_z);
    st.slot_mut(ExecState::<S>::RT).copy_from_slice(&p1_t);

    let m = npts - 1;
    let mut proj_x = AlignedBuf::new_filled(m * half, z0);
    let mut proj_y = AlignedBuf::new_filled(m * half, z0);
    let mut proj_z = AlignedBuf::new_filled(m * half, z0);
    let mut prefix_z = AlignedBuf::new_filled(m * half, z0);

    for k in 0..m {
        if k + 1 < m {
            ed_add_fixed_proj::<S, ODD_M, true>(
                simd,
                dwt,
                st,
                p2_xy.as_ptr(),
                p2_z.as_ptr(),
                p2_dt.as_ptr(),
            )
            .map_err(|e| ExecResult::Roundoff(0, "table_add", e))?;
        } else {
            ed_add_fixed_proj::<S, ODD_M, false>(
                simd,
                dwt,
                st,
                p2_xy.as_ptr(),
                p2_z.as_ptr(),
                p2_dt.as_ptr(),
            )
            .map_err(|e| ExecResult::Roundoff(0, "table_add", e))?;
        }
        let off = k * half;
        proj_x[off..off + half].copy_from_slice(st.slot(ExecState::<S>::RX));
        proj_y[off..off + half].copy_from_slice(st.slot(ExecState::<S>::RY));
        proj_z[off..off + half].copy_from_slice(st.slot(ExecState::<S>::RZ));

        if k == 0 {
            prefix_z[0..half].copy_from_slice(st.slot(ExecState::<S>::RZ));
        } else {
            mr = st.max_roundoff;
            unsafe {
                let prev_p = prefix_z.as_ptr().add((k - 1) * half);
                let cur_z = st.slot_ptr(ExecState::<S>::RZ);
                let dst_p = prefix_z.as_mut_ptr().add(off);
                let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
                let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
                let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
                prepare_into::<S, ODD_M>(simd, dwt, prev_p, tmp, s0);
                prepare_into::<S, ODD_M>(simd, dwt, cur_z, tmp, s1);
                prepared_product_into(simd, dwt, s0, s1, tmp);
                inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, dst_p, &mut mr)
                    .map_err(|e| ExecResult::Roundoff(0, "table_pref", e))?;
            }
            st.max_roundoff = mr;
        }
    }

    // Export final prefix product (4 integers total) and perform 1 modular inverse per active lane.
    let acc_lanes = dwt.export(&prefix_z[(m - 1) * half..m * half], ring_mod);
    let mut inv_lanes: Vec<Integer> = vec![Integer::new(); lanes];
    for l in 0..lanes {
        if !lane_active[l] {
            continue;
        }
        let v = mod_pos(&acc_lanes[l], ring_mod);
        if v == 0 {
            return Err(ExecResult::SetupNonUnit);
        }
        match invert_mod_n(&v, ring_mod) {
            Ok(inv) => inv_lanes[l] = inv,
            Err(_) => return Err(ExecResult::SetupNonUnit),
        }
    }
    for l in 0..lanes {
        if !lane_active[l] {
            inv_lanes[l] = inv_lanes[donor].clone();
        }
    }
    let inv_refs: Vec<&Integer> = inv_lanes.iter().collect();
    dwt.import_into(simd, &inv_refs, ring_mod, st.slot_mut(ExecState::<S>::RT));

    // Unwind Montgomery batch inversion and populate TableArena entries `j = npts-1 ..= 1` in SIMD.
    for j in (1..npts).rev() {
        let k = j - 1;
        let off = k * half;
        mr = st.max_roundoff;
        unsafe {
            let rx = st.slot_mut_ptr(ExecState::<S>::RX);
            let ry = st.slot_mut_ptr(ExecState::<S>::RY);
            let rz = st.slot_mut_ptr(ExecState::<S>::RZ);
            let rt = st.slot_mut_ptr(ExecState::<S>::RT);
            let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
            let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
            let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
            let s2 = st.slot_mut_ptr(ExecState::<S>::SPEC2);
            let s3 = st.slot_mut_ptr(ExecState::<S>::SPEC3);

            if j == 1 {
                std::ptr::copy_nonoverlapping(rt, rz, half);
            } else {
                prepare_into::<S, ODD_M>(simd, dwt, rt, tmp, s3); // prep(inv_acc)
                prepare_into::<S, ODD_M>(simd, dwt, prefix_z.as_ptr().add((k - 1) * half), tmp, s0);
                prepared_product_into(simd, dwt, s3, s0, tmp);
                inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rz, &mut mr)
                    .map_err(|e| ExecResult::Roundoff(0, "table_zinv", e))?;
                prepare_into::<S, ODD_M>(simd, dwt, proj_z.as_ptr().add(off), tmp, s1);
                prepared_product_into(simd, dwt, s3, s1, tmp);
                inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rt, &mut mr)
                    .map_err(|e| ExecResult::Roundoff(0, "table_inva", e))?;
            }

            prepare_into::<S, ODD_M>(simd, dwt, rz, tmp, s3); // prep(z_inv)
            prepare_into::<S, ODD_M>(simd, dwt, proj_x.as_ptr().add(off), tmp, s0);
            prepared_product_into(simd, dwt, s0, s3, tmp);
            inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rx, &mut mr)
                .map_err(|e| ExecResult::Roundoff(0, "table_ax", e))?;

            prepare_into::<S, ODD_M>(simd, dwt, proj_y.as_ptr().add(off), tmp, s1);
            prepared_product_into(simd, dwt, s1, s3, tmp);
            inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, ry, &mut mr)
                .map_err(|e| ExecResult::Roundoff(0, "table_ay", e))?;

            prepare_into::<S, ODD_M>(simd, dwt, rx, tmp, s0);
            prepare_into::<S, ODD_M>(simd, dwt, ry, tmp, s1);
            prepared_product_into(simd, dwt, s0, s1, tmp);
            inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rz, &mut mr)
                .map_err(|e| ExecResult::Roundoff(0, "table_xy", e))?;
            prepare_into::<S, ODD_M>(simd, dwt, rz, tmp, s2);
            prepared_product_into(simd, dwt, s2, d_spec.as_ptr(), tmp);
            inverse_and_normalize::<S, ODD_M, true>(simd, dwt, sc1, tmp, rz, &mut mr)
                .map_err(|e| ExecResult::Roundoff(0, "table_c", e))?;
            prepare_into::<S, ODD_M>(simd, dwt, rz, tmp, s2);
        }
        st.max_roundoff = mr;

        if j == top_idx {
            top_x.copy_from_slice(st.slot(ExecState::<S>::RX));
            top_y.copy_from_slice(st.slot(ExecState::<S>::RY));
        }
        table.write_entry(
            j,
            half,
            st.slot(ExecState::<S>::SPEC0),
            st.slot(ExecState::<S>::SPEC1),
            st.slot(ExecState::<S>::SPEC2),
        );
    }

    // Initialize w-NAF accumulator to `top_idx` point with Z = 1.
    st.slot_mut(ExecState::<S>::RX).copy_from_slice(&top_x);
    st.slot_mut(ExecState::<S>::RY).copy_from_slice(&top_y);
    dwt.import_into(simd, &one_refs, ring_mod, st.slot_mut(ExecState::<S>::RZ));
    Ok(())
}

type BatchExportedTriples = (Vec<Integer>, Vec<Integer>, Vec<Integer>);
type BatchRunOutput = (ExecResult, Vec<f64>, Option<BatchExportedTriples>);

type SimdScratchKey = (usize, SimdDwtShape, usize, TypeId);

thread_local! {
    static SIMD_WORKER_SCRATCH: RefCell<Option<(SimdScratchKey, Box<dyn Any>)>> =
        const { RefCell::new(None) };
}

struct SimdBatchScratch<S: Simd> {
    dwt: DwtPlan<S>,
    table: TableArena<S>,
    st: ExecState<S>,
}

#[allow(clippy::too_many_arguments)]
fn run_batch_with_simd_odd<S: Simd + 'static, const ODD_M: usize>(
    simd: S,
    shape: SimdDwtShape,
    p: usize,
    p1_lanes: &[(Integer, Integer)],
    prebuilt_pts: Option<&[Vec<(Integer, Integer)>]>,
    lane_active: &[bool],
    donor: usize,
    d_lanes: &[Integer],
    ring_mod: &Integer,
    plan_s1: &Stage1Plan,
    stop_flag: Option<&AtomicBool>,
) -> BatchRunOutput {
    let lanes = S::f64s::LEN;
    let npts = 1_usize << (plan_s1.naf.w - 2);
    let half = shape.half;
    let top_idx = plan_s1.naf.top_idx;
    let key: SimdScratchKey = (p, shape, npts, TypeId::of::<S>());

    SIMD_WORKER_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let reuse = guard.as_ref().is_some_and(|(k, _)| *k == key);
        if !reuse {
            let scratch = SimdBatchScratch {
                dwt: DwtPlan::new(simd, p, shape),
                table: TableArena::new(simd, npts, half),
                st: ExecState::new(simd, half),
            };
            *guard = Some((key, Box::new(scratch)));
        }
        let scratch = guard
            .as_mut()
            .unwrap()
            .1
            .downcast_mut::<SimdBatchScratch<S>>()
            .expect("SIMD worker scratch type matches TypeId key");
        let dwt = &scratch.dwt;
        let table = &mut scratch.table;
        let st = &mut scratch.st;
        st.max_roundoff = S::f64s::splat(simd, 0.0);

        if let Some(lane_pts) = prebuilt_pts {
            let mut xs_refs: Vec<&Integer> = Vec::with_capacity(lanes);
            let mut ys_refs: Vec<&Integer> = Vec::with_capacity(lanes);
            let mut cs_vals: Vec<Integer> = Vec::with_capacity(lanes);

            for j in 0..npts {
                xs_refs.clear();
                ys_refs.clear();
                cs_vals.clear();
                for l in 0..lanes {
                    let pt = if lane_active[l] {
                        &lane_pts[l][j]
                    } else {
                        &lane_pts[donor][j]
                    };
                    xs_refs.push(&pt.0);
                    ys_refs.push(&pt.1);
                    cs_vals.push(mod_pos(
                        &(Integer::from(&d_lanes[l] * &pt.0) * &pt.1),
                        ring_mod,
                    ));
                }
                let cs_refs: Vec<&Integer> = cs_vals.iter().collect();
                dwt.import_into(simd, &xs_refs, ring_mod, st.slot_mut(ExecState::<S>::RX));
                dwt.import_into(simd, &ys_refs, ring_mod, st.slot_mut(ExecState::<S>::RY));
                dwt.import_into(simd, &cs_refs, ring_mod, st.slot_mut(ExecState::<S>::RZ));
                unsafe {
                    let rx = st.slot_ptr(ExecState::<S>::RX);
                    let ry = st.slot_ptr(ExecState::<S>::RY);
                    let rz = st.slot_ptr(ExecState::<S>::RZ);
                    let tmp = st.slot_mut_ptr(ExecState::<S>::TMP);
                    let s0 = st.slot_mut_ptr(ExecState::<S>::SPEC0);
                    let s1 = st.slot_mut_ptr(ExecState::<S>::SPEC1);
                    let s2 = st.slot_mut_ptr(ExecState::<S>::SPEC2);
                    prepare_into::<S, ODD_M>(simd, dwt, rx, tmp, s0);
                    prepare_into::<S, ODD_M>(simd, dwt, ry, tmp, s1);
                    prepare_into::<S, ODD_M>(simd, dwt, rz, tmp, s2);
                }
                table.write_entry(
                    j,
                    half,
                    st.slot(ExecState::<S>::SPEC0),
                    st.slot(ExecState::<S>::SPEC1),
                    st.slot(ExecState::<S>::SPEC2),
                );
            }

            xs_refs.clear();
            ys_refs.clear();
            let one_int = Integer::from(1);
            let one_refs = vec![&one_int; lanes];
            for l in 0..lanes {
                let pt = if lane_active[l] {
                    &lane_pts[l][top_idx]
                } else {
                    &lane_pts[donor][top_idx]
                };
                xs_refs.push(&pt.0);
                ys_refs.push(&pt.1);
            }
            dwt.import_into(simd, &xs_refs, ring_mod, st.slot_mut(ExecState::<S>::RX));
            dwt.import_into(simd, &ys_refs, ring_mod, st.slot_mut(ExecState::<S>::RY));
            dwt.import_into(simd, &one_refs, ring_mod, st.slot_mut(ExecState::<S>::RZ));
        } else if let Err(exec_err) = build_table_simd::<S, ODD_M>(
            simd,
            dwt,
            st,
            table,
            p1_lanes,
            lane_active,
            donor,
            d_lanes,
            ring_mod,
            npts,
            top_idx,
        ) {
            let roundoff = st.max_roundoff.as_slice().to_vec();
            return (exec_err, roundoff, None);
        }

        let res =
            execute_wnaf_loop::<S, ODD_M>(simd, dwt, st, table, &plan_s1.naf.ops, stop_flag);
        let roundoff = st.max_roundoff.as_slice().to_vec();
        let exported = matches!(res, ExecResult::Ok { .. }).then(|| {
            (
                dwt.export(st.slot(ExecState::<S>::RX), ring_mod),
                dwt.export(st.slot(ExecState::<S>::RY), ring_mod),
                dwt.export(st.slot(ExecState::<S>::RZ), ring_mod),
            )
        });
        (res, roundoff, exported)
    })
}

#[allow(clippy::too_many_arguments)]
fn run_batch_with_simd<S: Simd + 'static>(
    simd: S,
    shape: SimdDwtShape,
    p: usize,
    p1_lanes: &[(Integer, Integer)],
    prebuilt_pts: Option<&[Vec<(Integer, Integer)>]>,
    lane_active: &[bool],
    donor: usize,
    d_lanes: &[Integer],
    ring_mod: &Integer,
    plan_s1: &Stage1Plan,
    stop_flag: Option<&AtomicBool>,
) -> BatchRunOutput {
    match shape.odd_m {
        1 => run_batch_with_simd_odd::<S, 1>(
            simd,
            shape,
            p,
            p1_lanes,
            prebuilt_pts,
            lane_active,
            donor,
            d_lanes,
            ring_mod,
            plan_s1,
            stop_flag,
        ),
        3 => run_batch_with_simd_odd::<S, 3>(
            simd,
            shape,
            p,
            p1_lanes,
            prebuilt_pts,
            lane_active,
            donor,
            d_lanes,
            ring_mod,
            plan_s1,
            stop_flag,
        ),
        5 => run_batch_with_simd_odd::<S, 5>(
            simd,
            shape,
            p,
            p1_lanes,
            prebuilt_pts,
            lane_active,
            donor,
            d_lanes,
            ring_mod,
            plan_s1,
            stop_flag,
        ),
        m => unreachable!("unsupported odd_m={m}"),
    }
}

// ================================================================================================
// Fast projective + Montgomery batch-inversion odd-multiple table builder (1 inv/curve vs 2*npts)
// ================================================================================================

fn proj_ed_dbl_gmp(
    (x, y, z): (&Integer, &Integer, &Integer),
    ring_mod: &Integer,
) -> (Integer, Integer, Integer) {
    let b = Integer::from(x + y);
    let b2 = mod_pos(&Integer::from(&b * &b), ring_mod);
    let c = mod_pos(&Integer::from(x * x), ring_mod);
    let d = mod_pos(&Integer::from(y * y), ring_mod);
    let e = mod_pos(&Integer::from(&c + &d), ring_mod);
    let h = mod_pos(&Integer::from(z * z), ring_mod);
    let j_raw = &e - Integer::from(&h << 1);
    let j = mod_pos(&j_raw, ring_mod);
    let b2_minus_e = Integer::from(&b2 - &e);
    let c_minus_d = Integer::from(&c - &d);
    let x3 = mod_pos(&Integer::from(&b2_minus_e * &j), ring_mod);
    let y3 = mod_pos(&Integer::from(&e * &c_minus_d), ring_mod);
    let z3 = mod_pos(&Integer::from(&e * &j), ring_mod);
    (x3, y3, z3)
}

fn proj_ed_add_gmp(
    (x1, y1, z1): (&Integer, &Integer, &Integer),
    (x2, y2, z2): (&Integer, &Integer, &Integer),
    d: &Integer,
    ring_mod: &Integer,
) -> (Integer, Integer, Integer) {
    let a = mod_pos(&Integer::from(z1 * z2), ring_mod);
    let b = mod_pos(&Integer::from(&a * &a), ring_mod);
    let c = mod_pos(&Integer::from(x1 * x2), ring_mod);
    let dd = mod_pos(&Integer::from(y1 * y2), ring_mod);
    let e = mod_pos(&(Integer::from(d * &c) * &dd), ring_mod);
    let f = mod_pos(&Integer::from(&b - &e), ring_mod);
    let g = mod_pos(&Integer::from(&b + &e), ring_mod);
    let s1 = Integer::from(x1 + y1);
    let s2 = Integer::from(x2 + y2);
    let cross = mod_pos(&(Integer::from(&s1 * &s2) - &c - &dd), ring_mod);
    let dd_minus_c = Integer::from(&dd - &c);
    let x3 = mod_pos(&(Integer::from(&a * &f) * &cross), ring_mod);
    let y3 = mod_pos(&(Integer::from(&a * &g) * &dd_minus_c), ring_mod);
    let z3 = mod_pos(&Integer::from(&f * &g), ring_mod);
    (x3, y3, z3)
}

fn build_odd_multiples_batch_gmp(
    p1: (Integer, Integer),
    npts: usize,
    d: &Integer,
    ring_mod: &Integer,
    n_mod: &Integer,
) -> Result<Vec<(Integer, Integer)>, Integer> {
    if npts == 1 {
        return Ok(vec![p1]);
    }
    let one = Integer::from(1);
    let mut proj: Vec<(Integer, Integer, Integer)> = Vec::with_capacity(npts);
    proj.push((p1.0.clone(), p1.1.clone(), one));
    let p2 = proj_ed_dbl_gmp((&proj[0].0, &proj[0].1, &proj[0].2), ring_mod);
    for _ in 1..npts {
        let prev = proj.last().unwrap();
        let nxt = proj_ed_add_gmp((&prev.0, &prev.1, &prev.2), (&p2.0, &p2.1, &p2.2), d, ring_mod);
        proj.push(nxt);
    }

    let mut prefix: Vec<Integer> = Vec::with_capacity(npts);
    let mut acc = Integer::from(1);
    for pt in &proj[1..] {
        let z_n = mod_pos(&pt.2, n_mod);
        if z_n == 0 {
            return Err(n_mod.clone());
        }
        acc = mod_pos(&Integer::from(&acc * &z_n), n_mod);
        prefix.push(acc.clone());
    }
    let mut inv_acc = match invert_mod_n(&acc, n_mod) {
        Ok(inv) => inv,
        Err(g) => {
            if verify_proper_divisor(&g, n_mod) {
                return Err(g);
            }
            for pt in &proj[1..] {
                let gz = gcd_val(&mod_pos(&pt.2, n_mod), n_mod);
                if verify_proper_divisor(&gz, n_mod) {
                    return Err(gz);
                }
            }
            return Err(g);
        }
    };

    let mut out = vec![(Integer::new(), Integer::new()); npts];
    out[0] = p1;
    for j in (1..npts).rev() {
        let z_inv = if j == 1 {
            inv_acc.clone()
        } else {
            mod_pos(&Integer::from(&inv_acc * &prefix[j - 2]), n_mod)
        };
        let z_n = mod_pos(&proj[j].2, n_mod);
        inv_acc = mod_pos(&Integer::from(&inv_acc * &z_n), n_mod);
        let ax = mod_pos(&(mod_pos(&proj[j].0, n_mod) * &z_inv), n_mod);
        let ay = mod_pos(&(mod_pos(&proj[j].1, n_mod) * &z_inv), n_mod);
        out[j] = (mod_pos(&ax, ring_mod), mod_pos(&ay, ring_mod));
    }
    Ok(out)
}

// ================================================================================================
// Public generalized batch entry point
// ================================================================================================

pub struct SimdBatchCurveInput<'a> {
    pub curve: &'a CurveE16,
    pub start_ed: Option<&'a (Integer, Integer)>,
}

#[derive(Clone)]
pub enum SimdCurveOutcome {
    Report(Box<Stage1Report>),
    Fallback(String),
}

/// Runs up to `native_simd_lanes()` independent `E_{16,Mers}` curves simultaneously in native SIMD
/// lanes modulo `M_p = 2^p - 1`, automatically bumping up the smooth DWT ladder on roundoff.
#[allow(clippy::too_many_arguments)]
pub fn run_stage1_edwards_wnaf_simd_batch(
    target: &TargetSpec,
    ring_mod: &Integer,
    inputs: &[SimdBatchCurveInput<'_>],
    plan: &Stage1Plan,
    opt: &Stage1Options<'_>,
    safety_margin: f32,
    larger_fft: i32,
) -> Vec<SimdCurveOutcome> {
    let lanes = native_simd_lanes();
    assert!(!inputs.is_empty() && inputs.len() <= lanes);

    let t0 = Instant::now();
    let count = inputs.len();
    let n_mod = &target.n;
    let base_step = larger_fft.max(0) as usize;
    let Some(init_shape) = select_simd_dwt_shape(target.p, safety_margin, base_step) else {
        return vec![
            SimdCurveOutcome::Fallback(format!(
                "No eligible SIMD DWT length for M{} (safety_margin={safety_margin}, larger_fft={larger_fft})",
                target.p
            ));
            count
        ];
    };

    let w = plan.naf.w;
    let npts = 1_usize << (w - 2);
    let n_ops = plan.naf.ops.len();
    let isa_name = native_simd_name();

    let mut outcomes: Vec<Option<SimdCurveOutcome>> = vec![None; count];
    let mut p1_init: Vec<Option<(Integer, Integer)>> = vec![None; lanes];
    let mut lane_active = vec![false; lanes];

    for (lane, inp) in inputs.iter().enumerate() {
        let (sx0, sy0) = match inp.start_ed {
            Some((x, y)) => (x.clone(), y.clone()),
            None => (inp.curve.ed_x0.clone(), inp.curve.ed_y0.clone()),
        };
        if n_ops == 0 {
            let rx_n = mod_pos(&sx0, ring_mod);
            let ry_n = mod_pos(&sy0, ring_mod);
            let qx_int = mod_pos(&(Integer::from(1) + &ry_n), ring_mod);
            let qz_int = mod_pos(&(Integer::from(1) + ring_mod - &ry_n), ring_mod);
            let mut rep = Stage1Report {
                q: Point {
                    x: qx_int,
                    z: qz_int,
                },
                ed_point: Some((mod_pos(&rx_n, n_mod), mod_pos(&ry_n, n_mod))),
                extra_powers: plan.extra_powers.clone(),
                fft_desc: format!(
                    "CurveBatch-M{}-{}-{}x({})",
                    target.p, init_shape.n, lanes, isa_name
                ),
                fft_len: init_shape.n,
                primes_processed: plan.prime_count,
                last_prime: opt.b1,
                ..Default::default()
            };
            rep.elapsed_sec = t0.elapsed().as_secs_f64();
            outcomes[lane] = Some(SimdCurveOutcome::Report(Box::new(rep)));
            continue;
        }

        p1_init[lane] = Some((mod_pos(&sx0, ring_mod), mod_pos(&sy0, ring_mod)));
        lane_active[lane] = true;
    }

    let first_active = lane_active.iter().position(|&a| a);
    let Some(mut donor) = first_active else {
        return outcomes.into_iter().map(|o| o.unwrap()).collect();
    };

    let build_lane_arrays = |lane_active: &[bool], donor: usize| -> (Vec<(Integer, Integer)>, Vec<Integer>) {
        let donor_p1 = p1_init[donor].as_ref().unwrap();
        let p1_lanes: Vec<(Integer, Integer)> = (0..lanes)
            .map(|l| {
                if lane_active[l] {
                    p1_init[l].as_ref().unwrap().clone()
                } else {
                    donor_p1.clone()
                }
            })
            .collect();
        let d_lanes: Vec<Integer> = (0..lanes)
            .map(|l| {
                if lane_active[l] {
                    inputs[l].curve.ed_d.clone()
                } else {
                    inputs[donor].curve.ed_d.clone()
                }
            })
            .collect();
        (p1_lanes, d_lanes)
    };

    let (mut p1_lanes, mut d_lanes) = build_lane_arrays(&lane_active, donor);

    let level = Level::new();
    let p_usize = target.p as usize;
    let mut used_shape = init_shape;
    let mut final_exec = ExecResult::Roundoff(0, "init", f64::INFINITY);
    let mut final_roundoff = vec![0.0_f64; lanes];
    let mut final_exported = None;

    for retry in 0..4_usize {
        let Some(shape) = select_simd_dwt_shape(target.p, safety_margin, base_step + retry) else {
            break;
        };
        used_shape = shape;
        let (exec_res, roundoff, exported) = dispatch!(level, simd => {
            run_batch_with_simd(
                simd,
                shape,
                p_usize,
                &p1_lanes,
                None,
                &lane_active,
                donor,
                &d_lanes,
                ring_mod,
                plan,
                opt.stop_flag,
            )
        });
        final_exec = exec_res;
        final_roundoff = roundoff;
        final_exported = exported;
        if !matches!(final_exec, ExecResult::Roundoff(..)) {
            break;
        }
    }

    // Rare fallback: a non-unit occurred during SIMD batch inversion (either a Stage-1 setup factor
    // hit or a known-factor clash mod M_p / n). Fall back cleanly to per-lane GMP table setup.
    if matches!(final_exec, ExecResult::SetupNonUnit) {
        let mut lane_pts: Vec<Vec<(Integer, Integer)>> = (0..lanes).map(|_| Vec::new()).collect();
        for lane in 0..count {
            if !lane_active[lane] {
                continue;
            }
            let p1 = p1_init[lane].as_ref().unwrap().clone();
            match build_odd_multiples_batch_gmp(p1, npts, &inputs[lane].curve.ed_d, ring_mod, n_mod) {
                Ok(pts) => {
                    lane_pts[lane] = pts;
                }
                Err(g) => {
                    lane_active[lane] = false;
                    if verify_proper_divisor(&g, n_mod) {
                        let rep = Stage1Report {
                            result: FactorResult {
                                found: true,
                                factor: g,
                                stage: "stage1".to_string(),
                                attribution: "stage1".to_string(),
                                detail: "Stage 1 factor found during SIMD Edwards table setup"
                                    .to_string(),
                                ..Default::default()
                            },
                            extra_powers: plan.extra_powers.clone(),
                            fft_desc: format!(
                                "CurveBatch-M{}-{}-{}x({})",
                                target.p, used_shape.n, lanes, isa_name
                            ),
                            fft_len: used_shape.n,
                            primes_processed: plan.prime_count,
                            last_prime: opt.b1,
                            elapsed_sec: t0.elapsed().as_secs_f64(),
                            ..Default::default()
                        };
                        outcomes[lane] = Some(SimdCurveOutcome::Report(Box::new(rep)));
                    } else {
                        outcomes[lane] = Some(SimdCurveOutcome::Fallback(
                            "non-proper gcd during SIMD Edwards table setup".to_string(),
                        ));
                    }
                }
            }
        }
        let Some(new_donor) = lane_active.iter().position(|&a| a) else {
            return outcomes.into_iter().map(|o| o.unwrap()).collect();
        };
        donor = new_donor;
        let rebuilt = build_lane_arrays(&lane_active, donor);
        p1_lanes = rebuilt.0;
        d_lanes = rebuilt.1;
        for retry in 0..4_usize {
            let Some(shape) = select_simd_dwt_shape(target.p, safety_margin, base_step + retry) else {
                break;
            };
            used_shape = shape;
            let (exec_res, roundoff, exported) = dispatch!(level, simd => {
                run_batch_with_simd(
                    simd,
                    shape,
                    p_usize,
                    &p1_lanes,
                    Some(&lane_pts),
                    &lane_active,
                    donor,
                    &d_lanes,
                    ring_mod,
                    plan,
                    opt.stop_flag,
                )
            });
            final_exec = exec_res;
            final_roundoff = roundoff;
            final_exported = exported;
            if !matches!(final_exec, ExecResult::Roundoff(..)) {
                break;
            }
        }
    }

    let active_count = lane_active.iter().filter(|&&a| a).count().max(1);
    let batch_dt = t0.elapsed().as_secs_f64();
    let per_curve_dt = batch_dt / (active_count as f64);
    let fft_desc = format!(
        "CurveBatch-M{}-{}-{}x({})",
        target.p, used_shape.n, lanes, isa_name
    );

    match final_exec {
        ExecResult::SetupNonUnit => unreachable!("SetupNonUnit handled above"),
        ExecResult::Interrupted => {
            for (l, slot) in outcomes.iter_mut().enumerate() {
                if slot.is_some() {
                    continue;
                }
                let mut rep = Stage1Report {
                    extra_powers: plan.extra_powers.clone(),
                    fft_desc: fft_desc.clone(),
                    fft_len: used_shape.n,
                    primes_processed: plan.prime_count,
                    last_prime: opt.resume_from_prime,
                    elapsed_sec: per_curve_dt,
                    maxerr: final_roundoff[l],
                    ..Default::default()
                };
                rep.result.interrupted = true;
                rep.result.stage = "stage1".to_string();
                rep.result.detail = "Stage 1 interrupted".to_string();
                *slot = Some(SimdCurveOutcome::Report(Box::new(rep)));
            }
        }
        ExecResult::Roundoff(op_i, step, err) => {
            for slot in &mut outcomes {
                if slot.is_none() {
                    *slot = Some(SimdCurveOutcome::Fallback(format!(
                        "{fft_desc} roundoff threshold reached at op {op_i} ({step}, {err:.4}); retrying with wider FFT"
                    )));
                }
            }
        }
        ExecResult::Ok { dbls, madds } => {
            let (xs, ys, zs) = final_exported.expect("exported values present on Ok");
            let ffts_per_curve = dbls * 14 + madds * 13;

            for (l, slot) in outcomes.iter_mut().enumerate() {
                if slot.is_some() {
                    continue;
                }
                let rx_int = &xs[l];
                let ry_int = &ys[l];
                let rz_int = &zs[l];
                let qx_int = mod_pos(&Integer::from(rz_int + ry_int), ring_mod);
                let qz_int = mod_pos(&(Integer::from(rz_int + ring_mod) - ry_int), ring_mod);

                let mut rep = Stage1Report {
                    q: Point {
                        x: qx_int,
                        z: qz_int.clone(),
                    },
                    extra_powers: plan.extra_powers.clone(),
                    fft_desc: fft_desc.clone(),
                    fft_len: used_shape.n,
                    ffts: ffts_per_curve,
                    maxerr: final_roundoff[l],
                    primes_processed: plan.prime_count,
                    last_prime: opt.b1,
                    elapsed_sec: per_curve_dt,
                    ..Default::default()
                };

                let qz_n = mod_pos(&qz_int, n_mod);
                let gz = gcd_val(&qz_n, n_mod);
                if verify_proper_divisor(&gz, n_mod) {
                    rep.result = FactorResult {
                        found: true,
                        factor: gz,
                        stage: "stage1".to_string(),
                        attribution: "stage1".to_string(),
                        detail: format!("Stage 1 SIMD Edwards w-NAF found factor (B1={})", opt.b1),
                        ..Default::default()
                    };
                }

                let rz_n = mod_pos(rz_int, n_mod);
                match invert_mod_n(&rz_n, n_mod) {
                    Ok(inv_rz) => {
                        let ed_x = mod_pos(&(mod_pos(rx_int, n_mod) * &inv_rz), n_mod);
                        let ed_y = mod_pos(&(mod_pos(ry_int, n_mod) * &inv_rz), n_mod);
                        rep.ed_point = Some((ed_x, ed_y));
                    }
                    Err(grz) => {
                        if !rep.result.found && verify_proper_divisor(&grz, n_mod) {
                            rep.result = FactorResult {
                                found: true,
                                factor: grz,
                                stage: "stage1".to_string(),
                                attribution: "stage1".to_string(),
                                detail: format!(
                                    "Stage 1 SIMD Edwards w-NAF Z normalization found factor (B1={})",
                                    opt.b1
                                ),
                                ..Default::default()
                            };
                        }
                    }
                }
                *slot = Some(SimdCurveOutcome::Report(Box::new(rep)));
            }
        }
    }

    outcomes.into_iter().map(|o| o.unwrap()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TargetSpec;
    use crate::curve_e16::build_curve;

    fn edwards_scalar_mul_gmp(
        p0: (&Integer, &Integer),
        exp: &Integer,
        d: &Integer,
        ring_mod: &Integer,
    ) -> (Integer, Integer) {
        let nbits = crate::stage1::cache::integer_bit_len(exp);
        let mut acc = (Integer::from(0), Integer::from(1), Integer::from(1));
        let base = (
            mod_pos(p0.0, ring_mod),
            mod_pos(p0.1, ring_mod),
            Integer::from(1),
        );
        for bit in (0..nbits).rev() {
            acc = proj_ed_dbl_gmp((&acc.0, &acc.1, &acc.2), ring_mod);
            if exp.get_bit(bit as u32) {
                acc = proj_ed_add_gmp((&acc.0, &acc.1, &acc.2), (&base.0, &base.1, &base.2), d, ring_mod);
            }
        }
        let inv_z = invert_mod_n(&acc.2, ring_mod).expect("reference Z invertible");
        (
            mod_pos(&(acc.0 * &inv_z), ring_mod),
            mod_pos(&(acc.1 * &inv_z), ring_mod),
        )
    }

    fn test_mul_with_simd_odd<S: Simd, const ODD_M: usize>(
        simd: S,
        p: usize,
        shape: SimdDwtShape,
    ) {
        let lanes = S::f64s::LEN;
        let m = (Integer::from(1) << (p as u32)) - 1;
        let dwt = DwtPlan::new(simd, p, shape);

        let mut a_vals = Vec::with_capacity(lanes);
        let mut b_vals = Vec::with_capacity(lanes);
        for l in 0..lanes {
            let a = mod_pos(
                &(Integer::from(&m / ((3 + 2 * l) as u64)) + ((l as u64 + 1) * 123_456_789)),
                &m,
            );
            let b = mod_pos(
                &(Integer::from(&m / ((5 + 2 * l) as u64)) + ((l as u64 + 1) * 987_654_321)),
                &m,
            );
            a_vals.push(a);
            b_vals.push(b);
        }
        let a_refs: Vec<&Integer> = a_vals.iter().collect();
        let b_refs: Vec<&Integer> = b_vals.iter().collect();

        let z = ComplexV::zero(simd);
        let mut ra = AlignedBuf::new_filled(shape.half, z);
        let mut rb = AlignedBuf::new_filled(shape.half, z);
        dwt.import_into(simd, &a_refs, &m, &mut ra);
        dwt.import_into(simd, &b_refs, &m, &mut rb);
        assert_eq!(dwt.export(&ra, &m), a_vals, "import/export mismatch p={p} shape={shape:?}");

        let mut tmp = AlignedBuf::new_filled(shape.half, z);
        let mut out = AlignedBuf::new_filled(shape.half, z);
        let mut sa = AlignedBuf::new_filled(shape.half, z);
        let mut sb = AlignedBuf::new_filled(shape.half, z);
        let mut max_err = S::f64s::splat(simd, 0.0);

        unsafe {
            prepare_into::<S, ODD_M>(simd, &dwt, ra.as_ptr(), tmp.as_mut_ptr(), sa.as_mut_ptr());
            prepare_into::<S, ODD_M>(simd, &dwt, rb.as_ptr(), tmp.as_mut_ptr(), sb.as_mut_ptr());

            prepared_product_into(simd, &dwt, sa.as_ptr(), sb.as_ptr(), tmp.as_mut_ptr());
            inverse_and_normalize::<S, ODD_M, true>(
                simd,
                &dwt,
                dwt.norm_scales.as_ptr(),
                tmp.as_mut_ptr(),
                out.as_mut_ptr(),
                &mut max_err,
            )
            .unwrap();
        }
        let got_ab = dwt.export(&out, &m);
        for l in 0..lanes {
            let exp = mod_pos(&Integer::from(&a_vals[l] * &b_vals[l]), &m);
            assert_eq!(got_ab[l], exp, "a*b mismatch p={p} shape={shape:?} lane={l}");
        }

        unsafe {
            forward::<S, ODD_M>(simd, &dwt, ra.as_ptr(), tmp.as_mut_ptr());
            spectral_square(simd, &dwt, tmp.as_mut_ptr());
            inverse_and_normalize::<S, ODD_M, true>(
                simd,
                &dwt,
                dwt.norm_scales.as_ptr(),
                tmp.as_mut_ptr(),
                out.as_mut_ptr(),
                &mut max_err,
            )
            .unwrap();
        }
        let got_a2 = dwt.export(&out, &m);
        for l in 0..lanes {
            let exp = mod_pos(&Integer::from(&a_vals[l] * &a_vals[l]), &m);
            assert_eq!(got_a2[l], exp, "a^2 mismatch p={p} shape={shape:?} lane={l}");
        }

        let mut sum_s = AlignedBuf::new_filled(shape.half, z);
        let mut diff_s = AlignedBuf::new_filled(shape.half, z);
        let mut out_sum = AlignedBuf::new_filled(shape.half, z);
        let mut out_diff = AlignedBuf::new_filled(shape.half, z);
        unsafe {
            combine_squares(
                simd,
                &dwt,
                sa.as_ptr(),
                sb.as_ptr(),
                sum_s.as_mut_ptr(),
                diff_s.as_mut_ptr(),
            );
            inverse_and_normalize::<S, ODD_M, true>(
                simd,
                &dwt,
                dwt.norm_scales.as_ptr(),
                sum_s.as_mut_ptr(),
                out_sum.as_mut_ptr(),
                &mut max_err,
            )
            .unwrap();
            inverse_and_normalize::<S, ODD_M, true>(
                simd,
                &dwt,
                dwt.norm_scales.as_ptr(),
                diff_s.as_mut_ptr(),
                out_diff.as_mut_ptr(),
                &mut max_err,
            )
            .unwrap();
        }
        let got_sum = dwt.export(&out_sum, &m);
        let got_diff = dwt.export(&out_diff, &m);
        for l in 0..lanes {
            let a2 = Integer::from(&a_vals[l] * &a_vals[l]);
            let b2 = Integer::from(&b_vals[l] * &b_vals[l]);
            assert_eq!(
                got_sum[l],
                mod_pos(&Integer::from(&b2 + &a2), &m),
                "b^2+a^2 mismatch p={p} shape={shape:?} lane={l}"
            );
            assert_eq!(
                got_diff[l],
                mod_pos(&Integer::from(&b2 - &a2), &m),
                "b^2-a^2 mismatch p={p} shape={shape:?} lane={l}"
            );
        }
    }

    fn test_mul_with_simd<S: Simd>(simd: S, p: usize, shape: SimdDwtShape) {
        match shape.odd_m {
            1 => test_mul_with_simd_odd::<S, 1>(simd, p, shape),
            3 => test_mul_with_simd_odd::<S, 3>(simd, p, shape),
            5 => test_mul_with_simd_odd::<S, 5>(simd, p, shape),
            m => panic!("unsupported odd_m={m}"),
        }
    }

    #[test]
    fn all_odd_radices_and_pow2_shapes_multiply_exact() {
        let level = Level::new();
        let test_cases: &[(usize, usize, usize)] = &[
            (67, 1, 4),        // N=8 (fft4)
            (127, 1, 8),       // N=16 (fft8)
            (257, 3, 4),       // N=24 (radix3 + fft4)
            (521, 1, 16),      // N=32 (fft16)
            (607, 5, 4),       // N=40 (radix5 + fft4)
            (751, 3, 8),       // N=48 (radix3 + fft8)
            (1279, 1, 32),     // N=64 (fft32)
            (1279, 5, 8),      // N=80 (radix5 + fft8)
            (1619, 3, 16),     // N=96 (radix3 + fft16)
            (2281, 1, 64),     // N=128 (r4 + fft16)
            (2557, 5, 16),     // N=160 (radix5 + fft16)
            (3217, 3, 32),     // N=192 (radix3 + fft32)
            (4423, 1, 128),    // N=256 (r4 + fft32)
            (9941, 1, 256),    // N=512 (r4 + r4 + fft16)
            (19937, 1, 512),   // N=1024 (r4 + r4 + fft32)
            (44497, 5, 256),   // N=2560 (radix5 + 256)
            (86243, 5, 512),   // N=5120 (radix5 + 512)
            (132049, 1, 4096), // N=8192 (r4 x 4 + fft16)
            (216091, 3, 2048), // N=12288 (radix3 + 2048)
        ];
        for &(p, odd_m, pow2_m) in test_cases {
            let half = odd_m * pow2_m;
            let shape = SimdDwtShape {
                n: 2 * half,
                half,
                odd_m,
                pow2_m,
            };
            dispatch!(level, simd => test_mul_with_simd(simd, p, shape));
        }
    }

    fn test_carry_repair_with_simd<S: Simd>(simd: S, p: usize, shape: SimdDwtShape) {
        let m = (Integer::from(1) << (p as u32)) - 1;
        let lanes = S::f64s::LEN;
        let dwt = DwtPlan::new(simd, p, shape);
        let a_vals: Vec<Integer> = (0..lanes)
            .map(|l| Integer::from(&m - (1_u64 << (l * 7))))
            .collect();
        let b_vals: Vec<Integer> = (0..lanes)
            .map(|l| Integer::from(&m - (3_u64 + l as u64 * 17)))
            .collect();
        let a_refs: Vec<&Integer> = a_vals.iter().collect();
        let b_refs: Vec<&Integer> = b_vals.iter().collect();
        let z = ComplexV::zero(simd);
        let mut ra = AlignedBuf::new_filled(shape.half, z);
        let mut rb = AlignedBuf::new_filled(shape.half, z);
        dwt.import_into(simd, &a_refs, &m, &mut ra);
        dwt.import_into(simd, &b_refs, &m, &mut rb);
        let mut tmp = AlignedBuf::new_filled(shape.half, z);
        let mut out = AlignedBuf::new_filled(shape.half, z);
        let mut sa = AlignedBuf::new_filled(shape.half, z);
        let mut sb = AlignedBuf::new_filled(shape.half, z);
        let mut max_err = S::f64s::splat(simd, 0.0);
        unsafe {
            prepare_into::<S, 3>(simd, &dwt, ra.as_ptr(), tmp.as_mut_ptr(), sa.as_mut_ptr());
            prepare_into::<S, 3>(simd, &dwt, rb.as_ptr(), tmp.as_mut_ptr(), sb.as_mut_ptr());
            prepared_product_into(simd, &dwt, sa.as_ptr(), sb.as_ptr(), tmp.as_mut_ptr());
            inverse_and_normalize::<S, 3, true>(
                simd,
                &dwt,
                dwt.norm_scales.as_ptr(),
                tmp.as_mut_ptr(),
                out.as_mut_ptr(),
                &mut max_err,
            )
            .unwrap();
        }
        let got = dwt.export(&out, &m);
        for l in 0..lanes {
            let exp = mod_pos(&Integer::from(&a_vals[l] * &b_vals[l]), &m);
            assert_eq!(got[l], exp, "carry repair mismatch lane {l}");
        }
    }

    #[test]
    fn boundary_carry_repair_matches_exact_arithmetic() {
        let level = Level::new();
        let p = 1619_usize;
        let shape = select_simd_dwt_shape(p as u64, 0.0, 0).unwrap();
        dispatch!(level, simd => test_carry_repair_with_simd(simd, p, shape));
    }

    #[test]
    fn general_simd_stage1_matches_gmp_across_wide_exponents() {
        let lanes = native_simd_lanes();
        for &(p, b1) in &[
            (67_u64, 250_u64),
            (127, 250),
            (521, 250),
            (1279, 250),
            (1619, 250),
            (2281, 200),
            (4423, 150),
            (9941, 100),
            (19937, 80),
            (44497, 50),
        ] {
            let target = TargetSpec::from_mersenne(p, Vec::new());
            let ring_mod = target.m_full.clone();
            let mut curves = Vec::with_capacity(lanes);
            for idx in 0..lanes {
                let model = if idx == 0 { 1 } else { 16 };
                let param = if idx == 0 { 1 } else { idx as u64 };
                let mut res = FactorResult::default();
                let c = build_curve(&target, model, idx as u64, param, &ring_mod, &mut res)
                    .unwrap()
                    .expect("curve build");
                curves.push(c);
            }

            let slot_b = simd_batch_slot_bytes(p, 0.0, 0).unwrap();
            let plan = Stage1Plan::build(b1, 1, slot_b, 32 * 1024 * 1024, 1);
            let opt = Stage1Options {
                b1,
                b1_prev_target: 0,
                resume_from_prime: 0,
                prev_extra_powers: Vec::new(),
                start_ed: None,
                stop_flag: None,
            };
            let inputs: Vec<SimdBatchCurveInput<'_>> = curves
                .iter()
                .map(|c| SimdBatchCurveInput {
                    curve: c,
                    start_ed: None,
                })
                .collect();
            let batch_out = run_stage1_edwards_wnaf_simd_batch(
                &target, &ring_mod, &inputs, &plan, &opt, 0.0, 0,
            );

            for (i, (curve, out)) in curves.iter().zip(batch_out).enumerate() {
                let simd_rep = match out {
                    SimdCurveOutcome::Report(r) => *r,
                    SimdCurveOutcome::Fallback(msg) => {
                        panic!("unexpected fallback on M{p} lane {i}: {msg}")
                    }
                };
                let ref_ed = edwards_scalar_mul_gmp(
                    (&curve.ed_x0, &curve.ed_y0),
                    &plan.exponent,
                    &curve.ed_d,
                    &ring_mod,
                );
                assert_eq!(
                    simd_rep.ed_point.as_ref(),
                    Some(&ref_ed),
                    "M{p} lane {i} affine ed_point mismatch vs exact GMP reference"
                );
                let ref_qx = mod_pos(&(Integer::from(1) + &ref_ed.1), &ring_mod);
                let ref_qz = mod_pos(&(Integer::from(1) + &ring_mod - &ref_ed.1), &ring_mod);
                let lhs = mod_pos(&Integer::from(&simd_rep.q.x * &ref_qz), &ring_mod);
                let rhs = mod_pos(&Integer::from(&ref_qx * &simd_rep.q.z), &ring_mod);
                assert_eq!(lhs, rhs, "M{p} lane {i} Montgomery X/Z mismatch vs exact GMP reference");
            }
        }
    }
}
