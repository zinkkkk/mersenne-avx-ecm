use crate::sieve::{parallel_stage1_exponent, stage1_delta_exponent};
use rug::Integer;
use rug::integer::Order;

/// Compressed RLE signed w-NAF instruction stream (`16-bit` ops: `(dbls << 10) | code`).
///
/// - `code == 0`: pure `dbls` doublings (`[1..63]`).
/// - `code > 0`: `dbls - 1` doublings, then `ed_dbl(need_T = true)`, then mixed addition
///   with `digit_idx = (code - 1) >> 1` and sign `is_neg = ((code - 1) & 1) != 0`.
#[derive(Debug, Clone)]
pub struct CompressedStage1Naf {
    pub w: usize,
    pub top_idx: usize,
    pub ops: Vec<u16>,
}

/// Prebuilt Stage-1 exponent & w-NAF plan shared read-only (`&Stage1Plan`) across curve workers.
/// Owned cleanly by the Stage-1 coordinator and explicitly dropped when `--clear-stage1-cache` is set.
#[derive(Debug, Clone)]
pub struct Stage1Plan {
    pub b1: u64,
    pub prime_count: u64,
    pub last_prime: u64,
    pub exponent: Integer,
    pub nbits: usize,
    pub naf: CompressedStage1Naf,
    pub extra_powers: Vec<(u64, u64)>,
}

/// Selects the cache-aware optimal window size `w in 4..=10` for `E_{16,Mers}` Un-Twisted Edwards
/// precomputation table size `3 * 2^{w-2} * slot_bytes` fitting cleanly inside shared L3 per worker.
#[must_use]
pub fn choose_optimal_w(nbits: usize, slot_bytes: u64, l3_bytes: u64, concurrent_workers: usize) -> usize {
    let conc = concurrent_workers.max(1) as u64;
    let eff_l3 = if l3_bytes > 0 { l3_bytes } else { 16 * 1024 * 1024 } / conc;
    let max_table_bytes = (eff_l3 * 9 / 10).clamp(1024 * 1024, 64 * 1024 * 1024);

    let mut best_w = 4_usize;
    let mut best_ffts = f64::INFINITY;
    for cand_w in 4..=10 {
        let npts = 1_u64 << (cand_w - 2);
        let bytes = 3 * npts * slot_bytes;
        if cand_w > 4 && bytes > max_table_bytes {
            break;
        }
        let est = 25.0 * (npts as f64) + (nbits as f64) * (14.0 + 14.0 / ((cand_w + 1) as f64));
        if est < best_ffts {
            best_ffts = est;
            best_w = cand_w;
        }
    }
    best_w
}

/// Returns the exact bit length of `exp` without overflowing `u32` when `exp >= 2^(2^32 - 1)`.
#[must_use]
pub fn integer_bit_len(exp: &Integer) -> usize {
    if *exp == 0 {
        return 0;
    }
    // SAFETY: `exp.as_raw()` points to an initialized GMP `mpz_t` and base `2` is valid.
    unsafe { gmp_mpfr_sys::gmp::mpz_sizeinbase(exp.as_raw(), 2) }
}

/// Encodes `exp` into compressed RLE signed `w`-NAF directly over raw `u64` limbs
/// (eliminating per-bit GMP FFI calls).
#[must_use]
pub fn build_rle_wnaf(exp: &Integer, w: usize) -> CompressedStage1Naf {
    let nbits = integer_bit_len(exp);
    if nbits == 0 {
        return CompressedStage1Naf {
            w,
            top_idx: 0,
            ops: Vec::new(),
        };
    }

    let limbs = exp.to_digits::<u64>(Order::LsfLe);
    let load_bit = |idx: usize| -> u64 {
        if idx >= nbits {
            return 0;
        }
        let wi = idx >> 6;
        if wi >= limbs.len() {
            return 0;
        }
        (limbs[wi] >> (idx & 63)) & 1
    };

    let mut ops = Vec::with_capacity(nbits / (w + 1) + 64);
    let mod_mask = (1_u64 << w) - 1;
    let half_mod = 1_i32 << (w - 1);
    let full_mod = 1_i32 << w;

    let mut win = 0_u64;
    for j in 0..=w {
        win |= load_bit(j) << j;
    }
    let mut bit_pos = 0_usize;
    let mut has_pending = false;
    let mut pending_code = 0_u16;
    let mut gap = 0_usize;

    while bit_pos < nbits || win != 0 {
        if (win & 1) != 0 {
            let mut di = (win & mod_mask) as i32;
            if di >= half_mod {
                di -= full_mod;
                win = ((win as i64) - (di as i64)) as u64;
            } else {
                win -= di as u64;
            }
            let is_neg = u16::from(di < 0);
            let tidx = ((di.unsigned_abs() - 1) >> 1) as u16;
            let code = ((tidx << 1) | is_neg) + 1;
            if !has_pending {
                let mut rem = gap;
                while rem > 0 {
                    let step = rem.min(63) as u16;
                    ops.push(step << 10);
                    rem -= step as usize;
                }
                has_pending = true;
            } else {
                let g_tail = (((gap - 1) % 63) + 1) as u16;
                ops.push((g_tail << 10) | pending_code);
                let mut rem = gap - (g_tail as usize);
                while rem > 0 {
                    ops.push(63_u16 << 10);
                    rem -= 63;
                }
            }
            pending_code = code;
            gap = 0;
        }
        win >>= 1;
        bit_pos += 1;
        gap += 1;
        win += load_bit(bit_pos + w) << w;
    }

    let top_idx = if has_pending {
        ops.reverse();
        ops.shrink_to_fit();
        ((pending_code - 1) >> 1) as usize
    } else {
        0
    };

    CompressedStage1Naf { w, top_idx, ops }
}

impl Stage1Plan {
    pub fn build(
        b1: u64,
        build_threads: usize,
        slot_bytes: u64,
        l3_bytes: u64,
        concurrent_workers: usize,
    ) -> Self {
        Self::build_range(b1, 0, b1, &[], build_threads, slot_bytes, l3_bytes, concurrent_workers)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_range(
        b1_prev_target: u64,
        b1_done: u64,
        b1_new: u64,
        prev_extra_powers: &[(u64, u64)],
        build_threads: usize,
        slot_bytes: u64,
        l3_bytes: u64,
        concurrent_workers: usize,
    ) -> Self {
        let (exponent, prime_count, last_prime, extra_powers) = if b1_done == 0 {
            let (e, c, lp) = parallel_stage1_exponent(b1_new, build_threads);
            (e, c, lp, Vec::new())
        } else {
            stage1_delta_exponent(b1_prev_target, b1_done, b1_new, prev_extra_powers, build_threads)
        };
        let nbits = integer_bit_len(&exponent);
        let w = choose_optimal_w(nbits, slot_bytes, l3_bytes, concurrent_workers);
        let naf = build_rle_wnaf(&exponent, w);
        Self {
            b1: b1_new,
            prime_count,
            last_prime,
            exponent,
            nbits,
            naf,
            extra_powers,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_bit_len_handles_small_and_over_u32_bit_integers() {
        assert_eq!(integer_bit_len(&Integer::from(0)), 0);
        assert_eq!(integer_bit_len(&Integer::from(1)), 1);
        assert_eq!(integer_bit_len(&Integer::from(7)), 3);
        assert_eq!(integer_bit_len(&(Integer::from(1) << 123u32)), 124);

        let over_u32_bits = Integer::from(1) << ((u32::MAX as usize) + 64);
        assert_eq!(integer_bit_len(&over_u32_bits), (u32::MAX as usize) + 65);
    }
}
