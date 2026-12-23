use crate::stage2::eds_bgs::flint_ffi::{flint_mul_integers, with_flint_threads};
use fearless_simd::{Level, Simd, SimdBase, dispatch};
use rug::Integer;
use std::sync::LazyLock;

const WHEEL30_RESIDUES: [u64; 8] = [1, 7, 11, 13, 17, 19, 23, 29];
const SMALL_PRIMES: [u64; 17] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59];
const SEG_BYTES: usize = 32 * 1024; // 32 KiB L1-resident segment (983,040 integers)
const SIMD_TAIL_PAD: usize = 64; // Allows unaligned 64B AVX-512 / 32B AVX2 loads without bounds branches

struct PresieveTables {
    pat17: Vec<u8>,   // 7*11*13*17 = 17,017 B
    pat19_23: Vec<u8>, // 19*23 = 437 B (+64B tail)
    pat29_31: Vec<u8>, // 29*31 = 899 B (+64B tail)
    pat37_41: Vec<u8>, // 37*41 = 1,517 B (+64B tail)
    pat43_47: Vec<u8>, // 43*47 = 2,021 B (+64B tail)
}

static PRESIEVE: LazyLock<PresieveTables> = LazyLock::new(|| PresieveTables {
    pat17: build_cyclic_pattern(7 * 11 * 13 * 17, &[7, 11, 13, 17], SIMD_TAIL_PAD),
    pat19_23: build_cyclic_pattern(19 * 23, &[19, 23], SIMD_TAIL_PAD),
    pat29_31: build_cyclic_pattern(29 * 31, &[29, 31], SIMD_TAIL_PAD),
    pat37_41: build_cyclic_pattern(37 * 41, &[37, 41], SIMD_TAIL_PAD),
    pat43_47: build_cyclic_pattern(43 * 47, &[43, 47], SIMD_TAIL_PAD),
});

#[inline]
const fn mod30_to_bit(r: usize) -> u8 {
    match r {
        1 => 0,
        7 => 1,
        11 => 2,
        13 => 3,
        17 => 4,
        19 => 5,
        23 => 6,
        29 => 7,
        _ => 255,
    }
}

fn build_cyclic_pattern(period: usize, primes: &[usize], wrap_tail: usize) -> Vec<u8> {
    let mut pat = vec![0xFF_u8; period + wrap_tail];
    for &p in primes {
        for &kr in &WHEEL30_RESIDUES {
            let prod_mod = (p * (kr as usize)) % 30;
            let mask = !(1_u8 << mod30_to_bit(prod_mod));
            let mut idx = (p * (kr as usize)) / 30;
            while idx < period {
                pat[idx] &= mask;
                idx += p;
            }
        }
    }
    for i in 0..wrap_tail {
        pat[period + i] = pat[i % period];
    }
    pat
}

/// Fuses `{7,11,13,17}` cyclic fill + 4 layered `{19..47}` Wheel-30 pattern tables directly
/// across `seg[..seg_bytes]` via `fearless_simd` multi-CPU vector bitwise AND (`u8s`),
/// eliminating all scalar crossing loops for the 11 smallest wheel-30 primes!
#[inline]
#[allow(clippy::too_many_arguments)]
fn simd_presieve_fill<S: Simd>(
    simd: S,
    seg: &mut [u8],
    len: usize,
    t: &PresieveTables,
    mut o17: usize,
    mut o19: usize,
    mut o29: usize,
    mut o37: usize,
    mut o43: usize,
) {
    const P17: usize = 7 * 11 * 13 * 17;
    const P19: usize = 19 * 23;
    const P29: usize = 29 * 31;
    const P37: usize = 37 * 41;
    const P43: usize = 43 * 47;

    let vlen = <S::u8s as SimdBase<S>>::LEN;
    let mut pos = 0_usize;

    #[inline(always)]
    fn advance(off: usize, step: usize, period: usize) -> usize {
        let next = off + step;
        if next >= period { next - period } else { next }
    }

    while pos + vlen <= len {
        let v17 = S::u8s::from_slice(simd, &t.pat17[o17..o17 + vlen]);
        let v19 = S::u8s::from_slice(simd, &t.pat19_23[o19..o19 + vlen]);
        let v29 = S::u8s::from_slice(simd, &t.pat29_31[o29..o29 + vlen]);
        let v37 = S::u8s::from_slice(simd, &t.pat37_41[o37..o37 + vlen]);
        let v43 = S::u8s::from_slice(simd, &t.pat43_47[o43..o43 + vlen]);

        let fused = ((v17 & v19) & (v29 & v37)) & v43;
        fused.store_slice(&mut seg[pos..pos + vlen]);

        pos += vlen;
        o17 = advance(o17, vlen, P17);
        o19 = advance(o19, vlen, P19);
        o29 = advance(o29, vlen, P29);
        o37 = advance(o37, vlen, P37);
        o43 = advance(o43, vlen, P43);
    }

    while pos < len {
        seg[pos] = t.pat17[o17] & t.pat19_23[o19] & t.pat29_31[o29] & t.pat37_41[o37] & t.pat43_47[o43];
        pos += 1;
        o17 = advance(o17, 1, P17);
        o19 = advance(o19, 1, P19);
        o29 = advance(o29, 1, P29);
        o37 = advance(o37, 1, P37);
        o43 = advance(o43, 1, P43);
    }
}

/// Emits every set bit in `buf[..len]` as `n_base + byte*30 + WHEEL30_RESIDUES[bit]` in ascending order,
/// processing 64 bits (8 Wheel-30 bytes = 240 integers) per word via `u64::trailing_zeros()`.
#[inline]
fn emit_bits_u64<F>(buf: &[u8], seg_lo: u64, min_n: u64, max_n: u64, cb: &mut F)
where
    F: FnMut(u64),
{
    let mut byte_off = 0_usize;
    let (chunks, rem) = buf.as_chunks::<8>();

    for &word_bytes in chunks {
        let mut word = u64::from_le_bytes(word_bytes);
        if word != 0 {
            let chunk_base = seg_lo + (byte_off as u64) * 30;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                word &= word - 1;
                let cand = chunk_base + ((tz >> 3) as u64) * 30 + WHEEL30_RESIDUES[tz & 7];
                if cand >= min_n && cand <= max_n {
                    cb(cand);
                }
            }
        }
        byte_off += 8;
    }

    for &b in rem {
        let mut m = b;
        if m != 0 {
            let base = seg_lo + (byte_off as u64) * 30;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                m &= m - 1;
                let cand = base + WHEEL30_RESIDUES[tz];
                if cand >= min_n && cand <= max_n {
                    cb(cand);
                }
            }
        }
        byte_off += 1;
    }
}

/// Small-bound segmented Wheel-30 base sieve returning all primes `<= limit`.
pub fn small_primes_up_to(limit: u64) -> Vec<u64> {
    if limit < 2 {
        return Vec::new();
    }
    let mut primes: Vec<u64> = SMALL_PRIMES.iter().copied().filter(|&p| p <= limit).collect();
    if limit < 61 {
        return primes;
    }
    let max_b = (limit / 30) as usize + 1;
    let mut bits = vec![0xFF_u8; max_b];
    // Mark composites of small primes {7..47} cleanly via SIMD presieve across [2..max_b)
    let tables = &*PRESIEVE;
    let level = Level::new();
    if max_b > 2 {
        let fill_len = max_b - 2;
        dispatch!(level, simd => simd_presieve_fill(
            simd,
            &mut bits[2..max_b],
            fill_len,
            tables,
            2,
            2,
            2,
            2,
            2,
        ));
    }

    let sq = limit.isqrt();

    // Clear multiples of 53 and 59 first, then extract surviving primes sequentially in [61..=limit].
    let cross_p = |bits: &mut [u8], p: u64| {
        let pu = p as usize;
        for &kr in &WHEEL30_RESIDUES {
            let mut k = (p / 30) * 30 + kr;
            if k < p {
                k += 30;
            }
            let prod = k * p;
            if prod > limit {
                continue;
            }
            let cmask = !(1_u8 << mod30_to_bit((prod % 30) as usize));
            let mut idx = (prod / 30) as usize;
            while idx < max_b {
                bits[idx] &= cmask;
                idx += pu;
            }
        }
    };
    cross_p(&mut bits, 53);
    cross_p(&mut bits, 59);

    for b in 2..max_b {
        let mut mask = bits[b];
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let p = (b as u64) * 30 + WHEEL30_RESIDUES[tz];
            if p > limit {
                return primes;
            }
            primes.push(p);
            if p <= sq && p >= 61 {
                cross_p(&mut bits, p);
            }
        }
    }
    primes
}

/// Calls `cb(p)` in sorted order for every prime `p` in `(lo_exclusive ..= hi_inclusive]`.
/// Uses L1-cache `fearless_simd` layered presieving (`{7..47}`) + 4x unrolled Wheel-30 crossing (`p >= 53`)
/// + 64-bit `trailing_zeros()` BMI1 extraction.
pub fn for_each_prime_in_range<F>(
    lo_exclusive: u64,
    hi_inclusive: u64,
    sieving_primes_from_19: &[u64],
    mut cb: F,
) where
    F: FnMut(u64),
{
    if hi_inclusive <= lo_exclusive || hi_inclusive < 2 {
        return;
    }
    let start_n = lo_exclusive + 1;
    for &sp in &SMALL_PRIMES {
        if sp >= start_n && sp <= hi_inclusive {
            cb(sp);
        }
    }
    let eff_start = start_n.max(61);
    if eff_start > hi_inclusive {
        return;
    }

    let tables = &*PRESIEVE;
    let level = Level::new();
    let p53_start = sieving_primes_from_19.partition_point(|&p| p < 53);
    let primes53 = &sieving_primes_from_19[p53_start..];

    let start_byte = eff_start / 30;
    let end_byte = (hi_inclusive / 30) + 1;
    let mut seg = [0_u8; SEG_BYTES];
    let mut cur_byte = start_byte;

    while cur_byte < end_byte {
        let seg_bytes = ((end_byte - cur_byte) as usize).min(SEG_BYTES);
        let seg_lo = cur_byte * 30;
        let seg_hi = (cur_byte + seg_bytes as u64) * 30 - 1;

        let cb_u = cur_byte as usize;
        dispatch!(level, simd => simd_presieve_fill(
            simd,
            &mut seg[..seg_bytes],
            seg_bytes,
            tables,
            cb_u % (7 * 11 * 13 * 17),
            cb_u % (19 * 23),
            cb_u % (29 * 31),
            cb_u % (37 * 41),
            cb_u % (43 * 47),
        ));

        let sq = seg_hi.isqrt();
        for &p in primes53 {
            if p > sq {
                break;
            }
            let pu = p as usize;
            let min_prod = seg_lo.max(p * p);
            let min_k = min_prod.div_ceil(p);
            let base_k30 = (min_k / 30) * 30;

            for &kr in &WHEEL30_RESIDUES {
                let mut k = base_k30 + kr;
                if k < min_k {
                    k += 30;
                }
                let first = k * p;
                if first > seg_hi {
                    continue;
                }
                let cmask = !(1_u8 << mod30_to_bit((first % 30) as usize));
                let mut idx = ((first - seg_lo) / 30) as usize;
                while idx + 4 * pu < seg_bytes {
                    seg[idx] &= cmask;
                    seg[idx + pu] &= cmask;
                    seg[idx + 2 * pu] &= cmask;
                    seg[idx + 3 * pu] &= cmask;
                    idx += 4 * pu;
                }
                while idx < seg_bytes {
                    seg[idx] &= cmask;
                    idx += pu;
                }
            }
        }

        emit_bits_u64(&seg[..seg_bytes], seg_lo, eff_start, hi_inclusive, &mut cb);
        cur_byte += seg_bytes as u64;
    }
}

#[inline]
pub fn max_prime_power_le(p: u64, b1: u64) -> u64 {
    let mut pw = p;
    let lim = b1 / p;
    while pw <= lim {
        pw *= p;
    }
    pw
}

#[inline]
pub fn prime_power_exp_le(p: u64, bound: u64) -> u32 {
    if bound < p {
        return 0;
    }
    let mut pw = p;
    let mut e = 1_u32;
    let lim = bound / p;
    while pw <= lim {
        pw *= p;
        e += 1;
    }
    e
}

pub type PrimePowerList = Vec<(u64, u64)>;

/// Computes exact prime-power extension deltas `(p, p^(e_new - e_old))` for primes `p <= b1_done`,
/// plus any overcovered `extra_powers` when `b1_new < b1_prev_target`.
pub fn collect_extension_delta_powers(
    b1_prev_target: u64,
    b1_done: u64,
    b1_new: u64,
    prev_extra_powers: &[(u64, u64)],
) -> (PrimePowerList, PrimePowerList) {
    let mut delta = Vec::new();
    let mut extra = Vec::new();
    if b1_prev_target == 0 || b1_done < 2 || b1_new < b1_done {
        return (delta, extra);
    }
    if b1_new == b1_prev_target && prev_extra_powers.is_empty() {
        return (delta, extra);
    }
    let mut lim = b1_prev_target.max(b1_new).isqrt();
    if let Some(&(max_p, _)) = prev_extra_powers.last() {
        lim = lim.max(max_p);
    }
    lim = lim.min(b1_done);
    if lim < 2 {
        return (delta, prev_extra_powers.to_vec());
    }

    let sq = lim.isqrt();
    let base_primes = small_primes_up_to(sq);
    let sieving_53: Vec<u64> = base_primes.into_iter().filter(|&p| p >= 53).collect();
    let mut extra_idx = 0_usize;

    for_each_prime_in_range(0, lim, &sieving_53, |p| {
        let mut e_old = prime_power_exp_le(p, b1_prev_target);
        let mut old_power = if e_old > 0 { p.pow(e_old) } else { 1 };
        if extra_idx < prev_extra_powers.len() && prev_extra_powers[extra_idx].0 == p {
            old_power = prev_extra_powers[extra_idx].1;
            extra_idx += 1;
            e_old = 0;
            let mut t = old_power;
            while t >= p {
                t /= p;
                e_old += 1;
            }
        }
        let e_new = prime_power_exp_le(p, b1_new);
        if e_new > e_old {
            delta.push((p, p.pow(e_new - e_old)));
        } else if e_old > e_new {
            extra.push((p, old_power));
        }
    });
    (delta, extra)
}

/// Builds the exact extension exponent
/// `E_delta = (prod_{p <= b1_done} p^{max(0, e_new - e_old)}) * (prod_{b1_done < p <= b1_new} p^{e_new})`
/// using balanced product trees, returning `(E_delta, count, last_prime, new_extra_powers)`.
pub fn stage1_delta_exponent(
    b1_prev_target: u64,
    b1_done: u64,
    b1_new: u64,
    prev_extra_powers: &[(u64, u64)],
    num_threads: usize,
) -> (Integer, u64, u64, Vec<(u64, u64)>) {
    if b1_done < 2 {
        let (exp, cnt, lp) = parallel_stage1_exponent(b1_new, num_threads);
        return (exp, cnt, lp, Vec::new());
    }
    if b1_new < b1_done {
        return (Integer::from(1), 0, b1_done, prev_extra_powers.to_vec());
    }
    let eff_prev_target = b1_prev_target.max(b1_done);
    let (delta_small, extra_out) =
        collect_extension_delta_powers(eff_prev_target, b1_done, b1_new, prev_extra_powers);

    let mut roots: Vec<Integer> = Vec::new();
    let mut total_count = delta_small.len() as u64;
    if !delta_small.is_empty() {
        let vals: Vec<u64> = delta_small.into_iter().map(|(_, pw)| pw).collect();
        roots.push(product_tree_u64(&vals));
    }

    let mut last_prime = b1_done;
    if b1_new > b1_done {
        let (range_prod, range_cnt, range_lp) =
            build_prime_power_range_product(b1_done, b1_new, b1_new, num_threads);
        if range_cnt > 0 {
            total_count += range_cnt;
            last_prime = last_prime.max(range_lp);
            roots.push(range_prod);
        }
    }

    (
        with_flint_threads(num_threads.clamp(1, 16), || fold_product_tree(roots)),
        total_count,
        last_prime,
        extra_out,
    )
}

/// Computes `(prod_{lo < p <= hi} p^{floor(log_p power_bound)}, count, last_prime)` using
/// single- or multi-threaded `fearless_simd` Wheel-30 segmented sieving + balanced product trees.
fn build_prime_power_range_product(
    lo_exclusive: u64,
    hi_inclusive: u64,
    power_bound: u64,
    num_threads: usize,
) -> (Integer, u64, u64) {
    if hi_inclusive <= lo_exclusive || hi_inclusive < 2 {
        return (Integer::from(1), 0, 0);
    }
    let sq = hi_inclusive.isqrt();
    let sieving_53: Vec<u64> = small_primes_up_to(sq)
        .into_iter()
        .filter(|&p| p >= 53)
        .collect();
    let span_total = hi_inclusive - lo_exclusive;
    let threads = if span_total < 1_000_000 {
        1
    } else {
        num_threads.clamp(1, 64)
    };

    if threads == 1 {
        let mut buf = Vec::with_capacity(65536);
        let mut chunks = Vec::new();
        let mut count = 0_u64;
        let mut last_p = 0_u64;
        for_each_prime_in_range(lo_exclusive, hi_inclusive, &sieving_53, |p| {
            last_p = p;
            count += 1;
            buf.push(max_prime_power_le(p, power_bound));
            if buf.len() >= 65536 {
                chunks.push(product_tree_u64(&buf));
                buf.clear();
            }
        });
        if !buf.is_empty() {
            chunks.push(product_tree_u64(&buf));
        }
        return (
            with_flint_threads(num_threads.clamp(1, 16), || fold_product_tree(chunks)),
            count,
            last_p,
        );
    }

    let mut partials: Vec<(Integer, u64, u64)> = vec![(Integer::from(1), 0, 0); threads];
    std::thread::scope(|s| {
        let sieving_ref = &sieving_53;
        let span = span_total.div_ceil(threads as u64);
        for (tid, slot) in partials.iter_mut().enumerate() {
            let lo = lo_exclusive + (tid as u64) * span;
            let hi = (lo + span).min(hi_inclusive);
            s.spawn(move || {
                if hi <= lo {
                    return;
                }
                let mut buf = Vec::with_capacity(32768);
                let mut chunks = Vec::new();
                let mut cnt = 0_u64;
                let mut lp = 0_u64;
                for_each_prime_in_range(lo, hi, sieving_ref, |p| {
                    lp = p;
                    cnt += 1;
                    buf.push(max_prime_power_le(p, power_bound));
                    if buf.len() >= 32768 {
                        chunks.push(product_tree_u64(&buf));
                        buf.clear();
                    }
                });
                if !buf.is_empty() {
                    chunks.push(product_tree_u64(&buf));
                }
                *slot = (fold_product_tree(chunks), cnt, lp);
            });
        }
    });

    let mut total_count = 0_u64;
    let mut last_prime = 0_u64;
    let mut roots = Vec::with_capacity(threads);
    for (prod, cnt, lp) in partials {
        if cnt > 0 {
            total_count += cnt;
            last_prime = last_prime.max(lp);
            roots.push(prod);
        }
    }
    (
        with_flint_threads(threads.min(16), || fold_product_tree(roots)),
        total_count,
        last_prime,
    )
}

/// Reduces a list of `Integer` nodes into a single product using a balanced binary tree,
/// powered by FLINT 3.7's `fft_small` (`_flint_mpn_mul`) for large operands.
pub fn fold_product_tree(mut nodes: Vec<Integer>) -> Integer {
    if nodes.is_empty() {
        return Integer::from(1);
    }
    while nodes.len() > 1 {
        let rem_len = nodes.len() & 1;
        let pair_cnt = nodes.len() >> 1;
        let mut next = Vec::with_capacity(pair_cnt + rem_len);
        let (pairs, rem) = nodes.as_chunks_mut::<2>();
        for pair in pairs {
            next.push(flint_mul_integers(&pair[0], &pair[1]));
        }
        if let Some(last) = rem.first_mut() {
            next.push(std::mem::take(last));
        }
        nodes = next;
    }
    nodes.into_iter().next().unwrap_or_else(|| Integer::from(1))
}

/// Multiplies a slice of `u64` powers into a single `rug::Integer` via balanced binary product tree.
pub fn product_tree_u64(vals: &[u64]) -> Integer {
    if vals.is_empty() {
        return Integer::from(1);
    }
    if vals.len() == 1 {
        return Integer::from(vals[0]);
    }
    let mut layer: Vec<Integer> = Vec::with_capacity(vals.len().div_ceil(2));
    let (pairs, rem) = vals.as_chunks::<2>();
    for pair in pairs {
        layer.push(Integer::from((pair[0] as u128) * (pair[1] as u128)));
    }
    if let Some(&odd) = rem.first() {
        layer.push(Integer::from(odd));
    }
    fold_product_tree(layer)
}

/// Builds `(E(B1) = prod_{p <= B1} p^{floor(log_p B1)}, count, last_prime)` in parallel
/// across all threads using `fearless_simd` Wheel-30 segmented sieving + balanced product trees.
pub fn parallel_stage1_exponent(b1: u64, num_threads: usize) -> (Integer, u64, u64) {
    build_prime_power_range_product(0, b1, b1, num_threads)
}
