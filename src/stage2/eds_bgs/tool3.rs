//! Unified-K1 Tool 3 wheel polynomial builder (`a_0 = h + (m + 1) D`) with gauge collapse.

use crate::config::{FactorResult, TargetSpec};
use crate::stage2::eds_bgs::mod_arith::{
    EdsCurveState, MpSpec, pick_preferred_factor_err, recover_batch_factor,
};
use crate::stage2::eds_bgs::poly_conv::{
    ConvProfileStats, FlintCrtSharedCtx, MiddleProductEngine, eds_profile_enabled,
};
use crate::stage2::eds_bgs::tool1::DirectRatioParams;
use crate::stage2::eds_bgs::wheel_eds::EdsWheelPlan;
use std::sync::Arc;

#[derive(Debug, Clone, Default)]
pub struct Tool3StageProfile {
    pub stage_idx: usize,
    pub f: usize,
    pub r_pairs: usize,
    pub m_new: usize,
    pub workers: usize,
    pub parallel_shifts: bool,
    pub eng_build_sec: f64,
    pub t1_sec: f64,
    pub ta_inv_sec: f64,
    pub conv_sec: f64,
    pub q_ta_sec: f64,
    pub wall_sec: f64,
}

#[derive(Debug, Clone, Default)]
pub struct Tool3Profile {
    pub psi_d_sec: f64,
    pub f_if_sec: f64,
    pub stages_sec: f64,
    pub final_u_sec: f64,
    pub conv_prof: ConvProfileStats,
    pub stages: Vec<Tool3StageProfile>,
}

/// Result of Tool 3: Step-5 middle-product filter `u_hat[0 .. n_u]` (`n_u = phi(D) + 2`).
#[derive(Debug, Clone)]
pub struct Tool3Output {
    pub u_hat: Vec<u64>,
    pub n_u: usize,
    pub m_half: usize,
    pub ffts: u64,
    pub maxerr: f64,
    pub profile: Option<Tool3Profile>,
}

/// Evaluate `exp_lam(i, m)` matching:
/// `sum_{u=i-m}^{i+m+1} u*(u-1)/2 - (i-m-1)*(i-m-2)/2 - (i+m+3)*(i+m+2)/2 + i`
/// in O(1) arithmetic (`i128` avoids overflow for all `m`).
#[inline]
pub fn exp_lam_i128(i: i128, m: usize) -> i128 {
    let i128_v = i;
    let m128 = m as i128;
    // Closed form using sum_{u=a}^{b} u*(u-1)/2 = F(b) - F(a-1) where F(n) = (n+1)*n*(n-1)/6.
    let sum_tri = |hi: i128, lo: i128| -> i128 {
        let f = |n: i128| -> i128 { (n + 1) * n * (n - 1) / 6 };
        f(hi) - f(lo - 1)
    };
    let num = sum_tri(i128_v + m128 + 1, i128_v - m128);
    let d1 = (i128_v - m128 - 1) * (i128_v - m128 - 2) / 2;
    let d2 = (i128_v + m128 + 3) * (i128_v + m128 + 2) / 2;
    num - d1 - d2 + i128_v
}

/// Build unified filter `u_uni` (`2*m + 2` entries: `k in -(m+1)..=m` stored at `idx = k + m + 1`)
/// from `hat_theta_src[0..=m]` evaluated at `v_k = h + k * D`.
///
/// Includes exact `S_4 = 4*Y_W^2` parity factor so reconstructing `hat_Theta(w_i)` requires ZERO `S_4`
/// correction afterwards regardless of whether `4 | D` or `2 || D`.
#[allow(clippy::too_many_arguments)]
fn build_u_uni_shifted(
    spec: &MpSpec,
    curve: &EdsCurveState,
    hat_theta_src: &[u64],
    m: usize,
    psi_d: &[u64],
    if_tab: &[u64],
    inv_psi_1d: &[u64],
    a0_extra_shift: usize, // 0 for standard a_0 = h + (m+1)D; 1 for a_0' = h + (m+2)D
    workers: usize,
) -> Result<Vec<u64>, String> {
    let w = spec.limbs;
    let n_u = 2 * m + 2;
    let mut u_uni = vec![0_u64; n_u * w];
    let _ = curve;

    let max_idx_needed = 2 * m + 3 + a0_extra_shift;
    let max_if_idx_needed = 2 * m + 1 + a0_extra_shift;
    if !psi_d.len().is_multiple_of(w)
        || psi_d.len() / w <= max_idx_needed
        || !if_tab.len().is_multiple_of(w)
        || if_tab.len() / w <= max_if_idx_needed
        || !hat_theta_src.len().is_multiple_of(w)
        || hat_theta_src.len() / w <= m
    {
        return Err(format!(
            "Tool 3 table shape error: psi_d_elems={} (need > {}), if_elems={} (need > {}), theta_elems={} (need > {}), w={w}",
            psi_d.len() / w,
            max_idx_needed,
            if_tab.len() / w,
            max_if_idx_needed,
            hat_theta_src.len() / w,
            m
        ));
    }

    let k_count = m + 1;
    let n_threads = if workers > 1 && (k_count >= 256 || k_count * w >= 4096) {
        workers.min(k_count / 32).max(1)
    } else {
        1
    };

    if n_threads <= 1 {
        let mut prod = vec![0_u64; 2 * w];
        let mut neg_psi = vec![0_u64; w];
        let mut base = vec![0_u64; w];
        let mut tmp1 = vec![0_u64; w];
        let mut tmp2 = vec![0_u64; w];
        for k in 0..=m {
            let theta_k = &hat_theta_src[k * w..(k + 1) * w];
            spec.mul_mod_scratch(theta_k, &if_tab[(m - k) * w..(m - k + 1) * w], &mut tmp1, &mut prod);
            spec.mul_mod_scratch(
                &tmp1,
                &if_tab[(k + m + 1) * w..(k + m + 2) * w],
                &mut tmp2,
                &mut prod,
            );
            spec.mul_mod_scratch(&tmp2, inv_psi_1d, &mut base, &mut prod);
            if ((m - k) & 1) == 1 {
                spec.neg_mod(&base, &mut tmp1);
                base.copy_from_slice(&tmp1);
            }

            let idx_diff = m + 1 + a0_extra_shift - k;
            let idx_sum = k + m + 3 + a0_extra_shift;
            spec.neg_mod(&psi_d[idx_diff * w..(idx_diff + 1) * w], &mut neg_psi);
            spec.mul_mod_scratch(&base, &neg_psi, &mut tmp1, &mut prod);
            spec.mul_mod_scratch(
                &tmp1,
                &psi_d[idx_sum * w..(idx_sum + 1) * w],
                &mut u_uni[(k + m + 1) * w..(k + m + 2) * w],
                &mut prod,
            );

            let idx_b1 = k + m + 2 + a0_extra_shift;
            let idx_b2 = m + 2 + a0_extra_shift - k;
            spec.mul_mod_scratch(&base, &psi_d[idx_b1 * w..(idx_b1 + 1) * w], &mut tmp1, &mut prod);
            spec.mul_mod_scratch(
                &tmp1,
                &psi_d[idx_b2 * w..(idx_b2 + 1) * w],
                &mut u_uni[(m - k) * w..(m - k + 1) * w],
                &mut prod,
            );
        }
    } else {
        let (lo_half, hi_half) = u_uni.split_at_mut((m + 1) * w);
        let chunk_k = k_count.div_ceil(n_threads);
        std::thread::scope(|scope| {
            let mut k_lo = 0usize;
            let mut lo_rem = lo_half;
            let mut hi_rem = hi_half;
            while k_lo < k_count {
                let cnt = (k_count - k_lo).min(chunk_k);
                let my_klo = k_lo;
                k_lo += cnt;
                let (hi_ch, hi_rest) = hi_rem.split_at_mut(cnt * w);
                hi_rem = hi_rest;
                let split_pt = lo_rem.len() - cnt * w;
                let (lo_rest, lo_ch) = lo_rem.split_at_mut(split_pt);
                lo_rem = lo_rest;
                // Notice inside lo_ch[0..cnt*w], element k maps to slot (cnt - 1 - local_k)!
                scope.spawn(move || {
                    let mut prod = vec![0_u64; 2 * w];
                    let mut neg_psi = vec![0_u64; w];
                    let mut base = vec![0_u64; w];
                    let mut tmp1 = vec![0_u64; w];
                    let mut tmp2 = vec![0_u64; w];
                    for local_k in 0..cnt {
                        let k = my_klo + local_k;
                        let theta_k = &hat_theta_src[k * w..(k + 1) * w];
                        spec.mul_mod_scratch(theta_k, &if_tab[(m - k) * w..(m - k + 1) * w], &mut tmp1, &mut prod);
                        spec.mul_mod_scratch(
                            &tmp1,
                            &if_tab[(k + m + 1) * w..(k + m + 2) * w],
                            &mut tmp2,
                            &mut prod,
                        );
                        spec.mul_mod_scratch(&tmp2, inv_psi_1d, &mut base, &mut prod);
                        if ((m - k) & 1) == 1 {
                            spec.neg_mod(&base, &mut tmp1);
                            base.copy_from_slice(&tmp1);
                        }

                        let idx_diff = m + 1 + a0_extra_shift - k;
                        let idx_sum = k + m + 3 + a0_extra_shift;
                        spec.neg_mod(&psi_d[idx_diff * w..(idx_diff + 1) * w], &mut neg_psi);
                        spec.mul_mod_scratch(&base, &neg_psi, &mut tmp1, &mut prod);
                        spec.mul_mod_scratch(
                            &tmp1,
                            &psi_d[idx_sum * w..(idx_sum + 1) * w],
                            &mut hi_ch[local_k * w..(local_k + 1) * w],
                            &mut prod,
                        );

                        let idx_b1 = k + m + 2 + a0_extra_shift;
                        let idx_b2 = m + 2 + a0_extra_shift - k;
                        let rev_idx = cnt - 1 - local_k;
                        spec.mul_mod_scratch(&base, &psi_d[idx_b1 * w..(idx_b1 + 1) * w], &mut tmp1, &mut prod);
                        spec.mul_mod_scratch(
                            &tmp1,
                            &psi_d[idx_b2 * w..(idx_b2 + 1) * w],
                            &mut lo_ch[rev_idx * w..(rev_idx + 1) * w],
                            &mut prod,
                        );
                    }
                });
            }
        });
    }

    Ok(u_uni)
}

/// Twist `u_uni` (`k in -(m+1)..=m` at slot `idx = k + m + 1`) by `lam^k`, optionally scaling all entries
/// by `extra_scale` (e.g., `S_4^{-m}` when `4 | D`).
fn twist_u_uni(
    spec: &MpSpec,
    params: &DirectRatioParams,
    u_uni: &[u64],
    m: usize,
    extra_scale: Option<&[u64]>,
    workers: usize,
) -> Vec<u64> {
    let w = spec.limbs;
    let n_u = 2 * m + 2;
    let mut u_hat = vec![0_u64; n_u * w];
    let k_count = m + 1;
    let n_threads = if workers > 1 && (k_count >= 256 || k_count * w >= 4096) {
        workers.min(k_count / 32).max(1)
    } else {
        1
    };

    if n_threads <= 1 {
        let mut prod = vec![0_u64; 2 * w];
        let mut tmp = vec![0_u64; w];

        let mut lam_pos = spec.one();
        for k in 0..=m {
            let idx = k + m + 1;
            let src = &u_uni[idx * w..(idx + 1) * w];
            spec.mul_mod_scratch(src, &lam_pos, &mut tmp, &mut prod);
            if let Some(sc) = extra_scale {
                spec.mul_mod_scratch(&tmp, sc, &mut u_hat[idx * w..(idx + 1) * w], &mut prod);
            } else {
                u_hat[idx * w..(idx + 1) * w].copy_from_slice(&tmp);
            }
            if k < m {
                spec.mul_mod_scratch(&lam_pos, &params.lam, &mut tmp, &mut prod);
                lam_pos.copy_from_slice(&tmp);
            }
        }

        let mut lam_neg = params.inv_lam.clone();
        for neg_k in 1..=(m + 1) {
            let idx = (m + 1) - neg_k;
            let src = &u_uni[idx * w..(idx + 1) * w];
            spec.mul_mod_scratch(src, &lam_neg, &mut tmp, &mut prod);
            if let Some(sc) = extra_scale {
                spec.mul_mod_scratch(&tmp, sc, &mut u_hat[idx * w..(idx + 1) * w], &mut prod);
            } else {
                u_hat[idx * w..(idx + 1) * w].copy_from_slice(&tmp);
            }
            if neg_k <= m {
                spec.mul_mod_scratch(&lam_neg, &params.inv_lam, &mut tmp, &mut prod);
                lam_neg.copy_from_slice(&tmp);
            }
        }
    } else {
        let half_len = m + 1;
        let (lo_half, hi_half) = u_hat.split_at_mut(half_len * w);
        let chunk_k = half_len.div_ceil(n_threads);
        std::thread::scope(|scope| {
            // Positive branch: slots (m + 1) + k for k in 0..half_len.
            let mut k_lo = 0usize;
            for hi_ch in hi_half.chunks_mut(chunk_k * w) {
                let cnt = hi_ch.len() / w;
                let my_klo = k_lo;
                k_lo += cnt;
                let src_ch = &u_uni[(half_len + my_klo) * w..(half_len + my_klo + cnt) * w];
                scope.spawn(move || {
                    let mut prod = vec![0_u64; 2 * w];
                    let mut tmp = vec![0_u64; w];
                    let mut lam_p = spec.pow_u64_mod(&params.lam, my_klo as u64);
                    for j in 0..cnt {
                        let src = &src_ch[j * w..(j + 1) * w];
                        spec.mul_mod_scratch(src, &lam_p, &mut tmp, &mut prod);
                        if let Some(sc) = extra_scale {
                            spec.mul_mod_scratch(&tmp, sc, &mut hi_ch[j * w..(j + 1) * w], &mut prod);
                        } else {
                            hi_ch[j * w..(j + 1) * w].copy_from_slice(&tmp);
                        }
                        if j + 1 < cnt {
                            spec.mul_mod_scratch(&lam_p, &params.lam, &mut tmp, &mut prod);
                            lam_p.copy_from_slice(&tmp);
                        }
                    }
                });
            }
            // Negative branch: slots 0..half_len correspond to k = -(m+1) ..= -1.
            let mut slot_lo = 0usize;
            for lo_ch in lo_half.chunks_mut(chunk_k * w) {
                let cnt = lo_ch.len() / w;
                let my_slo = slot_lo;
                slot_lo += cnt;
                let src_ch = &u_uni[my_slo * w..(my_slo + cnt) * w];
                let exp_start = (m + 1 - my_slo) as u64; // highest negative power at start of slice
                scope.spawn(move || {
                    let mut prod = vec![0_u64; 2 * w];
                    let mut tmp = vec![0_u64; w];
                    let mut lam_n = spec.pow_u64_mod(&params.inv_lam, exp_start);
                    for j in 0..cnt {
                        let src = &src_ch[j * w..(j + 1) * w];
                        spec.mul_mod_scratch(src, &lam_n, &mut tmp, &mut prod);
                        if let Some(sc) = extra_scale {
                            spec.mul_mod_scratch(&tmp, sc, &mut lo_ch[j * w..(j + 1) * w], &mut prod);
                        } else {
                            lo_ch[j * w..(j + 1) * w].copy_from_slice(&tmp);
                        }
                        if j + 1 < cnt {
                            // Going right increases k by +1, i.e., multiply by params.lam!
                            spec.mul_mod_scratch(&lam_n, &params.lam, &mut tmp, &mut prod);
                            lam_n.copy_from_slice(&tmp);
                        }
                    }
                });
            }
        });
    }

    u_hat
}

#[derive(Default, Clone)]
struct ShiftStats {
    t1: f64,
    ta_inv: f64,
    conv: f64,
    q_ta: f64,
    ffts_consumed: u64,
    maxerr: f64,
    conv_prof: ConvProfileStats,
}

enum StageEngine<'a> {
    Shared(&'a MiddleProductEngine),
    Consume(&'a mut Option<MiddleProductEngine>),
}

/// Evaluate shifted window `hat_Theta_cur((h - t_shift) + i * D)` for `i in i_lo..=i_hi`
/// using gauge-collapsed Tool 1 + Tool 2 (direct for smaller `m_cur`, FFT engine otherwise).
/// When `apply_lam_undo` is false, returns gauge-normalized `Z_i^{(t)} = Q_i^{(t)} * Y_i^{(t)}`.
#[allow(clippy::too_many_arguments)]
fn eval_shifted_theta_core(
    spec: &MpSpec,
    curve: &EdsCurveState,
    target: &TargetSpec,
    params: &DirectRatioParams,
    u_hat: &[u64],
    m_cur: usize,
    t_shift: i128,
    i_lo: i128,
    i_hi: i128,
    shared_engine: Option<StageEngine<'_>>,
    apply_lam_undo: bool,
    workers: usize,
    stats: &mut ShiftStats,
) -> Result<Vec<u64>, FactorResult> {
    let w = spec.limbs;
    let out_count = usize::try_from(i_hi - i_lo + 1)
        .map_err(|_| FactorResult {
            found: false,
            fft_error: true,
            stage: "stage2".to_string(),
            detail: format!("Tool 3 shift span {}..={} exceeds usize", i_lo, i_hi),
            ..Default::default()
        })?;
    let n_u = 2 * m_cur + 2;
    let m_i128 = m_cur as i128;

    // Range of u for a_t(u) = -t_shift + u * D:
    // Convolution needs r_t(i - k) for k in [-(m+1)..=m] and i in [i_lo..=i_hi]:
    //   u in [i_lo - m .. i_hi + m + 1]
    // Q_ta(i) needs ta[u] for u in [i_lo - m - 1 .. i_hi + m + 3] (since w_i + a_0 + D = a_t(i + m + 3)!).
    let u_min = i_lo - m_i128 - 1;
    let u_max = i_hi + m_i128 + 3;
    let n_a = usize::try_from(u_max - u_min + 1)
        .map_err(|_| FactorResult {
            found: false,
            fft_error: true,
            stage: "stage2".to_string(),
            detail: "Tool 3 ta window exceeds usize".to_string(),
            ..Default::default()
        })?;
    let n_r = n_a - 1; // r_t[u] for u in [u_min .. u_max - 1]

    // 1. Stream Direct-Ratio r_t[u] for u in [u_min .. u_min + n_r) using balanced batched chains.
    let ts_t1 = std::time::Instant::now();
    let mut r_t = vec![0_u64; n_r * w];
    params.stream_progression_parallel(
        spec,
        curve,
        target,
        -t_shift,
        u_min,
        n_r,
        workers,
        &mut r_t,
    )?;
    stats.t1 += ts_t1.elapsed().as_secs_f64();

    // 2. Convolution sum_{k = -(m+1)}^{m} u_hat[k] * r_t(i - k), written into `conv`,
    //    which is later updated in-place by Q_ta. Drop consumed single-use engine immediately.
    let mut shared_engine = shared_engine;
    let ts_conv = std::time::Instant::now();
    let mut conv = vec![0_u64; out_count * w];
    match shared_engine.take() {
        Some(StageEngine::Shared(eng)) => {
            eng.middle_product_blocks(spec, &r_t[w..], n_r - 1, out_count, &mut conv)
                .map_err(|msg| FactorResult {
                    found: false,
                    fft_error: true,
                    stage: "stage2".to_string(),
                    detail: msg,
                    ..Default::default()
                })?;
            stats.maxerr = stats.maxerr.max(eng.maxerr());
        }
        Some(StageEngine::Consume(slot)) => {
            if let Some(eng) = slot.as_ref() {
                eng.middle_product_blocks(spec, &r_t[w..], n_r - 1, out_count, &mut conv)
                    .map_err(|msg| FactorResult {
                        found: false,
                        fft_error: true,
                        stage: "stage2".to_string(),
                        detail: msg,
                        ..Default::default()
                    })?;
                stats.ffts_consumed += eng.fft_count();
                stats.maxerr = stats.maxerr.max(eng.maxerr());
                if eds_profile_enabled() {
                    stats.conv_prof.accumulate(&eng.profile_stats());
                }
            }
            *slot = None;
        }
        None => {
            let mut prod = vec![0_u64; 2 * w];
            let mut tmp = vec![0_u64; w];
            let mut acc = vec![0_u64; w];
            let mut sum_next = vec![0_u64; w];
            for s in 0..out_count {
                acc.fill(0);
                for idx in 0..n_u {
                    let r_off = 1 + s + (n_u - 1 - idx);
                    spec.mul_mod_scratch(
                        &u_hat[idx * w..(idx + 1) * w],
                        &r_t[r_off * w..(r_off + 1) * w],
                        &mut tmp,
                        &mut prod,
                    );
                    spec.add_mod(&acc, &tmp, &mut sum_next);
                    acc.copy_from_slice(&sum_next);
                }
                conv[s * w..(s + 1) * w].copy_from_slice(&acc);
            }
        }
    }
    stats.conv += ts_conv.elapsed().as_secs_f64();

    // 3a. Reconstruct gauge-scaled ta[u] = lam^{u*(u-1)/2} * a_t(u) and bucket products from r_t,
    //     then drop `r_t` BEFORE allocating `inv_ta` / `pref` to halve peak memory.
    let ts_ta = std::time::Instant::now();
    let mut ta = vec![0_u64; n_a * w];

    const SUB_BUCKETS: usize = 8;
    let par_workers = workers.max(1);
    let ta_chunks = if par_workers > 1 && (out_count >= 512 || out_count * w >= 16_384) {
        let min_pts = (8192 / w.max(1)).clamp(32, 128);
        par_workers.min(n_a / min_pts).max(1)
    } else {
        1
    };

    let mut buckets: Vec<(usize, usize)> = Vec::new();
    let mut bucket_prods: Vec<u64> = Vec::new();
    let mut chunk_bounds: Vec<(usize, usize)> = Vec::new();

    if ta_chunks <= 1 {
        let seed_a0 = curve.hat_psi_single(spec, -t_shift + u_min * (params.step as i128));
        let u_tri = u_min * (u_min - 1) / 2;
        let lam_pow = spec.pow_i128_mod(&params.lam, &params.inv_lam, u_tri);
        let mut prod = vec![0_u64; 2 * w];
        spec.mul_mod_scratch(&seed_a0, &lam_pow, &mut ta[0..w], &mut prod);
        for idx in 0..n_r {
            let (left, right) = ta.split_at_mut((idx + 1) * w);
            let prev = &left[idx * w..(idx + 1) * w];
            spec.mul_mod_scratch(prev, &r_t[idx * w..(idx + 1) * w], &mut right[0..w], &mut prod);
        }
        drop(r_t);
    } else {
        chunk_bounds.reserve(ta_chunks);
        let base_len = n_a / ta_chunks;
        let rem = n_a % ta_chunks;
        let mut cur_lo = 0usize;
        for c in 0..ta_chunks {
            let clen = base_len + usize::from(c < rem);
            let cur_hi = cur_lo + clen;
            chunk_bounds.push((cur_lo, cur_hi));
            let sb_base = clen / SUB_BUCKETS;
            let sb_rem = clen % SUB_BUCKETS;
            let mut b_lo = cur_lo;
            for b in 0..SUB_BUCKETS {
                let blen = sb_base + usize::from(b < sb_rem);
                if blen > 0 {
                    buckets.push((b_lo, b_lo + blen));
                    b_lo += blen;
                }
            }
            cur_lo = cur_hi;
        }
        bucket_prods.resize(buckets.len() * w, 0);

        std::thread::scope(|scope| {
            let mut ta_rest = &mut ta[..];
            let mut bp_rest = &mut bucket_prods[..];
            let r_t_ref = &r_t;
            let mut bucket_cursor = 0usize;

            for &(lo_c, hi_c) in &chunk_bounds {
                let clen = hi_c - lo_c;
                let (ta_ch, ta_tail) = ta_rest.split_at_mut(clen * w);
                ta_rest = ta_tail;

                let start_b = bucket_cursor;
                while bucket_cursor < buckets.len() && buckets[bucket_cursor].1 <= hi_c {
                    bucket_cursor += 1;
                }
                let nb_c = bucket_cursor - start_b;
                let (bp_ch, bp_tail) = bp_rest.split_at_mut(nb_c * w);
                bp_rest = bp_tail;
                let local_buckets = &buckets[start_b..bucket_cursor];

                scope.spawn(move || {
                    let mut prod = vec![0_u64; 2 * w];
                    let u_idx = u_min + (lo_c as i128);
                    let seed_a0 = curve.hat_psi_single(spec, -t_shift + u_idx * (params.step as i128));
                    let u_tri = u_idx * (u_idx - 1) / 2;
                    let lam_pow = spec.pow_i128_mod(&params.lam, &params.inv_lam, u_tri);
                    spec.mul_mod_scratch(&seed_a0, &lam_pow, &mut ta_ch[0..w], &mut prod);
                    for j in 0..(clen - 1) {
                        let (left, right) = ta_ch.split_at_mut((j + 1) * w);
                        let prev = &left[j * w..(j + 1) * w];
                        spec.mul_mod_scratch(
                            prev,
                            &r_t_ref[(lo_c + j) * w..(lo_c + j + 1) * w],
                            &mut right[0..w],
                            &mut prod,
                        );
                    }

                    let mut tmp_bp = vec![0_u64; w];
                    for (bi, &(b_lo, b_hi)) in local_buckets.iter().enumerate() {
                        let mut acc_b = spec.one();
                        for g_idx in b_lo..b_hi {
                            let l_idx = g_idx - lo_c;
                            spec.mul_mod_scratch(&acc_b, &ta_ch[l_idx * w..(l_idx + 1) * w], &mut tmp_bp, &mut prod);
                            acc_b.copy_from_slice(&tmp_bp);
                        }
                        bp_ch[bi * w..(bi + 1) * w].copy_from_slice(&acc_b);
                    }
                });
            }
        });
        drop(r_t);
    }

const INV_TILE: usize = 256;

/// Sliding 256-element batch-inversion window over `ta[0..n_a]` so Step 4 (`Q_ta`) never keeps
/// full `n_a`-element `inv_ta` or `pref` buffers in memory.
struct TaInvWindow<'a> {
    spec: &'a MpSpec,
    target: &'a TargetSpec,
    ta: &'a [u64],
    n_a: usize,
    inv_buf: Vec<u64>,
    pref_buf: Vec<u64>,
    prod: Vec<u64>,
    start: usize,
    len: usize,
}

impl<'a> TaInvWindow<'a> {
    fn new(spec: &'a MpSpec, target: &'a TargetSpec, ta: &'a [u64]) -> Self {
        let w = spec.limbs;
        let max_tile = INV_TILE + 1;
        Self {
            spec,
            target,
            ta,
            n_a: ta.len() / w,
            inv_buf: vec![0_u64; max_tile * w],
            pref_buf: vec![0_u64; max_tile * w],
            prod: vec![0_u64; 2 * w],
            start: 0,
            len: 0,
        }
    }

    fn refill(&mut self, from: usize, min_needed: usize) -> Result<(), FactorResult> {
        let w = self.spec.limbs;
        let cnt = (self.n_a - from).min(INV_TILE + min_needed.saturating_sub(1));
        let one = self.spec.one();
        let ta_sl = &self.ta[from * w..(from + cnt) * w];
        self.spec.alpha_seeded_batch_inv_target(
            ta_sl,
            cnt,
            &one,
            &mut self.inv_buf[..cnt * w],
            &mut self.pref_buf[..cnt * w],
            &mut self.prod,
            self.target,
            "Tool 3 ta invert",
            "stage2-tool3",
        )?;
        self.start = from;
        self.len = cnt;
        Ok(())
    }

    #[inline]
    fn ensure_pair(&mut self, idx: usize, need_next: bool) -> Result<(), FactorResult> {
        let req_end = idx + usize::from(need_next) + 1;
        if self.len == 0 || idx < self.start || req_end > self.start + self.len {
            self.refill(idx, 1 + usize::from(need_next))?;
        }
        Ok(())
    }

    #[inline]
    fn ensure_one(&mut self, idx: usize) -> Result<(), FactorResult> {
        if self.len == 0 || idx < self.start || idx >= self.start + self.len {
            self.refill(idx, 1)?;
        }
        Ok(())
    }

    #[inline(always)]
    fn get(&self, idx: usize) -> &[u64] {
        let w = self.spec.limbs;
        let off = (idx - self.start) * w;
        &self.inv_buf[off..off + w]
    }
}

    // 3b & 4. Stream `inv_ta` via two 256-element sliding batch-inversion windows (`lo` and `hi`)
    // and multiply conv[s] in-place by Q_ta(i) * lam^{-exp_lam(i, m_cur)}, eliminating `inv_ta` + `pref`.
    stats.ta_inv += ts_ta.elapsed().as_secs_f64();
    let ts_q = std::time::Instant::now();
    let q_chunks = if ta_chunks > 1 && (out_count >= 512 || out_count * w >= 16_384) {
        let min_q = (8192 / w.max(1)).clamp(32, 64);
        ta_chunks.min(out_count / min_q).max(1)
    } else {
        1
    };

    if q_chunks <= 1 {
        let mut prod = vec![0_u64; 2 * w];
        // Initial P_ta at i_lo: prod_{u = i_lo - m ..= i_lo + m + 1} ta[u - u_min].
        let mut p_ta = spec.one();
        let mut tmp = vec![0_u64; w];
        for idx in 1..=(2 * m_cur + 2) {
            spec.mul_mod_scratch(&p_ta, &ta[idx * w..(idx + 1) * w], &mut tmp, &mut prod);
            p_ta.copy_from_slice(&tmp);
        }

        if apply_lam_undo {
            let e0 = exp_lam_i128(i_lo, m_cur);
            let mut g_undo = spec.pow_i128_mod(&params.inv_lam, &params.lam, e0);
            let d1_init = exp_lam_i128(i_lo + 1, m_cur) - e0;
            let mut step_g = spec.pow_i128_mod(&params.inv_lam, &params.lam, d1_init);
            let step_inc = spec.pow_u64_mod(&params.inv_lam, (2 * m_cur) as u64);

            let mut lo_win = TaInvWindow::new(spec, target, &ta);
            let mut hi_win = TaInvWindow::new(spec, target, &ta);
            let mut q_ta = vec![0_u64; w];
            let mut t2 = vec![0_u64; w];
            for s in 0..out_count {
                let idx_den_lo = s;
                let idx_den_hi = s + 2 * m_cur + 4;
                let has_next = s + 1 < out_count;
                lo_win.ensure_pair(idx_den_lo, has_next)?;
                hi_win.ensure_one(idx_den_hi)?;

                spec.mul_mod_scratch(&p_ta, lo_win.get(idx_den_lo), &mut tmp, &mut prod);
                spec.mul_mod_scratch(&tmp, hi_win.get(idx_den_hi), &mut q_ta, &mut prod);
                spec.mul_mod_scratch(&q_ta, &conv[s * w..(s + 1) * w], &mut t2, &mut prod);
                spec.mul_mod_scratch(&t2, &g_undo, &mut conv[s * w..(s + 1) * w], &mut prod);

                if has_next {
                    let idx_mul = s + 2 * m_cur + 3;
                    let idx_div = s + 1;
                    spec.mul_mod_scratch(&p_ta, &ta[idx_mul * w..(idx_mul + 1) * w], &mut tmp, &mut prod);
                    spec.mul_mod_scratch(&tmp, lo_win.get(idx_div), &mut p_ta, &mut prod);

                    spec.mul_mod_scratch(&g_undo, &step_g, &mut tmp, &mut prod);
                    g_undo.copy_from_slice(&tmp);
                    spec.mul_mod_scratch(&step_g, &step_inc, &mut tmp, &mut prod);
                    step_g.copy_from_slice(&tmp);
                }
            }
        } else {
            let mut lo_win = TaInvWindow::new(spec, target, &ta);
            let mut hi_win = TaInvWindow::new(spec, target, &ta);
            let mut q_ta = vec![0_u64; w];
            let mut t2 = vec![0_u64; w];
            for s in 0..out_count {
                let idx_den_lo = s;
                let idx_den_hi = s + 2 * m_cur + 4;
                let has_next = s + 1 < out_count;
                lo_win.ensure_pair(idx_den_lo, has_next)?;
                hi_win.ensure_one(idx_den_hi)?;

                spec.mul_mod_scratch(&p_ta, lo_win.get(idx_den_lo), &mut tmp, &mut prod);
                spec.mul_mod_scratch(&tmp, hi_win.get(idx_den_hi), &mut q_ta, &mut prod);
                spec.mul_mod_scratch(&q_ta, &conv[s * w..(s + 1) * w], &mut t2, &mut prod);
                conv[s * w..(s + 1) * w].copy_from_slice(&t2);

                if has_next {
                    let idx_mul = s + 2 * m_cur + 3;
                    let idx_div = s + 1;
                    spec.mul_mod_scratch(&p_ta, &ta[idx_mul * w..(idx_mul + 1) * w], &mut tmp, &mut prod);
                    spec.mul_mod_scratch(&tmp, lo_win.get(idx_div), &mut p_ta, &mut prod);
                }
            }
        }
    } else {
        let step_inc = if apply_lam_undo {
            spec.pow_u64_mod(&params.inv_lam, (2 * m_cur) as u64)
        } else {
            Vec::new()
        };
        let q_len = out_count.div_ceil(q_chunks);
        let ta_ref = &ta;
        let buckets_ref = &buckets;
        let bp_ref = &bucket_prods;
        let step_inc_ref = &step_inc;

        let mut chunk_errs: Vec<Option<FactorResult>> = Vec::with_capacity(q_chunks);
        std::thread::scope(|scope| {
            let mut s_lo = 0usize;
            let mut handles = Vec::with_capacity(q_chunks);
            for ch in conv.chunks_mut(q_len * w) {
                let cnt = ch.len() / w;
                let my_slo = s_lo;
                s_lo += cnt;
                handles.push(scope.spawn(move || -> Option<FactorResult> {
                    let mut prod = vec![0_u64; 2 * w];
                    let mut tmp = vec![0_u64; w];
                    let mut q_ta = vec![0_u64; w];
                    let mut t2 = vec![0_u64; w];

                    let range_lo = my_slo + 1;
                    let range_hi = my_slo + 2 * m_cur + 3;
                    let mut p_ta = spec.one();
                    for (bi, &(b_lo, b_hi)) in buckets_ref.iter().enumerate() {
                        let ov_lo = range_lo.max(b_lo);
                        let ov_hi = range_hi.min(b_hi);
                        if ov_lo >= ov_hi {
                            continue;
                        }
                        if ov_lo == b_lo && ov_hi == b_hi {
                            spec.mul_mod_scratch(&p_ta, &bp_ref[bi * w..(bi + 1) * w], &mut tmp, &mut prod);
                            p_ta.copy_from_slice(&tmp);
                        } else {
                            for j in ov_lo..ov_hi {
                                spec.mul_mod_scratch(&p_ta, &ta_ref[j * w..(j + 1) * w], &mut tmp, &mut prod);
                                p_ta.copy_from_slice(&tmp);
                            }
                        }
                    }

                    let mut lo_win = TaInvWindow::new(spec, target, ta_ref);
                    let mut hi_win = TaInvWindow::new(spec, target, ta_ref);

                    if apply_lam_undo {
                        let i_chunk = i_lo + (my_slo as i128);
                        let e_c = exp_lam_i128(i_chunk, m_cur);
                        let mut g_undo = spec.pow_i128_mod(&params.inv_lam, &params.lam, e_c);
                        let d1_c = exp_lam_i128(i_chunk + 1, m_cur) - e_c;
                        let mut step_g = spec.pow_i128_mod(&params.inv_lam, &params.lam, d1_c);

                        for local_s in 0..cnt {
                            let s = my_slo + local_s;
                            let idx_den_lo = s;
                            let idx_den_hi = s + 2 * m_cur + 4;
                            let has_next = local_s + 1 < cnt;
                            if let Err(res) = lo_win.ensure_pair(idx_den_lo, has_next) {
                                return Some(res);
                            }
                            if let Err(res) = hi_win.ensure_one(idx_den_hi) {
                                return Some(res);
                            }
                            spec.mul_mod_scratch(&p_ta, lo_win.get(idx_den_lo), &mut tmp, &mut prod);
                            spec.mul_mod_scratch(&tmp, hi_win.get(idx_den_hi), &mut q_ta, &mut prod);
                            spec.mul_mod_scratch(&q_ta, &ch[local_s * w..(local_s + 1) * w], &mut t2, &mut prod);
                            spec.mul_mod_scratch(&t2, &g_undo, &mut ch[local_s * w..(local_s + 1) * w], &mut prod);

                            if has_next {
                                let idx_mul = s + 2 * m_cur + 3;
                                let idx_div = s + 1;
                                spec.mul_mod_scratch(
                                    &p_ta,
                                    &ta_ref[idx_mul * w..(idx_mul + 1) * w],
                                    &mut tmp,
                                    &mut prod,
                                );
                                spec.mul_mod_scratch(
                                    &tmp,
                                    lo_win.get(idx_div),
                                    &mut p_ta,
                                    &mut prod,
                                );

                                spec.mul_mod_scratch(&g_undo, &step_g, &mut tmp, &mut prod);
                                g_undo.copy_from_slice(&tmp);
                                spec.mul_mod_scratch(&step_g, step_inc_ref, &mut tmp, &mut prod);
                                step_g.copy_from_slice(&tmp);
                            }
                        }
                    } else {
                        for local_s in 0..cnt {
                            let s = my_slo + local_s;
                            let idx_den_lo = s;
                            let idx_den_hi = s + 2 * m_cur + 4;
                            let has_next = local_s + 1 < cnt;
                            if let Err(res) = lo_win.ensure_pair(idx_den_lo, has_next) {
                                return Some(res);
                            }
                            if let Err(res) = hi_win.ensure_one(idx_den_hi) {
                                return Some(res);
                            }
                            spec.mul_mod_scratch(&p_ta, lo_win.get(idx_den_lo), &mut tmp, &mut prod);
                            spec.mul_mod_scratch(&tmp, hi_win.get(idx_den_hi), &mut q_ta, &mut prod);
                            spec.mul_mod_scratch(&q_ta, &ch[local_s * w..(local_s + 1) * w], &mut t2, &mut prod);
                            ch[local_s * w..(local_s + 1) * w].copy_from_slice(&t2);

                            if has_next {
                                let idx_mul = s + 2 * m_cur + 3;
                                let idx_div = s + 1;
                                spec.mul_mod_scratch(
                                    &p_ta,
                                    &ta_ref[idx_mul * w..(idx_mul + 1) * w],
                                    &mut tmp,
                                    &mut prod,
                                );
                                spec.mul_mod_scratch(
                                    &tmp,
                                    lo_win.get(idx_div),
                                    &mut p_ta,
                                    &mut prod,
                                );
                            }
                        }
                    }
                    None
                }));
            }
            for h in handles {
                chunk_errs.push(h.join().unwrap());
            }
        });
        if let Some(res) = pick_preferred_factor_err(chunk_errs.into_iter().flatten()) {
            return Err(res);
        }
    }

    stats.q_ta += ts_q.elapsed().as_secs_f64();
    Ok(conv)
}

#[allow(clippy::too_many_arguments)]
fn eval_shifted_theta(
    spec: &MpSpec,
    curve: &EdsCurveState,
    target: &TargetSpec,
    params: &DirectRatioParams,
    u_hat: &[u64],
    m_cur: usize,
    t_shift: i128,
    i_lo: i128,
    i_hi: i128,
    shared_engine: Option<StageEngine<'_>>,
    workers: usize,
    stats: &mut ShiftStats,
) -> Result<Vec<u64>, FactorResult> {
    eval_shifted_theta_core(
        spec,
        curve,
        target,
        params,
        u_hat,
        m_cur,
        t_shift,
        i_lo,
        i_hi,
        shared_engine,
        true,
        workers,
        stats,
    )
}

/// P2 gauge scalar `gamma_m = lam^{C_m} / P_1`, `C_m = (2*m^3 - 3*m^2 - 17*m - 18) / 6`.
#[inline]
fn gamma_m_scalar(
    spec: &MpSpec,
    params: &DirectRatioParams,
    inv_psi_1d: &[u64],
    m: usize,
) -> Vec<u64> {
    let m128 = m as i128;
    let c_m = (2 * m128 * m128 * m128 - 3 * m128 * m128 - 17 * m128 - 18) / 6;
    let lam_cm = spec.pow_i128_mod(&params.lam, &params.inv_lam, c_m);
    let mut out = vec![0_u64; spec.limbs];
    spec.mul_mod(&lam_cm, inv_psi_1d, &mut out);
    out
}

/// Convert ordinary `Theta_{m,k}` into gauge-normalized `tilde_Theta_{m,k} = lam^{(2m-1)k(k+1)/2} * Theta_{m,k}`.
fn theta_to_norm_theta(
    spec: &MpSpec,
    params: &DirectRatioParams,
    theta: &[u64],
    m: usize,
) -> Vec<u64> {
    let w = spec.limbs;
    debug_assert_eq!(theta.len(), (m + 1) * w);
    let mut out = vec![0_u64; (m + 1) * w];
    let mut prod = vec![0_u64; 2 * w];
    let mut tmp = vec![0_u64; w];
    let lam_2m1 = spec.pow_i128_mod(&params.lam, &params.inv_lam, 2 * (m as i128) - 1);
    let mut g = spec.one();
    let mut step = lam_2m1.clone();
    for k in 0..=m {
        spec.mul_mod_scratch(&theta[k * w..(k + 1) * w], &g, &mut out[k * w..(k + 1) * w], &mut prod);
        if k < m {
            spec.mul_mod_scratch(&g, &step, &mut tmp, &mut prod);
            g.copy_from_slice(&tmp);
            spec.mul_mod_scratch(&step, &lam_2m1, &mut tmp, &mut prod);
            step.copy_from_slice(&tmp);
        }
    }
    out
}

/// Build universal tables `r_tab[1..=2*max_m+2]` (`R_j = lam^j P_{j+1}/P_j`) and
/// `lcal_tab[1..=2*max_m+2]` (storing `Lcal_j = T_{j+1}/Fcal_j` at slot `j+1`, `0 <= j <= 2*max_m+1`)
/// via in-place chunked prefix-suffix factorial inversion.
fn build_universal_r_and_lcal(
    spec: &MpSpec,
    curve: &EdsCurveState,
    target: &TargetSpec,
    params: &DirectRatioParams,
    max_m: usize,
    workers: usize,
) -> Result<(Vec<u64>, Vec<u64>, f64, f64), FactorResult> {
    let w = spec.limbs;
    let max_j = 2 * max_m + 1;
    let n_t = max_j + 1; // 2*max_m + 2

    let t0_r = std::time::Instant::now();
    let mut r_tab = vec![0_u64; (n_t + 1) * w];
    params.stream_progression_parallel(
        spec,
        curve,
        target,
        0,
        1,
        n_t,
        workers,
        &mut r_tab[w..(n_t + 1) * w],
    )?;
    let dt_r = t0_r.elapsed().as_secs_f64();

    let t0_l = std::time::Instant::now();
    let mut lcal_tab = vec![0_u64; (n_t + 1) * w];
    // 1. Reconstruct T_j = lam^{tau(j)} P_j into lcal_tab[1..=n_t] using T_{j+1} = T_j * R_j.
    let recon_parts = if workers > 1 && n_t * w >= 8192 {
        workers.min(n_t / 64).max(1)
    } else {
        1
    };
    if recon_parts <= 1 {
        let mut prod = vec![0_u64; 2 * w];
        lcal_tab[w..2 * w].copy_from_slice(&params.psi_s);
        for j in 1..n_t {
            let (left, right) = lcal_tab.split_at_mut((j + 1) * w);
            spec.mul_mod_scratch(
                &left[j * w..(j + 1) * w],
                &r_tab[j * w..(j + 1) * w],
                &mut right[..w],
                &mut prod,
            );
        }
    } else {
        let ch_len = n_t.div_ceil(recon_parts);
        let r_ref = &r_tab;
        std::thread::scope(|scope| {
            let mut j_base = 1usize;
            for t_ch in lcal_tab[w..(n_t + 1) * w].chunks_mut(ch_len * w) {
                let cnt = t_ch.len() / w;
                let my_j = j_base;
                j_base += cnt;
                scope.spawn(move || {
                    let mut l_prod = vec![0_u64; 2 * w];
                    if my_j == 1 {
                        t_ch[..w].copy_from_slice(&params.psi_s);
                    } else {
                        let mj = my_j as i128;
                        let p_val = curve.hat_psi_single(spec, mj * (params.step as i128));
                        let tau_j = mj * (mj - 1) / 2;
                        let lam_tau = spec.pow_i128_mod(&params.lam, &params.inv_lam, tau_j);
                        spec.mul_mod_scratch(&p_val, &lam_tau, &mut t_ch[..w], &mut l_prod);
                    }
                    for loc in 0..(cnt - 1) {
                        let (left, right) = t_ch.split_at_mut((loc + 1) * w);
                        spec.mul_mod_scratch(
                            &left[loc * w..(loc + 1) * w],
                            &r_ref[(my_j + loc) * w..(my_j + loc + 1) * w],
                            &mut right[..w],
                            &mut l_prod,
                        );
                    }
                });
            }
        });
    }

    // 2. Invert Fcal_J = prod_{l=1..=max_j} T_l and transform T -> Lcal[0..=max_j] IN PLACE at slots 1..=max_j+1.
    let f_parts = if workers > 1 && max_j >= 128 && max_j * w >= 8192 {
        workers.min(max_j / 64).max(1)
    } else {
        1
    };
    if f_parts <= 1 {
        let mut prod = vec![0_u64; 2 * w];
        let mut f_tot = spec.one();
        let mut tmp = vec![0_u64; w];
        for l in 1..=max_j {
            spec.mul_mod_scratch(&f_tot, &lcal_tab[l * w..(l + 1) * w], &mut tmp, &mut prod);
            f_tot.copy_from_slice(&tmp);
        }
        let mut run_inv = match spec.invert_for_target_res(
            &f_tot,
            &target.n,
            "Tool 3 P2 Fcal_max invert",
            "stage2-tool3",
        ) {
            Ok(v) => v,
            Err(res) => {
                if res.found {
                    return Err(res);
                }
                // All T_1..=T_{max_j} are still intact inside lcal_tab!
                return Err(recover_batch_factor(
                    spec,
                    target,
                    &lcal_tab[w..(max_j + 1) * w],
                    max_j,
                    "Tool 3 P2 Fcal_max invert",
                    "stage2-tool3",
                ));
            }
        };
        let mut l_val = vec![0_u64; w];
        for j in (0..=max_j).rev() {
            spec.mul_mod_scratch(
                &lcal_tab[(j + 1) * w..(j + 2) * w],
                &run_inv,
                &mut l_val,
                &mut prod,
            );
            if j > 0 {
                spec.mul_mod_scratch(
                    &run_inv,
                    &lcal_tab[j * w..(j + 1) * w],
                    &mut tmp,
                    &mut prod,
                );
                run_inv.copy_from_slice(&tmp);
            }
            lcal_tab[(j + 1) * w..(j + 2) * w].copy_from_slice(&l_val);
        }
    } else {
        let total_j = max_j + 1; // j in 0..=max_j
        let ch_len = total_j.div_ceil(f_parts);
        let mut bounds: Vec<(usize, usize)> = Vec::with_capacity(f_parts);
        let mut cur_lo = 0usize;
        while cur_lo <= max_j {
            let cur_hi = (cur_lo + ch_len - 1).min(max_j);
            bounds.push((cur_lo, cur_hi));
            cur_lo = cur_hi + 1;
        }
        let act_parts = bounds.len();
        let t_ref = &lcal_tab;
        let mut chunk_prods: Vec<Vec<u64>> = Vec::with_capacity(act_parts);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(act_parts);
            for &(lo_j, hi_j) in &bounds {
                handles.push(scope.spawn(move || {
                    let mut l_prod = vec![0_u64; 2 * w];
                    let mut acc = spec.one();
                    let mut tmp = vec![0_u64; w];
                    for l in lo_j.max(1)..=hi_j {
                        spec.mul_mod_scratch(&acc, &t_ref[l * w..(l + 1) * w], &mut tmp, &mut l_prod);
                        acc.copy_from_slice(&tmp);
                    }
                    acc
                }));
            }
            for h in handles {
                chunk_prods.push(h.join().unwrap());
            }
        });

        let mut prod = vec![0_u64; 2 * w];
        let mut tmp = vec![0_u64; w];
        let mut f_tot = spec.one();
        for cp in &chunk_prods {
            spec.mul_mod_scratch(&f_tot, cp, &mut tmp, &mut prod);
            f_tot.copy_from_slice(&tmp);
        }
        let mut run_inv = match spec.invert_for_target_res(
            &f_tot,
            &target.n,
            "Tool 3 P2 Fcal_max invert",
            "stage2-tool3",
        ) {
            Ok(v) => v,
            Err(res) => {
                if res.found {
                    return Err(res);
                }
                return Err(recover_batch_factor(
                    spec,
                    target,
                    &lcal_tab[w..(max_j + 1) * w],
                    max_j,
                    "Tool 3 P2 Fcal_max invert",
                    "stage2-tool3",
                ));
            }
        };
        let mut inv_after = vec![vec![0_u64; w]; act_parts];
        for c in (0..act_parts).rev() {
            inv_after[c].copy_from_slice(&run_inv);
            if c > 0 {
                spec.mul_mod_scratch(&run_inv, &chunk_prods[c], &mut tmp, &mut prod);
                run_inv.copy_from_slice(&tmp);
            }
        }

        // Backward overwrite in disjoint mutable chunks covering slots (lo_j + 1)..=(hi_j + 1).
        std::thread::scope(|scope| {
            let mut rem = &mut lcal_tab[w..(max_j + 2) * w];
            for (c, &(lo_j, hi_j)) in bounds.iter().enumerate() {
                let cnt = hi_j - lo_j + 1;
                let (ch, tail) = rem.split_at_mut(cnt * w);
                rem = tail;
                let mut my_inv = inv_after[c].clone();
                scope.spawn(move || {
                    let mut l_prod = vec![0_u64; 2 * w];
                    let mut l_tmp = vec![0_u64; w];
                    let mut l_val = vec![0_u64; w];
                    for loc in (0..cnt).rev() {
                        spec.mul_mod_scratch(
                            &ch[loc * w..(loc + 1) * w],
                            &my_inv,
                            &mut l_val,
                            &mut l_prod,
                        );
                        if loc > 0 {
                            spec.mul_mod_scratch(
                                &my_inv,
                                &ch[(loc - 1) * w..loc * w],
                                &mut l_tmp,
                                &mut l_prod,
                            );
                            my_inv.copy_from_slice(&l_tmp);
                        }
                        ch[loc * w..(loc + 1) * w].copy_from_slice(&l_val);
                    }
                });
            }
        });
    }
    let dt_l = t0_l.elapsed().as_secs_f64();
    Ok((r_tab, lcal_tab, dt_r, dt_l))
}

/// Build collapsed `u_hat[0..2*m+2]` directly from gauge-normalized `theta_tilde[0..=m]`, `r_tab`, and `lcal_tab`.
#[allow(clippy::too_many_arguments)]
fn build_collapsed_filter_norm(
    spec: &MpSpec,
    params: &DirectRatioParams,
    inv_psi_1d: &[u64],
    theta_tilde: &[u64],
    m: usize,
    r_tab: &[u64],
    lcal_tab: &[u64],
    include_gamma: bool,
    workers: usize,
) -> Vec<u64> {
    let w = spec.limbs;
    let n_u = 2 * m + 2;
    let mut u_hat = vec![0_u64; n_u * w];
    let gamma_opt = include_gamma.then(|| gamma_m_scalar(spec, params, inv_psi_1d, m));
    let k_count = m + 1;
    let n_threads = if workers > 1 && (k_count >= 256 || k_count * w >= 4096) {
        workers.min(k_count / 32).max(1)
    } else {
        1
    };

    if n_threads <= 1 {
        let mut prod = vec![0_u64; 2 * w];
        let mut t1 = vec![0_u64; w];
        let mut a_val = vec![0_u64; w];
        let mut neg_a = vec![0_u64; w];
        for k in 0..=m {
            let a = m - k;
            let b = m + k + 1;
            // Lcal[j] is stored at lcal_tab[(j + 1) * w..].
            spec.mul_mod_scratch(
                &theta_tilde[k * w..(k + 1) * w],
                &lcal_tab[(a + 1) * w..(a + 2) * w],
                &mut t1,
                &mut prod,
            );
            spec.mul_mod_scratch(
                &t1,
                &lcal_tab[(b + 1) * w..(b + 2) * w],
                &mut a_val,
                &mut prod,
            );
            if let Some(ref gm) = gamma_opt {
                spec.mul_mod_scratch(&a_val, gm, &mut t1, &mut prod);
                a_val.copy_from_slice(&t1);
            }
            if (a & 1) == 1 {
                spec.neg_mod(&a_val, &mut t1);
                a_val.copy_from_slice(&t1);
            }
            spec.neg_mod(&a_val, &mut neg_a);
            spec.mul_mod_scratch(
                &neg_a,
                &r_tab[(b + 1) * w..(b + 2) * w],
                &mut u_hat[(m + 1 + k) * w..(m + 2 + k) * w],
                &mut prod,
            );
            spec.mul_mod_scratch(
                &a_val,
                &r_tab[(a + 1) * w..(a + 2) * w],
                &mut u_hat[(m - k) * w..(m - k + 1) * w],
                &mut prod,
            );
        }
    } else {
        let (lo_half, hi_half) = u_hat.split_at_mut((m + 1) * w);
        let chunk_k = k_count.div_ceil(n_threads);
        let gamma_ref = gamma_opt.as_deref();
        std::thread::scope(|scope| {
            let mut k_lo = 0usize;
            for (hi_ch, lo_ch) in hi_half.chunks_mut(chunk_k * w).zip(lo_half.rchunks_mut(chunk_k * w)) {
                let cnt = hi_ch.len() / w;
                let my_klo = k_lo;
                k_lo += cnt;
                scope.spawn(move || {
                    let mut prod = vec![0_u64; 2 * w];
                    let mut t1 = vec![0_u64; w];
                    let mut a_val = vec![0_u64; w];
                    let mut neg_a = vec![0_u64; w];
                    for local_k in 0..cnt {
                        let k = my_klo + local_k;
                        let a = m - k;
                        let b = m + k + 1;
                        spec.mul_mod_scratch(
                            &theta_tilde[k * w..(k + 1) * w],
                            &lcal_tab[(a + 1) * w..(a + 2) * w],
                            &mut t1,
                            &mut prod,
                        );
                        spec.mul_mod_scratch(
                            &t1,
                            &lcal_tab[(b + 1) * w..(b + 2) * w],
                            &mut a_val,
                            &mut prod,
                        );
                        if let Some(gm) = gamma_ref {
                            spec.mul_mod_scratch(&a_val, gm, &mut t1, &mut prod);
                            a_val.copy_from_slice(&t1);
                        }
                        if (a & 1) == 1 {
                            spec.neg_mod(&a_val, &mut t1);
                            a_val.copy_from_slice(&t1);
                        }
                        spec.neg_mod(&a_val, &mut neg_a);
                        spec.mul_mod_scratch(
                            &neg_a,
                            &r_tab[(b + 1) * w..(b + 2) * w],
                            &mut hi_ch[local_k * w..(local_k + 1) * w],
                            &mut prod,
                        );
                        let rev_idx = cnt - 1 - local_k;
                        spec.mul_mod_scratch(
                            &a_val,
                            &r_tab[(a + 1) * w..(a + 2) * w],
                            &mut lo_ch[rev_idx * w..(rev_idx + 1) * w],
                            &mut prod,
                        );
                    }
                });
            }
        });
    }
    u_hat
}

/// Apply P2 even-lift scalar & triangular gauge factor `gamma_m^f * lam^{-k(k+1)/2 - r*m - f*e_m}`
/// to `theta_tilde[0..=m_new]` in-place (with parallel worker chunking).
#[allow(clippy::too_many_arguments)]
fn apply_even_lift_gauge_inplace(
    spec: &MpSpec,
    params: &DirectRatioParams,
    inv_psi_1d: &[u64],
    theta_tilde: &mut [u64],
    m_cur: usize,
    f_even: usize,
    m_new: usize,
    workers: usize,
) {
    let w = spec.limbs;
    let m128 = m_cur as i128;
    let f128 = f_even as i128;
    let r128 = f128 / 2;
    let e_m = (m128 * m128 * m128 - 10 * m128 - 12) / 3;
    let base_exp = -r128 * m128 - f128 * e_m;
    let lam_base = spec.pow_i128_mod(&params.lam, &params.inv_lam, base_exp);
    let gamma_m = gamma_m_scalar(spec, params, inv_psi_1d, m_cur);
    let gamma_f = spec.pow_u64_mod(&gamma_m, f_even as u64);
    let mut c_stage = vec![0_u64; w];
    spec.mul_mod(&lam_base, &gamma_f, &mut c_stage);

    let total_k = m_new + 1;
    let min_k = (4096 / w.max(1)).clamp(32, 256);
    let k_par = workers.min(total_k / min_k).max(1);

    if k_par <= 1 {
        let mut prod = vec![0_u64; 2 * w];
        let mut tmp = vec![0_u64; w];
        let mut g_k = c_stage;
        let mut step_k = params.inv_lam.clone();
        for k in 0..=m_new {
            let slot = &mut theta_tilde[k * w..(k + 1) * w];
            spec.mul_mod_scratch(slot, &g_k, &mut tmp, &mut prod);
            slot.copy_from_slice(&tmp);
            if k < m_new {
                spec.mul_mod_scratch(&g_k, &step_k, &mut tmp, &mut prod);
                g_k.copy_from_slice(&tmp);
                spec.mul_mod_scratch(&step_k, &params.inv_lam, &mut tmp, &mut prod);
                step_k.copy_from_slice(&tmp);
            }
        }
    } else {
        let k_chunk = total_k.div_ceil(k_par);
        let c_ref = &c_stage;
        std::thread::scope(|scope| {
            let mut k_base = 0usize;
            for ch in theta_tilde[..total_k * w].chunks_mut(k_chunk * w) {
                let cnt = ch.len() / w;
                let my_k = k_base;
                k_base += cnt;
                scope.spawn(move || {
                    let mut prod = vec![0_u64; 2 * w];
                    let mut tmp = vec![0_u64; w];
                    let mk = my_k as i128;
                    let tri = mk * (mk + 1) / 2;
                    let lam_tri = spec.pow_i128_mod(&params.inv_lam, &params.lam, tri);
                    let mut g_k = vec![0_u64; w];
                    spec.mul_mod_scratch(c_ref, &lam_tri, &mut g_k, &mut prod);
                    let mut step_k = spec.pow_u64_mod(&params.inv_lam, (my_k + 1) as u64);
                    for local_k in 0..cnt {
                        let slot = &mut ch[local_k * w..(local_k + 1) * w];
                        spec.mul_mod_scratch(slot, &g_k, &mut tmp, &mut prod);
                        slot.copy_from_slice(&tmp);
                        if local_k + 1 < cnt {
                            spec.mul_mod_scratch(&g_k, &step_k, &mut tmp, &mut prod);
                            g_k.copy_from_slice(&tmp);
                            spec.mul_mod_scratch(&step_k, &params.inv_lam, &mut tmp, &mut prod);
                            step_k.copy_from_slice(&tmp);
                        }
                    }
                });
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn build_tool3_stage_engine(
    spec: &MpSpec,
    shared_crt: &Option<Arc<FlintCrtSharedCtx>>,
    u_hat: &Arc<Vec<u64>>,
    m_cur: usize,
    m_new: usize,
    per_shift_workers: usize,
    eng_build_sec: &mut f64,
) -> Result<Option<MiddleProductEngine>, FactorResult> {
    let n_u_stage = 2 * m_cur + 2;
    if m_cur < 24 {
        return Ok(None);
    }
    let te = std::time::Instant::now();
    let max_crt_depth = shared_crt.as_ref().map_or(20, |c| c.max_depth);
    let min_stage_l = (n_u_stage + n_u_stage / 2).max(256).next_power_of_two();
    let base_cap = if max_crt_depth >= 26 {
        1usize << max_crt_depth.min(30)
    } else {
        1usize << 24
    };
    let cap_st = (1usize << max_crt_depth).min(min_stage_l.max(base_cap));
    let single_block_l = (n_u_stage + (2 * m_new + 2) + 4)
        .next_power_of_two()
        .min(cap_st);
    let depth_st = (single_block_l.max(min_stage_l).trailing_zeros() as usize)
        .max(8)
        .min(max_crt_depth);
    let l_st = 1usize << depth_st;
    let crt_cnt = shared_crt.as_ref().map_or_else(
        || crate::stage2::eds_bgs::poly_conv::crt_prime_count(spec.p, n_u_stage),
        |c| c.primes.len(),
    );
    let cache_depth = shared_crt.as_ref().map_or(max_crt_depth, |c| c.fft_cache_depth);
    let stage_streamed =
        depth_st > cache_depth || (crt_cnt as u64) * (l_st as u64) * 8 > 512 * 1024 * 1024;
    let wave_cap = if m_new >= 9_000_000 { 4 } else { 8 };
    let eng = MiddleProductEngine::build_with_shared_owned_wave_opts(
        shared_crt.clone(),
        spec,
        std::sync::Arc::clone(u_hat),
        n_u_stage,
        depth_st,
        0,
        stage_streamed,
        per_shift_workers,
        wave_cap,
        Some(2 * m_new + 3),
    )
    .map_err(|detail| FactorResult {
        found: false,
        fft_error: true,
        stage: "stage2".to_string(),
        detail,
        ..Default::default()
    })?;
    *eng_build_sec += te.elapsed().as_secs_f64();
    Ok(Some(eng))
}

/// Execute Tool 3 over the prime-power wheel decomposition and return the Step-5 filter `u_hat`.
pub fn run_tool3(
    spec: &MpSpec,
    curve: &EdsCurveState,
    target: &TargetSpec,
    params: &DirectRatioParams,
    plan: &EdsWheelPlan,
    workers: usize,
) -> Result<Tool3Output, FactorResult> {
    run_tool3_with_shared(spec, curve, target, params, plan, workers, None)
}

/// Execute Tool 3 reusing an optional pre-initialized `FlintCrtSharedCtx` across all stages.
pub fn run_tool3_with_shared(
    spec: &MpSpec,
    curve: &EdsCurveState,
    target: &TargetSpec,
    params: &DirectRatioParams,
    plan: &EdsWheelPlan,
    workers: usize,
    shared_crt: Option<Arc<FlintCrtSharedCtx>>,
) -> Result<Tool3Output, FactorResult> {
    run_tool3_with_progress(spec, curve, target, params, plan, workers, shared_crt, None)
}

/// Execute Tool 3 reusing `FlintCrtSharedCtx` and invoking an optional `(done_work, total_work)` callback.
/// Uses the P2 gauge-normalized pipeline when an even suffix exists (unless `ECM_EDS_TOOL3_REF=1`).
#[allow(clippy::too_many_arguments)]
pub fn run_tool3_with_progress(
    spec: &MpSpec,
    curve: &EdsCurveState,
    target: &TargetSpec,
    params: &DirectRatioParams,
    plan: &EdsWheelPlan,
    workers: usize,
    shared_crt: Option<Arc<FlintCrtSharedCtx>>,
    progress_cb: Option<&mut dyn FnMut(usize, usize)>,
) -> Result<Tool3Output, FactorResult> {
    let force_ref = std::env::var("ECM_EDS_TOOL3_REF")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false);
    let prefix_cnt = plan.summands[1..]
        .iter()
        .rposition(|s| s.has_zero || !s.f.is_multiple_of(2))
        .map_or(0, |idx| idx + 1);
    let has_even_suffix = prefix_cnt < plan.summands.len().saturating_sub(1);
    if !force_ref && has_even_suffix {
        run_tool3_p2_with_progress(
            spec,
            curve,
            target,
            params,
            plan,
            prefix_cnt,
            workers,
            shared_crt,
            progress_cb,
        )
    } else {
        run_tool3_reference_with_progress(
            spec,
            curve,
            target,
            params,
            plan,
            workers,
            shared_crt,
            progress_cb,
        )
    }
}

fn emit_tool3_profile(
    dt_psi: f64,
    dt_f: f64,
    dt_stages: f64,
    eng_build_sec: f64,
    dt_fin: f64,
    shift_stats: ShiftStats,
    stage_profiles: Vec<Tool3StageProfile>,
) -> Option<Tool3Profile> {
    if !eds_profile_enabled() {
        return None;
    }
    let cp = &shift_stats.conv_prof;
    eprintln!(
        "[tool3-profile] psiD={dt_psi:.3}s F_IF={dt_f:.3}s stages={dt_stages:.3}s (eng_u={eng_build_sec:.3}s r_t={:.3}s ta_inv={:.3}s conv={:.3}s q_ta={:.3}s) final_u={dt_fin:.3}s ffts={} maxerr={:.4}",
        shift_stats.t1, shift_stats.ta_inv, shift_stats.conv, shift_stats.q_ta, shift_stats.ffts_consumed, shift_stats.maxerr
    );
    if cp.calls > 0 {
        eprintln!(
            "[tool3-conv-profile] calls={} blocks={} outputs={} L_max={} K_max={} recomputes={} reduce={:.3}s filter_fft={:.3}s seq_fft={:.3}s point_mul={:.3}s ifft={:.3}s transpose={:.3}s crt={:.3}s alloc={:.3}s worker_cpu={:.3}s p1_wall={:.3}s p2_wall={:.3}s",
            cp.calls,
            cp.blocks,
            cp.outputs,
            cp.l_len,
            cp.k_crt,
            cp.filter_fft_recomputes,
            cp.reduce_pack_cpu_sec,
            cp.filter_fft_cpu_sec,
            cp.seq_fft_cpu_sec,
            cp.point_mul_cpu_sec,
            cp.ifft_cpu_sec,
            cp.extract_transpose_cpu_sec,
            cp.crt_recon_cpu_sec,
            cp.worker_alloc_cpu_sec,
            cp.summed_worker_cpu_sec(),
            cp.pass1_wall_sec,
            cp.pass2_wall_sec,
        );
        eprintln!(
            "[tool3-p1-detail] filt_uniq={} seq_uniq={} filt_red={} seq_red={} overlap_reused={} fallback_red={} zero_mib={:.1} copy_mib={:.1} arith_cpu={:.3}s zero_copy_cpu={:.3}s",
            cp.filter_unique_elems,
            cp.seq_unique_elems,
            cp.filter_reductions,
            cp.seq_reductions,
            cp.overlap_reused_elems,
            cp.fallback_prime_reductions,
            cp.zeroed_bytes as f64 / (1024.0 * 1024.0),
            cp.copied_bytes as f64 / (1024.0 * 1024.0),
            cp.reduce_arith_cpu_sec,
            cp.reduce_zero_copy_cpu_sec,
        );
    }
    for sp in &stage_profiles {
        eprintln!(
            "[tool3-stage-{}] f={} r={} m={} workers={} par_shifts={} wall={:.3}s (eng_u={:.3}s r_t={:.3}s ta_inv={:.3}s conv={:.3}s q_ta={:.3}s)",
            sp.stage_idx,
            sp.f,
            sp.r_pairs,
            sp.m_new,
            sp.workers,
            sp.parallel_shifts,
            sp.wall_sec,
            sp.eng_build_sec,
            sp.t1_sec,
            sp.ta_inv_sec,
            sp.conv_sec,
            sp.q_ta_sec,
        );
    }
    Some(Tool3Profile {
        psi_d_sec: dt_psi,
        f_if_sec: dt_f,
        stages_sec: dt_stages,
        final_u_sec: dt_fin,
        conv_prof: shift_stats.conv_prof,
        stages: stage_profiles,
    })
}

fn estimate_tool3_stage_total_work(plan: &EdsWheelPlan) -> usize {
    let mut stage_total_work: usize = 2 * plan.m_half + 5;
    let mut est_m = 1usize;
    for s in &plan.summands[1..] {
        let est_new = est_m * (s.f as usize);
        let sh = (s.half_pairs() as usize) + usize::from(s.has_zero);
        stage_total_work += sh * (2 * est_new + 2);
        est_m = est_new;
    }
    stage_total_work.max(1)
}

#[allow(clippy::too_many_arguments)]
fn run_tool3_p2_with_progress(
    spec: &MpSpec,
    curve: &EdsCurveState,
    target: &TargetSpec,
    params: &DirectRatioParams,
    plan: &EdsWheelPlan,
    prefix_cnt: usize,
    workers: usize,
    shared_crt: Option<Arc<FlintCrtSharedCtx>>,
    mut progress_cb: Option<&mut dyn FnMut(usize, usize)>,
) -> Result<Tool3Output, FactorResult> {
    let w = spec.limbs;
    let m_final = plan.m_half;
    let d = plan.d;
    let h = plan.h as i128;
    let stage_total_work = estimate_tool3_stage_total_work(plan);
    let mut work_done = 0usize;
    if let Some(cb) = progress_cb.as_deref_mut() {
        cb(0, stage_total_work);
    }

    let prof_en = eds_profile_enabled();
    let mut shift_stats = ShiftStats::default();
    let mut eng_build_sec = 0.0f64;
    let mut stage_profiles: Vec<Tool3StageProfile> = if prof_en {
        Vec::with_capacity(plan.summands.len())
    } else {
        Vec::new()
    };

    // 1. Run odd/has_zero prefix (tiny `m_prefix`) using the reference path and drop prefix tables immediately.
    let (mut m_cur, mut theta_tilde, pre_psi_sec, pre_f_sec) = if prefix_cnt == 0 {
        let mut prod = vec![0_u64; 2 * w];
        let step1 = plan.summands[0].step as i128;
        let mut theta_1 = vec![0_u64; 2 * w];
        for k in 0..=1 {
            let v = h + (k as i128) * (d as i128);
            let p_minus = curve.hat_psi_single(spec, v + step1);
            let p_plus = curve.hat_psi_single(spec, v - step1);
            spec.mul_mod_scratch(&p_minus, &p_plus, &mut theta_1[k * w..(k + 1) * w], &mut prod);
        }
        (1usize, theta_to_norm_theta(spec, params, &theta_1, 1), 0.0, 0.0)
    } else {
        let m_prefix: usize = plan.summands[1..1 + prefix_cnt]
            .iter()
            .map(|s| s.f as usize)
            .product();
        let mut pre_plan = plan.clone();
        pre_plan.m_half = m_prefix;
        pre_plan.phi_d = 2 * m_prefix;
        pre_plan.n_u = 2 * m_prefix + 2;
        pre_plan.summands = plan.summands[..1 + prefix_cnt].to_vec();
        let pre_res = run_tool3_reference_core(
            spec,
            curve,
            target,
            params,
            &pre_plan,
            workers,
            shared_crt.clone(),
            None,
            false,
        )?
        .0;
        work_done += 2 * m_prefix + 5;
        for s in &pre_plan.summands[1..] {
            let mut m_tmp = 1usize;
            for prev in &pre_plan.summands[1..] {
                m_tmp *= prev.f as usize;
                if std::ptr::eq(prev, s) {
                    break;
                }
            }
            let sh = (s.half_pairs() as usize) + usize::from(s.has_zero);
            work_done += sh * (2 * m_tmp + 2);
        }
        shift_stats.t1 += pre_res.shift_stats.t1;
        shift_stats.ta_inv += pre_res.shift_stats.ta_inv;
        shift_stats.conv += pre_res.shift_stats.conv;
        shift_stats.q_ta += pre_res.shift_stats.q_ta;
        shift_stats.ffts_consumed += pre_res.shift_stats.ffts_consumed;
        shift_stats.maxerr = shift_stats.maxerr.max(pre_res.shift_stats.maxerr);
        if prof_en {
            shift_stats.conv_prof.accumulate(&pre_res.shift_stats.conv_prof);
            stage_profiles.extend(pre_res.stage_profiles);
        }
        eng_build_sec += pre_res.eng_build_sec;
        (
            pre_res.m_cur,
            theta_to_norm_theta(spec, params, &pre_res.theta_cur, pre_res.m_cur),
            pre_res.dt_psi,
            pre_res.dt_f,
        )
    };

    // 2. Build universal R and in-place Lcal tables ONCE up to 2*m_final + 2.
    let inv_psi_1d = spec.invert_for_target_res(&params.psi_s, &target.n, "Tool 3 P_1 invert", "stage2-tool3")?;
    let (r_tab, lcal_tab, r_sec, l_sec) =
        build_universal_r_and_lcal(spec, curve, target, params, m_final, workers)?;
    let dt_psi = pre_psi_sec + r_sec;
    let dt_f = pre_f_sec + l_sec;
    work_done = work_done.max(2 * m_final + 5);
    if let Some(cb) = progress_cb.as_deref_mut() {
        cb(work_done.min(stage_total_work), stage_total_work);
    }

    // 3. Execute remaining even (!has_zero) stages using collapsed filter + gauge-transported Z_i^{(t)}.
    let t0_stages = std::time::Instant::now();
    for (rel_idx, s) in plan.summands[1 + prefix_cnt..].iter().enumerate() {
        let stage_idx = prefix_cnt + rel_idx;
        let t_stage = prof_en.then(std::time::Instant::now);
        let stage_eng_start = eng_build_sec;
        let stage_t1_start = shift_stats.t1;
        let stage_ta_start = shift_stats.ta_inv;
        let stage_conv_start = shift_stats.conv;
        let stage_q_start = shift_stats.q_ta;

        let m_new = m_cur * (s.f as usize);
        let f_even = s.f as usize;
        let r_pairs = s.half_pairs() as i128;
        let rp_usize = r_pairs as usize;
        let step = s.step as i128;
        debug_assert!(!s.has_zero && f_even.is_multiple_of(2));

        let u_hat = std::sync::Arc::new(build_collapsed_filter_norm(
            spec,
            params,
            &inv_psi_1d,
            &theta_tilde,
            m_cur,
            &r_tab,
            &lcal_tab,
            false,
            workers,
        ));
        drop(std::mem::take(&mut theta_tilde));

        let parallel_shifts = rp_usize >= 2 && workers > 1 && (32..512).contains(&m_new) && m_new * w < 8192;
        let per_shift_workers = if parallel_shifts {
            (workers / rp_usize).max(1)
        } else {
            workers
        };
        let mut shared_engine = build_tool3_stage_engine(
            spec,
            &shared_crt,
            &u_hat,
            m_cur,
            m_new,
            per_shift_workers,
            &mut eng_build_sec,
        )?;

        let inplace_single_shift = r_pairs == 1;
        let mut prod = vec![0_u64; 2 * w];
        let mut t1_val = vec![0_u64; w];
        let mut t2_val = vec![0_u64; w];
        let mut theta_new = if inplace_single_shift {
            Vec::new()
        } else {
            vec![0_u64; (m_new + 1) * w]
        };

        if parallel_shifts {
            theta_new.fill(0);
            for slot in 0..=m_new {
                theta_new[slot * w] = 1;
            }
            let mut results: Vec<Result<(Vec<u64>, ShiftStats), FactorResult>> = Vec::with_capacity(rp_usize);
            let shared_ref = shared_engine.as_ref();
            let u_hat_ref = &u_hat;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(rp_usize);
                for t in 1..=r_pairs {
                    let t_shift = t * step;
                    handles.push(scope.spawn(move || {
                        let mut local_stats = ShiftStats::default();
                        let res = eval_shifted_theta_core(
                            spec,
                            curve,
                            target,
                            params,
                            u_hat_ref,
                            m_cur,
                            t_shift,
                            -((m_new + 1) as i128),
                            m_new as i128,
                            shared_ref.map(StageEngine::Shared),
                            false,
                            per_shift_workers,
                            &mut local_stats,
                        );
                        res.map(|v| (v, local_stats))
                    }));
                }
                for h in handles {
                    results.push(h.join().unwrap());
                }
            });
            if let Some(err_res) =
                pick_preferred_factor_err(results.iter().filter_map(|r| r.as_ref().err().cloned()))
            {
                return Err(err_res);
            }
            for res in results {
                let (shifted, ls) = res?;
                shift_stats.t1 += ls.t1;
                shift_stats.ta_inv += ls.ta_inv;
                shift_stats.conv += ls.conv;
                shift_stats.q_ta += ls.q_ta;
                shift_stats.maxerr = shift_stats.maxerr.max(ls.maxerr);
                for k in 0..=m_new {
                    let idx_minus = m_new + 1 + k;
                    let idx_plus = m_new - k;
                    spec.mul_mod_scratch(
                        &shifted[idx_minus * w..(idx_minus + 1) * w],
                        &shifted[idx_plus * w..(idx_plus + 1) * w],
                        &mut t1_val,
                        &mut prod,
                    );
                    spec.mul_mod_scratch(
                        &theta_new[k * w..(k + 1) * w],
                        &t1_val,
                        &mut t2_val,
                        &mut prod,
                    );
                    theta_new[k * w..(k + 1) * w].copy_from_slice(&t2_val);
                }
            }
            apply_even_lift_gauge_inplace(
                spec,
                params,
                &inv_psi_1d,
                &mut theta_new,
                m_cur,
                f_even,
                m_new,
                workers,
            );
            theta_tilde = theta_new;
        } else if inplace_single_shift {
            // f == 2 single shift: fold hi_half[k] *= lo_half[m_new - k] in place, then apply gauge in place!
            let mut u_hat_opt = Some(u_hat);
            let local_u = if shared_engine.is_some() {
                drop(u_hat_opt.take());
                &[][..]
            } else {
                u_hat_opt.as_deref().map_or(&[][..], |v| v.as_slice())
            };
            let eng_arg = if shared_engine.is_some() {
                Some(StageEngine::Consume(&mut shared_engine))
            } else {
                None
            };
            let mut shifted = eval_shifted_theta_core(
                spec,
                curve,
                target,
                params,
                local_u,
                m_cur,
                step,
                -((m_new + 1) as i128),
                m_new as i128,
                eng_arg,
                false,
                workers,
                &mut shift_stats,
            )?;
            let half_words = (m_new + 1) * w;
            let (lo_half, hi_half) = shifted.split_at_mut(half_words);
            let total_k = m_new + 1;
            let min_k = (4096 / w.max(1)).clamp(16, 128);
            let k_par = workers.min(total_k / min_k).max(1);
            if k_par <= 1 {
                for k in 0..=m_new {
                    let idx_plus = m_new - k;
                    spec.mul_mod_scratch(
                        &hi_half[k * w..(k + 1) * w],
                        &lo_half[idx_plus * w..(idx_plus + 1) * w],
                        &mut t1_val,
                        &mut prod,
                    );
                    hi_half[k * w..(k + 1) * w].copy_from_slice(&t1_val);
                }
            } else {
                let k_chunk = total_k.div_ceil(k_par);
                let lo_ref = &*lo_half;
                std::thread::scope(|scope| {
                    let mut k_base = 0usize;
                    for hi_ch in hi_half.chunks_mut(k_chunk * w) {
                        let cnt = hi_ch.len() / w;
                        let my_k = k_base;
                        k_base += cnt;
                        scope.spawn(move || {
                            let mut prod_l = vec![0_u64; 2 * w];
                            let mut l_t1 = vec![0_u64; w];
                            for local_k in 0..cnt {
                                let k = my_k + local_k;
                                let idx_plus = m_new - k;
                                let slot = &mut hi_ch[local_k * w..(local_k + 1) * w];
                                spec.mul_mod_scratch(
                                    slot,
                                    &lo_ref[idx_plus * w..(idx_plus + 1) * w],
                                    &mut l_t1,
                                    &mut prod_l,
                                );
                                slot.copy_from_slice(&l_t1);
                            }
                        });
                    }
                });
            }
            apply_even_lift_gauge_inplace(
                spec,
                params,
                &inv_psi_1d,
                hi_half,
                m_cur,
                f_even,
                m_new,
                workers,
            );
            theta_tilde = hi_half.to_vec();
            work_done += 2 * m_new + 2;
            if let Some(cb) = progress_cb.as_deref_mut() {
                cb(work_done.min(stage_total_work), stage_total_work);
            }
        } else {
            theta_new.fill(0);
            for slot in 0..=m_new {
                theta_new[slot * w] = 1;
            }
            let mut u_hat_opt = Some(u_hat);
            for t in 1..=r_pairs {
                let is_last_shift = t == r_pairs;
                let t_shift = t * step;
                let local_u = if is_last_shift && shared_engine.is_some() {
                    let dropped = u_hat_opt.take();
                    drop(dropped);
                    &[][..]
                } else {
                    u_hat_opt.as_deref().map_or(&[][..], |v| v.as_slice())
                };
                let eng_arg = if is_last_shift && shared_engine.is_some() {
                    Some(StageEngine::Consume(&mut shared_engine))
                } else {
                    shared_engine.as_ref().map(StageEngine::Shared)
                };
                let shifted = eval_shifted_theta_core(
                    spec,
                    curve,
                    target,
                    params,
                    local_u,
                    m_cur,
                    t_shift,
                    -((m_new + 1) as i128),
                    m_new as i128,
                    eng_arg,
                    false,
                    workers,
                    &mut shift_stats,
                )?;
                let total_k = m_new + 1;
                let min_k = (4096 / w.max(1)).clamp(16, 128);
                let k_par = workers.min(total_k / min_k).max(1);
                if k_par <= 1 {
                    for k in 0..=m_new {
                        let idx_minus = m_new + 1 + k;
                        let idx_plus = m_new - k;
                        spec.mul_mod_scratch(
                            &shifted[idx_minus * w..(idx_minus + 1) * w],
                            &shifted[idx_plus * w..(idx_plus + 1) * w],
                            &mut t1_val,
                            &mut prod,
                        );
                        if t == 1 {
                            theta_new[k * w..(k + 1) * w].copy_from_slice(&t1_val);
                        } else {
                            spec.mul_mod_scratch(
                                &theta_new[k * w..(k + 1) * w],
                                &t1_val,
                                &mut t2_val,
                                &mut prod,
                            );
                            theta_new[k * w..(k + 1) * w].copy_from_slice(&t2_val);
                        }
                    }
                } else {
                    let k_chunk = total_k.div_ceil(k_par);
                    let s_ref = &shifted;
                    std::thread::scope(|scope| {
                        let mut k_base = 0usize;
                        for t_ch in theta_new.chunks_mut(k_chunk * w) {
                            let cnt = t_ch.len() / w;
                            let my_k = k_base;
                            k_base += cnt;
                            scope.spawn(move || {
                                let mut prod_l = vec![0_u64; 2 * w];
                                let mut lt1 = vec![0_u64; w];
                                let mut lt2 = vec![0_u64; w];
                                for local_k in 0..cnt {
                                    let k = my_k + local_k;
                                    let idx_minus = m_new + 1 + k;
                                    let idx_plus = m_new - k;
                                    spec.mul_mod_scratch(
                                        &s_ref[idx_minus * w..(idx_minus + 1) * w],
                                        &s_ref[idx_plus * w..(idx_plus + 1) * w],
                                        &mut lt1,
                                        &mut prod_l,
                                    );
                                    let slot = &mut t_ch[local_k * w..(local_k + 1) * w];
                                    if t == 1 {
                                        slot.copy_from_slice(&lt1);
                                    } else {
                                        spec.mul_mod_scratch(slot, &lt1, &mut lt2, &mut prod_l);
                                        slot.copy_from_slice(&lt2);
                                    }
                                }
                            });
                        }
                    });
                }
                work_done += 2 * m_new + 2;
                if let Some(cb) = progress_cb.as_deref_mut() {
                    cb(work_done.min(stage_total_work), stage_total_work);
                }
            }
            apply_even_lift_gauge_inplace(
                spec,
                params,
                &inv_psi_1d,
                &mut theta_new,
                m_cur,
                f_even,
                m_new,
                workers,
            );
            theta_tilde = theta_new;
        }
        m_cur = m_new;
        if let Some(ref eng) = shared_engine {
            shift_stats.ffts_consumed += eng.fft_count();
            shift_stats.maxerr = shift_stats.maxerr.max(eng.maxerr());
            if prof_en {
                shift_stats.conv_prof.accumulate(&eng.profile_stats());
            }
        }
        if parallel_shifts {
            work_done += rp_usize * (2 * m_new + 2);
            if let Some(cb) = progress_cb.as_deref_mut() {
                cb(work_done.min(stage_total_work), stage_total_work);
            }
        }
        if prof_en {
            stage_profiles.push(Tool3StageProfile {
                stage_idx,
                f: f_even,
                r_pairs: rp_usize,
                m_new,
                workers: per_shift_workers,
                parallel_shifts,
                eng_build_sec: eng_build_sec - stage_eng_start,
                t1_sec: shift_stats.t1 - stage_t1_start,
                ta_inv_sec: shift_stats.ta_inv - stage_ta_start,
                conv_sec: shift_stats.conv - stage_conv_start,
                q_ta_sec: shift_stats.q_ta - stage_q_start,
                wall_sec: t_stage.map_or(0.0, |t| t.elapsed().as_secs_f64()),
            });
        }
    }

    assert_eq!(m_cur, m_final);
    let dt_stages = t0_stages.elapsed().as_secs_f64();
    let t0_fin = std::time::Instant::now();
    let final_u_hat = build_collapsed_filter_norm(
        spec,
        params,
        &inv_psi_1d,
        &theta_tilde,
        m_final,
        &r_tab,
        &lcal_tab,
        true,
        workers,
    );
    let dt_fin = t0_fin.elapsed().as_secs_f64();
    let profile = emit_tool3_profile(
        dt_psi,
        dt_f,
        dt_stages,
        eng_build_sec,
        dt_fin,
        shift_stats.clone(),
        stage_profiles,
    );
    Ok(Tool3Output {
        u_hat: final_u_hat,
        n_u: 2 * m_final + 2,
        m_half: m_final,
        ffts: shift_stats.ffts_consumed,
        maxerr: shift_stats.maxerr,
        profile,
    })
}

struct RefStagesOut {
    theta_cur: Vec<u64>,
    m_cur: usize,
    dt_psi: f64,
    dt_f: f64,
    shift_stats: ShiftStats,
    eng_build_sec: f64,
    stage_profiles: Vec<Tool3StageProfile>,
}

/// Shared reference execution path (used both for full reference runs and tiny odd/`has_zero` prefixes).
#[allow(clippy::too_many_arguments)]
fn run_tool3_reference_with_progress(
    spec: &MpSpec,
    curve: &EdsCurveState,
    target: &TargetSpec,
    params: &DirectRatioParams,
    plan: &EdsWheelPlan,
    workers: usize,
    shared_crt: Option<Arc<FlintCrtSharedCtx>>,
    progress_cb: Option<&mut dyn FnMut(usize, usize)>,
) -> Result<Tool3Output, FactorResult> {
    let (_, out_opt) = run_tool3_reference_core(
        spec,
        curve,
        target,
        params,
        plan,
        workers,
        shared_crt,
        progress_cb,
        true,
    )?;
    Ok(out_opt.expect("build_final_u=true yields Tool3Output"))
}

#[allow(clippy::too_many_arguments)]
fn run_tool3_reference_core(
    spec: &MpSpec,
    curve: &EdsCurveState,
    target: &TargetSpec,
    params: &DirectRatioParams,
    plan: &EdsWheelPlan,
    workers: usize,
    shared_crt: Option<Arc<FlintCrtSharedCtx>>,
    mut progress_cb: Option<&mut dyn FnMut(usize, usize)>,
    build_final_u: bool,
) -> Result<(RefStagesOut, Option<Tool3Output>), FactorResult> {
    let w = spec.limbs;
    let m_final = plan.m_half;
    let d = plan.d;
    let h = plan.h as i128;
    let max_j = 2 * m_final + 5;

    // Estimate weighted progress units for smooth Tool 3 percentage reporting.
    let mut stage_total_work: usize = 2 * m_final + 5;
    let mut est_m = 1usize;
    for s in &plan.summands[1..] {
        let est_new = est_m * (s.f as usize);
        let sh = (s.half_pairs() as usize) + usize::from(s.has_zero);
        stage_total_work += sh * (2 * est_new + 2);
        est_m = est_new;
    }
    let stage_total_work = stage_total_work.max(1);
    let mut work_done = 0usize;
    if let Some(cb) = progress_cb.as_deref_mut() {
        cb(0, stage_total_work);
    }

    let t0_psi = std::time::Instant::now();
    // 1. Precompute `hat_psi_{j*D}` for j = 0..=max_j using Tool 1 stream (starting at u = 4).
    let mut psi_d = vec![0_u64; (max_j + 1) * w];
    psi_d[w..2 * w].copy_from_slice(&params.psi_s);
    psi_d[2 * w..3 * w].copy_from_slice(&params.psi_2s);
    psi_d[3 * w..4 * w].copy_from_slice(&params.psi_3s);
    let mut prod = vec![0_u64; 2 * w];
    if max_j >= 4 {
        let p4 = curve.hat_psi_single(spec, 4 * (d as i128));
        psi_d[4 * w..5 * w].copy_from_slice(&p4);
    }
    if max_j >= 5 {
        let count_r = max_j - 4;
        let mut r_d = vec![0_u64; count_r * w];
        params.stream_progression_parallel(
            spec,
            curve,
            target,
            0,
            4,
            count_r,
            workers,
            &mut r_d,
        )?;
        let recon_parts = if workers > 1 && count_r * w >= 8192 {
            workers.min(count_r / 32).max(1)
        } else {
            1
        };
        if recon_parts <= 1 {
            let mut inv_lam_u = spec.pow_u64_mod(&params.inv_lam, 4);
            let mut tmp = vec![0_u64; w];
            let mut nxt = vec![0_u64; w];
            for j in 4..max_j {
                spec.mul_mod_scratch(
                    &r_d[(j - 4) * w..(j - 3) * w],
                    &inv_lam_u,
                    &mut tmp,
                    &mut prod,
                );
                let (left, right) = psi_d.split_at_mut((j + 1) * w);
                spec.mul_mod_scratch(&left[j * w..(j + 1) * w], &tmp, &mut right[0..w], &mut prod);
                if j + 1 < max_j {
                    spec.mul_mod_scratch(&inv_lam_u, &params.inv_lam, &mut nxt, &mut prod);
                    inv_lam_u.copy_from_slice(&nxt);
                }
            }
        } else {
            let total_fill = max_j + 1 - 4; // indices 4..=max_j
            let ch_len = total_fill.div_ceil(recon_parts);
            let r_d_ref = &r_d;
            let p4_copy = psi_d[4 * w..5 * w].to_vec();
            std::thread::scope(|scope| {
                let mut j_base = 4usize;
                for psi_ch in psi_d[4 * w..(max_j + 1) * w].chunks_mut(ch_len * w) {
                    let cnt = psi_ch.len() / w;
                    let my_j = j_base;
                    j_base += cnt;
                    let p4_ref = &p4_copy;
                    scope.spawn(move || {
                        let mut l_prod = vec![0_u64; 2 * w];
                        let mut tmp = vec![0_u64; w];
                        let mut nxt = vec![0_u64; w];
                        if my_j == 4 {
                            psi_ch[0..w].copy_from_slice(p4_ref);
                        } else {
                            let seed = curve.hat_psi_single(spec, (my_j as i128) * (d as i128));
                            psi_ch[0..w].copy_from_slice(&seed);
                        }
                        let mut inv_lam_u = spec.pow_u64_mod(&params.inv_lam, my_j as u64);
                        for loc in 0..(cnt - 1) {
                            let r_idx = (my_j + loc) - 4;
                            spec.mul_mod_scratch(
                                &r_d_ref[r_idx * w..(r_idx + 1) * w],
                                &inv_lam_u,
                                &mut tmp,
                                &mut l_prod,
                            );
                            let (left, right) = psi_ch.split_at_mut((loc + 1) * w);
                            spec.mul_mod_scratch(
                                &left[loc * w..(loc + 1) * w],
                                &tmp,
                                &mut right[0..w],
                                &mut l_prod,
                            );
                            if loc + 2 < cnt {
                                spec.mul_mod_scratch(&inv_lam_u, &params.inv_lam, &mut nxt, &mut l_prod);
                                inv_lam_u.copy_from_slice(&nxt);
                            }
                        }
                    });
                }
            });
        }
    }

    let dt_psi = t0_psi.elapsed().as_secs_f64();
    let t0_f = std::time::Instant::now();
    // Build F[j] = prod_{i=1..=j} hat_psi_{i*D} and IF[j] = 1 / F[j] via 1 inversion (parallel chunks when heavy).
    let mut f_tab = vec![0_u64; (max_j + 1) * w];
    f_tab[0..w].copy_from_slice(&spec.one());
    let mut if_tab = vec![0_u64; (max_j + 1) * w];
    let f_parts = if workers > 1 && max_j * w >= 8192 && max_j >= 32 {
        workers.min(max_j / 16).max(1)
    } else {
        1
    };

    if f_parts <= 1 {
        for j in 1..=max_j {
            let (left, right) = f_tab.split_at_mut(j * w);
            spec.mul_mod_scratch(
                &left[(j - 1) * w..j * w],
                &psi_d[j * w..(j + 1) * w],
                &mut right[0..w],
                &mut prod,
            );
        }
        let inv_f_max = match spec.invert_for_target_res(
            &f_tab[max_j * w..(max_j + 1) * w],
            &target.n,
            "Tool 3 F_max invert",
            "stage2-tool3",
        ) {
            Ok(v) => v,
            Err(res) => {
                if res.found {
                    return Err(res);
                }
                return Err(recover_batch_factor(
                    spec,
                    target,
                    &psi_d[w..(max_j + 1) * w],
                    max_j,
                    "Tool 3 F_max invert",
                    "stage2-tool3",
                ));
            }
        };
        if_tab[max_j * w..(max_j + 1) * w].copy_from_slice(&inv_f_max);
        for j in (1..=max_j).rev() {
            let (left, right) = if_tab.split_at_mut(j * w);
            spec.mul_mod_scratch(
                &right[0..w],
                &psi_d[j * w..(j + 1) * w],
                &mut left[(j - 1) * w..j * w],
                &mut prod,
            );
        }
    } else {
        let ch_len = max_j.div_ceil(f_parts);
        let psi_ref = &psi_d;
        // Pass 1: local prefix products inside each chunk [1..=max_j].
        let mut chunk_prods: Vec<Vec<u64>> = Vec::with_capacity(f_parts);
        let mut chunk_lens: Vec<usize> = Vec::with_capacity(f_parts);
        std::thread::scope(|scope| {
            let mut j_base = 1usize;
            let mut handles = Vec::with_capacity(f_parts);
            for f_ch in f_tab[w..(max_j + 1) * w].chunks_mut(ch_len * w) {
                let cnt = f_ch.len() / w;
                chunk_lens.push(cnt);
                let my_j = j_base;
                j_base += cnt;
                handles.push(scope.spawn(move || {
                    let mut l_prod = vec![0_u64; 2 * w];
                    f_ch[0..w].copy_from_slice(&psi_ref[my_j * w..(my_j + 1) * w]);
                    for loc in 1..cnt {
                        let (left, right) = f_ch.split_at_mut(loc * w);
                        spec.mul_mod_scratch(
                            &left[(loc - 1) * w..loc * w],
                            &psi_ref[(my_j + loc) * w..(my_j + loc + 1) * w],
                            &mut right[0..w],
                            &mut l_prod,
                        );
                    }
                    f_ch[(cnt - 1) * w..cnt * w].to_vec()
                }));
            }
            for h in handles {
                chunk_prods.push(h.join().unwrap());
            }
        });
        let act_parts = chunk_prods.len();
        let mut pref_before = Vec::with_capacity(act_parts);
        let mut running = spec.one();
        let mut tmp = vec![0_u64; w];
        for cp in &chunk_prods {
            pref_before.push(running.clone());
            spec.mul_mod_scratch(&running, cp, &mut tmp, &mut prod);
            running.copy_from_slice(&tmp);
        }
        let inv_total = match spec.invert_for_target_res(
            &running,
            &target.n,
            "Tool 3 F_max invert",
            "stage2-tool3",
        ) {
            Ok(v) => v,
            Err(res) => {
                if res.found {
                    return Err(res);
                }
                return Err(recover_batch_factor(
                    spec,
                    target,
                    &psi_d[w..(max_j + 1) * w],
                    max_j,
                    "Tool 3 F_max invert",
                    "stage2-tool3",
                ));
            }
        };
        let mut inv_after = vec![vec![0_u64; w]; act_parts];
        let mut run_inv = inv_total;
        for c in (0..act_parts).rev() {
            inv_after[c].copy_from_slice(&run_inv);
            if c > 0 {
                spec.mul_mod_scratch(&run_inv, &chunk_prods[c], &mut tmp, &mut prod);
                run_inv.copy_from_slice(&tmp);
            }
        }
        if_tab[0..w].copy_from_slice(&spec.one());
        // Pass 2: scale f_tab in parallel and compute if_tab top-down per chunk cleanly.
        std::thread::scope(|scope| {
            let mut f_rem = &mut f_tab[w..(max_j + 1) * w];
            let mut if_rem = &mut if_tab[w..(max_j + 1) * w];
            let mut j_base = 1usize;
            for (c, &cnt) in chunk_lens.iter().enumerate() {
                let (f_ch, f_tail) = f_rem.split_at_mut(cnt * w);
                f_rem = f_tail;
                let (if_ch, if_tail) = if_rem.split_at_mut(cnt * w);
                if_rem = if_tail;
                let my_j = j_base;
                j_base += cnt;
                let pb = &pref_before[c];
                let ia = &inv_after[c];
                scope.spawn(move || {
                    let mut l_prod = vec![0_u64; 2 * w];
                    let mut tmp_f = vec![0_u64; w];
                    for loc in 0..cnt {
                        let slot = &mut f_ch[loc * w..(loc + 1) * w];
                        spec.mul_mod_scratch(slot, pb, &mut tmp_f, &mut l_prod);
                        slot.copy_from_slice(&tmp_f);
                    }
                    if_ch[(cnt - 1) * w..cnt * w].copy_from_slice(ia);
                    for loc in (1..cnt).rev() {
                        let (left, right) = if_ch.split_at_mut(loc * w);
                        spec.mul_mod_scratch(
                            &right[0..w],
                            &psi_ref[(my_j + loc) * w..(my_j + loc + 1) * w],
                            &mut left[(loc - 1) * w..loc * w],
                            &mut l_prod,
                        );
                    }
                });
            }
        });
    }
    let inv_psi_1d = &if_tab[w..2 * w];
    // Pre-extract only the few `f_tab[(2*m_cur+2)]` scalars needed by `has_zero` stages
    // and drop `f_tab` immediately so multi-GiB prefix tables do not sit idle in RAM.
    let f_zero_vals: Vec<Option<Vec<u64>>> = {
        let mut out = Vec::with_capacity(plan.summands.len().saturating_sub(1));
        let mut m_tmp = 1usize;
        for s in &plan.summands[1..] {
            let m_nx = m_tmp * (s.f as usize);
            if s.has_zero && m_nx > m_tmp {
                out.push(Some(
                    f_tab[(2 * m_tmp + 2) * w..(2 * m_tmp + 3) * w].to_vec(),
                ));
            } else {
                out.push(None);
            }
            m_tmp = m_nx;
        }
        out
    };
    drop(f_tab);
    let dt_f = t0_f.elapsed().as_secs_f64();
    work_done += 2 * m_final + 5;
    if let Some(cb) = progress_cb.as_deref_mut() {
        cb(work_done, stage_total_work);
    }
    let t0_stages = std::time::Instant::now();
    let mut shift_stats = ShiftStats::default();
    let mut eng_build_sec = 0.0f64;
    let prof_en = eds_profile_enabled();
    let mut stage_profiles: Vec<Tool3StageProfile> = if prof_en {
        Vec::with_capacity(plan.summands.len())
    } else {
        Vec::new()
    };

    // No S_4 parity adjustment is ever required because in `Theta_S(w_i) = Q_ta(i) * sum u_uni * K_1`:
    // both `Theta_S` and `Q_ta * u_uni` carry identical net `(2*Y_W)` parity `m * (h % 2)` for all even `t`
    // in Tool 3 and for `t = h` in Step 5 (`m * ((h - t) % 2) == m * ((1 - t%2) + (h%2) - 1)`!).
    let step1 = plan.summands[0].step as i128;
    let mut m_cur = 1usize;
    let mut theta_cur = vec![0_u64; 2 * w];
    for k in 0..=1 {
        let v = h + (k as i128) * (d as i128);
        let p_minus = curve.hat_psi_single(spec, v + step1);
        let p_plus = curve.hat_psi_single(spec, v - step1);
        spec.mul_mod_scratch(&p_minus, &p_plus, &mut theta_cur[k * w..(k + 1) * w], &mut prod);
    }

    // 3. Iteratively expand through summands[1..].
    for (stage_idx, s) in plan.summands[1..].iter().enumerate() {
        let t_stage = prof_en.then(std::time::Instant::now);
        let stage_eng_start = eng_build_sec;
        let stage_t1_start = shift_stats.t1;
        let stage_ta_start = shift_stats.ta_inv;
        let stage_conv_start = shift_stats.conv;
        let stage_q_start = shift_stats.q_ta;
        let m_new = m_cur * (s.f as usize);
        let r_pairs = s.half_pairs() as i128;
        let step = s.step as i128;

        let u_hat = {
            let u_uni = build_u_uni_shifted(
                spec,
                curve,
                &theta_cur,
                m_cur,
                &psi_d,
                &if_tab,
                inv_psi_1d,
                0,
                workers,
            )
            .map_err(|detail| FactorResult {
                found: false,
                stage: "stage2".to_string(),
                detail,
                ..Default::default()
            })?;
            std::sync::Arc::new(twist_u_uni(spec, params, &u_uni, m_cur, None, workers))
        };

        let old_theta = std::mem::take(&mut theta_cur);
        let inplace_single_shift = !s.has_zero && r_pairs == 1;
        let mut theta_new = if inplace_single_shift {
            Vec::new()
        } else {
            vec![0_u64; (m_new + 1) * w]
        };
        let mut zero_tail_pending = false;
        if s.has_zero {
            // t = 0: copy [0..=m_cur] directly, single point m_cur+1 via a0_shift=1, [m_cur+2..=m_new] via shift(0).
            theta_new[0..(m_cur + 1) * w].copy_from_slice(&old_theta);
            if m_new > m_cur {
                let u_uni_alt = build_u_uni_shifted(
                    spec,
                    curve,
                    &old_theta,
                    m_cur,
                    &psi_d,
                    &if_tab,
                    inv_psi_1d,
                    1,
                    workers,
                )
                .map_err(|detail| FactorResult {
                    found: false,
                    stage: "stage2".to_string(),
                    detail,
                    ..Default::default()
                })?;
                drop(old_theta);
                let i_pt = (m_cur + 1) as isize;
                let cnt_k = 2 * m_cur + 2;
                let one = spec.one();
                let mut conv_num = spec.zero();
                let mut tmp_a = vec![0_u64; w];
                let mut tmp_b = vec![0_u64; w];
                let has_zero_par = if workers > 1 && (cnt_k >= 512 || cnt_k * w >= 8192) {
                    workers.min(cnt_k / 128).max(1)
                } else {
                    1
                };
                if has_zero_par <= 1 {
                    let mut inv_p = vec![0_u64; cnt_k * w];
                    let mut pref = vec![0_u64; cnt_k * w];
                    let mut sum_next = vec![0_u64; w];
                    spec.alpha_seeded_batch_inv_target(
                        &psi_d[w..(cnt_k + 1) * w],
                        cnt_k,
                        &one,
                        &mut inv_p,
                        &mut pref,
                        &mut prod,
                        target,
                        "Tool 3 t=0 seed",
                        "stage2-tool3",
                    )?;
                    for idx in 0..cnt_k {
                        let k_signed = (idx as isize) - (m_cur as isize + 1);
                        let u_idx = (i_pt - k_signed) as usize;
                        spec.mul_mod_scratch(
                            &psi_d[(u_idx + 1) * w..(u_idx + 2) * w],
                            &inv_p[(u_idx - 1) * w..u_idx * w],
                            &mut tmp_a,
                            &mut prod,
                        );
                        spec.mul_mod_scratch(
                            &u_uni_alt[idx * w..(idx + 1) * w],
                            &tmp_a,
                            &mut tmp_b,
                            &mut prod,
                        );
                        spec.add_mod(&conv_num, &tmp_b, &mut sum_next);
                        conv_num.copy_from_slice(&sum_next);
                    }
                } else {
                    // Parallel tiled batch-inversion + accumulation across u_idx in 1..=cnt_k.
                    // Note u_idx = cnt_k - idx, so idx = cnt_k - u_idx.
                    let chunk_u = cnt_k.div_ceil(has_zero_par);
                    let psi_ref = &psi_d;
                    let u_alt_ref = &u_uni_alt;
                    let mut partials: Vec<Result<Vec<u64>, FactorResult>> = Vec::with_capacity(has_zero_par);
                    std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(has_zero_par);
                        let mut u_lo = 1usize;
                        while u_lo <= cnt_k {
                            let u_hi = (u_lo + chunk_u).min(cnt_k + 1);
                            handles.push(scope.spawn(move || -> Result<Vec<u64>, FactorResult> {
                                const TILE_Z: usize = 256;
                                let mut l_prod = vec![0_u64; 2 * w];
                                let mut l_ta = vec![0_u64; w];
                                let mut l_tb = vec![0_u64; w];
                                let mut l_sum = vec![0_u64; w];
                                let mut l_next = vec![0_u64; w];
                                let mut inv_t = vec![0_u64; TILE_Z * w];
                                let mut pref_t = vec![0_u64; TILE_Z * w];
                                let one_l = spec.one();
                                let mut pos = u_lo;
                                while pos < u_hi {
                                    let cnt = (u_hi - pos).min(TILE_Z);
                                    let psi_sl = &psi_ref[pos * w..(pos + cnt) * w];
                                    spec.alpha_seeded_batch_inv_target(
                                        psi_sl,
                                        cnt,
                                        &one_l,
                                        &mut inv_t[..cnt * w],
                                        &mut pref_t[..cnt * w],
                                        &mut l_prod,
                                        target,
                                        "Tool 3 t=0 seed",
                                        "stage2-tool3",
                                    )?;
                                    for j in 0..cnt {
                                        let u_idx = pos + j;
                                        let idx = cnt_k - u_idx;
                                        spec.mul_mod_scratch(
                                            &psi_ref[(u_idx + 1) * w..(u_idx + 2) * w],
                                            &inv_t[j * w..(j + 1) * w],
                                            &mut l_ta,
                                            &mut l_prod,
                                        );
                                        spec.mul_mod_scratch(
                                            &u_alt_ref[idx * w..(idx + 1) * w],
                                            &l_ta,
                                            &mut l_tb,
                                            &mut l_prod,
                                        );
                                        spec.add_mod(&l_sum, &l_tb, &mut l_next);
                                        l_sum.copy_from_slice(&l_next);
                                    }
                                    pos += cnt;
                                }
                                Ok(l_sum)
                            }));
                            u_lo = u_hi;
                        }
                        for h in handles {
                            partials.push(h.join().unwrap());
                        }
                    });
                    if let Some(err_res) = pick_preferred_factor_err(
                        partials.iter().filter_map(|r| r.as_ref().err().cloned()),
                    ) {
                        return Err(err_res);
                    }
                    let mut sum_next = vec![0_u64; w];
                    for res in partials {
                        let p_sum = res?;
                        spec.add_mod(&conv_num, &p_sum, &mut sum_next);
                        conv_num.copy_from_slice(&sum_next);
                    }
                }
                let mut inv_pair = vec![0_u64; 2 * w];
                let pair = [
                    &psi_d[w..2 * w],
                    &psi_d[(2 * m_cur + 5) * w..(2 * m_cur + 6) * w],
                ]
                .concat();
                spec.alpha_seeded_batch_inv_target(
                    &pair,
                    2,
                    &one,
                    &mut inv_pair,
                    &mut vec![0_u64; 2 * w],
                    &mut prod,
                    target,
                    "Tool 3 t=0 Q'",
                    "stage2-tool3",
                )?;
                let f_val = f_zero_vals[stage_idx]
                    .as_ref()
                    .expect("f_zero_vals entry for has_zero stage");
                spec.mul_mod_scratch(f_val, &inv_pair[0..w], &mut tmp_a, &mut prod);
                spec.mul_mod_scratch(&tmp_a, &inv_pair[w..2 * w], &mut tmp_b, &mut prod);
                spec.neg_mod(&tmp_b, &mut tmp_a);
                spec.mul_mod_scratch(&tmp_a, &conv_num, &mut theta_new[(m_cur + 1) * w..(m_cur + 2) * w], &mut prod);
            } else {
                drop(old_theta);
            }
            zero_tail_pending = m_new >= m_cur + 2;
        } else {
            drop(old_theta);
            if !inplace_single_shift {
                theta_new.fill(0);
                for slot in 0..=m_new {
                    theta_new[slot * w] = 1;
                }
            }
        }

        let rp_usize = r_pairs as usize;
        let parallel_shifts = rp_usize >= 2 && workers > 1 && (32..512).contains(&m_new) && m_new * w < 8192;
        let per_shift_workers = if parallel_shifts {
            (workers / rp_usize).max(1)
        } else {
            workers
        };

        let mut shared_engine = build_tool3_stage_engine(
            spec,
            &shared_crt,
            &u_hat,
            m_cur,
            m_new,
            per_shift_workers,
            &mut eng_build_sec,
        )?;

        if zero_tail_pending {
            let tail = eval_shifted_theta(
                spec,
                curve,
                target,
                params,
                &u_hat,
                m_cur,
                0,
                (m_cur + 2) as i128,
                m_new as i128,
                shared_engine.as_ref().map(StageEngine::Shared),
                workers,
                &mut shift_stats,
            )?;
            theta_new[(m_cur + 2) * w..(m_new + 1) * w].copy_from_slice(&tail);
        }

        // Loop t = 1..=r_pairs: shift range [-(m_new + 1) ..= m_new] gives BOTH v_k - t*step and v_k + t*step!
        // Run independent shifts `t` in parallel across workers when `parallel_shifts`.
        let mut t1_val = vec![0_u64; w];
        let mut t2_val = vec![0_u64; w];
        if parallel_shifts {
            let mut results: Vec<Result<(Vec<u64>, ShiftStats), FactorResult>> = Vec::with_capacity(rp_usize);
            let shared_ref = shared_engine.as_ref();
            let u_hat_ref = &u_hat;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(rp_usize);
                for t in 1..=r_pairs {
                    let t_shift = t * step;
                    handles.push(scope.spawn(move || {
                        let mut local_stats = ShiftStats::default();
                        let res = eval_shifted_theta(
                            spec,
                            curve,
                            target,
                            params,
                            u_hat_ref,
                            m_cur,
                            t_shift,
                            -((m_new + 1) as i128),
                            m_new as i128,
                            shared_ref.map(StageEngine::Shared),
                            per_shift_workers,
                            &mut local_stats,
                        );
                        res.map(|v| (v, local_stats))
                    }));
                }
                for h in handles {
                    results.push(h.join().unwrap());
                }
            });
            if let Some(err_res) =
                pick_preferred_factor_err(results.iter().filter_map(|r| r.as_ref().err().cloned()))
            {
                return Err(err_res);
            }
            for res in results {
                let (shifted, ls) = res?;
                shift_stats.t1 += ls.t1;
                shift_stats.ta_inv += ls.ta_inv;
                shift_stats.conv += ls.conv;
                shift_stats.q_ta += ls.q_ta;
                shift_stats.maxerr = shift_stats.maxerr.max(ls.maxerr);
                for k in 0..=m_new {
                    let idx_minus = m_new + 1 + k;
                    let idx_plus = m_new - k;
                    spec.mul_mod_scratch(
                        &shifted[idx_minus * w..(idx_minus + 1) * w],
                        &shifted[idx_plus * w..(idx_plus + 1) * w],
                        &mut t1_val,
                        &mut prod,
                    );
                    spec.mul_mod_scratch(
                        &theta_new[k * w..(k + 1) * w],
                        &t1_val,
                        &mut t2_val,
                        &mut prod,
                    );
                    theta_new[k * w..(k + 1) * w].copy_from_slice(&t2_val);
                }
            }
        } else {
            let mut u_hat_opt = Some(u_hat);
            for t in 1..=r_pairs {
                let is_last_shift = t == r_pairs;
                let t_shift = t * step;
                let local_u = if is_last_shift && shared_engine.is_some() {
                    // FFT engine holds its own Arc<Vec<u64>> (or u_hat_ffts); release caller's ref
                    // so *slot = None inside eval_shifted_theta frees `u_hat` before ta+inv_ta!
                    let dropped = u_hat_opt.take();
                    drop(dropped);
                    &[][..]
                } else {
                    u_hat_opt.as_deref().map_or(&[][..], |v| v.as_slice())
                };
                let eng_arg = if is_last_shift && shared_engine.is_some() {
                    Some(StageEngine::Consume(&mut shared_engine))
                } else {
                    shared_engine.as_ref().map(StageEngine::Shared)
                };
                let mut shifted = eval_shifted_theta(
                    spec,
                    curve,
                    target,
                    params,
                    local_u,
                    m_cur,
                    t_shift,
                    -((m_new + 1) as i128),
                    m_new as i128,
                    eng_arg,
                    workers,
                    &mut shift_stats,
                )?;
                // In `shifted`, index `i` is stored at slot `(i + m_new + 1)`.
                if inplace_single_shift {
                    // Fold `hi_half[k] *= lo_half[m_new - k]` in-place without allocating `theta_new`.
                    let half_words = (m_new + 1) * w;
                    let (lo_half, hi_half) = shifted.split_at_mut(half_words);
                    let total_k = m_new + 1;
                    let min_k = (4096 / w.max(1)).clamp(16, 128);
                    let k_par = workers.min(total_k / min_k).max(1);
                    if k_par <= 1 {
                        for k in 0..=m_new {
                            let idx_plus = m_new - k;
                            spec.mul_mod_scratch(
                                &hi_half[k * w..(k + 1) * w],
                                &lo_half[idx_plus * w..(idx_plus + 1) * w],
                                &mut t1_val,
                                &mut prod,
                            );
                            hi_half[k * w..(k + 1) * w].copy_from_slice(&t1_val);
                        }
                    } else {
                        let k_chunk = total_k.div_ceil(k_par);
                        let lo_ref = &*lo_half;
                        std::thread::scope(|scope| {
                            let mut k_base = 0usize;
                            for hi_ch in hi_half.chunks_mut(k_chunk * w) {
                                let cnt = hi_ch.len() / w;
                                let my_k = k_base;
                                k_base += cnt;
                                scope.spawn(move || {
                                    let mut prod_l = vec![0_u64; 2 * w];
                                    let mut l_t1 = vec![0_u64; w];
                                    for local_k in 0..cnt {
                                        let k = my_k + local_k;
                                        let idx_plus = m_new - k;
                                        let slot = &mut hi_ch[local_k * w..(local_k + 1) * w];
                                        spec.mul_mod_scratch(
                                            slot,
                                            &lo_ref[idx_plus * w..(idx_plus + 1) * w],
                                            &mut l_t1,
                                            &mut prod_l,
                                        );
                                        slot.copy_from_slice(&l_t1);
                                    }
                                });
                            }
                        });
                    }
                    shifted.copy_within(half_words..2 * half_words, 0);
                    shifted.truncate(half_words);
                    theta_new = shifted;
                } else if workers > 1 && (m_new >= 512 || m_new * w >= 8192) {
                    let total_k = m_new + 1;
                    let min_k = (4096 / w.max(1)).clamp(16, 128);
                    let k_par = workers.min(total_k / min_k).max(1);
                    if k_par <= 1 {
                        for k in 0..=m_new {
                            let idx_minus = m_new + 1 + k;
                            let idx_plus = m_new - k;
                            spec.mul_mod_scratch(
                                &shifted[idx_minus * w..(idx_minus + 1) * w],
                                &shifted[idx_plus * w..(idx_plus + 1) * w],
                                &mut t1_val,
                                &mut prod,
                            );
                            spec.mul_mod_scratch(
                                &theta_new[k * w..(k + 1) * w],
                                &t1_val,
                                &mut t2_val,
                                &mut prod,
                            );
                            theta_new[k * w..(k + 1) * w].copy_from_slice(&t2_val);
                        }
                    } else {
                        let k_chunk = total_k.div_ceil(k_par);
                        let sh_ref = &shifted;
                        std::thread::scope(|scope| {
                            let mut k_base = 0usize;
                            for th_ch in theta_new.chunks_mut(k_chunk * w) {
                                let cnt = th_ch.len() / w;
                                let my_k = k_base;
                                k_base += cnt;
                                scope.spawn(move || {
                                    let mut prod_l = vec![0_u64; 2 * w];
                                    let mut l_t1 = vec![0_u64; w];
                                    let mut l_t2 = vec![0_u64; w];
                                    for local_k in 0..cnt {
                                        let k = my_k + local_k;
                                        let idx_minus = m_new + 1 + k;
                                        let idx_plus = m_new - k;
                                        spec.mul_mod_scratch(
                                            &sh_ref[idx_minus * w..(idx_minus + 1) * w],
                                            &sh_ref[idx_plus * w..(idx_plus + 1) * w],
                                            &mut l_t1,
                                            &mut prod_l,
                                        );
                                        let slot = &mut th_ch[local_k * w..(local_k + 1) * w];
                                        spec.mul_mod_scratch(slot, &l_t1, &mut l_t2, &mut prod_l);
                                        slot.copy_from_slice(&l_t2);
                                    }
                                });
                            }
                        });
                    }
                } else {
                    for k in 0..=m_new {
                        let idx_minus = m_new + 1 + k; // i = +k -> v_k - t_shift
                        let idx_plus = m_new - k;      // i = -k - 1 -> -(v_k + t_shift)
                        spec.mul_mod_scratch(
                            &shifted[idx_minus * w..(idx_minus + 1) * w],
                            &shifted[idx_plus * w..(idx_plus + 1) * w],
                            &mut t1_val,
                            &mut prod,
                        );
                        spec.mul_mod_scratch(
                            &theta_new[k * w..(k + 1) * w],
                            &t1_val,
                            &mut t2_val,
                            &mut prod,
                        );
                        theta_new[k * w..(k + 1) * w].copy_from_slice(&t2_val);
                    }
                }
                work_done += 2 * m_new + 2;
                if let Some(cb) = progress_cb.as_deref_mut() {
                    cb(work_done, stage_total_work);
                }
            }
        }

        if rp_usize >= 2 && workers > 1 && (32..512).contains(&m_new) && m_new * w < 8192 {
            work_done += rp_usize * (2 * m_new + 2);
            if let Some(cb) = progress_cb.as_deref_mut() {
                cb(work_done, stage_total_work);
            }
        }
        theta_cur = theta_new;
        m_cur = m_new;
        if let Some(ref eng) = shared_engine {
            shift_stats.ffts_consumed += eng.fft_count();
            shift_stats.maxerr = shift_stats.maxerr.max(eng.maxerr());
            if prof_en {
                shift_stats.conv_prof.accumulate(&eng.profile_stats());
            }
        }
        if prof_en {
            stage_profiles.push(Tool3StageProfile {
                stage_idx,
                f: s.f as usize,
                r_pairs: rp_usize,
                m_new,
                workers: per_shift_workers,
                parallel_shifts,
                eng_build_sec: eng_build_sec - stage_eng_start,
                t1_sec: shift_stats.t1 - stage_t1_start,
                ta_inv_sec: shift_stats.ta_inv - stage_ta_start,
                conv_sec: shift_stats.conv - stage_conv_start,
                q_ta_sec: shift_stats.q_ta - stage_q_start,
                wall_sec: t_stage.map_or(0.0, |t| t.elapsed().as_secs_f64()),
            });
        }
    }

    assert_eq!(m_cur, m_final);

    let dt_stages = t0_stages.elapsed().as_secs_f64();
    if !build_final_u {
        return Ok((
            RefStagesOut {
                theta_cur,
                m_cur,
                dt_psi,
                dt_f,
                shift_stats,
                eng_build_sec,
                stage_profiles,
            },
            None,
        ));
    }

    let t0_fin = std::time::Instant::now();
    // Build final Step-5 filter `u_hat` from final `theta_cur[0..=m_final]`!
    let final_u_uni = build_u_uni_shifted(
        spec,
        curve,
        &theta_cur,
        m_final,
        &psi_d,
        &if_tab,
        inv_psi_1d,
        0,
        workers,
    )
    .map_err(|detail| FactorResult {
        found: false,
        fft_error: true,
        stage: "stage2".to_string(),
        detail,
        ..Default::default()
    })?;
    let final_u_hat = twist_u_uni(spec, params, &final_u_uni, m_final, None, workers);
    let dt_fin = t0_fin.elapsed().as_secs_f64();
    let ffts = shift_stats.ffts_consumed;
    let maxerr = shift_stats.maxerr;
    let profile = emit_tool3_profile(
        dt_psi,
        dt_f,
        dt_stages,
        eng_build_sec,
        dt_fin,
        shift_stats.clone(),
        stage_profiles.clone(),
    );

    Ok((
        RefStagesOut {
            theta_cur,
            m_cur,
            dt_psi,
            dt_f,
            shift_stats,
            eng_build_sec,
            stage_profiles,
        },
        Some(Tool3Output {
            u_hat: final_u_hat,
            n_u: 2 * m_final + 2,
            m_half: m_final,
            ffts,
            maxerr,
            profile,
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::mod_pos;
    use crate::stage2::eds_bgs::wheel_eds::{materialize_wheel_set, plan_eds_bgs};
    use rug::Integer;

    #[test]
    fn exp_lam_closed_form_matches_sum() {
        for m in [1usize, 3, 6, 12, 48] {
            for i in -15i128..=15 {
                let mut s = 0i128;
                for u in (i - m as i128)..=(i + m as i128 + 1) {
                    let u128 = u;
                    s += u128 * (u128 - 1) / 2;
                }
                let i128_v = i;
                let m128 = m as i128;
                s -= (i128_v - m128 - 1) * (i128_v - m128 - 2) / 2;
                s -= (i128_v + m128 + 3) * (i128_v + m128 + 2) / 2;
                s += i128_v;
                assert_eq!(exp_lam_i128(i, m), s, "exp_lam mismatch m={m} i={i}");
            }
        }
    }

    #[test]
    fn tool3_end_to_end_matches_naive_theta_across_both_wheel_parities() {
        // Test across prime Mersennes M_61 (single-limb) and M_127 (multi-limb) so no small factor
        // interrupts the D = 12, 30, 90, 210, 2310 (m_cur > 64) algebra parity check.
        for p in [61usize, 127usize] {
            let spec = MpSpec::new(p);
            let m_mod = spec.m_full.clone();
            let target = TargetSpec::from_mersenne(p as u64, Vec::new());

            let x_w = mod_pos(&Integer::from(1234567u64), &m_mod);
            let y_w = mod_pos(&Integer::from(89101112u64), &m_mod);
            let a_w = mod_pos(&Integer::from(5u64), &m_mod);
            let y_w2 = mod_pos(&Integer::from(&y_w * &y_w), &m_mod);
            let x2 = mod_pos(&Integer::from(&x_w * &x_w), &m_mod);
            let x3 = mod_pos(&Integer::from(&x2 * &x_w), &m_mod);
            let ax = mod_pos(&Integer::from(&a_w * &x_w), &m_mod);
            let rhs = mod_pos(&(x3 + ax), &m_mod);
            let b_w = mod_pos(&(Integer::from(&y_w2 + &m_mod) - rhs), &m_mod);
            let curve = EdsCurveState::from_weierstrass_parts(&spec, &x_w, &y_w2, &a_w, &b_w, Some(&y_w));

            for &d in &[12u64, 30, 90, 210, 2310] {
                if p == 127 && d != 2310 && d != 30 {
                    continue;
                }
                let plan = plan_eds_bgs(p, 500, 10000, Some(d), 256, false, false, 2).unwrap();
                let params = DirectRatioParams::new_even_step(&spec, &curve, &target, d).unwrap();
                let t3 = run_tool3(&spec, &curve, &target, &params, &plan, 2).unwrap();
                let wheel_set = materialize_wheel_set(&plan.summands);

                let h_i = plan.h as i128;
                let m_half = plan.m_half;
                let mut naive_theta_src = vec![0_u64; (m_half + 1) * spec.limbs];
                {
                    let mut prod = vec![0_u64; 2 * spec.limbs];
                    let mut tmp = vec![0_u64; spec.limbs];
                    for k in 0..=m_half {
                        let v = h_i + (k as i128) * (d as i128);
                        let mut acc = spec.one();
                        for &z in &wheel_set {
                            let pv = curve.hat_psi_single(&spec, v - z);
                            spec.mul_mod_scratch(&acc, &pv, &mut tmp, &mut prod);
                            acc.copy_from_slice(&tmp);
                        }
                        naive_theta_src[k * spec.limbs..(k + 1) * spec.limbs].copy_from_slice(&acc);
                    }
                }
                let max_j = 2 * m_half + 5;
                let mut psi_d_dbg = vec![0_u64; (max_j + 1) * spec.limbs];
                let mut f_dbg = vec![0_u64; (max_j + 1) * spec.limbs];
                let mut if_dbg = vec![0_u64; (max_j + 1) * spec.limbs];
                f_dbg[0] = 1;
                if_dbg[0] = 1;
                let mut prod_d = vec![0_u64; 2 * spec.limbs];
                for j in 1..=max_j {
                    let pd = curve.hat_psi_single(&spec, (j as i128) * (d as i128));
                    psi_d_dbg[j * spec.limbs..(j + 1) * spec.limbs].copy_from_slice(&pd);
                    let (l, r) = f_dbg.split_at_mut(j * spec.limbs);
                    spec.mul_mod_scratch(&l[(j - 1) * spec.limbs..j * spec.limbs], &pd, &mut r[..spec.limbs], &mut prod_d);
                    let inv = spec.invert_or_gcd(&r[..spec.limbs]).unwrap();
                    if_dbg[j * spec.limbs..(j + 1) * spec.limbs].copy_from_slice(&inv);
                }
                let naive_u_uni = build_u_uni_shifted(
                    &spec,
                    &curve,
                    &naive_theta_src,
                    m_half,
                    &psi_d_dbg,
                    &if_dbg,
                    &if_dbg[spec.limbs..2 * spec.limbs],
                    0,
                    1,
                )
                .unwrap();
                let naive_u_hat = twist_u_uni(&spec, &params, &naive_u_uni, m_half, None, 1);
                assert_eq!(t3.u_hat, naive_u_hat, "Tool3 u_hat mismatch vs naive for p={p} D={d}");
                let u_start = 10u64;
                let total_out = if d >= 210 { 2usize } else { 8usize };
                let m_half = plan.m_half;
                let n_u = t3.n_u;
                let n_r = total_out + n_u - 1;
                let r_u_min = (u_start as i128) - (m_half as i128);
                let mut r_win = vec![0_u64; n_r * spec.limbs];
                params
                    .stream_progression(&spec, &curve, &target, -h_i, r_u_min, n_r, 2, &mut r_win)
                    .unwrap();

                let depth = ((n_r + n_u).max(256).next_power_of_two().trailing_zeros() as usize).max(8);
                let eng = MiddleProductEngine::build(
                    &spec,
                    &t3.u_hat,
                    n_u,
                    depth,
                    0,
                    2,
                )
                .unwrap();
                let mut conv = vec![0_u64; total_out * spec.limbs];
                eng.middle_product_blocks(&spec, &r_win, n_r, total_out, &mut conv)
                    .unwrap();

                let mut conv_sb = vec![0_u64; spec.limbs];
                {
                    let mut prod = vec![0_u64; 2 * spec.limbs];
                    let mut tmp = vec![0_u64; spec.limbs];
                    let mut tmp2 = vec![0_u64; spec.limbs];
                    for idx in 0..n_u {
                        spec.mul_mod_scratch(
                            &t3.u_hat[idx * spec.limbs..(idx + 1) * spec.limbs],
                            &r_win[(n_u - 1 - idx) * spec.limbs..(n_u - idx) * spec.limbs],
                            &mut tmp,
                            &mut prod,
                        );
                        spec.add_mod(&conv_sb, &tmp, &mut tmp2);
                        conv_sb.copy_from_slice(&tmp2);
                    }
                }
                assert_eq!(conv[..spec.limbs], conv_sb[..], "FLINT vs schoolbook mismatch inside Tool3 p={p} D={d}");

                for s in 0..total_out {
                    let u = u_start + s as u64;
                    let ui = u as i128;
                    let mut q_ta = spec.one();
                    let mut prod = vec![0_u64; 2 * spec.limbs];
                    let mut tmp = vec![0_u64; spec.limbs];
                    for j in (ui - m_half as i128)..=(ui + m_half as i128 + 1) {
                        let aj = curve.hat_psi_single(&spec, -h_i + j * (d as i128));
                        let lp = spec.pow_i128_mod(&params.lam, &params.inv_lam, j * (j - 1) / 2);
                        let mut tj = vec![0_u64; spec.limbs];
                        spec.mul_mod_scratch(&aj, &lp, &mut tj, &mut prod);
                        spec.mul_mod_scratch(&q_ta, &tj, &mut tmp, &mut prod);
                        q_ta.copy_from_slice(&tmp);
                    }
                    for j in [ui - m_half as i128 - 1, ui + m_half as i128 + 3] {
                        let aj = curve.hat_psi_single(&spec, -h_i + j * (d as i128));
                        let lp = spec.pow_i128_mod(&params.lam, &params.inv_lam, j * (j - 1) / 2);
                        let mut tj = vec![0_u64; spec.limbs];
                        spec.mul_mod_scratch(&aj, &lp, &mut tj, &mut prod);
                        let inv_tj = spec.invert_or_gcd(&tj).unwrap();
                        spec.mul_mod_scratch(&q_ta, &inv_tj, &mut tmp, &mut prod);
                        q_ta.copy_from_slice(&tmp);
                    }
                    let undo = spec.pow_i128_mod(&params.inv_lam, &params.lam, exp_lam_i128(ui, m_half));
                    let mut got = vec![0_u64; spec.limbs];
                    spec.mul_mod_scratch(&q_ta, &conv[s * spec.limbs..(s + 1) * spec.limbs], &mut tmp, &mut prod);
                    spec.mul_mod_scratch(&tmp, &undo, &mut got, &mut prod);

                    let mut exp_theta = spec.one();
                    for &z in &wheel_set {
                        let p_val = curve.hat_psi_single(&spec, ui * (d as i128) - z);
                        spec.mul_mod_scratch(&exp_theta, &p_val, &mut tmp, &mut prod);
                        exp_theta.copy_from_slice(&tmp);
                    }
                    assert_eq!(got, exp_theta, "Tool 3 / Step 5 parity failed at p={p} D={d} u={u}");
                }
            }
        }
    }

    #[test]
    fn p0_build_u_uni_shifted_shape_guard_checks_element_counts() {
        // M_127 uses w=2 limbs per element: `psi_d.len() = 10` u64s is only 5 elements,
        // which used to sneak past `psi_d.len() <= max_idx_needed` (= 9) and panic out-of-bounds!
        let spec = MpSpec::new(127);
        let w = spec.limbs;
        assert!(w >= 2);
        let m = 2usize;
        let a0_extra_shift = 1usize; // needs psi_d_elems > 2*2 + 3 + 1 = 8
        let theta_src = vec![1_u64; (m + 1) * w];
        let psi_short = vec![1_u64; 6 * w]; // 12 u64 words (> 8), but only 6 elements (<= 8)!
        let if_ok = vec![1_u64; 10 * w];
        let inv1d = vec![1_u64; w];
        let dummy_curve = EdsCurveState::from_weierstrass_parts(
            &spec,
            &Integer::from(3u64),
            &Integer::from(9u64),
            &Integer::from(5u64),
            &Integer::from(7u64),
            None,
        );
        let err = build_u_uni_shifted(
            &spec,
            &dummy_curve,
            &theta_src,
            m,
            &psi_short,
            &if_ok,
            &inv1d,
            a0_extra_shift,
            1,
        )
        .expect_err("must reject undersized psi_d element count cleanly");
        assert!(err.contains("table shape error"), "unexpected err: {err}");
    }

    #[test]
    fn p2_tool3_matches_reference_exact_across_wheels() {
        for &(p, d, workers) in &[
            (41usize, 30u64, 1usize),
            (61usize, 60u64, 2usize),
            (61usize, 210u64, 1usize),
            (127usize, 420u64, 4usize),
            (127usize, 900u64, 4usize),
            (127usize, 2310u64, 4usize),
            (1619usize, 30030u64, 4usize),
        ] {
            let spec = MpSpec::new(p);
            let m = &spec.m_full;
            let target = TargetSpec::from_mersenne(p as u64, Vec::new());
            let x_w = mod_pos(&Integer::from(1234567u64), m);
            let y_w = mod_pos(&Integer::from(89101112u64), m);
            let a_w = mod_pos(&Integer::from(5u64), m);
            let y_w2 = mod_pos(&Integer::from(&y_w * &y_w), m);
            let x2 = mod_pos(&Integer::from(&x_w * &x_w), m);
            let x3 = mod_pos(&Integer::from(&x2 * &x_w), m);
            let ax = mod_pos(&Integer::from(&a_w * &x_w), m);
            let b_w = mod_pos(&(Integer::from(&y_w2 + m) - (x3 + ax)), m);
            let curve = EdsCurveState::from_weierstrass_parts(&spec, &x_w, &y_w2, &a_w, &b_w, Some(&y_w));

            let plan = plan_eds_bgs(p, 500, 10_000, Some(d), 256, false, false, workers).unwrap();
            let params = DirectRatioParams::new_even_step(&spec, &curve, &target, d).unwrap();
            let prefix_cnt = plan.summands[1..]
                .iter()
                .rposition(|s| s.has_zero || !s.f.is_multiple_of(2))
                .map_or(0, |idx| idx + 1);
            assert!(
                prefix_cnt < plan.summands.len() - 1,
                "expected even suffix for p={p} D={d}"
            );

            let out_ref = run_tool3_reference_with_progress(
                &spec, &curve, &target, &params, &plan, workers, None, None,
            )
            .unwrap();
            let out_p2 = run_tool3_p2_with_progress(
                &spec, &curve, &target, &params, &plan, prefix_cnt, workers, None, None,
            )
            .unwrap();

            assert_eq!(out_p2.n_u, out_ref.n_u, "P2 n_u mismatch p={p} D={d}");
            assert_eq!(out_p2.m_half, out_ref.m_half, "P2 m_half mismatch p={p} D={d}");
            assert_eq!(
                out_p2.u_hat, out_ref.u_hat,
                "P2 bit-for-bit u_hat mismatch vs reference p={p} D={d} workers={workers}"
            );
        }

        // Also test P2 with a known cofactor N | M_41 (`M_41 = 13367 * 164511353`).
        let p = 41usize;
        let spec = MpSpec::new(p);
        let m = &spec.m_full;
        let known = Integer::from(13367u64);
        let target_cof = TargetSpec::from_mersenne(41, vec![known]);
        let x_w = mod_pos(&Integer::from(1234567u64), m);
        let y_w = mod_pos(&Integer::from(89101112u64), m);
        let a_w = mod_pos(&Integer::from(5u64), m);
        let y_w2 = mod_pos(&Integer::from(&y_w * &y_w), m);
        let x2 = mod_pos(&Integer::from(&x_w * &x_w), m);
        let x3 = mod_pos(&Integer::from(&x2 * &x_w), m);
        let ax = mod_pos(&Integer::from(&a_w * &x_w), m);
        let b_w = mod_pos(&(Integer::from(&y_w2 + m) - (x3 + ax)), m);
        let curve = EdsCurveState::from_weierstrass_parts(&spec, &x_w, &y_w2, &a_w, &b_w, Some(&y_w));

        let plan = plan_eds_bgs(p, 500, 10_000, Some(210), 256, false, false, 2).unwrap();
        let params = DirectRatioParams::new_even_step(&spec, &curve, &target_cof, 210).unwrap();
        let prefix_cnt = plan.summands[1..]
            .iter()
            .rposition(|s| s.has_zero || !s.f.is_multiple_of(2))
            .map_or(0, |idx| idx + 1);
        let out_ref = run_tool3_reference_with_progress(
            &spec, &curve, &target_cof, &params, &plan, 2, None, None,
        )
        .unwrap();
        let out_p2 = run_tool3_p2_with_progress(
            &spec, &curve, &target_cof, &params, &plan, prefix_cnt, 2, None, None,
        )
        .unwrap();
        let w = spec.limbs;
        assert_eq!(out_p2.u_hat.len(), out_ref.u_hat.len());
        for i in 0..out_p2.n_u {
            let a = mod_pos(&spec.to_integer(&out_p2.u_hat[i * w..(i + 1) * w]), &target_cof.n);
            let b = mod_pos(&spec.to_integer(&out_ref.u_hat[i * w..(i + 1) * w]), &target_cof.n);
            assert_eq!(a, b, "P2 cofactor mod N mismatch at slot {i}");
        }
    }
}
