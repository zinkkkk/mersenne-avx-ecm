//! Prime-power wheel decomposition and RAM-aware EDS-BGS Stage 2 planner.

use crate::stage2::eds_bgs::mod_arith::MpSpec;

/// One symmetric summand step in the EDS-BGS wheel decomposition `S = (+) R_j`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SummandSpec {
    pub step: u64,
    pub f: u64,
    /// True iff `t = 0` belongs to `R_j` (occurs on lifting levels of odd prime powers `q^e, e >= 2`, so `f = q` is odd).
    pub has_zero: bool,
}

impl SummandSpec {
    #[inline]
    pub fn half_pairs(&self) -> u64 {
        if self.has_zero {
            (self.f - 1) / 2
        } else {
            self.f / 2
        }
    }
}

/// Developer/benchmark override knobs read from `ECM_EDS_*` environment variables.
/// Normal users leave `--wheel 0` (auto) and no env vars set.
#[derive(Debug, Clone, Default)]
pub struct EdsDevOverrides {
    pub force_d: Option<u64>,
    pub force_depth: Option<usize>,
    pub force_wave: Option<usize>,
    pub force_streamed: Option<bool>,
    pub cache_spectra: Option<usize>,
    pub group_blocks: Option<usize>,
    pub block_out: Option<usize>,
    pub max_blocks: Option<usize>,
    pub reduced_halo: Option<bool>,
    pub tiled_c3: Option<bool>,
    pub partitioned: Option<bool>,
    pub plan_only: bool,
}

impl EdsDevOverrides {
    pub fn from_env() -> Self {
        fn parse_u64(name: &str) -> Option<u64> {
            std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
        }
        fn parse_usize(name: &str) -> Option<usize> {
            std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
        }
        fn parse_bool(name: &str) -> Option<bool> {
            std::env::var(name).ok().and_then(|v| {
                let s = v.trim();
                if s.is_empty() {
                    None
                } else if s == "0" || s.eq_ignore_ascii_case("false") {
                    Some(false)
                } else {
                    Some(true)
                }
            })
        }
        Self {
            force_d: parse_u64("ECM_EDS_FORCE_D"),
            force_depth: parse_usize("ECM_EDS_FORCE_DEPTH"),
            force_wave: parse_usize("ECM_EDS_FORCE_WAVE"),
            force_streamed: parse_bool("ECM_EDS_FORCE_STREAMED"),
            cache_spectra: parse_usize("ECM_EDS_CACHE_SPECTRA"),
            group_blocks: parse_usize("ECM_EDS_GROUP_BLOCKS"),
            block_out: parse_usize("ECM_EDS_BLOCK_OUT"),
            max_blocks: parse_usize("ECM_EDS_MAX_BLOCKS"),
            reduced_halo: parse_bool("ECM_EDS_REDUCED_HALO"),
            tiled_c3: parse_bool("ECM_EDS_TILED_C3"),
            partitioned: parse_bool("ECM_EDS_PARTITIONED"),
            plan_only: parse_bool("ECM_EDS_PLAN_ONLY").unwrap_or(false),
        }
    }
}

/// Complete execution plan for EDS-BGS Stage 2.
#[derive(Debug, Clone)]
pub struct EdsWheelPlan {
    pub p: usize,
    pub b1: u64,
    pub b2: u64,
    pub d: u64,
    pub h: u64,
    pub phi_d: usize,
    pub m_half: usize,
    pub n_u: usize,
    pub summands: Vec<SummandSpec>,
    pub max_abs_z: i128,
    pub conv_depth: usize,
    pub l_len: usize,
    pub m_blk: usize,
    /// Per-block output count `b <= m_blk` (equals `m_blk` unless decoupled for multi-block groups).
    pub block_out: usize,
    pub num_crt_primes: usize,
    /// Number of consecutive blocks `S` executed per prime wave in streamed Step 5.
    pub superbatch: usize,
    /// Number of full-block filter spectra cached in RAM in streamed Step 5 (`0..=num_crt_primes`).
    pub cache_spectra: usize,
    pub streamed_u: bool,
    pub wave_w: usize,
    pub reduced_halo: bool,
    pub tiled_c3: bool,
    pub partitioned: bool,
    pub u_start: i128,
    pub u_end: i128,
    pub small_prime_cutoff: u64,
    pub est_bytes: u64,
}

pub fn largest_prime_factor(mut n: u64) -> u64 {
    let mut largest = 1u64;
    while n.is_multiple_of(2) {
        largest = 2;
        n /= 2;
    }
    let mut f = 3u64;
    while f.saturating_mul(f) <= n {
        if n.is_multiple_of(f) {
            largest = f;
            while n.is_multiple_of(f) {
                n /= f;
            }
        }
        f += 2;
    }
    if n > 1 {
        largest = n;
    }
    largest
}

pub fn euler_phi_u64(mut n: u64) -> u64 {
    let mut res = n;
    let mut f = 2u64;
    while f.saturating_mul(f) <= n {
        if n.is_multiple_of(f) {
            while n.is_multiple_of(f) {
                n /= f;
            }
            res -= res / f;
        }
        f = if f == 2 { 3 } else { f + 2 };
    }
    if n > 1 {
        res -= res / n;
    }
    res
}

/// Split `R_{q-1}` for odd prime `q` into prime-length centered step-2 symmetric progressions
/// via Montgomery-Kruppa `R_{ab} = b * R_a + R_b`, minimizing Tool 3 intermediate work and
/// keeping final wheel stages as single-shift `f = 2` doublings.
fn push_q_minus_1_factors(rest: &mut Vec<SummandSpec>, q: u64, nq: u64) {
    let mut rem = q - 1;
    let mut mult = nq;
    while rem.is_multiple_of(2) {
        rest.push(SummandSpec {
            step: mult,
            f: 2,
            has_zero: false,
        });
        mult *= 2;
        rem /= 2;
    }
    let mut f = 3u64;
    while f.saturating_mul(f) <= rem {
        while rem.is_multiple_of(f) {
            rest.push(SummandSpec {
                step: 2 * mult,
                f,
                has_zero: true,
            });
            mult *= f;
            rem /= f;
        }
        f += 2;
    }
    if rem > 1 {
        rest.push(SummandSpec {
            step: 2 * mult,
            f: rem,
            has_zero: true,
        });
    }
}

/// Decompose a wheel `D` (requiring `4 | D` or `6 | D`) into centered progression summands
/// ordered with one `f = 2` base step first and the remaining steps descending by `f`.
pub fn decompose_wheel(d: u64) -> Result<Vec<SummandSpec>, String> {
    if d < 4 || !d.is_multiple_of(2) || (!d.is_multiple_of(4) && !d.is_multiple_of(3)) {
        return Err(format!(
            "EDS-BGS wheel D={d} must be even and divisible by 4 or 3 (e.g., 12, 30, 90, 210, 2310)"
        ));
    }

    let a = d.trailing_zeros();
    let mut rem = d >> a;
    let mut odd_powers: Vec<(u64, u32)> = Vec::new();
    let mut f = 3u64;
    while f.saturating_mul(f) <= rem {
        if rem.is_multiple_of(f) {
            let mut e = 0u32;
            while rem.is_multiple_of(f) {
                rem /= f;
                e += 1;
            }
            odd_powers.push((f, e));
        }
        f += 2;
    }
    if rem > 1 {
        odd_powers.push((rem, 1));
    }

    let first: SummandSpec;
    let mut rest: Vec<SummandSpec> = Vec::new();

    if a >= 2 {
        // 4 | D: R_{2,0} = {+- M_2} first, remaining 2-levels later, all odd powers have 4 | N_q.
        let m2 = d >> a;
        first = SummandSpec {
            step: m2,
            f: 2,
            has_zero: false,
        };
        for ell in 1..=(a - 2) {
            rest.push(SummandSpec {
                step: m2 << ell,
                f: 2,
                has_zero: false,
            });
        }
        for &(q, e) in &odd_powers {
            let qe = q.pow(e);
            let nq = d / qe;
            push_q_minus_1_factors(&mut rest, q, nq);
            let mut q_pow = q;
            for _ in 1..e {
                rest.push(SummandSpec {
                    step: q_pow * nq,
                    f: q,
                    has_zero: true,
                });
                q_pow *= q;
            }
        }
    } else {
        // 2 || D and 3 | D: anchor with 3^e base f=2 step (odd), lifting levels of 3 get factor 2.
        let &(_, e3) = odd_powers
            .iter()
            .find(|&&(q, _)| q == 3)
            .expect("3 divides D checked above");
        let n3_base = d / (2 * 3u64.pow(e3));
        first = SummandSpec {
            step: n3_base,
            f: 2,
            has_zero: false,
        };
        let mut pow3 = 3u64;
        for _ in 1..e3 {
            rest.push(SummandSpec {
                step: 2 * pow3 * n3_base,
                f: 3,
                has_zero: true,
            });
            pow3 *= 3;
        }
        for &(q, e) in &odd_powers {
            if q == 3 {
                continue;
            }
            let qe = q.pow(e);
            let nq = d / qe;
            push_q_minus_1_factors(&mut rest, q, nq);
            let mut q_pow = q;
            for _ in 1..e {
                rest.push(SummandSpec {
                    step: q_pow * nq,
                    f: q,
                    has_zero: true,
                });
                q_pow *= q;
            }
        }
    }

    // Descending f minimizes Tool 3 intermediate polynomial work!
    rest.sort_by(|x, y| y.f.cmp(&x.f).then_with(|| y.step.cmp(&x.step)));

    let mut out = Vec::with_capacity(1 + rest.len());
    out.push(first);
    out.extend(rest);
    Ok(out)
}

#[inline]
pub fn compute_max_abs_z(summands: &[SummandSpec]) -> i128 {
    let mut sum = 0i128;
    for s in summands {
        sum += (s.half_pairs() as i128) * (s.step as i128);
    }
    sum
}

/// Calibrated Step-5 wall-time proxy (in Tool-1 modular-point work units on 1 thread, divided by `par`).
///
/// Calibrated directly against M1619 Ryzen 7 5800X measurements across `L = 2^22..2^25`,
/// `W = 4..8`, `S = 1..5`, `C = 0..67`, and full cached vs prime-wave-major streamed modes.
#[allow(clippy::too_many_arguments)]
fn step5_calibrated_score(
    n_u: usize,
    l_len: usize,
    conv_depth: usize,
    streamed_u: bool,
    wave_w: usize,
    default_wave: usize,
    superbatch: usize,
    block_out: usize,
    cache_spectra: usize,
    num_crt_primes: usize,
    total_u: usize,
    workers: usize,
) -> f64 {
    let par = (workers.max(1) as f64).min(16.0);
    let m_blk = l_len.saturating_sub(n_u).saturating_add(1).max(1);
    let b_out = block_out.clamp(1, m_blk);
    let total_u_f = total_u.max(1) as f64;
    let n_blocks = (total_u_f / (b_out as f64)).ceil().max(1.0);

    let k = num_crt_primes.max(1);
    let crt_rel = (k as f64) / 67.0;
    let l_f = l_len as f64;
    let n_u_f = n_u as f64;
    let b_f = b_out as f64;
    let depth_scale = 0.85 + 0.15 * (conv_depth as f64) / 22.0;
    let t_frac = ((n_u + b_out - 1).min(l_len) as f64) / l_f;
    let fft_trunc_scale = 0.25 + 0.75 * t_frac;

    if !streamed_u {
        let filter_build_once = 0.24 * l_f * depth_scale + 0.26 * n_u_f;
        let per_block = 0.52 * l_f * depth_scale * fft_trunc_scale + 0.26 * (n_u_f + b_f);
        let per_out = 0.78 * total_u_f;
        return ((filter_build_once + n_blocks * per_block + per_out) * crt_rel) / par;
    }

    let wv = wave_w.clamp(1, k);
    let dw = default_wave.clamp(1, k);
    let eff_fft_w = if conv_depth >= 24 && wv.min(workers.max(1)) > 4 {
        (workers / 2).clamp(4, wv.min(workers.max(1)))
    } else {
        wv.min(workers.max(1)).max(1)
    };
    let fft_par_ratio = ((wv.div_ceil(eff_fft_w) * eff_fft_w) as f64) / (wv as f64);
    let waves_rel = (k.div_ceil(wv) as f64) / (k.div_ceil(dw) as f64);
    let red_wv_scale = 0.70 + 0.30 * waves_rel;
    let crt_wv_scale = 0.35 + 0.65 * waves_rel;
    let eff_s = (superbatch.max(1) as f64).min(n_blocks);
    let n_groups = (n_blocks / eff_s).ceil().max(1.0);
    let cached_k = cache_spectra.min(k);
    let uncached_frac = ((k - cached_k) as f64) / (k as f64);
    let cache_d = conv_depth.clamp(8, 20);
    let ctx_alloc = if conv_depth > cache_d {
        0.075 * l_f * ((wv as f64) / 8.0)
    } else {
        0.0
    };
    let filter_cost_all = 0.24 * l_f * depth_scale * fft_par_ratio + 0.26 * n_u_f * red_wv_scale;
    let cache_build_once = (1.0 - uncached_frac) * filter_cost_all;
    let per_group_fixed = uncached_frac * filter_cost_all + ctx_alloc;
    let per_block =
        0.56 * l_f * depth_scale * fft_trunc_scale * fft_par_ratio + 0.26 * (n_u_f + b_f) * red_wv_scale;
    let per_out = (0.62 * crt_wv_scale + 0.18) * total_u_f;

    ((cache_build_once + n_groups * per_group_fixed + n_blocks * per_block + per_out) * crt_rel) / par
}

/// Choose FLINT CRT prime count, convolution depth, streaming mode, and memory usage for wheel `d`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_wheel_plan(
    spec: &MpSpec,
    d: u64,
    b1: u64,
    b2: u64,
    mem_budget_mib: usize,
    force_low_mem: bool,
    workers: usize,
) -> Result<EdsWheelPlan, String> {
    let summands = decompose_wheel(d)?;
    let phi_d: usize = summands
        .iter()
        .map(|s| s.f as usize)
        .try_fold(1usize, |acc, x| acc.checked_mul(x))
        .ok_or_else(|| format!("phi({d}) overflows usize"))?;
    if phi_d < 2 || !phi_d.is_multiple_of(2) {
        return Err(format!("Wheel D={d} gave invalid phi(D)={phi_d}"));
    }
    let m_half = phi_d / 2;
    let n_u = phi_d + 2;
    let max_abs_z = compute_max_abs_z(&summands);

    let num_crt_primes = crate::stage2::eds_bgs::poly_conv::crt_prime_count(spec.p, n_u);

    // Choose baseline convolution length L >= max(256, 4/3 * n_u) (rounded up to power of 2)
    // so M_blk >= L / 4 while allowing larger wheels at dense FFT thresholds before jumping 2x in L.
    let min_l = (n_u + n_u / 3).max(256).next_power_of_two();
    let mut conv_depth = min_l.trailing_zeros() as usize;
    if conv_depth < 8 {
        conv_depth = 8;
    }

    // Span of giant u steps to cover primes in (B1, B2].
    // Because gcd(z, D) = 1 for every z in S, u*D - z != 0 for all integers u (even u <= 0).
    // Allowing u_start <= 0 guarantees EVERY prime p > max(B1, max_prime_factor(D)) lies in [u_start..=u_end],
    // completely eliminating the expensive trial-division pre-window scan on large wheels.
    let small_prime_cutoff = largest_prime_factor(d);
    let u_start_i = (b1 as i128 - max_abs_z).div_euclid(d as i128);
    let u_end_i = (b2 as i128 + max_abs_z).div_euclid(d as i128) + 1;
    let u_start = u_start_i;
    let u_end = u_end_i.max(u_start + 1);
    let total_u = usize::try_from(u_end - u_start + 1)
        .map_err(|_| format!("Wheel D={d} giant span {} exceeds usize", u_end - u_start + 1))?;
    let mut l_len = 1usize << conv_depth;

    let budget_bytes = (mem_budget_mib as u64) * 1024 * 1024;
    // Twiddle tables (`w2tab`) are explicitly modeled below, so keep ~6% OS/arena slack.
    let safe_budget = (budget_bytes * 15) / 16;
    let p_bytes = spec.packed_bytes() as u64;
    let w_plus2 = (spec.limbs + 2) as u64;

    let compute_tool3_peak = |ctx_depth: usize, step5_streamed: bool| -> u64 {
        let last_s = summands[1..]
            .iter()
            .min_by_key(|s| (s.f, std::cmp::Reverse(s.step)))
            .copied()
            .unwrap_or(SummandSpec {
                step: 1,
                f: 2,
                has_zero: false,
            });
        let last_f = (last_s.f as usize).max(2);
        let m_cur = (m_half / last_f).max(1);
        let n_u_st = 2 * m_cur + 2;
        let out_cnt_st = 2 * m_half + 2;
        let n_r_st = out_cnt_st + n_u_st + 2;
        let r_pairs_st = last_s.half_pairs();

        let cache_d = if step5_streamed {
            ctx_depth.clamp(8, 20)
        } else {
            ctx_depth.max(8)
        };
        let shared_twiddle = (num_crt_primes as u64) * (1u64 << cache_d) * 4;

        let eng_bytes = if m_cur < 24 {
            0u64
        } else {
            let max_d = ctx_depth.max(8);
            let min_st = (n_u_st + n_u_st / 2).max(256).next_power_of_two();
            let base_cap = if ctx_depth >= 26 {
                1usize << ctx_depth.min(30)
            } else {
                1usize << 24
            };
            let cap_st = (1usize << max_d).min(min_st.max(base_cap));
            let single_blk = (n_u_st + out_cnt_st + 4).next_power_of_two().min(cap_st);
            let depth_st = single_blk
                .max(min_st)
                .trailing_zeros()
                .max(8)
                .min(max_d as u32) as usize;
            let l_st = 1usize << depth_st;
            let acc_cnt = out_cnt_st.min(l_st - n_u_st + 1) as u64;
            let streamed_st =
                depth_st > cache_d || (num_crt_primes as u64) * (l_st as u64) * 8 > 512 * 1024 * 1024;
            if streamed_st {
                let wave_cap = if m_half >= 9_000_000 { 4 } else { 8 };
                let wave_w = workers.clamp(1, wave_cap).min(num_crt_primes.max(1)) as u64;
                let transient_tw = if depth_st > cache_d {
                    wave_w * (l_st as u64) * 4
                } else {
                    0
                };
                acc_cnt * (w_plus2 * 8)
                    + 2 * wave_w * (l_st as u64) * 8
                    + transient_tw
            } else {
                (num_crt_primes as u64) * (l_st as u64 + acc_cnt) * 8
                    + (workers.clamp(1, num_crt_primes.max(1)) as u64) * (l_st as u64) * 8
            }
        };

        // `f_tab`, `u_uni`, `theta_cur`, and `r_t` are dropped early; `inv_ta` + `pref` use 256-elem
        // sliding tiles; single-shift f=2 updates `conv` in-place without allocating `theta_new`.
        let theta_words = if last_f == 2 && !last_s.has_zero { 0 } else { m_half };
        let base_live =
            (4 * m_half + n_u_st + theta_words + 64) as u64 * p_bytes + shared_twiddle;
        let step_conv = base_live + (n_r_st + out_cnt_st) as u64 * p_bytes + eng_bytes;
        let step_inv = base_live
            + (n_r_st + out_cnt_st) as u64 * p_bytes
            + if r_pairs_st <= 1 { 0 } else { eng_bytes };
        step_conv.max(step_inv)
    };

    let default_wave = workers.clamp(1, 8).min(num_crt_primes.max(1)).max(1);
    let ov = EdsDevOverrides::from_env();
    let compute_step5_bytes = |l: usize,
                               depth: usize,
                               streamed: bool,
                               wave: usize,
                               sb: usize,
                               blk_out: usize,
                               cache_sp: usize,
                               red_halo: bool|
     -> u64 {
        let m_blk = l - n_u + 1;
        let b_out = blk_out.clamp(1, m_blk);
        let sb_out = (sb.max(1).saturating_mul(b_out)).min(total_u.max(1)) as u64;
        let r_win_bytes = (sb_out + (n_u as u64).saturating_sub(1)) * p_bytes;
        let u_hat_bytes = (n_u as u64) * p_bytes;
        if streamed {
            let cache_d = depth.clamp(8, 20);
            let shared_twiddle = (num_crt_primes as u64) * (1u64 << cache_d) * 4;
            let wave_w = wave.clamp(1, 8).min(num_crt_primes.max(1)) as u64;
            let c_sp = cache_sp.min(num_crt_primes) as u64;
            let transient_tw = if depth > cache_d {
                wave_w * (l as u64) * 4
            } else {
                0
            };
            let cached_sp_bytes = c_sp * (l as u64) * 8;
            let halo_bytes = if red_halo && sb > 1 {
                wave_w * (n_u.saturating_sub(1) as u64) * 8
            } else {
                0
            };
            shared_twiddle
                + transient_tw
                + cached_sp_bytes
                + u_hat_bytes
                + r_win_bytes
                + sb_out * (w_plus2 * 8)
                + 2 * wave_w * (l as u64) * 8
                + halo_bytes
        } else {
            let twiddle_bytes = (num_crt_primes as u64) * (l as u64) * 4;
            let static_u = (num_crt_primes as u64) * (l as u64) * 8;
            let u_mat = (num_crt_primes as u64) * sb_out * 8;
            let fft_scratch = (workers.max(1).min(num_crt_primes.max(1)) as u64) * (l as u64) * 8;
            twiddle_bytes + static_u + u_hat_bytes.max(r_win_bytes + u_mat + fft_scratch)
        }
    };

    let mut wave_w = default_wave;
    let mut superbatch = 1usize;
    let mut block_out = l_len - n_u + 1;
    let mut cache_spectra = 0usize;
    let min_l_peak_cached = compute_tool3_peak(conv_depth, false)
        .max(compute_step5_bytes(l_len, conv_depth, false, wave_w, 1, l_len - n_u + 1, 0, false));
    let mut streamed_u = force_low_mem || min_l_peak_cached > safe_budget;

    if !force_low_mem {
        let l_cap = 1usize << 34;
        let max_helpful_l = total_u
            .saturating_add(n_u)
            .checked_next_power_of_two()
            .unwrap_or(l_cap)
            .min(l_cap)
            .max(l_len);
        let mut best_l = l_len;
        let mut best_depth = conv_depth;
        let mut best_streamed = streamed_u;
        let mut best_wave = wave_w;
        let mut best_sb = 1usize;
        let mut best_blk_out = l_len - n_u + 1;
        let mut best_cache_sp = 0usize;
        let mut best_work = f64::INFINITY;

        let mut consider = |cl: usize,
                            cd: usize,
                            st: bool,
                            wv: usize,
                            sb: usize,
                            bo: usize,
                            csp: usize,
                            t3p: u64| {
            let s5p = compute_step5_bytes(cl, cd, st, wv, sb, bo, csp, false);
            if t3p.max(s5p) <= safe_budget {
                let work = step5_calibrated_score(
                    n_u,
                    cl,
                    cd,
                    st,
                    wv,
                    default_wave,
                    sb,
                    bo,
                    csp,
                    num_crt_primes,
                    total_u,
                    workers,
                );
                if work < best_work {
                    best_work = work;
                    best_l = cl;
                    best_depth = cd;
                    best_streamed = st;
                    best_wave = wv;
                    best_sb = sb;
                    best_blk_out = bo;
                    best_cache_sp = csp;
                }
            }
        };

        let mut cand_l = l_len;
        let mut cand_depth = conv_depth;
        while cand_l <= max_helpful_l {
            let cand_m_blk = cand_l - n_u + 1;
            let cand_n_blks_full = total_u.div_ceil(cand_m_blk).max(1);
            for &st_mode in &[false, true] {
                let t3p = compute_tool3_peak(cand_depth, st_mode);
                if t3p > safe_budget {
                    continue;
                }
                if !st_mode {
                    consider(cand_l, cand_depth, false, default_wave, 1, cand_m_blk, 0, t3p);
                    continue;
                }

                let wave_cands: &[usize] = &[default_wave, 4, 2, 1];
                let mut prev_wv = usize::MAX;
                for &wv in wave_cands {
                    if wv > default_wave || wv == prev_wv {
                        continue;
                    }
                    prev_wv = wv;

                    let cache_d = cand_depth.clamp(8, 20);
                    let fixed_bytes = (num_crt_primes as u64) * (1u64 << cache_d) * 4
                        + if cand_depth > cache_d {
                            (wv as u64) * (cand_l as u64) * 4
                        } else {
                            0
                        }
                        + (n_u as u64) * p_bytes
                        + (n_u.saturating_sub(1) as u64) * p_bytes
                        + 2 * (wv as u64) * (cand_l as u64) * 8;
                    if fixed_bytes >= safe_budget {
                        continue;
                    }
                    let rem = safe_budget - fixed_bytes;
                    let per_out = p_bytes + w_plus2 * 8;
                    let max_group_out = ((rem / per_out) as usize).min(total_u.max(1));
                    if max_group_out == 0 {
                        continue;
                    }
                    let sp_bytes = (cand_l as u64) * 8;

                    // 1. Single-block `S = 1`, spending spare RAM on wave-aligned `cache_spectra` if >1 block total.
                    let bo1 = cand_m_blk.min(max_group_out);
                    consider(cand_l, cand_depth, true, wv, 1, bo1, 0, t3p);
                    if cand_n_blks_full > 1 && bo1 == cand_m_blk {
                        let used1 = (bo1.min(total_u) as u64) * per_out;
                        let raw_c = (((rem.saturating_sub(used1)) / sp_bytes) as usize)
                            .min(num_crt_primes);
                        let c1 = if raw_c >= num_crt_primes {
                            num_crt_primes
                        } else {
                            (raw_c / wv) * wv
                        };
                        if c1 > 0 {
                            consider(cand_l, cand_depth, true, wv, 1, bo1, c1, t3p);
                        }
                    }

                    // 2. Multi-block prime-wave-major superbatches `S in [2, 3, 4, 6, 8]`.
                    if cand_n_blks_full > 1 {
                        let min_decoupled = (cand_m_blk * 3) / 4;
                        for &sb in &[2usize, 3, 4, 6, 8] {
                            let sb_eff = sb.min(cand_n_blks_full);
                            if sb_eff < 2 {
                                continue;
                            }
                            let full_need = sb_eff.saturating_mul(cand_m_blk).min(total_u);
                            if full_need <= max_group_out {
                                consider(cand_l, cand_depth, true, wv, sb_eff, cand_m_blk, 0, t3p);
                                // If there are still multiple groups, spend remaining RAM on wave-aligned spectrum cache.
                                if cand_n_blks_full > sb_eff {
                                    let used = (full_need as u64) * per_out;
                                    let raw_c = (((rem.saturating_sub(used)) / sp_bytes) as usize)
                                        .min(num_crt_primes);
                                    let c_rem = if raw_c >= num_crt_primes {
                                        num_crt_primes
                                    } else {
                                        (raw_c / wv) * wv
                                    };
                                    if c_rem > 0 {
                                        consider(
                                            cand_l, cand_depth, true, wv, sb_eff, cand_m_blk, c_rem,
                                            t3p,
                                        );
                                    }
                                }
                            } else {
                                // Decoupled `block_out < m_blk` (keeps >=75% FFT duty cycle while unlocking `S >= 2`).
                                let dec_b = (max_group_out / sb_eff).min(cand_m_blk);
                                if dec_b >= min_decoupled.max(1) {
                                    consider(cand_l, cand_depth, true, wv, sb_eff, dec_b, 0, t3p);
                                }
                            }
                        }
                    }
                }
            }
            if cand_l == max_helpful_l {
                break;
            }
            cand_l <<= 1;
            cand_depth += 1;
        }
        if best_work.is_finite() {
            l_len = best_l;
            conv_depth = best_depth;
            streamed_u = best_streamed;
            wave_w = best_wave;
            superbatch = best_sb;
            block_out = best_blk_out;
            cache_spectra = best_cache_sp;
        }
    }

    let forced_geom = ov.force_depth.is_some() || ov.force_streamed.is_some() || ov.force_wave.is_some();
    if let Some(fd) = ov.force_depth {
        let fd_clamped = fd.clamp(8, 34);
        let forced_l = 1usize << fd_clamped;
        if forced_l >= n_u {
            conv_depth = fd_clamped;
            l_len = forced_l;
        }
    }
    if let Some(fs) = ov.force_streamed {
        streamed_u = fs;
    }
    if let Some(fw) = ov.force_wave {
        wave_w = fw.clamp(1, num_crt_primes.max(1));
    }

    let m_blk = l_len - n_u + 1;
    if forced_geom {
        block_out = m_blk;
        superbatch = 1;
        cache_spectra = 0;
    }
    block_out = ov.block_out.map_or(block_out.clamp(1, m_blk), |b| b.clamp(1, m_blk));
    superbatch = ov.group_blocks.map_or(superbatch.max(1), |s| s.max(1));
    cache_spectra = if streamed_u {
        ov.cache_spectra.unwrap_or(cache_spectra).min(num_crt_primes)
    } else {
        0
    };
    let reduced_halo = ov.reduced_halo.unwrap_or(false);
    let tiled_c3 = ov.tiled_c3.unwrap_or(true);
    let partitioned = ov.partitioned.unwrap_or(false);
    let est_bytes = compute_tool3_peak(conv_depth, streamed_u).max(compute_step5_bytes(
        l_len,
        conv_depth,
        streamed_u,
        wave_w,
        superbatch,
        block_out,
        cache_spectra,
        reduced_halo,
    ));

    Ok(EdsWheelPlan {
        p: spec.p,
        b1,
        b2,
        d,
        h: d / 2,
        phi_d,
        m_half,
        n_u,
        summands,
        max_abs_z,
        conv_depth,
        l_len,
        m_blk,
        block_out,
        num_crt_primes,
        superbatch,
        cache_spectra,
        streamed_u,
        wave_w,
        reduced_halo,
        tiled_c3,
        partitioned,
        u_start,
        u_end,
        small_prime_cutoff,
        est_bytes,
    })
}

/// Dense smooth prime-power wheel catalog spanning small tests (`D=12`) to multi-TB deep-B2 runs.
pub fn candidate_wheels() -> &'static [u64] {
    static WHEELS: std::sync::LazyLock<Vec<u64>> = std::sync::LazyLock::new(|| {
        let mut out: Vec<u64> = vec![
            12, 30, 60, 90, 210, 420, 840, 2310, 4620, 9240, 13860, 30030, 60060, 90090, 120120,
            150150, 180180, 300300, 330330, 510510, 630630, 1021020, 2042040,
        ];
        let smooth_mults: Vec<u64> = (1u64..=64)
            .filter(|&m| largest_prime_factor(m) <= 13)
            .collect();
        for &(core, max_m) in &[
            (30_030u64, 48u64),
            (510_510u64, 64u64),
            (9_699_690u64, 64u64),
            (223_092_870u64, 64u64),
            (6_469_693_230u64, 32u64),
        ] {
            for &m in &smooth_mults {
                if m > max_m {
                    break;
                }
                if let Some(d) = core.checked_mul(m) {
                    out.push(d);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    });
    &WHEELS
}

/// Automatically select the fastest RAM-legal prime-power wheel for `(p, b1, b2)`.
#[allow(clippy::too_many_arguments)]
pub fn plan_eds_bgs(
    p: usize,
    b1: u64,
    b2: u64,
    forced_wheel: Option<u64>,
    mem_budget_mib: usize,
    allow_over_budget: bool,
    force_low_mem: bool,
    workers: usize,
) -> Result<EdsWheelPlan, String> {
    if b2 <= b1 {
        return Err(format!("B2 ({b2}) must be strictly greater than B1 ({b1})"));
    }
    let spec = MpSpec::new(p);
    let budget_bytes = (mem_budget_mib.max(64) as u64) * 1024 * 1024;

    let ov = EdsDevOverrides::from_env();
    let effective_forced = forced_wheel.or(ov.force_d);
    if let Some(d) = effective_forced {
        let plan = evaluate_wheel_plan(&spec, d, b1, b2, mem_budget_mib, force_low_mem, workers)?;
        if plan.est_bytes > budget_bytes && !allow_over_budget && ov.force_d.is_none() {
            return Err(format!(
                "Wheel D={d} estimated RAM {:.1} MiB exceeds --memory-mib={mem_budget_mib} (pass --allow-over-budget or smaller --wheel)",
                plan.est_bytes as f64 / (1024.0 * 1024.0)
            ));
        }
        return Ok(plan);
    }

    // Broad dense ladder of smooth even prime-power wheels spanning toy tests up to >1 TB deep-B2 runs.
    let candidates = candidate_wheels();

    let span = b2.saturating_sub(b1);
    let auto_budget = (budget_bytes * 15) / 16;
    let mut best_plan: Option<EdsWheelPlan> = None;
    let mut best_score = f64::INFINITY;

    for &d in candidates {
        // Keep enough giant steps and reasonable wheel size relative to Stage 2 span.
        if d > span.max(60) && d > 30 {
            continue;
        }
        let Ok(plan) = evaluate_wheel_plan(&spec, d, b1, b2, mem_budget_mib, force_low_mem, workers)
        else {
            continue;
        };
        if plan.est_bytes > auto_budget && !allow_over_budget {
            continue;
        }
        // Calibrated cost model (in units of 1 Tool-1 modular point on 1 thread):
        let par = (workers.max(1) as f64).min(16.0);
        let total_u = (plan.u_end - plan.u_start + 1) as f64;
        let tool1_ops = (total_u + plan.n_u as f64) / par;
        let crt_rel = (plan.num_crt_primes as f64) / 67.0;
        let mut tool3_ops = (2 * plan.m_half + 5) as f64 / par;
        let mut m_cur = 1usize;
        for (idx, s) in plan.summands.iter().enumerate() {
            if idx == 0 {
                continue;
            }
            let m_new = m_cur * (s.f as usize);
            let shifts = (s.half_pairs() as usize) + usize::from(s.has_zero);
            let pts = (2 * m_new + 2) as f64;
            let eff_par = if m_new >= 512 {
                par
            } else {
                par.min((shifts as f64).max(1.0))
            };
            // r_t (~1.0/pt) + ta (~0.6/pt) + sliding batch-inv+q_ta (~1.8/pt) + theta_new (~0.4/pt)
            tool3_ops += (3.8 * pts * (shifts as f64)) / eff_par;
            if m_cur >= 24 {
                let n_u_st = 2 * m_cur + 2;
                let base_cap = if plan.conv_depth >= 26 {
                    1usize << plan.conv_depth.min(30)
                } else {
                    1usize << 24
                };
                let min_st = (n_u_st + n_u_st / 2).max(256).next_power_of_two();
                let cap_st = plan.l_len.min(min_st.max(base_cap));
                let raw_st = (n_u_st + 2 * m_new + 2 + 4).next_power_of_two().min(cap_st);
                let l_st = raw_st.max(min_st).min(plan.l_len);
                let l_st_f = l_st as f64;
                let n_st_out = (2 * m_new + 2) as f64;
                let n_blk_st = (n_st_out / (l_st_f - n_u_st as f64).max(1.0)).ceil().max(1.0);
                let stage_streamed = (plan.num_crt_primes as u64) * (l_st as u64) * 8 > 512 * 1024 * 1024;
                let st_u_coef = if stage_streamed { 0.65 } else { 0.25 };
                let st_c_coef = if stage_streamed { 1.65 } else { 1.50 };
                tool3_ops += ((shifts as f64) * n_blk_st * (st_u_coef * crt_rel * l_st_f + st_c_coef * crt_rel * (n_st_out / n_blk_st))) / eff_par;
            } else {
                tool3_ops += ((shifts as f64) * (m_cur as f64) * pts * 0.4) / eff_par;
            }
            m_cur = m_new;
        }
        let total_u_usize = (plan.u_end - plan.u_start + 1).max(1) as usize;
        let default_wave = workers.clamp(1, 8).min(plan.num_crt_primes.max(1)).max(1);
        let step5_ops = step5_calibrated_score(
            plan.n_u,
            plan.l_len,
            plan.conv_depth,
            plan.streamed_u,
            plan.wave_w,
            default_wave,
            plan.superbatch,
            plan.block_out,
            plan.cache_spectra,
            plan.num_crt_primes,
            total_u_usize,
            workers,
        );
        let score = tool1_ops + tool3_ops + step5_ops;
        if score < best_score {
            best_score = score;
            best_plan = Some(plan);
        }
    }

    if let Some(plan) = best_plan {
        return Ok(plan);
    }

    // Fallback: smallest valid wheel (12 or 30).
    let fallback = evaluate_wheel_plan(&spec, 12, b1, b2, mem_budget_mib, force_low_mem, workers)?;
    if fallback.est_bytes > budget_bytes && !allow_over_budget {
        return Err(format!(
            "Even minimal wheel D=12 requires {:.1} MiB > --memory-mib={mem_budget_mib} (pass --allow-over-budget)",
            fallback.est_bytes as f64 / (1024.0 * 1024.0)
        ));
    }
    Ok(fallback)
}

/// Enumerate the explicit signed integer set `S = (+) R_j` generated by `summands`.
pub fn materialize_wheel_set(summands: &[SummandSpec]) -> Vec<i128> {
    let mut cur = vec![0i128];
    for s in summands {
        let r = s.half_pairs() as i128;
        let step = s.step as i128;
        let mut next = Vec::with_capacity(cur.len() * (s.f as usize));
        for &base in &cur {
            for t in -r..=r {
                if t == 0 && !s.has_zero {
                    continue;
                }
                next.push(base + t * step);
            }
        }
        cur = next;
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    }

    #[test]
    fn prime_power_wheel_decompositions_are_exact_coprime_bijections() {
        for &d in &[
            4u64, 6, 12, 18, 24, 30, 36, 60, 90, 180, 210, 420, 900, 2310, 4620, 30030, 60060,
            120120, 510510,
        ] {
            let summands = decompose_wheel(d).unwrap();
            let phi: u64 = summands.iter().map(|s| s.f).product();
            assert_eq!(phi, euler_phi_u64(d), "phi mismatch for D={d}");

            let set = materialize_wheel_set(&summands);
            assert_eq!(set.len() as u64, phi);

            let max_abs = compute_max_abs_z(&summands);
            let mut residues = BTreeSet::new();
            for &z in &set {
                assert!(z != 0, "wheel D={d} must never include 0");
                assert!(z.abs() <= max_abs);
                let r = z.rem_euclid(d as i128) as u64;
                assert_eq!(gcd_u64(r, d), 1, "residue {r} not coprime to D={d}");
                assert!(residues.insert(r), "duplicate residue {r} mod D={d}");
            }
            assert_eq!(residues.len() as u64, phi);

            // Symmetry check: -z in S for every z in S.
            let raw_set: BTreeSet<i128> = set.iter().copied().collect();
            for &z in &set {
                assert!(raw_set.contains(&(-z)), "S not symmetric at z={z} D={d}");
            }
        }
    }

    #[test]
    fn plan_eds_bgs_m1619_24gb_deep_b2_respects_budget_and_uses_streamed_l25() {
        let p17 = plan_eds_bgs(1619, 1_000_000, 100_000_000_000_000_000, None, 24_000, false, false, 8)
            .unwrap();
        assert!(p17.streamed_u, "B2=1e17 in 24GB should choose streamed_u");
        assert_eq!(p17.conv_depth, 25, "B2=1e17 should unlock L=2^25");
        assert!(p17.d >= 58_198_140, "unexpected small D={}", p17.d);
        assert!(p17.est_bytes <= (24_000u64 * 1024 * 1024 * 15) / 16);
    }

    #[test]
    fn plan_eds_bgs_scales_smoothly_for_deep_b2_and_large_ram_up_to_1tb() {
        // Every candidate wheel must decompose cleanly without overflow.
        for &d in candidate_wheels() {
            let sum = decompose_wheel(d).unwrap();
            let phi: u64 = sum.iter().map(|s| s.f).product();
            assert_eq!(phi, euler_phi_u64(d), "phi mismatch for candidate D={d}");
        }

        // Verify deep B2=1e17..1e19 plans scale across 32 GiB -> 1+ TiB smoothly beyond D=223M and L=2^25.
        let p64 = plan_eds_bgs(1619, 1_000_000, 100_000_000_000_000_000, None, 65_536, false, false, 8).unwrap();
        let p128 = plan_eds_bgs(1619, 1_000_000, 100_000_000_000_000_000, None, 131_072, false, false, 8).unwrap();
        let p256 = plan_eds_bgs(1619, 1_000_000, 1_000_000_000_000_000_000, None, 262_144, false, false, 8).unwrap();
        let p512 = plan_eds_bgs(1619, 1_000_000, 1_000_000_000_000_000_000, None, 524_288, false, false, 8).unwrap();
        let p1tb = plan_eds_bgs(1619, 1_000_000, 10_000_000_000_000_000_000, None, 1_048_576, false, false, 8).unwrap();

        for &(budget_mib, plan) in &[
            (65_536u64, &p64),
            (131_072, &p128),
            (262_144, &p256),
            (524_288, &p512),
            (1_048_576, &p1tb),
        ] {
            eprintln!(
                "[plan-scale] mem={} GiB D={} phi={} L=2^{} st={} wv={} S={} b={} C={} est={:.2} GiB",
                budget_mib / 1024,
                plan.d,
                plan.phi_d,
                plan.conv_depth,
                plan.streamed_u,
                plan.wave_w,
                plan.superbatch,
                plan.block_out,
                plan.cache_spectra,
                plan.est_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            assert!(
                plan.est_bytes <= (budget_mib * 1024 * 1024 * 15) / 16,
                "exceeded budget {budget_mib}: est={}",
                plan.est_bytes
            );
        }
        for &mem_mib in &[24_000usize, 24_576, 25_000, 26_624, 28_672, 32_768] {
            for &b2 in &[100_000_000_000_000_000u64, 1_000_000_000_000_000_000] {
                let p = plan_eds_bgs(1619, 20_000_000_000, b2, None, mem_mib, false, false, 8).unwrap();
                eprintln!(
                    "[plan-24-32] mem={mem_mib} MiB B2={b2:.0e} -> D={} phi={} L=2^{} st={} wv={} S={} b={} (m_blk={}) C={} est={:.2} GiB",
                    p.d,
                    p.phi_d,
                    p.conv_depth,
                    p.streamed_u,
                    p.wave_w,
                    p.superbatch,
                    p.block_out,
                    p.m_blk,
                    p.cache_spectra,
                    p.est_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
        }
        assert!(p64.conv_depth >= 26 && p64.d > 116_396_280, "64GB plan={:?}", (p64.d, p64.conv_depth));
        assert!(p128.conv_depth >= 26 && p128.phi_d > p64.phi_d, "128GB plan={:?}", (p128.d, p128.conv_depth));
        assert!(p256.conv_depth >= 28 && p256.phi_d > p128.phi_d, "256GB plan={:?}", (p256.d, p256.conv_depth));
        // At 512 GiB B2=1e18, either a larger wheel/depth OR higher wave/superbatch/cache upgrades the 256 GiB plan.
        assert!(
            p512.conv_depth >= 28
                && (p512.phi_d > p256.phi_d
                    || p512.conv_depth > p256.conv_depth
                    || p512.wave_w > p256.wave_w
                    || p512.superbatch > p256.superbatch
                    || p512.cache_spectra > p256.cache_spectra
                    || !p512.streamed_u),
            "512GB plan={:?}",
            (p512.d, p512.conv_depth, p512.wave_w, p512.superbatch, p512.cache_spectra)
        );
        assert!(p1tb.conv_depth >= 30 && p1tb.phi_d > p512.phi_d, "1TB plan={:?}", (p1tb.d, p1tb.conv_depth));

        let p128_18 = plan_eds_bgs(1619, 1_000_000, 1_000_000_000_000_000_000, None, 131_072, false, false, 8).unwrap();
        assert!(p128_18.conv_depth >= 27, "128GB B2=1e18 plan={:?}", (p128_18.d, p128_18.conv_depth));
    }
}
