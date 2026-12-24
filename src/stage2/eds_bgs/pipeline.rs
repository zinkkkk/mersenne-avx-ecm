//! End-to-end EDS-BGS Stage 2 pipeline with superbatch streaming & binary-split factor isolation.

use crate::config::{FactorResult, Point, TargetSpec, gcd_val, mod_pos, verify_proper_divisor};
use crate::curve_e16::CurveE16;
use crate::stage2::eds_bgs::mod_arith::{
    EdsCurveState, MpSpec, make_gcd_result, validate_eds_target,
};
use crate::stage2::eds_bgs::poly_conv::{
    FlintCrtSharedCtx, MiddleProductEngine, PackedRingWindow, PackedWindowView, StreamedEngineOpts,
    eds_profile_enabled,
};
use crate::stage2::eds_bgs::progress::{
    Stage2ProgressRecord, curve_stage2_fingerprint, load_progress_file,
    upsert_progress_record_atomic,
};
use crate::stage2::eds_bgs::tool1::DirectRatioParams;
use crate::stage2::eds_bgs::tool3::run_tool3_with_progress;
use crate::stage2::eds_bgs::wheel_eds::{
    EdsDevOverrides, EdsWheelPlan, materialize_wheel_set, plan_eds_bgs,
};
use crate::stage2::{Stage2Options, Stage2Outcome, Stage2Progress, Stage2Report};
use rug::Integer;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

fn read_proc_mem_mib(key: &str) -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

fn read_proc_vmhwm_mib() -> Option<f64> {
    read_proc_mem_mib("VmHWM:")
}

fn read_proc_vmrss_mib() -> Option<f64> {
    read_proc_mem_mib("VmRSS:")
}

#[inline]
fn outcome_from_result(res: &FactorResult, completed: bool) -> Stage2Outcome {
    if res.found {
        Stage2Outcome::FactorFound
    } else if res.interrupted {
        Stage2Outcome::Interrupted
    } else if res.fft_error {
        Stage2Outcome::ArithmeticError
    } else if completed {
        Stage2Outcome::CompletedNoFactor
    } else {
        Stage2Outcome::SaturatedUnresolved
    }
}

fn check_stop(opt: &Stage2Options<'_>) -> Option<FactorResult> {
    if opt.stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
        return Some(FactorResult {
            interrupted: true,
            stage: "stage2".to_string(),
            detail: "Stage 2 interrupted".to_string(),
            ..Default::default()
        });
    }
    None
}

/// Binary-split `[lo..hi)` within `y_out` (`block_out` packed scalars) to isolate a proper factor
/// when accumulated product has `gcd == target.n` (saturation) or `gcd != 1`.
#[allow(clippy::too_many_arguments)]
fn binary_isolate_factor(
    spec: &MpSpec,
    curve: &EdsCurveState,
    target: &TargetSpec,
    plan: &EdsWheelPlan,
    y_out: &[u64],
    cur_u: i128,
    lo: usize,
    hi: usize,
) -> FactorResult {
    let w = spec.limbs;
    if lo >= hi {
        return FactorResult::default();
    }
    if hi - lo == 1 {
        let s = lo;
        let v_int = spec.to_integer(&y_out[s * w..(s + 1) * w]);
        let g = gcd_val(&v_int, &target.n);
        if verify_proper_divisor(&g, &target.n) {
            return make_gcd_result(&g, &target.n, &format!("giant u={}", cur_u + s as i128), "stage2-eds");
        }
        if g == target.n {
            // Multiple prime factors landed inside the same giant step `u = cur_u + s`:
            // scan individual coprime offsets `z in S` at `u * D - z`.
            let u = cur_u + s as i128;
            let wheel_set = materialize_wheel_set(&plan.summands);
            for z in wheel_set {
                let k = u * (plan.d as i128) - z;
                if k.abs() <= 1 {
                    continue;
                }
                let pk = curve.hat_psi_single(spec, k);
                let gi = gcd_val(&spec.to_integer(&pk), &target.n);
                if verify_proper_divisor(&gi, &target.n) {
                    return make_gcd_result(&gi, &target.n, &format!("wheel point k={k}"), "stage2-eds");
                }
            }
            return make_gcd_result(&g, &target.n, &format!("giant u={u} (full saturation)"), "stage2-eds");
        }
        return FactorResult::default();
    }

    let mid = lo + (hi - lo) / 2;
    let mut prod = vec![0_u64; 2 * w];
    let mut tmp = vec![0_u64; w];
    let mut acc = spec.one();
    for s in lo..mid {
        spec.mul_mod_scratch(&acc, &y_out[s * w..(s + 1) * w], &mut tmp, &mut prod);
        acc.copy_from_slice(&tmp);
    }
    let g_left = gcd_val(&spec.to_integer(&acc), &target.n);
    if verify_proper_divisor(&g_left, &target.n) {
        return make_gcd_result(&g_left, &target.n, "binary split left", "stage2-eds");
    }
    if g_left != 1 {
        let res = binary_isolate_factor(spec, curve, target, plan, y_out, cur_u, lo, mid);
        if res.found {
            return res;
        }
    }

    let mut acc_r = spec.one();
    for s in mid..hi {
        spec.mul_mod_scratch(&acc_r, &y_out[s * w..(s + 1) * w], &mut tmp, &mut prod);
        acc_r.copy_from_slice(&tmp);
    }
    let g_right = gcd_val(&spec.to_integer(&acc_r), &target.n);
    if verify_proper_divisor(&g_right, &target.n) {
        return make_gcd_result(&g_right, &target.n, "binary split right", "stage2-eds");
    }
    if g_right != 1 {
        return binary_isolate_factor(spec, curve, target, plan, y_out, cur_u, mid, hi);
    }

    FactorResult {
        found: false,
        stage: "stage2".to_string(),
        detail: "Binary split saturation resolved without proper factor".to_string(),
        ..Default::default()
    }
}

/// Bounded-memory saturation replay: binary-splits `[lo..hi)` via `middle_product_block_product`
/// until the sub-range fits in `MAX_REPLAY_ELEMS` (`<= 65,536` elements, `~13 MiB` at M1619),
/// avoiding a multi-GiB full-block `y_replay` allocation on deep `L = 2^25` wheels.
const MAX_SATURATION_REPLAY_ELEMS: usize = 65_536;

#[allow(clippy::too_many_arguments)]
fn bounded_isolate_factor(
    spec: &MpSpec,
    curve: &EdsCurveState,
    target: &TargetSpec,
    plan: &EdsWheelPlan,
    engine: &MiddleProductEngine,
    r_view: PackedWindowView<'_>,
    n_u: usize,
    cur_u: i128,
    lo: usize,
    hi: usize,
    replay_cap: usize,
) -> Result<FactorResult, String> {
    let w = spec.limbs;
    if lo >= hi {
        return Ok(FactorResult::default());
    }
    let cnt = hi - lo;
    if cnt <= replay_cap.max(1) {
        let sub_nr = cnt + n_u - 1;
        let mut y_replay = vec![0_u64; cnt * w];
        engine.middle_product_blocks_view(spec, r_view.subrange(lo, sub_nr), cnt, &mut y_replay)?;
        return Ok(binary_isolate_factor(
            spec,
            curve,
            target,
            plan,
            &y_replay,
            cur_u + (lo as i128),
            0,
            cnt,
        ));
    }

    let mid = lo + cnt / 2;
    let left_cnt = mid - lo;
    let left_nr = left_cnt + n_u - 1;
    let acc_l = engine.middle_product_block_product_view(
        spec,
        r_view.subrange(lo, left_nr),
        left_cnt,
    )?;
    let g_left = gcd_val(&spec.to_integer(&acc_l), &target.n);
    if verify_proper_divisor(&g_left, &target.n) {
        return Ok(make_gcd_result(
            &g_left,
            &target.n,
            "bounded binary split left",
            "stage2-eds",
        ));
    }
    if g_left != 1 {
        let res = bounded_isolate_factor(
            spec, curve, target, plan, engine, r_view, n_u, cur_u, lo, mid, replay_cap,
        )?;
        if res.found {
            return Ok(res);
        }
    }

    let right_cnt = hi - mid;
    let right_nr = right_cnt + n_u - 1;
    let acc_r = engine.middle_product_block_product_view(
        spec,
        r_view.subrange(mid, right_nr),
        right_cnt,
    )?;
    let g_right = gcd_val(&spec.to_integer(&acc_r), &target.n);
    if verify_proper_divisor(&g_right, &target.n) {
        return Ok(make_gcd_result(
            &g_right,
            &target.n,
            "bounded binary split right",
            "stage2-eds",
        ));
    }
    if g_right != 1 {
        return bounded_isolate_factor(
            spec, curve, target, plan, engine, r_view, n_u, cur_u, mid, hi, replay_cap,
        );
    }

    Ok(FactorResult {
        found: false,
        stage: "stage2".to_string(),
        detail: "Bounded binary split saturation resolved without proper factor".to_string(),
        ..Default::default()
    })
}

/// Fallback exact check for any prime in `(B1, min(B2, small_prime_cutoff)]` when `B1` is smaller
/// than `max_abs_z + D`. Only runs for tiny-`B1` synthetic tests.
fn check_small_primes_below_window(
    spec: &MpSpec,
    curve: &EdsCurveState,
    target: &TargetSpec,
    b1: u64,
    hi: u64,
) -> Option<FactorResult> {
    if hi <= b1 {
        return None;
    }
    let w = spec.limbs;
    let mut acc = spec.one();
    let mut prod = vec![0_u64; 2 * w];
    let mut tmp = vec![0_u64; w];
    let start = (b1 + 1).max(3);
    let mut checked = Vec::new();
    for p in start..=hi {
        if p == 2 || p.is_multiple_of(2) {
            continue;
        }
        let mut is_p = true;
        let mut d = 3u64;
        while d.saturating_mul(d) <= p {
            if p.is_multiple_of(d) {
                is_p = false;
                break;
            }
            d += 2;
        }
        if !is_p {
            continue;
        }
        let pv = curve.hat_psi_single(spec, p as i128);
        spec.mul_mod_scratch(&acc, &pv, &mut tmp, &mut prod);
        acc.copy_from_slice(&tmp);
        checked.push(p);
    }
    if checked.is_empty() {
        return None;
    }
    let g = gcd_val(&spec.to_integer(&acc), &target.n);
    if g == 1 {
        return None;
    }
    if verify_proper_divisor(&g, &target.n) {
        return Some(make_gcd_result(&g, &target.n, "small prime pre-window", "stage2-eds"));
    }
    for p in checked {
        let pv = curve.hat_psi_single(spec, p as i128);
        let gp = gcd_val(&spec.to_integer(&pv), &target.n);
        if verify_proper_divisor(&gp, &target.n) {
            return Some(make_gcd_result(&gp, &target.n, &format!("prime p={p}"), "stage2-eds"));
        }
    }
    Some(make_gcd_result(&g, &target.n, "small prime pre-window", "stage2-eds"))
}

/// Curve-independent Stage 2 prebuilt context (Mersenne arithmetic spec, wheel plan,
/// 50-bit CRT primes/weights, and pre-initialized FLINT `sd_fft` twiddle tables).
/// Built once per run and shared read-only across all curves and Stage-2 worker threads.
pub struct Stage2Prebuilt {
    pub spec: MpSpec,
    pub overrides: EdsDevOverrides,
    pub search_lo: u64,
    pub b2: u64,
    pub forced_wheel: u64,
    pub plan: EdsWheelPlan,
    pub shared_crt: Arc<FlintCrtSharedCtx>,
    pub build_sec: f64,
}

impl Stage2Prebuilt {
    /// Prebuilds the curve-independent EDS-BGS plan and FLINT CRT/FFT context once for reuse
    /// across all curves and concurrent Stage-2 workers. Returns `Ok(None)` when `B2 <= max(B1, B2_min)`
    /// or `ECM_EDS_PLAN_ONLY` dry-run mode is active.
    pub fn new(
        target: &TargetSpec,
        opt: &Stage2Options<'_>,
        init_workers: usize,
    ) -> Result<Option<Self>, String> {
        let search_lo = opt.b1.max(opt.b2_min);
        if opt.b2 <= search_lo {
            return Ok(None);
        }
        let t0 = Instant::now();
        let spec = MpSpec::new(target.p as usize);
        validate_eds_target(&spec, target)?;
        let overrides = EdsDevOverrides::from_env();
        if overrides.plan_only {
            return Ok(None);
        }
        let forced = (opt.forced_wheel > 0).then_some(opt.forced_wheel);
        let plan = plan_eds_bgs(
            spec.p,
            search_lo,
            opt.b2,
            forced,
            opt.memory_budget_mib as usize,
            opt.allow_over_budget,
            opt.force_low_mem,
            opt.stage2_threads.max(1),
        )?;
        let cache_depth = if plan.streamed_u {
            plan.conv_depth.min(20)
        } else {
            plan.conv_depth
        };
        let shared_crt = Arc::new(FlintCrtSharedCtx::new_with_cache_depth_workers(
            &spec,
            plan.conv_depth,
            cache_depth,
            plan.n_u,
            plan.num_crt_primes,
            init_workers.max(1),
        )?);
        let build_sec = t0.elapsed().as_secs_f64();
        Ok(Some(Self {
            spec,
            overrides,
            search_lo,
            b2: opt.b2,
            forced_wheel: opt.forced_wheel,
            plan,
            shared_crt,
            build_sec,
        }))
    }
}

/// Physics-based relative work estimate `(tool3_work, step5_work, step5_t1_frac)` accounting for
/// limb count, wheel size `phi(D)`, FFT depth `L * log2(L)`, overlap ratio `L / block_out`,
/// streamed filter recomputation, and out-of-L3 DRAM scaling.
fn estimate_stage2_phase_weights(spec: &MpSpec, plan: &EdsWheelPlan, total_u: usize) -> (f64, f64, f64) {
    let w = spec.limbs.max(1) as f64;
    let phi_d = plan.phi_d.max(1) as f64;
    let l_len = plan.l_len.max(256) as f64;
    let depth = plan.conv_depth.max(8) as f64;
    let k_crt = plan.num_crt_primes.max(1) as f64;
    let blk_out = plan.block_out.max(1);
    let n_blk = total_u.max(1).div_ceil(blk_out) as f64;
    let sb = plan.superbatch.max(1);
    let n_grp = (n_blk as usize).div_ceil(sb) as f64;

    let t1_unit = w.powf(1.32) * 0.025;
    let dram_mult = if plan.conv_depth >= 22 {
        2.0
    } else if plan.conv_depth >= 21 {
        1.55
    } else {
        1.0
    };
    let part_mult = if plan.partitioned { 1.35 } else { 1.0 };
    let filt_pass = if plan.streamed_u {
        (1.0 - (plan.cache_spectra.min(plan.num_crt_primes) as f64) / k_crt) * (n_grp / n_blk)
    } else {
        1.0 / n_blk
    };

    let s5_t1 = (total_u.max(1) as f64) * t1_unit;
    let s5_conv =
        n_blk * l_len * k_crt * ((2.0 + filt_pass) * (depth / 16.0) + 1.0) * dram_mult * part_mult * 0.0048;
    let s5_total = (s5_t1 + s5_conv).max(1e-6);

    let d_t3 = ((2.0 * phi_d).max(256.0)).log2();
    let t3_dram = if d_t3 >= 21.0 { 1.35 } else { 1.0 };
    let t3_t1 = phi_d * 7.5 * t1_unit;
    let t3_conv = (2.0 * phi_d) * k_crt * (3.2 * (d_t3 / 16.0) + 1.4) * t3_dram * 0.0048;
    let t3_total = (t3_t1 + t3_conv).max(1e-6);

    let t1_frac = (s5_t1 / s5_total).clamp(0.10, 0.85);
    (t3_total, s5_total, t1_frac)
}

/// Core runner taking any initialized `EdsCurveState` (used both by ECM pipeline and direct Weierstrass unit tests).
pub fn run_stage2_eds_bgs_on_state(
    spec: &MpSpec,
    target: &TargetSpec,
    curve: &EdsCurveState,
    opt: &Stage2Options<'_>,
) -> Result<Stage2Report, String> {
    if opt.prebuilt.is_none_or(|pre| pre.spec.p != spec.p) {
        validate_eds_target(spec, target)?;
    }
    let t_total = Instant::now();
    let workers = opt.stage2_threads.max(1);
    let search_lo = opt.b1.max(opt.b2_min);
    let prebuilt_match = opt.prebuilt.filter(|pre| {
        pre.spec.p == spec.p
            && pre.search_lo == search_lo
            && pre.b2 == opt.b2
            && pre.forced_wheel == opt.forced_wheel
    });
    let ov = prebuilt_match
        .map(|pre| pre.overrides.clone())
        .unwrap_or_else(EdsDevOverrides::from_env);
    if opt.b2 <= search_lo {
        return Ok(Stage2Report {
            result: FactorResult {
                found: false,
                stage: "stage2".to_string(),
                detail: "no Stage 2 range to search (B2 <= max(B1, B2_min))".to_string(),
                ..Default::default()
            },
            outcome: Stage2Outcome::CompletedNoFactor,
            covered_lo: search_lo.saturating_add(1),
            covered_hi: opt.b2.max(search_lo),
            total_sec: t_total.elapsed().as_secs_f64(),
            ..Default::default()
        });
    }

    let progress_path = opt.stage2_progress_path.as_deref().map(Path::new);
    let curve_fp = curve_stage2_fingerprint(spec, target, curve, opt.b1);
    let prior_progress: Option<Stage2ProgressRecord> = if let Some(pp) = progress_path {
        let map = load_progress_file(pp)?;
        map.get(&curve_fp).cloned()
    } else {
        None
    };

    if let Some(ref rec) = prior_progress
        && rec.b2_min <= search_lo
        && rec.covered_hi >= opt.b2
    {
        if !opt.quiet {
            eprintln!(
                "[stage2-resume] curve {} already covered up to B2={} (requested {}) via sidecar; skipping",
                opt.curve_index, rec.covered_hi, opt.b2
            );
        }
        return Ok(Stage2Report {
            result: FactorResult {
                found: false,
                stage: "stage2".to_string(),
                detail: "Stage 2 already covered by progress sidecar".to_string(),
                ..Default::default()
            },
            outcome: Stage2Outcome::CompletedNoFactor,
            wheel: rec.wheel_d,
            covered_lo: search_lo.saturating_add(1),
            covered_hi: opt.b2,
            total_sec: t_total.elapsed().as_secs_f64(),
            ..Default::default()
        });
    }

    let forced = if opt.forced_wheel > 0 {
        Some(opt.forced_wheel)
    } else {
        None
    };
    let mut effective_search_lo = search_lo;
    let mut plan = if let Some(pre) = prebuilt_match {
        pre.plan.clone()
    } else {
        plan_eds_bgs(
            spec.p,
            effective_search_lo,
            opt.b2,
            forced,
            opt.memory_budget_mib as usize,
            opt.allow_over_budget,
            opt.force_low_mem,
            workers,
        )?
    };

    let mut resume_u_pos = 0usize;
    let mut resumed_last_committed_u: Option<i128> = None;
    if let Some(ref rec) = prior_progress
        && rec.b2_min <= search_lo
    {
        if rec.wheel_d == plan.d
            && rec.max_abs_z == plan.max_abs_z
            && rec.next_u > plan.u_start
        {
            if rec.next_u > plan.u_end {
                return Ok(Stage2Report {
                    result: FactorResult {
                        found: false,
                        stage: "stage2".to_string(),
                        detail: "Stage 2 giant range already covered by progress sidecar".to_string(),
                        ..Default::default()
                    },
                    outcome: Stage2Outcome::CompletedNoFactor,
                    wheel: plan.d,
                    baby_count: plan.phi_d as u64,
                    giant_count: (plan.u_end - plan.u_start + 1).max(0) as u64,
                    covered_lo: search_lo.saturating_add(1),
                    covered_hi: opt.b2,
                    total_sec: t_total.elapsed().as_secs_f64(),
                    ..Default::default()
                });
            }
            resume_u_pos = (rec.next_u - plan.u_start) as usize;
            resumed_last_committed_u = Some(rec.last_committed_u);
            if !opt.quiet {
                eprintln!(
                    "[stage2-resume] curve {} exact continuation on D={} at next_u={} (covered_hi={})",
                    opt.curve_index, plan.d, rec.next_u, rec.covered_hi
                );
            }
        } else if rec.covered_hi > effective_search_lo && rec.covered_hi < opt.b2 {
            effective_search_lo = rec.covered_hi;
            plan = plan_eds_bgs(
                spec.p,
                effective_search_lo,
                opt.b2,
                forced,
                opt.memory_budget_mib as usize,
                opt.allow_over_budget,
                opt.force_low_mem,
                workers,
            )?;
            if !opt.quiet {
                eprintln!(
                    "[stage2-resume] curve {} wheel changed ({} -> {}); resuming from proven covered_hi={}",
                    opt.curve_index, rec.wheel_d, plan.d, effective_search_lo
                );
            }
        }
    }

    if !opt.quiet || ov.plan_only {
        let should_print = ov.plan_only
            || opt
                .plan_printed
                .is_none_or(|flag| !flag.swap(true, Ordering::Relaxed));
        if should_print {
            let build_suffix = prebuilt_match
                .map(|pre| format!(" (prebuilt in {:.3}s)", pre.build_sec))
                .unwrap_or_default();
            eprintln!(
                "[stage2-plan] engine=eds-bgs backend={} D={} phi(D)={} L={} M_blk={} blk_out={} K_crt={} wave={} sb={} cache_sp={} tiled={} halo={} part={} u=[{}..{}] lo={} est_ram={:.1} MiB{build_suffix}",
                if plan.streamed_u {
                    "flint-crt-streamed"
                } else {
                    "flint-crt"
                },
                plan.d,
                plan.phi_d,
                plan.l_len,
                plan.m_blk,
                plan.block_out,
                plan.num_crt_primes,
                plan.wave_w,
                plan.superbatch,
                plan.cache_spectra,
                u8::from(plan.tiled_c3),
                u8::from(plan.reduced_halo),
                u8::from(plan.partitioned),
                plan.u_start,
                plan.u_end,
                effective_search_lo,
                plan.est_bytes as f64 / (1024.0 * 1024.0),
            );
        }
    }

    if ov.plan_only {
        return Ok(Stage2Report {
            result: FactorResult {
                interrupted: true,
                stage: "stage2".to_string(),
                detail: "ECM_EDS_PLAN_ONLY dry run".to_string(),
                ..Default::default()
            },
            outcome: Stage2Outcome::Interrupted,
            wheel: plan.d,
            baby_count: plan.phi_d as u64,
            giant_count: (plan.u_end - plan.u_start + 1).max(0) as u64,
            covered_lo: search_lo.saturating_add(1),
            covered_hi: effective_search_lo,
            total_sec: t_total.elapsed().as_secs_f64(),
            est_memory_bytes: plan.est_bytes,
            ..Default::default()
        });
    }

    let covered_hi_for = |outcome: Stage2Outcome, last_u: Option<i128>, pre_cov: u64| -> u64 {
        match outcome {
            Stage2Outcome::CompletedNoFactor => opt.b2,
            Stage2Outcome::FactorFound
            | Stage2Outcome::SaturatedUnresolved
            | Stage2Outcome::Interrupted
            | Stage2Outcome::ArithmeticError => {
                if let Some(u) = last_u {
                    (u * (plan.d as i128) - plan.max_abs_z)
                        .clamp(effective_search_lo as i128, opt.b2 as i128) as u64
                } else {
                    pre_cov.min(opt.b2)
                }
            }
        }
    };

    let make_report = |res: FactorResult,
                       completed: bool,
                       last_u: Option<i128>,
                       pre_cov: u64,
                       pt_sec: f64,
                       norm_sec: f64,
                       gcd_sec: f64,
                       ffts: u64,
                       maxerr: f64| {
        let outcome = outcome_from_result(&res, completed);
        let fft_len = plan.l_len;
        let fft_desc = format!(
            "{} (D={}, phi={}, L={}, K={})",
            if plan.streamed_u {
                "flint-streamed"
            } else {
                "flint-crt"
            },
            plan.d,
            plan.phi_d,
            plan.l_len,
            plan.num_crt_primes
        );
        Stage2Report {
            result: res,
            outcome,
            wheel: plan.d,
            baby_count: plan.phi_d as u64,
            giant_count: (plan.u_end - plan.u_start + 1).max(0) as u64,
            covered_lo: search_lo.saturating_add(1),
            covered_hi: covered_hi_for(outcome, last_u, pre_cov),
            point_gen_sec: pt_sec,
            normalize_sec: norm_sec,
            gcd_sec,
            total_sec: t_total.elapsed().as_secs_f64(),
            ffts,
            maxerr,
            fft_len,
            fft_desc,
            low_mem_tree: opt.force_low_mem,
            est_memory_bytes: plan.est_bytes,
        }
    };

    let total_u = (plan.u_end - plan.u_start + 1).max(1) as usize;
    let (tool3_rel, step5_rel, s5_t1_frac) = estimate_stage2_phase_weights(spec, &plan, total_u);
    let mut progress = Stage2Progress::new_weighted(
        opt,
        [0.02 * tool3_rel, 0.98 * tool3_rel, step5_rel, 0.0],
    );
    let mut pre_cov = effective_search_lo;

    if let Some(res) = check_stop(opt) {
        return Ok(make_report(res, false, resumed_last_committed_u, pre_cov, 0.0, 0.0, 0.0, 0, 0.0));
    }

    // Small-B1 edge guard: primes <= max_prime_factor(D) checked cleanly upfront if search_lo < small_prime_cutoff.
    if effective_search_lo < plan.small_prime_cutoff.min(opt.b2) && resume_u_pos == 0 {
        let hi = plan.small_prime_cutoff.min(opt.b2);
        if let Some(res) = check_small_primes_below_window(spec, curve, target, effective_search_lo, hi) {
            return Ok(make_report(res, false, resumed_last_committed_u, pre_cov, 0.0, 0.0, 0.0, 0, 0.0));
        }
        pre_cov = hi;
    }

    let t_pt = Instant::now();
    progress.update("crt-init", 0.0, 0.0, 0.0, 0.0);
    let cache_depth = if plan.streamed_u {
        plan.conv_depth.min(20)
    } else {
        plan.conv_depth
    };
    let shared_crt = if let Some(pre) = opt.prebuilt
        && pre.spec.p == spec.p
        && pre.shared_crt.max_depth >= plan.conv_depth
        && pre.shared_crt.fft_cache_depth >= cache_depth
        && pre.shared_crt.primes.len() >= plan.num_crt_primes
        && pre.plan.n_u >= plan.n_u
    {
        Some(Arc::clone(&pre.shared_crt))
    } else {
        Some(Arc::new(FlintCrtSharedCtx::new_with_cache_depth_workers(
            spec,
            plan.conv_depth,
            cache_depth,
            plan.n_u,
            plan.num_crt_primes,
            workers,
        )?))
    };
    let crt_sec = t_pt.elapsed().as_secs_f64();
    progress.update("tool3", 1.0, 0.0, 0.0, 0.0);

    let t_t3 = Instant::now();
    let params = match DirectRatioParams::new_even_step(spec, curve, target, plan.d) {
        Ok(p) => p,
        Err(res) => {
            return Ok(make_report(
                res,
                false,
                None,
                pre_cov,
                t_pt.elapsed().as_secs_f64(),
                0.0,
                0.0,
                0,
                0.0,
            ));
        }
    };

    let t3 = match run_tool3_with_progress(
        spec,
        curve,
        target,
        &params,
        &plan,
        workers,
        shared_crt.clone(),
        Some(&mut |done: usize, total: usize| {
            let frac = (done as f64) / (total.max(1) as f64);
            progress.update("tool3", 1.0, frac, 0.0, 0.0);
        }),
    ) {
        Ok(out) => out,
        Err(res) => {
            return Ok(make_report(
                res,
                false,
                None,
                pre_cov,
                t_pt.elapsed().as_secs_f64(),
                0.0,
                0.0,
                0,
                0.0,
            ));
        }
    };
    let tool3_sec = t_t3.elapsed().as_secs_f64();
    let mut pt_sec = t_pt.elapsed().as_secs_f64();
    let t3_ffts = t3.ffts;
    let t3_maxerr = t3.maxerr;
    let t3_conv_prof = t3.profile.as_ref().map(|p| p.conv_prof.clone());

    if let Some(res) = check_stop(opt) {
        return Ok(make_report(
            res,
            false,
            None,
            pre_cov,
            pt_sec,
            0.0,
            0.0,
            t3_ffts,
            t3_maxerr,
        ));
    }

    progress.update("u-fft", 1.0, 0.98, 0.0, 0.0);
    let t_eng = Instant::now();
    let n_u = t3.n_u;
    let mut u_hat_arc_opt = Some(Arc::new(t3.u_hat));
    let engine = if plan.streamed_u {
        let arc_in = Arc::clone(u_hat_arc_opt.as_ref().unwrap());
        MiddleProductEngine::build_with_streamed_opts(
            shared_crt.clone(),
            spec,
            arc_in,
            n_u,
            plan.conv_depth,
            plan.num_crt_primes,
            workers,
            StreamedEngineOpts {
                wave_cap: plan.wave_w,
                block_out: plan.block_out,
                cache_spectra: plan.cache_spectra,
                tiled_c3: plan.tiled_c3,
                reduced_halo: plan.reduced_halo,
            },
        )?
    } else {
        // Cached FLINT mode pre-transforms u_hat into u_hat_ffts and never needs raw u_hat again;
        // take ownership so u_hat is freed immediately after build (honest live-lifetime RAM!).
        let arc_in = u_hat_arc_opt.take().unwrap();
        MiddleProductEngine::build_with_shared_owned_wave_opts(
            shared_crt.clone(),
            spec,
            arc_in,
            n_u,
            plan.conv_depth,
            plan.num_crt_primes,
            false,
            workers,
            plan.wave_w,
            None,
        )?
    };
    let eng_sec = t_eng.elapsed().as_secs_f64();
    progress.update("u-fft", 1.0, 1.0, 0.0, 0.0);

    // Step 5 superbatch overlap-save streaming over u in [u_start ..= u_end].
    let w = spec.limbs;
    let total_u = usize::try_from(plan.u_end - plan.u_start + 1)
        .map_err(|_| "Stage 2 giant span exceeds usize".to_string())?;
    progress.begin_step5((resume_u_pos as f64) / (total_u.max(1) as f64));
    let sb_out_max = (plan.superbatch.saturating_mul(plan.block_out)).min(total_u.max(1));
    let m_half_i128 = plan.m_half as i128;
    let h_i128 = plan.h as i128;

    let mut norm_sec = 0.0f64;
    let mut t1_step5_sec = 0.0f64;
    let mut gcd_sec = 0.0f64;
    let mut u_pos = resume_u_pos;
    let mut prev_block_out = 0usize;
    let mut have_prev_window = false;
    let mut last_committed_u: Option<i128> = resumed_last_committed_u;
    let step5_ffts_accum = 0u64;
    let step5_maxerr_accum = t3_maxerr;
    let mut groups_done = 0usize;
    let mut stopped_at_max_blocks = false;

    let mut r_ring = PackedRingWindow::new(sb_out_max + n_u - 1, w);

    while u_pos < total_u {
        if let Some(max_b) = ov.max_blocks
            && groups_done >= max_b
        {
            stopped_at_max_blocks = true;
            break;
        }
        if let Some(res) = check_stop(opt) {
            return Ok(make_report(
                res,
                false,
                last_committed_u,
                pre_cov,
                pt_sec,
                norm_sec,
                gcd_sec,
                t3_ffts + step5_ffts_accum + engine.fft_count(),
                step5_maxerr_accum.max(engine.maxerr()),
            ));
        }

        let block_out = (total_u - u_pos).min(sb_out_max);
        let n_r = block_out + n_u - 1;
        let cur_u = plan.u_start + u_pos as i128;
        let r_u_min = cur_u - m_half_i128;

        // Zero-copy circular ring overlap-save: advance head by `prev_block_out` so the `(n_u - 1)`
        // overlap tail sits at logical index 0 with zero memory copy, then stream only `block_out` new points.
        let (overlap, new_r, r_fetch_u_min) = if have_prev_window {
            let ov_len = n_u - 1;
            r_ring.advance(prev_block_out);
            (ov_len, block_out, r_u_min + ov_len as i128)
        } else {
            (0usize, n_r, r_u_min)
        };

        // Parallel Tool 1 stream across workers (64 Montgomery chains per worker) for a_h(j) = -h + j * D:
        let t_r = Instant::now();
        let (dst1, dst2) = r_ring.mut_slices_for(overlap, new_r);
        let n1 = dst1.len() / w;
        let n2 = dst2.len() / w;
        if n1 > 0
            && let Err(res) = params.stream_progression_parallel(
                spec,
                curve,
                target,
                -h_i128,
                r_fetch_u_min,
                n1,
                workers,
                dst1,
            )
        {
            let dt_r = t_r.elapsed().as_secs_f64();
            return Ok(make_report(
                res,
                false,
                last_committed_u,
                pre_cov,
                pt_sec + dt_r,
                norm_sec,
                gcd_sec,
                t3_ffts + step5_ffts_accum + engine.fft_count(),
                step5_maxerr_accum.max(engine.maxerr()),
            ));
        }
        if n2 > 0
            && let Err(res) = params.stream_progression_parallel(
                spec,
                curve,
                target,
                -h_i128,
                r_fetch_u_min + n1 as i128,
                n2,
                workers,
                dst2,
            )
        {
            let dt_r = t_r.elapsed().as_secs_f64();
            return Ok(make_report(
                res,
                false,
                last_committed_u,
                pre_cov,
                pt_sec + dt_r,
                norm_sec,
                gcd_sec,
                t3_ffts + step5_ffts_accum + engine.fft_count(),
                step5_maxerr_accum.max(engine.maxerr()),
            ));
        }
        let dt_r = t_r.elapsed().as_secs_f64();
        t1_step5_sec += dt_r;
        pt_sec += dt_r;
        progress.update(
            "giant-pts",
            1.0,
            1.0,
            ((u_pos as f64) + s5_t1_frac * (block_out as f64)) / (total_u as f64),
            0.0,
        );

        let r_view = r_ring.view(0, n_r);
        let t_conv = Instant::now();
        let acc = match engine.middle_product_block_product_view(spec, r_view, block_out) {
            Ok(v) => v,
            Err(msg) => {
                norm_sec += t_conv.elapsed().as_secs_f64();
                let err_res = FactorResult {
                    found: false,
                    fft_error: true,
                    stage: "stage2".to_string(),
                    attribution: "stage2-crt".to_string(),
                    detail: msg,
                    ..Default::default()
                };
                return Ok(make_report(
                    err_res,
                    false,
                    last_committed_u,
                    pre_cov,
                    pt_sec,
                    norm_sec,
                    gcd_sec,
                    t3_ffts + step5_ffts_accum + engine.fft_count(),
                    step5_maxerr_accum.max(engine.maxerr()),
                ));
            }
        };
        norm_sec += t_conv.elapsed().as_secs_f64();
        progress.update(
            "giant-conv",
            1.0,
            1.0,
            ((u_pos as f64) + 0.99 * (block_out as f64)) / (total_u as f64),
            0.0,
        );

        let t_gcd = Instant::now();
        let acc_int = spec.to_integer(&acc);
        let g = gcd_val(&acc_int, &target.n);
        gcd_sec += t_gcd.elapsed().as_secs_f64();

        if g != 1 {
            let t_iso = Instant::now();
            if verify_proper_divisor(&g, &target.n) {
                return Ok(make_report(
                    make_gcd_result(&g, &target.n, &format!("superbatch u={cur_u}"), "stage2-eds"),
                    false,
                    last_committed_u,
                    pre_cov,
                    pt_sec,
                    norm_sec,
                    gcd_sec + t_iso.elapsed().as_secs_f64(),
                    t3_ffts + step5_ffts_accum + engine.fft_count(),
                    step5_maxerr_accum.max(engine.maxerr()),
                ));
            }
            let iso = match bounded_isolate_factor(
                spec,
                curve,
                target,
                &plan,
                &engine,
                r_view,
                n_u,
                cur_u,
                0,
                block_out,
                MAX_SATURATION_REPLAY_ELEMS,
            ) {
                Ok(r) => r,
                Err(msg) => {
                    gcd_sec += t_iso.elapsed().as_secs_f64();
                    return Ok(make_report(
                        FactorResult {
                            found: false,
                            fft_error: true,
                            stage: "stage2".to_string(),
                            detail: msg,
                            ..Default::default()
                        },
                        false,
                        last_committed_u,
                        pre_cov,
                        pt_sec,
                        norm_sec,
                        gcd_sec,
                        t3_ffts + step5_ffts_accum + engine.fft_count(),
                        step5_maxerr_accum.max(engine.maxerr()),
                    ));
                }
            };
            gcd_sec += t_iso.elapsed().as_secs_f64();
            return Ok(make_report(
                iso,
                false,
                last_committed_u,
                pre_cov,
                pt_sec,
                norm_sec,
                gcd_sec,
                t3_ffts + step5_ffts_accum + engine.fft_count(),
                step5_maxerr_accum.max(engine.maxerr()),
            ));
        }

        let committed_u = cur_u + (block_out as i128) - 1;
        last_committed_u = Some(committed_u);
        prev_block_out = block_out;
        have_prev_window = true;
        u_pos += block_out;
        groups_done += 1;

        if let Some(pp) = progress_path {
            let is_done = u_pos >= total_u;
            let cov_hi = if is_done {
                opt.b2
            } else {
                (committed_u * (plan.d as i128) - plan.max_abs_z)
                    .clamp(effective_search_lo as i128, opt.b2 as i128) as u64
            };
            let rec = Stage2ProgressRecord {
                fingerprint: curve_fp.clone(),
                p: target.p,
                b1: opt.b1,
                b2_min: search_lo,
                b2_target: opt.b2,
                wheel_d: plan.d,
                max_abs_z: plan.max_abs_z,
                conv_depth: plan.conv_depth,
                u_start: plan.u_start,
                last_committed_u: committed_u,
                next_u: committed_u + 1,
                covered_hi: cov_hi,
                completed: is_done,
            };
            upsert_progress_record_atomic(pp, rec)?;
        }
        progress.update("gcd", 1.0, 1.0, (u_pos as f64) / (total_u as f64), 0.0);
    }

    let total_ffts = t3_ffts + step5_ffts_accum + engine.fft_count();
    let total_maxerr = step5_maxerr_accum.max(engine.maxerr());
    if eds_profile_enabled() {
        let s5 = engine.profile_stats();
        let vmrss_str = read_proc_vmrss_mib()
            .map(|m| format!("{m:.1}MiB"))
            .unwrap_or_else(|| "n/a".to_string());
        let vmhwm_str = read_proc_vmhwm_mib()
            .map(|m| format!("{m:.1}MiB"))
            .unwrap_or_else(|| "n/a".to_string());
        let r_win_bytes = r_ring.byte_len();
        let major_buf_mib = (s5.major_buf_bytes + r_win_bytes) as f64 / (1024.0 * 1024.0);
        let out_rate = if norm_sec > 0.0 {
            (s5.outputs as f64) / norm_sec
        } else {
            0.0
        };
        eprintln!(
            "[eds-bgs-profile] backend={} L={} K={} wave_w={} workers={} crt_init={crt_sec:.3}s tool3={tool3_sec:.3}s u_fft={eng_sec:.3}s step5_t1={t1_step5_sec:.3}s step5_conv={norm_sec:.3}s ({:.0} out/s) gcd={gcd_sec:.3}s ffts={total_ffts} maxerr={total_maxerr:.4} major_buf={major_buf_mib:.1}MiB rss={vmrss_str} max_rss={vmhwm_str}",
            if plan.streamed_u { "flint-streamed" } else { "flint-crt" },
            s5.l_len,
            s5.k_crt,
            s5.wave_w,
            s5.workers,
            out_rate,
        );
        if let Some(ref sc) = shared_crt {
            let (dmin, dp50, dmax, lt2p30, ktot) = sc.prime_delta_summary();
            eprintln!(
                "[eds-crt-primes] K={} delta_min={} delta_p50={} delta_max={} fast_fold_primes={}/{}",
                ktot, dmin, dp50, dmax, lt2p30, ktot
            );
        }
        eprintln!(
            "[step5-conv-profile] calls={} blocks={} outputs={} recomputes={} reduce={:.3}s filter_fft={:.3}s seq_fft={:.3}s point_mul={:.3}s ifft={:.3}s transpose={:.3}s crt={:.3}s block_prod={:.3}s alloc={:.3}s worker_cpu={:.3}s p1_wall={:.3}s p2_wall={:.3}s",
            s5.calls,
            s5.blocks,
            s5.outputs,
            s5.filter_fft_recomputes,
            s5.reduce_pack_cpu_sec,
            s5.filter_fft_cpu_sec,
            s5.seq_fft_cpu_sec,
            s5.point_mul_cpu_sec,
            s5.ifft_cpu_sec,
            s5.extract_transpose_cpu_sec,
            s5.crt_recon_cpu_sec,
            s5.block_prod_cpu_sec,
            s5.worker_alloc_cpu_sec,
            s5.summed_worker_cpu_sec(),
            s5.pass1_wall_sec,
            s5.pass2_wall_sec,
        );
        if s5.calls > 0 || s5.filter_reductions > 0 {
            eprintln!(
                "[step5-p1-detail] filt_uniq={} seq_uniq={} filt_red={} seq_red={} overlap_reused={} fallback_red={} zero_mib={:.1} copy_mib={:.1} arith_cpu={:.3}s zero_copy_cpu={:.3}s",
                s5.filter_unique_elems,
                s5.seq_unique_elems,
                s5.filter_reductions,
                s5.seq_reductions,
                s5.overlap_reused_elems,
                s5.fallback_prime_reductions,
                s5.zeroed_bytes as f64 / (1024.0 * 1024.0),
                s5.copied_bytes as f64 / (1024.0 * 1024.0),
                s5.reduce_arith_cpu_sec,
                s5.reduce_zero_copy_cpu_sec,
            );
        }
        let _ = t3_conv_prof;
    }

    if stopped_at_max_blocks {
        return Ok(make_report(
            FactorResult {
                found: false,
                interrupted: true,
                stage: "stage2".to_string(),
                detail: format!("stopped at ECM_EDS_MAX_BLOCKS ({groups_done} groups)"),
                ..Default::default()
            },
            false,
            last_committed_u,
            pre_cov,
            pt_sec,
            norm_sec,
            gcd_sec,
            total_ffts,
            total_maxerr,
        ));
    }

    Ok(make_report(
        FactorResult {
            found: false,
            stage: "stage2".to_string(),
            detail: "no Stage 2 factor found".to_string(),
            ..Default::default()
        },
        true,
        last_committed_u,
        pre_cov,
        pt_sec,
        norm_sec,
        gcd_sec,
        total_ffts,
        total_maxerr,
    ))
}

/// Public entry point matching `stage2::run_stage2_e16`.
pub fn run_stage2_eds_bgs(
    target: &TargetSpec,
    ring_mod: &Integer,
    curve: &CurveE16,
    q_in: &Point,
    opt: &Stage2Options<'_>,
) -> Result<Stage2Report, String> {
    let _ = mod_pos(&q_in.x, ring_mod);
    let owned_spec: Option<MpSpec>;
    let spec: &MpSpec = if let Some(pre) = opt.prebuilt
        && pre.spec.p == target.p as usize
    {
        &pre.spec
    } else {
        let s = MpSpec::new(target.p as usize);
        validate_eds_target(&s, target)?;
        owned_spec = Some(s);
        owned_spec.as_ref().unwrap()
    };
    let state = match EdsCurveState::from_stage1(spec, target, curve, q_in) {
        Ok(s) => s,
        Err(res) => {
            let outcome = outcome_from_result(&res, false);
            return Ok(Stage2Report {
                result: res,
                outcome,
                covered_lo: opt.b1.max(opt.b2_min).saturating_add(1),
                covered_hi: opt.b1.max(opt.b2_min),
                total_sec: 0.0,
                ..Default::default()
            });
        }
    };
    run_stage2_eds_bgs_on_state(spec, target, &state, opt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage2::eds_bgs::mod_arith::EdsCurveState;

    fn ec_add_mod_p(p1: Option<(Integer, Integer)>, p2: Option<(Integer, Integer)>, a: &Integer, m: &Integer) -> Option<(Integer, Integer)> {
        let Some((x1, y1)) = p1 else { return p2; };
        let Some((x2, y2)) = p2 else { return Some((x1, y1)); };
        if x1 == x2 {
            if mod_pos(&Integer::from(&y1 + &y2), m) == 0 {
                return None;
            }
            let x1_sq = mod_pos(&Integer::from(&x1 * &x1), m);
            let num = mod_pos(&(Integer::from(3 * &x1_sq) + a), m);
            let inv2y = mod_pos(&Integer::from(2 * &y1), m).invert(m).ok()?;
            let lam = mod_pos(&Integer::from(&num * &inv2y), m);
            let x3 = mod_pos(&(Integer::from(&lam * &lam) + m + m - &x1 - &x2), m);
            let y3 = mod_pos(&((&lam * (Integer::from(&x1 + m) - &x3)) + m - &y1), m);
            Some((x3, y3))
        } else {
            let dx = mod_pos(&(Integer::from(&x2 + m) - &x1), m);
            let dy = mod_pos(&(Integer::from(&y2 + m) - &y1), m);
            let invdx = dx.invert(m).ok()?;
            let lam = mod_pos(&Integer::from(&dy * &invdx), m);
            let x3 = mod_pos(&(Integer::from(&lam * &lam) + m + m - &x1 - &x2), m);
            let y3 = mod_pos(&((&lam * (Integer::from(&x1 + m) - &x3)) + m - &y1), m);
            Some((x3, y3))
        }
    }

    fn ec_mul_mod_p(mut k: u64, pt: (Integer, Integer), a: &Integer, m: &Integer) -> Option<(Integer, Integer)> {
        let mut r = None;
        let mut q = Some(pt);
        while k > 0 {
            if (k & 1) != 0 {
                r = ec_add_mod_p(r, q.clone(), a, m);
            }
            k >>= 1;
            if k > 0 {
                let qc = q.clone();
                q = ec_add_mod_p(q, qc, a, m);
            }
        }
        r
    }

    #[test]
    fn gate3_eds_bgs_finds_planted_factor_on_m41_and_m67() {
        // Test 1: M_41 = 13367 * 164511353 -> pick curve whose order mod p1 has prime cofactor in (B1, B2].
        let p = 41usize;
        let spec = MpSpec::new(p);
        let p1 = Integer::from(13367u64);
        let target = TargetSpec::from_mersenne(p as u64, Vec::new());

        let a_w = Integer::from(3u64);
        let mut found_curve = None;
        'search: for x0 in 2u64..200 {
            let y0 = Integer::from(7u64);
            let x_i = Integer::from(x0);
            let y2 = mod_pos(&Integer::from(&y0 * &y0), &spec.m_full);
            let x2 = mod_pos(&Integer::from(&x_i * &x_i), &spec.m_full);
            let x3 = mod_pos(&Integer::from(&x2 * &x_i), &spec.m_full);
            let ax = mod_pos(&Integer::from(&a_w * &x_i), &spec.m_full);
            let b_w = mod_pos(&(Integer::from(&y2 + &spec.m_full) - mod_pos(&(x3 + ax), &spec.m_full)), &spec.m_full);

            // Compute order of (x0, y0) mod p1 directly (Hasse bound ~ 13367 +- 232 < 14000)
            let mut cur = Some((mod_pos(&x_i, &p1), mod_pos(&y0, &p1)));
            let p0 = cur.clone();
            let mut ord = 1u64;
            while cur.is_some() && ord < 15000 {
                cur = ec_add_mod_p(cur, p0.clone(), &a_w, &p1);
                ord += 1;
            }
            if cur.is_some() {
                continue;
            }
            let mut rem = ord;
            let mut smooth = 1u64;
            for f in 2u64..150 {
                while rem.is_multiple_of(f) {
                    rem /= f;
                    smooth *= f;
                }
            }
            if rem > 400 && rem < 2000 && smooth > 1 {
                // Q_c = [smooth] * (x0, y0) mod M41 has exact prime order `rem` mod p1!
                if let Some((qx, qy)) = ec_mul_mod_p(smooth, (x_i, y0), &a_w, &spec.m_full) {
                    let qy2 = mod_pos(&Integer::from(&qy * &qy), &spec.m_full);
                    let state = EdsCurveState::from_weierstrass_parts(&spec, &qx, &qy2, &a_w, &b_w, Some(&qy));
                    found_curve = Some((state, rem));
                    break 'search;
                }
            }
        }
        let (state, ell) = found_curve.expect("must find planted M41 curve");
        let opt = Stage2Options {
            b1: 350,
            b2: 2200,
            forced_wheel: 30,
            stage2_threads: 2,
            memory_budget_mib: 256,
            quiet: true,
            ..Default::default()
        };
        let rep = run_stage2_eds_bgs_on_state(&spec, &target, &state, &opt).unwrap();
        assert!(
            rep.result.found,
            "M41 Stage 2 failed to recover p1={p1} (order ell={ell}): {:?}",
            rep.result
        );
        assert_eq!(rep.result.factor, p1);
    }

    #[test]
    fn gate4_eds_bgs_factors_m67_and_m53_with_known() {
        use crate::config::CliConfig;
        use crate::curve_e16::build_curve;
        use crate::scheduler::run_ecm_pipeline;
        use crate::stage1::Stage1Options;
        use crate::stage1::cache::Stage1Plan;
        use crate::stage1::simd_edwards::{
            SimdBatchCurveInput, SimdCurveOutcome, run_stage1_edwards_wnaf_simd_batch,
            simd_batch_slot_bytes,
        };

        // 1. Direct `run_stage2_eds_bgs` Stage 1 -> Stage 2 handoff on M67 = 193707721 * 761838257287.
        let t67 = TargetSpec::from_mersenne(67, Vec::new());
        let slot_b = simd_batch_slot_bytes(67, 0.0, 0).unwrap();
        let plan_67 = Stage1Plan::build(5_000, 1, slot_b, 16 * 1024 * 1024, 1);
        let s1_opt = Stage1Options {
            b1: 5_000,
            b1_prev_target: 0,
            resume_from_prime: 0,
            prev_extra_powers: Vec::new(),
            start_ed: None,
            stop_flag: None,
        };
        let mut found_67 = None;
        for cid in 1_u64..=24 {
            let mut setup_res = FactorResult::default();
            let Some(curve) = build_curve(&t67, 16, cid, cid, &t67.m_full, &mut setup_res).unwrap() else {
                continue;
            };
            let inputs = [SimdBatchCurveInput {
                curve: &curve,
                start_ed: None,
            }];
            let out = run_stage1_edwards_wnaf_simd_batch(
                &t67,
                &t67.m_full,
                &inputs,
                &plan_67,
                &s1_opt,
                0.0,
                0,
            );
            let s1 = match out.into_iter().next().unwrap() {
                SimdCurveOutcome::Report(r) => *r,
                SimdCurveOutcome::Fallback(msg) => panic!("unexpected M67 SIMD fallback: {msg}"),
            };
            if s1.result.found {
                found_67 = Some(s1.result.factor.to_string());
                break;
            }
            let opt = Stage2Options {
                b1: 5_000,
                b2: 250_000,
                stage2_threads: 2,
                memory_budget_mib: 512,
                quiet: true,
                ..Default::default()
            };
            let rep = run_stage2_eds_bgs(&t67, &t67.m_full, &curve, &s1.q, &opt).unwrap();
            if rep.result.found {
                found_67 = Some(rep.result.factor.to_string());
                break;
            }
        }
        let f67 = found_67.expect("M67 should factor within 24 curves @ B1=5k, B2=250k with EDS-BGS");
        assert!(
            f67 == "193707721" || f67 == "761838257287",
            "unexpected M67 factor {f67}"
        );

        // 2. Full scheduler pipeline on M53 = 6361 * 69431 * 20394401 with `--known 6361`.
        let t53 = TargetSpec::from_mersenne(53, vec![Integer::from(6361)]);
        let cfg53 = CliConfig {
            target: t53,
            curve_model: 16,
            b1: 500,
            b2_min: 0,
            b2: 80_000,
            stage2_progress_path: None,
            curves: 24,
            seed_x: None,
            rng_seed: 0,
            wheel: 0,
            stage1_only: false,
            workers: 2,
            stage2_workers: 1,
            stage2_threads: 2,
            memory_budget_mib: 512,
            allow_over_budget: false,
            force_low_mem: false,
            clear_stage1_cache: false,
            safety_margin: 0.0,
            larger_fft: 0,
            maxerr_limit: 0.42,
            save_path: None,
            factor_output: crate::config::FactorOutput::None,
            resume_paths: Vec::new(),
            all_curves: false,
            json: true,
            quiet: true,
            verbose: false,
            selftest: false,
        };
        let sum = run_ecm_pipeline(&cfg53).unwrap();
        let f_str = sum
            .found_factor
            .as_deref()
            .expect("M53 with known=6361 should factor under EDS-BGS");
        assert!(
            f_str == "69431" || f_str == "20394401",
            "unexpected M53 factor {f_str}"
        );
    }

    #[test]
    fn p0_stage2_incomplete_and_saturated_coverage_semantics() {
        use crate::stage2::Stage2Outcome;
        use std::sync::atomic::AtomicBool;

        let spec = MpSpec::new(41);
        let target = TargetSpec::from_mersenne(41, Vec::new());
        let x_w = Integer::from(3u64);
        let a_w = Integer::from(5u64);
        let y_w = Integer::from(7u64);
        let y_w2 = mod_pos(&Integer::from(&y_w * &y_w), &spec.m_full);
        let x2 = mod_pos(&Integer::from(&x_w * &x_w), &spec.m_full);
        let x3 = mod_pos(&Integer::from(&x2 * &x_w), &spec.m_full);
        let ax = mod_pos(&Integer::from(&a_w * &x_w), &spec.m_full);
        let b_w = mod_pos(&(Integer::from(&y_w2 + &spec.m_full) - (x3 + ax)), &spec.m_full);
        let state = EdsCurveState::from_weierstrass_parts(&spec, &x_w, &y_w2, &a_w, &b_w, Some(&y_w));

        // 1. Pre-interrupted run must report Stage2Outcome::Interrupted and NOT covered_hi == B2.
        let stop = AtomicBool::new(true);
        let opt_int = Stage2Options {
            b1: 500,
            b2: 20_000,
            forced_wheel: 30,
            stage2_threads: 1,
            memory_budget_mib: 256,
            stop_flag: Some(&stop),
            quiet: true,
            ..Default::default()
        };
        let rep_int = run_stage2_eds_bgs_on_state(&spec, &target, &state, &opt_int).unwrap();
        assert_eq!(rep_int.outcome, Stage2Outcome::Interrupted);
        assert!(rep_int.result.interrupted);
        assert!(rep_int.covered_hi < opt_int.b2);

        // 2. Unresolved Z == 0 saturation on setup must report SaturatedUnresolved and NOT FactorFound / CompletedNoFactor.
        let mut setup_res = FactorResult::default();
        let c_e16 = crate::curve_e16::build_curve(&target, 16, 1, 1, &target.m_full, &mut setup_res)
            .unwrap()
            .unwrap();
        let q_zero_z = Point {
            x: Integer::from(3u64),
            z: Integer::from(0u64),
        };
        let rep_sat = run_stage2_eds_bgs(&target, &target.m_full, &c_e16, &q_zero_z, &Stage2Options {
            b1: 500,
            b2: 20_000,
            forced_wheel: 30,
            quiet: true,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(rep_sat.outcome, Stage2Outcome::SaturatedUnresolved);
        assert!(!rep_sat.result.found);
        assert_eq!(rep_sat.covered_hi, 500);

        // 3. Complete run with no factor must set CompletedNoFactor, covered_hi == b2, and report ffts > 0.
        let opt_ok = Stage2Options {
            b1: 2_000,
            b2: 5_000,
            forced_wheel: 30,
            stage2_threads: 2,
            memory_budget_mib: 256,
            quiet: true,
            ..Default::default()
        };
        let rep_ok = run_stage2_eds_bgs_on_state(&spec, &target, &state, &opt_ok).unwrap();
        assert_eq!(rep_ok.outcome, Stage2Outcome::CompletedNoFactor);
        assert_eq!(rep_ok.covered_hi, opt_ok.b2);
        assert!(rep_ok.ffts > 0);
    }

    #[test]
    fn d0_b2_min_and_sidecar_resume_and_wheel_change() {
        use crate::stage2::Stage2Outcome;

        // Reuse the planted M41 curve whose prime cofactor ell is in (400, 2000).
        let spec = MpSpec::new(41);
        let p1 = Integer::from(13367u64);
        let target = TargetSpec::from_mersenne(41, Vec::new());
        let a_w = Integer::from(3u64);
        let mut found_curve = None;
        'search: for x0 in 2u64..200 {
            let y0 = Integer::from(7u64);
            let x_i = Integer::from(x0);
            let y2 = mod_pos(&Integer::from(&y0 * &y0), &spec.m_full);
            let x2 = mod_pos(&Integer::from(&x_i * &x_i), &spec.m_full);
            let x3 = mod_pos(&Integer::from(&x2 * &x_i), &spec.m_full);
            let ax = mod_pos(&Integer::from(&a_w * &x_i), &spec.m_full);
            let b_w = mod_pos(
                &(Integer::from(&y2 + &spec.m_full) - mod_pos(&(x3 + ax), &spec.m_full)),
                &spec.m_full,
            );
            let mut cur = Some((mod_pos(&x_i, &p1), mod_pos(&y0, &p1)));
            let p0 = cur.clone();
            let mut ord = 1u64;
            while cur.is_some() && ord < 15000 {
                cur = ec_add_mod_p(cur, p0.clone(), &a_w, &p1);
                ord += 1;
            }
            if cur.is_some() {
                continue;
            }
            let mut rem = ord;
            let mut smooth = 1u64;
            for f in 2u64..150 {
                while rem.is_multiple_of(f) {
                    rem /= f;
                    smooth *= f;
                }
            }
            if rem > 800 && rem < 2000 && smooth > 1
                && let Some((qx, qy)) = ec_mul_mod_p(smooth, (x_i, y0), &a_w, &spec.m_full)
            {
                let qy2 = mod_pos(&Integer::from(&qy * &qy), &spec.m_full);
                let state = EdsCurveState::from_weierstrass_parts(&spec, &qx, &qy2, &a_w, &b_w, Some(&qy));
                found_curve = Some((state, rem));
                break 'search;
            }
        }
        let (state, ell) = found_curve.expect("must find planted M41 curve with ell in (800, 2000)");

        let tmp_sidecar = std::env::temp_dir().join(format!(
            "mecm_eds_d0_resume_{}.s2progress",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_sidecar);
        let sidecar_str = tmp_sidecar.to_string_lossy().into_owned();

        let split_b2 = ell - 150;
        let opt_part1 = Stage2Options {
            b1: 350,
            b2_min: 350,
            b2: split_b2,
            forced_wheel: 30,
            stage2_threads: 2,
            memory_budget_mib: 256,
            stage2_progress_path: Some(sidecar_str.clone()),
            quiet: true,
            ..Default::default()
        };
        let rep1 = run_stage2_eds_bgs_on_state(&spec, &target, &state, &opt_part1).unwrap();
        assert_eq!(rep1.outcome, Stage2Outcome::CompletedNoFactor);
        assert_eq!(rep1.covered_hi, split_b2);

        // Verify sidecar persisted and already-covered re-run is skipped immediately.
        let rep1_dup = run_stage2_eds_bgs_on_state(&spec, &target, &state, &opt_part1).unwrap();
        assert_eq!(rep1_dup.outcome, Stage2Outcome::CompletedNoFactor);
        assert_eq!(rep1_dup.ffts, 0, "already-covered range should skip immediately");

        // 2. Extend B2 past ell on SAME wheel (exact next_u continuation) -> must find p1!
        let opt_part2_same = Stage2Options {
            b1: 350,
            b2_min: 350,
            b2: ell + 400,
            forced_wheel: 30,
            stage2_threads: 2,
            memory_budget_mib: 256,
            stage2_progress_path: Some(sidecar_str.clone()),
            quiet: true,
            ..Default::default()
        };
        let rep2_same = run_stage2_eds_bgs_on_state(&spec, &target, &state, &opt_part2_same).unwrap();
        assert!(rep2_same.result.found, "same-wheel continuation failed to find p1");
        assert_eq!(rep2_same.result.factor, p1);

        // 3. Extend B2 past ell on DIFFERENT wheel (D=60, proven covered_hi prefix resume) -> must find p1!
        let opt_part2_diff = Stage2Options {
            b1: 350,
            b2_min: 350,
            b2: ell + 400,
            forced_wheel: 60,
            stage2_threads: 2,
            memory_budget_mib: 256,
            stage2_progress_path: Some(sidecar_str.clone()),
            quiet: true,
            ..Default::default()
        };
        let rep2_diff = run_stage2_eds_bgs_on_state(&spec, &target, &state, &opt_part2_diff).unwrap();
        assert!(rep2_diff.result.found, "different-wheel continuation failed to find p1");
        assert_eq!(rep2_diff.result.factor, p1);

        // 4. Direct --b2-min continuation without sidecar (b2_min = split_b2, b2 = ell + 400) -> must find p1!
        let opt_b2min = Stage2Options {
            b1: 350,
            b2_min: split_b2,
            b2: ell + 400,
            forced_wheel: 30,
            stage2_threads: 2,
            memory_budget_mib: 256,
            quiet: true,
            ..Default::default()
        };
        let rep_b2min = run_stage2_eds_bgs_on_state(&spec, &target, &state, &opt_b2min).unwrap();
        assert!(rep_b2min.result.found, "--b2-min range failed to find p1");
        assert_eq!(rep_b2min.result.factor, p1);
        assert_eq!(rep_b2min.covered_lo, split_b2 + 1);

        let _ = std::fs::remove_file(&tmp_sidecar);
    }
}
