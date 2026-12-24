use crate::checkpoint::{
    CheckpointData, load_checkpoints, resolve_resume_paths, save_checkpoints_atomic,
};
use crate::config::{
    CliConfig, FactorOutput, FactorResult, Point, TargetSpec, should_stop, stop_requested,
    verify_proper_divisor,
};
use crate::curve_e16::{CurveE16, build_curve, curve_param_for_index};
use crate::stage1::cache::Stage1Plan;
use crate::stage1::simd_edwards::{
    SimdBatchCurveInput, SimdCurveOutcome, native_simd_lanes, run_stage1_edwards_wnaf_simd_batch,
    simd_batch_fft_desc_and_len, simd_batch_slot_bytes,
};
use crate::stage1::{Stage1Options, Stage1Report, trim_heap_if_linux};
use crate::stage2::{Stage2Options, Stage2Outcome, Stage2Prebuilt, Stage2Report, run_stage2_e16};
use crate::system::l3_cache_kb;
use anyhow::{Context, Result};
use rug::Integer;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct CurveOutcome {
    pub curve_index: usize,
    pub curve_id: u64,
    pub curve_param: u64,
    pub b_checksum: String,
    pub stage1: Stage1Report,
    pub stage2: Option<Stage2Report>,
    pub final_result: FactorResult,
}

#[derive(Debug, Clone, Serialize)]
pub struct CurveJson {
    pub curve_index: usize,
    pub curve_id: u64,
    pub curve_param: u64,
    pub b_checksum: String,
    pub found: bool,
    pub factor: Option<String>,
    pub stage: String,
    pub detail: String,
    pub stage1_sec: f64,
    pub stage1_ffts: u64,
    pub stage1_maxerr: f64,
    pub stage2_sec: f64,
    pub stage2_point_gen_sec: f64,
    pub stage2_normalize_sec: f64,
    pub stage2_gcd_sec: f64,
    pub stage2_ffts: u64,
    pub stage2_maxerr: f64,
    pub wheel: u64,
    pub baby_count: u64,
    pub giant_count: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunSummaryJson {
    pub p: u64,
    pub b1: u64,
    pub b2: u64,
    pub curve_model: u32,
    pub total_sec: f64,
    pub stage1_plan_sec: f64,
    pub interrupted: bool,
    pub found_factor: Option<String>,
    pub curves_completed: usize,
    pub curves: Vec<CurveJson>,
}

/// Streaming O(1)-memory outcome accumulator.
///
/// When `collect_json` is false (normal CLI runs), completed curve structs (`CurveE16`, `Point`,
/// `Stage1Report`, `Stage2Report`) are dropped immediately so memory stays constant even across
/// tens of millions of curves. When `collect_json` is true, each curve is compacted to `CurveJson`
/// immediately rather than retaining big-integer points.
struct OutcomeSink<'a> {
    target_n: &'a Integer,
    collect_json: bool,
    curves_completed: AtomicUsize,
    any_interrupted: AtomicBool,
    found_factor: Mutex<Option<(usize, String)>>,
    json_curves: Mutex<Vec<CurveJson>>,
}

impl<'a> OutcomeSink<'a> {
    fn new(target_n: &'a Integer, collect_json: bool) -> Self {
        Self {
            target_n,
            collect_json,
            curves_completed: AtomicUsize::new(0),
            any_interrupted: AtomicBool::new(false),
            found_factor: Mutex::new(None),
            json_curves: Mutex::new(Vec::new()),
        }
    }

    fn record_outcome(&self, o: CurveOutcome) {
        self.curves_completed.fetch_add(1, Ordering::Relaxed);
        if o.final_result.interrupted {
            self.any_interrupted.store(true, Ordering::Relaxed);
        }
        if o.final_result.found && verify_proper_divisor(&o.final_result.factor, self.target_n) {
            let mut guard = self.found_factor.lock().unwrap_or_else(|e| e.into_inner());
            let replace = guard.as_ref().is_none_or(|(prev_idx, _)| o.curve_index < *prev_idx);
            if replace {
                *guard = Some((o.curve_index, o.final_result.factor.to_string()));
            }
        }
        if self.collect_json {
            let s2 = o.stage2.as_ref();
            let cj = CurveJson {
                curve_index: o.curve_index,
                curve_id: o.curve_id,
                curve_param: o.curve_param,
                b_checksum: o.b_checksum,
                found: o.final_result.found,
                factor: if o.final_result.found {
                    Some(o.final_result.factor.to_string())
                } else {
                    None
                },
                stage: o.final_result.stage,
                detail: o.final_result.detail,
                stage1_sec: o.stage1.elapsed_sec,
                stage1_ffts: o.stage1.ffts,
                stage1_maxerr: o.stage1.maxerr,
                stage2_sec: s2.map_or(0.0, |r| r.total_sec),
                stage2_point_gen_sec: s2.map_or(0.0, |r| r.point_gen_sec),
                stage2_normalize_sec: s2.map_or(0.0, |r| r.normalize_sec),
                stage2_gcd_sec: s2.map_or(0.0, |r| r.gcd_sec),
                stage2_ffts: s2.map_or(0, |r| r.ffts),
                stage2_maxerr: s2.map_or(0.0, |r| r.maxerr),
                wheel: s2.map_or(0, |r| r.wheel),
                baby_count: s2.map_or(0, |r| r.baby_count),
                giant_count: s2.map_or(0, |r| r.giant_count),
            };
            self.json_curves
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(cj);
        }
    }

    fn record_stage1_step(&self, step_res: Stage1StepResult) {
        match step_res {
            Stage1StepResult::SetupDone(co) => self.record_outcome(co),
            Stage1StepResult::Ready(task, s1_rep) => {
                let final_res = s1_rep.result.clone();
                self.record_outcome(CurveOutcome {
                    curve_index: task.curve_index,
                    curve_id: task.curve.curve_id,
                    curve_param: task.curve.curve_param,
                    b_checksum: task.curve.b_checksum,
                    stage1: s1_rep,
                    stage2: None,
                    final_result: final_res,
                });
            }
        }
    }

    fn finish(self) -> (usize, Option<String>, bool, Vec<CurveJson>) {
        let count = self.curves_completed.into_inner();
        let found = self
            .found_factor
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .map(|(_, f)| f);
        let any_int = self.any_interrupted.into_inner();
        let mut curves = self
            .json_curves
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
        curves.sort_by_key(|c| c.curve_index);
        (count, found, any_int, curves)
    }
}

type Stage1PlanKey = (u64, u64, Vec<(u64, u64)>);

#[derive(Clone)]
struct PreparedCurve {
    curve_index: usize,
    curve: CurveE16,
    b1_prev_target: u64,
    b1_done: u64,
    prev_extra_powers: Vec<(u64, u64)>,
    start_q: Point,
    start_ed: Option<(Integer, Integer)>,
    prior_s1_ffts: u64,
    prior_s1_sec: f64,
    prior_s1_primes: u64,
    prior_s1_maxerr: f64,
}

enum CurveSource {
    Resumed(Vec<PreparedCurve>),
    Fresh { count: usize },
}

impl CurveSource {
    fn len(&self) -> usize {
        match self {
            Self::Resumed(v) => v.len(),
            Self::Fresh { count } => *count,
        }
    }

    fn collect_plan_keys_in(&self, lo: usize, hi: usize, target_b1: u64) -> BTreeSet<Stage1PlanKey> {
        let mut keys = BTreeSet::new();
        if target_b1 < 2 {
            return keys;
        }
        match self {
            Self::Resumed(v) => {
                let end = hi.min(v.len());
                for c in &v[lo.min(end)..end] {
                    if c.b1_done < target_b1 {
                        keys.insert((c.b1_done, c.b1_prev_target, c.prev_extra_powers.clone()));
                    }
                }
            }
            Self::Fresh { count } => {
                if lo < hi.min(*count) {
                    keys.insert((0, 0, Vec::new()));
                }
            }
        }
        keys
    }

    fn max_remaining_span(&self, lo: usize, hi: usize, target_b1: u64) -> u64 {
        if target_b1 < 2 {
            return 0;
        }
        match self {
            Self::Resumed(v) => {
                let end = hi.min(v.len());
                v[lo.min(end)..end]
                    .iter()
                    .map(|c| target_b1.saturating_sub(c.b1_done))
                    .max()
                    .unwrap_or(0)
            }
            Self::Fresh { count } => {
                if lo < hi.min(*count) {
                    target_b1
                } else {
                    0
                }
            }
        }
    }
}

enum Stage1StepResult {
    Ready(PreparedCurve, Stage1Report),
    SetupDone(CurveOutcome),
}

struct FactorHitContext<'a> {
    curve_index: usize,
    curve_id: u64,
    curve_param: u64,
    b_checksum: &'a str,
    b1_done: u64,
    wheel: Option<u64>,
}

/// Format current UTC wall clock as `YYYY-MM-DDTHH:MM:SSZ` without external crate dependencies.
fn utc_timestamp_iso8601() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    // Howard Hinnant civil-from-days algorithm (exact for all proleptic Gregorian dates).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

/// Write a durable, self-contained factor discovery record to disk (never touching any known-factors DB).
fn write_factor_file(
    cfg: &CliConfig,
    ctx: &FactorHitContext<'_>,
    res: &FactorResult,
) -> std::io::Result<Option<String>> {
    let target_path: std::path::PathBuf = match &cfg.factor_output {
        FactorOutput::None => return Ok(None),
        FactorOutput::File(p) => std::path::PathBuf::from(p),
        FactorOutput::AutoPerFactor => {
            let digits = res.factor.to_string().len();
            let base = format!("factor_M{}_c{}_{}d", cfg.target.p, ctx.curve_id, digits);
            let mut candidate = std::path::PathBuf::from(format!("{base}.txt"));
            let mut suffix = 2usize;
            while candidate.exists() {
                candidate = std::path::PathBuf::from(format!("{base}_{suffix}.txt"));
                suffix += 1;
            }
            candidate
        }
    };

    if let Some(parent) = target_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let factor_str = res.factor.to_string();
    let factor_digits = factor_str.len();
    let factor_bits = res.factor.significant_bits();
    let divides_m_full = cfg.target.m_full.is_divisible(&res.factor);
    let divides_cofactor = cfg.target.n.is_divisible(&res.factor);
    let cofactor_after = if divides_cofactor {
        Integer::from(&cfg.target.n / &res.factor)
    } else {
        cfg.target.n.clone()
    };
    let known_str = if cfg.target.known_factors.is_empty() {
        "none".to_string()
    } else {
        cfg.target
            .known_factors
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    let resume_str = if cfg.resume_paths.is_empty() {
        "none".to_string()
    } else {
        cfg.resume_paths.join(",")
    };
    let wheel_str = ctx.wheel.map_or_else(|| "none".to_string(), |w| w.to_string());
    let b2_min_eff = cfg.b1.max(cfg.b2_min);

    let mut text = String::new();
    text.push_str("========================================================================\n");
    text.push_str("MERSENNE-ECM FACTOR FOUND\n");
    text.push_str("========================================================================\n");
    text.push_str(&format!("timestamp_utc    = {}\n", utc_timestamp_iso8601()));
    text.push_str(&format!("target           = M{} (2^{} - 1)\n", cfg.target.p, cfg.target.p));
    text.push_str(&format!("exponent_p       = {}\n", cfg.target.p));
    text.push_str(&format!("factor           = {factor_str}\n"));
    text.push_str(&format!("factor_digits    = {factor_digits}\n"));
    text.push_str(&format!("factor_bits      = {factor_bits}\n"));
    text.push_str(&format!("divides_m_full   = {divides_m_full}\n"));
    text.push_str(&format!("divides_cofactor = {divides_cofactor}\n"));
    text.push_str(&format!("stage            = {}\n", res.stage));
    text.push_str(&format!("attribution      = {}\n", res.attribution));
    text.push_str(&format!("detail           = {}\n", res.detail));
    text.push_str(&format!("b1               = {}\n", cfg.b1.max(ctx.b1_done)));
    text.push_str(&format!("b2_min           = {b2_min_eff}\n"));
    text.push_str(&format!("b2               = {}\n", cfg.b2));
    text.push_str(&format!("wheel            = {wheel_str}\n"));
    text.push_str("stage2_engine    = eds-bgs\n");
    text.push_str(&format!("curve_index      = {}\n", ctx.curve_index));
    text.push_str(&format!("curve_id         = {}\n", ctx.curve_id));
    text.push_str(&format!("curve_param      = {}\n", ctx.curve_param));
    text.push_str(&format!("curve_model      = {}\n", cfg.curve_model));
    text.push_str(&format!("b_checksum       = {}\n", ctx.b_checksum));
    text.push_str(&format!("known_factors    = {known_str}\n"));
    text.push_str(&format!("resume_files     = {resume_str}\n"));
    text.push_str(&format!("cofactor_after   = {cofactor_after}\n"));
    text.push_str(&format!("cofactor_bits    = {}\n", cofactor_after.significant_bits()));
    text.push('\n');

    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&target_path)?;
    f.write_all(text.as_bytes())?;
    f.sync_all()?;
    Ok(Some(target_path.to_string_lossy().into_owned()))
}

fn handle_factor_hit(
    cfg: &CliConfig,
    ctx: &FactorHitContext<'_>,
    res: &FactorResult,
    stop_flag: &AtomicBool,
    factor_found_flag: &AtomicBool,
) -> bool {
    if res.found && verify_proper_divisor(&res.factor, &cfg.target.n) {
        factor_found_flag.store(true, Ordering::Release);
        if !cfg.all_curves {
            stop_flag.store(true, Ordering::Release);
        }
        let saved_msg = match write_factor_file(cfg, ctx, res) {
            Ok(Some(path)) => Some(path),
            Ok(None) => None,
            Err(e) => {
                eprintln!("[error] failed to write factor file: {e}");
                None
            }
        };
        if !cfg.quiet && !cfg.json {
            eprint!("\r\x1b[K");
            let _ = std::io::stderr().flush();
            let f_str = res.factor.to_string();
            let f_bits = res.factor.significant_bits();
            println!(
                "*** FACTOR FOUND: M{} | c{} (id={}, param={}) | {} | {} digits ({} bits) ***",
                cfg.target.p,
                ctx.curve_index,
                ctx.curve_id,
                ctx.curve_param,
                res.stage,
                f_str.len(),
                f_bits,
            );
            println!("Factor: {f_str}");
            if let Some(path) = saved_msg {
                println!("Saved:  {path}");
            }
            let _ = std::io::stdout().flush();
        }
        return true;
    }
    false
}

struct CheckpointStore<'a> {
    path: &'a Path,
    state: std::sync::Mutex<BTreeMap<usize, CheckpointData>>,
    saved_count: AtomicUsize,
}

impl<'a> CheckpointStore<'a> {
    fn new(path: &'a Path, source: &CurveSource) -> Self {
        let mut init = BTreeMap::new();
        if let CurveSource::Resumed(v) = source {
            for c in v {
                if c.b1_done > 0 {
                    init.insert(
                        c.curve_index,
                        CheckpointData {
                            format_version: if c.prev_extra_powers.is_empty() { 3 } else { 5 },
                            target: TargetSpec {
                                p: 0,
                                m_full: Integer::from(0),
                                n: Integer::from(0),
                                known_factors: Vec::new(),
                            },
                            curve: c.curve.clone(),
                            b1_target: c.b1_prev_target.max(c.b1_done),
                            b1_done: c.b1_done,
                            extra_powers: c.prev_extra_powers.clone(),
                            q: c.start_q.clone(),
                            ed_point: c.start_ed.clone(),
                            stage1_ffts: c.prior_s1_ffts,
                            stage1_seconds: c.prior_s1_sec,
                        },
                    );
                }
            }
        }
        Self {
            path,
            state: std::sync::Mutex::new(init),
            saved_count: AtomicUsize::new(0),
        }
    }

    fn init_targets(&self, target: &TargetSpec) {
        if let Ok(mut map) = self.state.lock() {
            for rec in map.values_mut() {
                rec.target = target.clone();
            }
        }
    }

    fn record_and_flush(&self, cfg: &CliConfig, tasks: &[&PreparedCurve]) {
        if tasks.is_empty() {
            return;
        }
        let Ok(mut map) = self.state.lock() else {
            return;
        };
        let mut changed = false;
        for task in tasks {
            if task.b1_done == 0 {
                continue;
            }
            map.insert(
                task.curve_index,
                CheckpointData {
                    format_version: if task.prev_extra_powers.is_empty() { 3 } else { 5 },
                    target: cfg.target.clone(),
                    curve: task.curve.clone(),
                    b1_target: cfg.b1.max(task.b1_done),
                    b1_done: task.b1_done,
                    extra_powers: task.prev_extra_powers.clone(),
                    q: task.start_q.clone(),
                    ed_point: task.start_ed.clone(),
                    stage1_ffts: task.prior_s1_ffts,
                    stage1_seconds: task.prior_s1_sec,
                },
            );
            changed = true;
        }
        if changed && !map.is_empty() {
            let records: Vec<CheckpointData> = map.values().cloned().collect();
            if save_checkpoints_atomic(self.path, &records).is_ok() {
                self.saved_count.store(records.len(), Ordering::Release);
            }
        }
    }

    fn count(&self) -> usize {
        self.saved_count.load(Ordering::Acquire)
    }
}

const MAX_UNSAVED_STAGE1_SLICE_SPAN: u64 = 250_000_000;

fn max_save_slice_span(target: &TargetSpec) -> u64 {
    // Target ~40-60s per 4-curve SIMD slice at M1619, scaled proportionally for larger exponents.
    (16_190_000_000_u64 / target.p.max(100)).clamp(100_000, 10_000_000)
}

fn next_stage1_slice_bound(
    b1_start: u64,
    b1_end: u64,
    next_higher_start: Option<u64>,
    max_span: u64,
    save_enabled: bool,
) -> u64 {
    let hard_cap = next_higher_start.map_or(b1_end, |nh| b1_end.min(nh));
    if !save_enabled || hard_cap <= b1_start || b1_end < 100_000 || (hard_cap - b1_start) < 100_000 {
        return hard_cap;
    }
    let span = hard_cap - b1_start;
    let step = if span <= 4_000_000 {
        (span / 4).max(50_000).min(max_span)
    } else if span <= 40_000_000 {
        (span / 8).clamp(100_000, max_span)
    } else {
        max_span
    };
    let next = b1_start.saturating_add(step).min(hard_cap);
    if hard_cap > next && (hard_cap - next) < (step / 4) {
        hard_cap
    } else {
        next
    }
}

fn probe_stage1_hw_params(cfg: &CliConfig, s1_workers: usize) -> (u64, u64, usize) {
    let slot_bytes =
        simd_batch_slot_bytes(cfg.target.p, cfg.safety_margin, cfg.larger_fft).unwrap_or(4096);
    let l3_bytes = (l3_cache_kb() as u64) * 1024;
    (slot_bytes, l3_bytes, s1_workers.max(1))
}

#[allow(clippy::too_many_arguments)]
fn build_single_slice_plans(
    cfg: &CliConfig,
    keys: &BTreeSet<Stage1PlanKey>,
    next_bound: u64,
    slot_bytes: u64,
    l3_bytes: u64,
    s1_workers: usize,
    max_span: u64,
    log_plan: bool,
    plan_sec_acc: &mut f64,
) -> BTreeMap<Stage1PlanKey, Stage1Plan> {
    let mut plans = BTreeMap::new();
    if cfg.b1 < 2 || keys.is_empty() || stop_requested() {
        return plans;
    }
    let t_p = Instant::now();
    let build_threads = s1_workers.max(1);
    let s1_conc = s1_workers.max(1);
    let thread_word = if build_threads == 1 { "thread" } else { "threads" };

    for key in keys {
        if stop_requested() {
            break;
        }
        let &(b1_done, b1_prev_target, ref prev_extra) = key;
        if b1_done >= next_bound {
            continue;
        }
        let t_k = Instant::now();
        let plan = Stage1Plan::build_range(
            b1_prev_target,
            b1_done,
            next_bound,
            prev_extra,
            build_threads,
            slot_bytes,
            l3_bytes,
            s1_conc,
        );
        let dt_k = t_k.elapsed().as_secs_f64();
        if log_plan && !cfg.quiet && !cfg.json {
            let slice_note = if next_bound < cfg.b1 {
                if cfg.save_path.is_some() {
                    format!(" (streaming --save slices <= {max_span})")
                } else {
                    format!(" (sliced stage1 <= {max_span})")
                }
            } else {
                String::new()
            };
            if b1_done == 0 {
                eprintln!(
                    "[stage1-plan] B1={} primes={} exp_bits={} w={} ops={} built in {:.3}s ({} {}){}",
                    next_bound,
                    plan.prime_count,
                    plan.nbits,
                    plan.naf.w,
                    plan.naf.ops.len(),
                    dt_k,
                    build_threads,
                    thread_word,
                    slice_note,
                );
            } else {
                eprintln!(
                    "[stage1-plan] extend={}->{} delta_steps={} exp_bits={} w={} ops={} built in {:.3}s ({} {}){}",
                    b1_done,
                    next_bound,
                    plan.prime_count,
                    plan.nbits,
                    plan.naf.w,
                    plan.naf.ops.len(),
                    dt_k,
                    build_threads,
                    thread_word,
                    slice_note,
                );
            }
        }
        plans.insert(key.clone(), plan);
    }
    *plan_sec_acc += t_p.elapsed().as_secs_f64();
    plans
}

fn build_stage1_plans_if_needed(
    cfg: &CliConfig,
    keys: &BTreeSet<Stage1PlanKey>,
    s1_workers: usize,
    plan_sec_acc: &mut f64,
) -> BTreeMap<Stage1PlanKey, Stage1Plan> {
    if cfg.b1 < 2 || keys.is_empty() || stop_requested() {
        return BTreeMap::new();
    }
    let (slot_bytes, l3_bytes, build_threads) = probe_stage1_hw_params(cfg, s1_workers);
    build_single_slice_plans(
        cfg,
        keys,
        cfg.b1,
        slot_bytes,
        l3_bytes,
        build_threads,
        cfg.b1,
        true,
        plan_sec_acc,
    )
}

#[inline]
fn choose_stage1_batch_stride(total: usize, workers: usize) -> usize {
    let lanes = native_simd_lanes();
    let w = workers.max(1);
    if total >= w * lanes {
        lanes
    } else {
        total.div_ceil(w).clamp(1, lanes)
    }
}

fn log_stage1_backend(cfg: &CliConfig, workers: usize, stride: usize) {
    if cfg.quiet || cfg.json {
        return;
    }
    let lanes = native_simd_lanes();
    let (desc, _) = simd_batch_fft_desc_and_len(
        cfg.target.p,
        cfg.safety_margin,
        cfg.larger_fft,
    )
    .unwrap_or_else(|| (format!("CurveBatch-M{}-{}x", cfg.target.p, lanes), 0));
    eprintln!(
        "[stage1-backend] {lanes}-lane SIMD batch ({desc}, batch={stride}, workers={workers})"
    );
}

fn prepare_curve_at(
    cfg: &CliConfig,
    ring_mod: &Integer,
    source: &CurveSource,
    idx: usize,
    stop_ref: &AtomicBool,
    factor_found_ref: &AtomicBool,
) -> std::result::Result<PreparedCurve, Box<CurveOutcome>> {
    match source {
        CurveSource::Resumed(v) => Ok(v[idx].clone()),
        CurveSource::Fresh { .. } => {
            let curve_id = idx as u64;
            let (model_for_curve, param) = if cfg.curve_model == 1 {
                if idx == 0 {
                    if let Some(sx) = &cfg.seed_x {
                        let p = sx.to_u64().unwrap_or(1);
                        if p <= 1 { (1_u32, 1_u64) } else { (16_u32, p) }
                    } else {
                        (1_u32, 1_u64)
                    }
                } else if cfg.rng_seed == 0 {
                    (16_u32, idx as u64)
                } else {
                    (16_u32, curve_param_for_index(curve_id - 1, cfg.rng_seed))
                }
            } else {
                let p = if idx == 0 && cfg.rng_seed == 0 && let Some(sx) = &cfg.seed_x {
                    sx.to_u64().unwrap_or_else(|| curve_param_for_index(curve_id, cfg.rng_seed))
                } else {
                    curve_param_for_index(curve_id, cfg.rng_seed)
                };
                (16_u32, p)
            };
            let mut setup_res = FactorResult::default();
            match build_curve(&cfg.target, model_for_curve, curve_id, param, ring_mod, &mut setup_res) {
                Ok(Some(curve)) => {
                    let start_q = Point {
                        x: curve.x0.clone(),
                        z: curve.z0.clone(),
                    };
                    Ok(PreparedCurve {
                        curve_index: idx,
                        curve,
                        b1_prev_target: 0,
                        b1_done: 0,
                        prev_extra_powers: Vec::new(),
                        start_q,
                        start_ed: None,
                        prior_s1_ffts: 0,
                        prior_s1_sec: 0.0,
                        prior_s1_primes: 0,
                        prior_s1_maxerr: 0.0,
                    })
                }
                Ok(None) => {
                    let hit_ctx = FactorHitContext {
                        curve_index: idx,
                        curve_id,
                        curve_param: param,
                        b_checksum: "",
                        b1_done: 0,
                        wheel: None,
                    };
                    handle_factor_hit(cfg, &hit_ctx, &setup_res, stop_ref, factor_found_ref);
                    Err(Box::new(CurveOutcome {
                        curve_index: idx,
                        curve_id,
                        curve_param: param,
                        b_checksum: String::new(),
                        stage1: Stage1Report::default(),
                        stage2: None,
                        final_result: setup_res,
                    }))
                }
                Err(msg) => {
                    let res = FactorResult {
                        fft_error: true,
                        stage: "setup".to_string(),
                        detail: msg,
                        ..Default::default()
                    };
                    Err(Box::new(CurveOutcome {
                        curve_index: idx,
                        curve_id,
                        curve_param: param,
                        b_checksum: String::new(),
                        stage1: Stage1Report::default(),
                        stage2: None,
                        final_result: res,
                    }))
                }
            }
        }
    }
}

fn finalize_stage1_report(
    cfg: &CliConfig,
    task_orig: PreparedCurve,
    mut s1_rep: Stage1Report,
    stop_ref: &AtomicBool,
    factor_found_ref: &AtomicBool,
    skipped: bool,
) -> Stage1StepResult {
    s1_rep.ffts += task_orig.prior_s1_ffts;
    s1_rep.primes_processed += task_orig.prior_s1_primes;
    s1_rep.maxerr = s1_rep.maxerr.max(task_orig.prior_s1_maxerr);
    if task_orig.b1_done > 0 {
        s1_rep.elapsed_sec += task_orig.prior_s1_sec;
    }
    let hit_ctx = FactorHitContext {
        curve_index: task_orig.curve_index,
        curve_id: task_orig.curve.curve_id,
        curve_param: task_orig.curve.curve_param,
        b_checksum: &task_orig.curve.b_checksum,
        b1_done: s1_rep.last_prime.max(task_orig.b1_done),
        wheel: None,
    };
    let is_hit = handle_factor_hit(cfg, &hit_ctx, &s1_rep.result, stop_ref, factor_found_ref);
    let silent_stop = !is_hit
        && s1_rep.result.interrupted
        && factor_found_ref.load(Ordering::Acquire)
        && !cfg.all_curves;
    if !cfg.quiet && !cfg.json && !is_hit && !silent_stop && (!skipped || cfg.verbose) {
        if cfg.verbose {
            let tag = if s1_rep.result.interrupted {
                " [INTERRUPTED]".to_string()
            } else if s1_rep.result.fft_error {
                " [FFT_ERROR]".to_string()
            } else {
                String::new()
            };
            let fft_tag = if s1_rep.fft_desc.is_empty() {
                String::new()
            } else {
                format!(", fft={}", s1_rep.fft_desc)
            };
            eprintln!(
                "[curve {}] Stage 1 B1_done={}/{} (primes={}, ffts={}, maxerr={:.4}, {:.3}s{}){}",
                task_orig.curve_index,
                s1_rep.last_prime,
                cfg.b1,
                s1_rep.primes_processed,
                s1_rep.ffts,
                s1_rep.maxerr,
                s1_rep.elapsed_sec,
                fft_tag,
                tag
            );
        } else if s1_rep.result.interrupted {
            eprintln!(
                "[c{}] S1 [INT] B1={}/{} ({:.1}s)",
                task_orig.curve_index, s1_rep.last_prime, cfg.b1, s1_rep.elapsed_sec
            );
        } else if s1_rep.result.fft_error {
            eprintln!(
                "[c{}] S1 [ERR] {} ({:.1}s)",
                task_orig.curve_index, s1_rep.result.detail, s1_rep.elapsed_sec
            );
        } else {
            eprintln!(
                "[c{}] S1 [NF] B1={} ({:.1}s)",
                task_orig.curve_index, s1_rep.last_prime, s1_rep.elapsed_sec
            );
        }
    }
    let done_bound = if s1_rep.result.interrupted || s1_rep.result.fft_error || s1_rep.result.found {
        s1_rep.last_prime
    } else {
        cfg.b1
    };
    let task_done = PreparedCurve {
        curve_index: task_orig.curve_index,
        curve: task_orig.curve,
        b1_prev_target: cfg.b1.max(done_bound),
        b1_done: done_bound,
        prev_extra_powers: s1_rep.extra_powers.clone(),
        start_q: s1_rep.q.clone(),
        start_ed: s1_rep.ed_point.clone(),
        prior_s1_ffts: s1_rep.ffts,
        prior_s1_sec: s1_rep.elapsed_sec,
        prior_s1_primes: s1_rep.primes_processed,
        prior_s1_maxerr: s1_rep.maxerr,
    };
    Stage1StepResult::Ready(task_done, s1_rep)
}

fn interrupted_report_from_task(task: &PreparedCurve, slice_rep: Stage1Report) -> Stage1Report {
    Stage1Report {
        q: task.start_q.clone(),
        ed_point: task.start_ed.clone(),
        extra_powers: task.prev_extra_powers.clone(),
        result: slice_rep.result,
        fft_desc: slice_rep.fft_desc,
        fft_len: slice_rep.fft_len,
        ffts: slice_rep.ffts,
        maxerr: slice_rep.maxerr,
        primes_processed: 0,
        last_prime: task.b1_done,
        elapsed_sec: slice_rep.elapsed_sec,
    }
}

fn advance_task_with_slice(task: &mut PreparedCurve, slice_b1: u64, rep: &Stage1Report) {
    task.start_q = rep.q.clone();
    task.start_ed = rep.ed_point.clone();
    task.b1_done = slice_b1;
    task.b1_prev_target = slice_b1.max(task.b1_prev_target);
    task.prev_extra_powers = rep.extra_powers.clone();
    task.prior_s1_ffts += rep.ffts;
    task.prior_s1_sec += rep.elapsed_sec;
    task.prior_s1_primes += rep.primes_processed;
    task.prior_s1_maxerr = task.prior_s1_maxerr.max(rep.maxerr);
}

enum SliceProgress {
    Continue(Box<PreparedCurve>),
    Done(usize, Box<Stage1StepResult>),
}

fn interrupted_step_from_task(
    cfg: &CliConfig,
    task: PreparedCurve,
    fft_desc: String,
    fft_len: usize,
    stop_ref: &AtomicBool,
    factor_found_ref: &AtomicBool,
    ckpt_store: Option<&CheckpointStore<'_>>,
) -> (usize, Stage1StepResult) {
    if let Some(store) = ckpt_store
        && task.b1_done > 0
    {
        store.record_and_flush(cfg, &[&task]);
    }
    let cidx = task.curve_index;
    let stop_rep = Stage1Report {
        q: task.start_q.clone(),
        ed_point: task.start_ed.clone(),
        extra_powers: task.prev_extra_powers.clone(),
        result: FactorResult {
            interrupted: true,
            stage: "stage1".to_string(),
            detail: "Stage 1 interrupted".to_string(),
            ..Default::default()
        },
        fft_desc,
        fft_len,
        last_prime: task.b1_done,
        ..Default::default()
    };
    (cidx, finalize_stage1_report(cfg, task, stop_rep, stop_ref, factor_found_ref, false))
}

#[allow(clippy::too_many_arguments)]
fn apply_slice_report(
    cfg: &CliConfig,
    mut task: PreparedCurve,
    slice_b1: u64,
    s1_rep: Stage1Report,
    stop_ref: &AtomicBool,
    factor_found_ref: &AtomicBool,
    ckpt_store: Option<&CheckpointStore<'_>>,
    flush_immediately: bool,
) -> SliceProgress {
    let cidx = task.curve_index;
    if s1_rep.result.found || s1_rep.result.fft_error {
        return SliceProgress::Done(
            cidx,
            Box::new(finalize_stage1_report(cfg, task, s1_rep, stop_ref, factor_found_ref, false)),
        );
    }
    if s1_rep.result.interrupted {
        let saved_report = if s1_rep.last_prime > task.b1_done {
            let progressed = PreparedCurve {
                b1_done: s1_rep.last_prime,
                b1_prev_target: slice_b1.max(s1_rep.last_prime),
                prev_extra_powers: s1_rep.extra_powers.clone(),
                start_q: s1_rep.q.clone(),
                start_ed: s1_rep.ed_point.clone(),
                prior_s1_ffts: task.prior_s1_ffts + s1_rep.ffts,
                prior_s1_sec: task.prior_s1_sec + s1_rep.elapsed_sec,
                ..task.clone()
            };
            if let Some(store) = ckpt_store {
                store.record_and_flush(cfg, &[&progressed]);
            }
            s1_rep
        } else {
            if let Some(store) = ckpt_store
                && task.b1_done > 0
            {
                store.record_and_flush(cfg, &[&task]);
            }
            interrupted_report_from_task(&task, s1_rep)
        };
        return SliceProgress::Done(
            cidx,
            Box::new(finalize_stage1_report(
                cfg,
                task,
                saved_report,
                stop_ref,
                factor_found_ref,
                false,
            )),
        );
    }

    advance_task_with_slice(&mut task, slice_b1, &s1_rep);
    if flush_immediately && let Some(store) = ckpt_store {
        store.record_and_flush(cfg, &[&task]);
    }
    if slice_b1 >= cfg.b1 {
        let zero_tail = Stage1Report {
            q: task.start_q.clone(),
            ed_point: task.start_ed.clone(),
            extra_powers: task.prev_extra_powers.clone(),
            fft_desc: s1_rep.fft_desc,
            fft_len: s1_rep.fft_len,
            last_prime: task.b1_done,
            ..Default::default()
        };
        return SliceProgress::Done(
            cidx,
            Box::new(finalize_stage1_report(
                cfg,
                task,
                zero_tail,
                stop_ref,
                factor_found_ref,
                false,
            )),
        );
    }
    SliceProgress::Continue(Box::new(task))
}

fn stage1_error_report(detail: String) -> Stage1Report {
    let mut r = Stage1Report::default();
    r.result.fft_error = true;
    r.result.stage = "stage1".to_string();
    r.result.detail = detail;
    r
}

struct StreamingSliceWork {
    key: Stage1PlanKey,
    batch: Vec<PreparedCurve>,
}

/// Formats Stage 1 slice progress (`[save]` / `[stage1-slice]`) with B1 % complete and ETA.
fn format_stage1_slice_progress(
    active_len: usize,
    next_bound: u64,
    target_b1: u64,
    slice_sec: f64,
    eta_sec: Option<f64>,
    saved_n: Option<usize>,
) -> String {
    let pct = if target_b1 > 0 {
        (next_bound as f64 / target_b1 as f64) * 100.0
    } else {
        100.0
    };
    let eta = eta_sec.map_or_else(|| "?".to_string(), crate::stage2::format_eta_sec);
    if let Some(saved) = saved_n {
        format!(
            "[save] wave curves={active_len} B1_done={next_bound}/{target_b1} ({pct:.1}%) slice={slice_sec:.3}s eta={eta} (saved {saved} curve(s))"
        )
    } else {
        format!(
            "[stage1-slice] wave curves={active_len} B1_done={next_bound}/{target_b1} ({pct:.1}%) slice={slice_sec:.3}s eta={eta}"
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_wave_streaming_slices(
    cfg: &CliConfig,
    ring_mod: &Integer,
    source: &CurveSource,
    wave_lo: usize,
    wave_hi: usize,
    wave_s1_workers: usize,
    stop_ref: &AtomicBool,
    factor_found_ref: &AtomicBool,
    ckpt_store: Option<&CheckpointStore<'_>>,
    plan_sec_acc: &mut f64,
) -> Vec<(usize, Stage1StepResult)> {
    let mut wave_done: Vec<(usize, Stage1StepResult)> = Vec::with_capacity(wave_hi - wave_lo);
    let mut wave_tasks: Vec<PreparedCurve> = Vec::with_capacity(wave_hi - wave_lo);
    let mut skipped_s1 = 0usize;

    for idx in wave_lo..wave_hi {
        if should_stop(Some(stop_ref)) {
            break;
        }
        match prepare_curve_at(cfg, ring_mod, source, idx, stop_ref, factor_found_ref) {
            Ok(task) => {
                if task.b1_done >= cfg.b1 {
                    let cidx = task.curve_index;
                    let rep = Stage1Report {
                        q: task.start_q.clone(),
                        ed_point: task.start_ed.clone(),
                        extra_powers: task.prev_extra_powers.clone(),
                        last_prime: task.b1_done,
                        ..Default::default()
                    };
                    if cfg.verbose && !cfg.quiet && !cfg.json {
                        eprintln!(
                            "[curve {}] Stage 1 skipped (already at B1_done={})",
                            task.curve_index, task.b1_done
                        );
                    }
                    skipped_s1 += 1;
                    wave_done.push((
                        cidx,
                        finalize_stage1_report(cfg, task, rep, stop_ref, factor_found_ref, true),
                    ));
                } else {
                    wave_tasks.push(task);
                }
            }
            Err(setup_co) => wave_done.push((idx, Stage1StepResult::SetupDone(*setup_co))),
        }
    }
    if skipped_s1 > 0 && !cfg.verbose && !cfg.quiet && !cfg.json {
        eprintln!("[stage1] skipped {skipped_s1} curve(s) (already >= B1={})", cfg.b1);
    }

    if wave_tasks.is_empty() {
        wave_done.sort_by_key(|item| item.0);
        return wave_done;
    }

    let (slot_bytes, l3_bytes, build_threads) = probe_stage1_hw_params(cfg, wave_s1_workers);
    let save_enabled = cfg.save_path.is_some();
    let max_span = if save_enabled {
        max_save_slice_span(&cfg.target)
    } else {
        MAX_UNSAVED_STAGE1_SLICE_SPAN
    };
    let slice_enabled = save_enabled
        || wave_tasks
            .iter()
            .any(|t| cfg.b1.saturating_sub(t.b1_done) > max_span);
    let simd_lanes = native_simd_lanes();
    if wave_lo == 0 {
        let stride = choose_stage1_batch_stride(wave_tasks.len(), wave_s1_workers);
        log_stage1_backend(cfg, wave_s1_workers, stride);
    }
    let mut slice_idx = 0_usize;
    let t_wave = Instant::now();
    let mut done_work_units = 0_u128;

    while !wave_tasks.is_empty() && !should_stop(Some(stop_ref)) {
        let min_done = wave_tasks.iter().map(|t| t.b1_done).min().unwrap_or(cfg.b1);
        let next_higher = wave_tasks
            .iter()
            .filter(|t| t.b1_done > min_done)
            .map(|t| t.b1_done)
            .min();
        let next_bound = next_stage1_slice_bound(min_done, cfg.b1, next_higher, max_span, slice_enabled);

        let mut active: Vec<PreparedCurve> = Vec::new();
        let mut waiting: Vec<PreparedCurve> = Vec::new();
        let mut slice_work_units = 0_u128;
        for t in wave_tasks.drain(..) {
            if t.b1_done < next_bound {
                slice_work_units += u128::from(next_bound - t.b1_done);
                active.push(t);
            } else {
                waiting.push(t);
            }
        }

        let keys: BTreeSet<Stage1PlanKey> = active
            .iter()
            .map(|t| (t.b1_done, t.b1_prev_target, t.prev_extra_powers.clone()))
            .collect();
        let slice_plans = build_single_slice_plans(
            cfg,
            &keys,
            next_bound,
            slot_bytes,
            l3_bytes,
            build_threads,
            max_span,
            slice_idx == 0,
            plan_sec_acc,
        );
        if should_stop(Some(stop_ref)) {
            for t in active.into_iter().chain(waiting) {
                wave_done.push(interrupted_step_from_task(
                    cfg,
                    t,
                    String::new(),
                    0,
                    stop_ref,
                    factor_found_ref,
                    ckpt_store,
                ));
            }
            break;
        }

        let active_len = active.len();
        let mut work_items: VecDeque<StreamingSliceWork> = VecDeque::new();
        let mut groups: BTreeMap<Stage1PlanKey, Vec<PreparedCurve>> = BTreeMap::new();
        for task in active {
            let key = (task.b1_done, task.b1_prev_target, task.prev_extra_powers.clone());
            if task.b1_done > 0 && task.start_ed.is_none() {
                let cidx = task.curve_index;
                let err_rep = stage1_error_report(
                    "Resumed checkpoint is missing Edwards coordinates (EdX_hex/EdY_hex)".to_string(),
                );
                wave_done.push((
                    cidx,
                    finalize_stage1_report(cfg, task, err_rep, stop_ref, factor_found_ref, false),
                ));
                continue;
            }
            groups.entry(key).or_default().push(task);
        }
        for (key, mut list) in groups {
            while !list.is_empty() {
                let take = list.len().min(simd_lanes);
                let batch: Vec<PreparedCurve> = list.drain(..take).collect();
                work_items.push_back(StreamingSliceWork {
                    key: key.clone(),
                    batch,
                });
            }
        }

        let n_workers = wave_s1_workers.min(work_items.len().max(1)).max(1);
        let work_queue = Mutex::new(work_items);
        let mut per_worker_out: Vec<Vec<SliceProgress>> =
            (0..n_workers).map(|_| Vec::new()).collect();
        let t_slice = Instant::now();

        std::thread::scope(|s| {
            for out_slot in &mut per_worker_out {
                let q_ref = &work_queue;
                let plans_ref = &slice_plans;
                s.spawn(move || {
                    loop {
                        if should_stop(Some(stop_ref)) {
                            break;
                        }
                        let item = {
                            let Ok(mut guard) = q_ref.lock() else {
                                break;
                            };
                            guard.pop_front()
                        };
                        let Some(StreamingSliceWork { key, batch: chunk }) = item else {
                            break;
                        };
                        let Some(plan) = plans_ref.get(&key) else {
                            for task in chunk {
                                let cidx = task.curve_index;
                                let err_rep = stage1_error_report(
                                    "Missing Stage-1 w-NAF plan for SIMD slice".to_string(),
                                );
                                out_slot.push(SliceProgress::Done(
                                    cidx,
                                    Box::new(finalize_stage1_report(
                                        cfg,
                                        task,
                                        err_rep,
                                        stop_ref,
                                        factor_found_ref,
                                        false,
                                    )),
                                ));
                            }
                            continue;
                        };
                        let first = &chunk[0];
                        let opt = Stage1Options {
                            b1: plan.b1,
                            b1_prev_target: first.b1_prev_target,
                            resume_from_prime: first.b1_done,
                            prev_extra_powers: first.prev_extra_powers.clone(),
                            start_ed: None,
                            stop_flag: Some(stop_ref),
                        };
                        let inputs: Vec<SimdBatchCurveInput<'_>> = chunk
                            .iter()
                            .map(|t| SimdBatchCurveInput {
                                curve: &t.curve,
                                start_ed: t.start_ed.as_ref(),
                            })
                            .collect();
                        let batch_out = run_stage1_edwards_wnaf_simd_batch(
                            &cfg.target,
                            ring_mod,
                            &inputs,
                            plan,
                            &opt,
                            cfg.safety_margin,
                            cfg.larger_fft,
                        );
                        let mut flush_idxs: Vec<usize> = Vec::new();
                        let mut local_items: Vec<SliceProgress> = Vec::with_capacity(chunk.len());
                        for (task, outcome) in chunk.into_iter().zip(batch_out) {
                            match outcome {
                                SimdCurveOutcome::Report(rep) => {
                                    let prog = apply_slice_report(
                                        cfg,
                                        task,
                                        plan.b1,
                                        *rep,
                                        stop_ref,
                                        factor_found_ref,
                                        ckpt_store,
                                        false,
                                    );
                                    if matches!(prog, SliceProgress::Continue(_))
                                        || matches!(&prog, SliceProgress::Done(_, box_res) if matches!(&**box_res, Stage1StepResult::Ready(t, r) if !r.result.found && !r.result.fft_error && !r.result.interrupted && t.b1_done > 0))
                                    {
                                        flush_idxs.push(local_items.len());
                                    }
                                    local_items.push(prog);
                                }
                                SimdCurveOutcome::Fallback(msg) => {
                                    let cidx = task.curve_index;
                                    let err_rep = stage1_error_report(msg);
                                    local_items.push(SliceProgress::Done(
                                        cidx,
                                        Box::new(finalize_stage1_report(
                                            cfg,
                                            task,
                                            err_rep,
                                            stop_ref,
                                            factor_found_ref,
                                            false,
                                        )),
                                    ));
                                }
                            }
                        }
                        if let Some(store) = ckpt_store
                            && !flush_idxs.is_empty()
                        {
                            let refs: Vec<&PreparedCurve> = flush_idxs
                                .iter()
                                .filter_map(|&i| match &local_items[i] {
                                    SliceProgress::Continue(t) => Some(t.as_ref()),
                                    SliceProgress::Done(_, box_res) => match &**box_res {
                                        Stage1StepResult::Ready(t, _) => Some(t),
                                        Stage1StepResult::SetupDone(_) => None,
                                    },
                                })
                                .collect();
                            store.record_and_flush(cfg, &refs);
                        }
                        out_slot.extend(local_items);
                    }
                });
            }
        });

        let mut next_tasks: Vec<PreparedCurve> = waiting;
        for list in per_worker_out {
            for item in list {
                match item {
                    SliceProgress::Continue(t) => next_tasks.push(*t),
                    SliceProgress::Done(cidx, step_res) => wave_done.push((cidx, *step_res)),
                }
            }
        }
        if let Ok(mut guard) = work_queue.lock() {
            let (desc, fft_len) = simd_batch_fft_desc_and_len(
                cfg.target.p,
                cfg.safety_margin,
                cfg.larger_fft,
            )
            .unwrap_or_else(|| (String::new(), 0));
            while let Some(rem) = guard.pop_front() {
                for t in rem.batch {
                    wave_done.push(interrupted_step_from_task(
                        cfg,
                        t,
                        desc.clone(),
                        fft_len,
                        stop_ref,
                        factor_found_ref,
                        ckpt_store,
                    ));
                }
            }
        }

        if should_stop(Some(stop_ref)) {
            for t in next_tasks.drain(..) {
                wave_done.push(interrupted_step_from_task(
                    cfg,
                    t,
                    String::new(),
                    0,
                    stop_ref,
                    factor_found_ref,
                    ckpt_store,
                ));
            }
            break;
        }

        done_work_units += slice_work_units;
        if !cfg.quiet && !cfg.json && next_bound < cfg.b1 && active_len > 0 {
            let slice_sec = t_slice.elapsed().as_secs_f64();
            let elapsed_sec = t_wave.elapsed().as_secs_f64();
            let rem_work_units: u128 = next_tasks
                .iter()
                .map(|t| u128::from(cfg.b1.saturating_sub(t.b1_done)))
                .sum();
            let eta_sec = (done_work_units > 0 && elapsed_sec > 0.0)
                .then_some(elapsed_sec * (rem_work_units as f64) / (done_work_units as f64));
            let saved_n = save_enabled.then(|| ckpt_store.map_or(0, CheckpointStore::count));
            eprintln!(
                "{}",
                format_stage1_slice_progress(
                    active_len,
                    next_bound,
                    cfg.b1,
                    slice_sec,
                    eta_sec,
                    saved_n,
                )
            );
        }

        wave_tasks = next_tasks;
        slice_idx += 1;
        drop(slice_plans);
        if cfg.clear_stage1_cache {
            trim_heap_if_linux();
        }
    }

    wave_done.sort_by_key(|item| item.0);
    wave_done
}

#[allow(clippy::too_many_arguments)]
fn execute_stage1_chunk(
    cfg: &CliConfig,
    ring_mod: &Integer,
    source: &CurveSource,
    indices: std::ops::Range<usize>,
    plans: &BTreeMap<Stage1PlanKey, Stage1Plan>,
    stop_ref: &AtomicBool,
    factor_found_ref: &AtomicBool,
    ckpt_store: Option<&CheckpointStore<'_>>,
) -> Vec<(usize, Stage1StepResult)> {
    let mut results: Vec<(usize, Stage1StepResult)> = Vec::with_capacity(indices.len());
    let mut prepared: Vec<PreparedCurve> = Vec::with_capacity(indices.len());
    for idx in indices {
        if should_stop(Some(stop_ref)) {
            break;
        }
        match prepare_curve_at(cfg, ring_mod, source, idx, stop_ref, factor_found_ref) {
            Ok(task) => prepared.push(task),
            Err(setup_co) => results.push((idx, Stage1StepResult::SetupDone(*setup_co))),
        }
    }

    let simd_lanes = native_simd_lanes();
    let mut groups: BTreeMap<Stage1PlanKey, Vec<PreparedCurve>> = BTreeMap::new();
    for task in prepared {
        if task.b1_done >= cfg.b1 {
            let cidx = task.curve_index;
            let rep = Stage1Report {
                q: task.start_q.clone(),
                ed_point: task.start_ed.clone(),
                extra_powers: task.prev_extra_powers.clone(),
                last_prime: task.b1_done,
                ..Default::default()
            };
            if cfg.verbose && !cfg.quiet && !cfg.json {
                eprintln!(
                    "[curve {}] Stage 1 skipped (already at B1_done={})",
                    task.curve_index, task.b1_done
                );
            }
            results.push((
                cidx,
                finalize_stage1_report(cfg, task, rep, stop_ref, factor_found_ref, true),
            ));
            continue;
        }
        if task.b1_done > 0 && task.start_ed.is_none() {
            let cidx = task.curve_index;
            let err_rep = stage1_error_report(
                "Resumed checkpoint is missing Edwards coordinates (EdX_hex/EdY_hex)".to_string(),
            );
            results.push((
                cidx,
                finalize_stage1_report(cfg, task, err_rep, stop_ref, factor_found_ref, false),
            ));
            continue;
        }
        let key = (
            task.b1_done,
            task.b1_prev_target,
            task.prev_extra_powers.clone(),
        );
        groups.entry(key).or_default().push(task);
    }

    let (simd_desc, simd_fft_len) = simd_batch_fft_desc_and_len(
        cfg.target.p,
        cfg.safety_margin,
        cfg.larger_fft,
    )
    .unwrap_or_else(|| (String::new(), 0));

    for (_start_key, mut list) in groups {
        while !list.is_empty() && !should_stop(Some(stop_ref)) {
            let take = list.len().min(simd_lanes);
            let mut chunk: Vec<PreparedCurve> = list.drain(..take).collect();
            while !chunk.is_empty() {
                let first = &chunk[0];
                if first.b1_done >= cfg.b1 {
                    for task in chunk.drain(..) {
                        let cidx = task.curve_index;
                        let done_rep = Stage1Report {
                            q: task.start_q.clone(),
                            ed_point: task.start_ed.clone(),
                            extra_powers: task.prev_extra_powers.clone(),
                            fft_desc: simd_desc.clone(),
                            fft_len: simd_fft_len,
                            last_prime: task.b1_done,
                            ..Default::default()
                        };
                        results.push((
                            cidx,
                            finalize_stage1_report(cfg, task, done_rep, stop_ref, factor_found_ref, false),
                        ));
                    }
                    break;
                }
                let key = (
                    first.b1_done,
                    first.b1_prev_target,
                    first.prev_extra_powers.clone(),
                );
                let Some(plan) = plans.get(&key) else {
                    for task in chunk.drain(..) {
                        let cidx = task.curve_index;
                        let err_rep = stage1_error_report(
                            "Missing Stage-1 w-NAF plan for SIMD batch".to_string(),
                        );
                        results.push((
                            cidx,
                            finalize_stage1_report(cfg, task, err_rep, stop_ref, factor_found_ref, false),
                        ));
                    }
                    break;
                };
                let slice_b1 = plan.b1;
                let opt = Stage1Options {
                    b1: slice_b1,
                    b1_prev_target: first.b1_prev_target,
                    resume_from_prime: first.b1_done,
                    prev_extra_powers: first.prev_extra_powers.clone(),
                    start_ed: None,
                    stop_flag: Some(stop_ref),
                };
                let inputs: Vec<SimdBatchCurveInput<'_>> = chunk
                    .iter()
                    .map(|t| SimdBatchCurveInput {
                        curve: &t.curve,
                        start_ed: t.start_ed.as_ref(),
                    })
                    .collect();
                let batch_out = run_stage1_edwards_wnaf_simd_batch(
                    &cfg.target,
                    ring_mod,
                    &inputs,
                    plan,
                    &opt,
                    cfg.safety_margin,
                    cfg.larger_fft,
                );

                let mut next_chunk = Vec::with_capacity(chunk.len());
                let mut flush_refs: Vec<usize> = Vec::new();
                for (task, outcome) in chunk.into_iter().zip(batch_out) {
                    let cidx = task.curve_index;
                    match outcome {
                        SimdCurveOutcome::Report(rep) => {
                            if rep.result.found || rep.result.fft_error {
                                results.push((
                                    cidx,
                                    finalize_stage1_report(
                                        cfg,
                                        task,
                                        *rep,
                                        stop_ref,
                                        factor_found_ref,
                                        false,
                                    ),
                                ));
                            } else if rep.result.interrupted {
                                if let Some(store) = ckpt_store
                                    && task.b1_done > 0
                                {
                                    store.record_and_flush(cfg, &[&task]);
                                }
                                let int_rep = interrupted_report_from_task(&task, *rep);
                                results.push((
                                    cidx,
                                    finalize_stage1_report(
                                        cfg,
                                        task,
                                        int_rep,
                                        stop_ref,
                                        factor_found_ref,
                                        false,
                                    ),
                                ));
                            } else {
                                let mut updated = task;
                                advance_task_with_slice(&mut updated, slice_b1, &rep);
                                flush_refs.push(next_chunk.len());
                                next_chunk.push(updated);
                            }
                        }
                        SimdCurveOutcome::Fallback(msg) => {
                            let err_rep = stage1_error_report(msg);
                            results.push((
                                cidx,
                                finalize_stage1_report(
                                    cfg,
                                    task,
                                    err_rep,
                                    stop_ref,
                                    factor_found_ref,
                                    false,
                                ),
                            ));
                        }
                    }
                }
                if let Some(store) = ckpt_store
                    && !flush_refs.is_empty()
                {
                    let refs: Vec<&PreparedCurve> =
                        flush_refs.iter().map(|&idx| &next_chunk[idx]).collect();
                    store.record_and_flush(cfg, &refs);
                }
                if should_stop(Some(stop_ref)) && !next_chunk.is_empty() {
                    let at_done = next_chunk[0].b1_done;
                    if at_done < cfg.b1 {
                        for task in next_chunk.drain(..) {
                            let cidx = task.curve_index;
                            let int_rep = Stage1Report {
                                q: task.start_q.clone(),
                                ed_point: task.start_ed.clone(),
                                extra_powers: task.prev_extra_powers.clone(),
                                result: FactorResult {
                                    interrupted: true,
                                    stage: "stage1".to_string(),
                                    detail: "Stage 1 interrupted".to_string(),
                                    ..Default::default()
                                },
                                fft_desc: simd_desc.clone(),
                                fft_len: simd_fft_len,
                                last_prime: task.b1_done,
                                ..Default::default()
                            };
                            results.push((
                                cidx,
                                finalize_stage1_report(
                                    cfg,
                                    task,
                                    int_rep,
                                    stop_ref,
                                    factor_found_ref,
                                    false,
                                ),
                            ));
                        }
                        break;
                    }
                }
                chunk = next_chunk;
            }
        }
    }
    results
}

struct Stage2PrebuiltCache {
    cell: std::sync::OnceLock<Result<Option<Stage2Prebuilt>, String>>,
    init_workers: usize,
}

impl Stage2PrebuiltCache {
    fn new(init_workers: usize) -> Self {
        Self {
            cell: std::sync::OnceLock::new(),
            init_workers: init_workers.max(1),
        }
    }

    fn get_or_build(
        &self,
        target: &TargetSpec,
        opt: &Stage2Options<'_>,
    ) -> &Result<Option<Stage2Prebuilt>, String> {
        self.cell
            .get_or_init(|| Stage2Prebuilt::new(target, opt, self.init_workers))
    }
}

fn execute_stage2_for_curve(
    cfg: &CliConfig,
    ring_mod: &Integer,
    curve: &CurveE16,
    q_s1: &Point,
    opt: &Stage2Options<'_>,
    prebuilt_cache: &Stage2PrebuiltCache,
    factor_found_ref: &AtomicBool,
) -> Stage2Report {
    let cidx = opt.curve_index;
    let s2_rep = match prebuilt_cache.get_or_build(&cfg.target, opt) {
        Ok(pre_opt) => {
            let mut run_opt = opt.clone();
            run_opt.prebuilt = pre_opt.as_ref();
            match run_stage2_e16(&cfg.target, ring_mod, curve, q_s1, &run_opt) {
                Ok(r) => r,
                Err(msg) => Stage2Report {
                    outcome: Stage2Outcome::ArithmeticError,
                    result: FactorResult {
                        fft_error: true,
                        stage: "stage2".to_string(),
                        detail: msg,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            }
        }
        Err(msg) => Stage2Report {
            outcome: Stage2Outcome::ArithmeticError,
            result: FactorResult {
                fft_error: true,
                stage: "stage2".to_string(),
                detail: msg.clone(),
                ..Default::default()
            },
            ..Default::default()
        },
    };

    let is_hit = if let Some(stop_ref) = opt.stop_flag {
        let hit_ctx = FactorHitContext {
            curve_index: cidx,
            curve_id: curve.curve_id,
            curve_param: curve.curve_param,
            b_checksum: &curve.b_checksum,
            b1_done: cfg.b1,
            wheel: (s2_rep.wheel > 0).then_some(s2_rep.wheel),
        };
        handle_factor_hit(cfg, &hit_ctx, &s2_rep.result, stop_ref, factor_found_ref)
    } else {
        false
    };
    let silent_stop = !is_hit
        && s2_rep.result.interrupted
        && factor_found_ref.load(Ordering::Acquire)
        && !cfg.all_curves;
    if !cfg.quiet && !cfg.json && !is_hit && !silent_stop {
        if cfg.verbose {
            let tag = if s2_rep.result.interrupted {
                " [INTERRUPTED]".to_string()
            } else if s2_rep.result.fft_error {
                format!(" [FFT_ERROR: {}]", s2_rep.result.detail)
            } else if s2_rep.outcome == Stage2Outcome::SaturatedUnresolved {
                format!(" [SATURATED: {}]", s2_rep.result.detail)
            } else {
                " [NF]".to_string()
            };
            eprintln!(
                "[curve {}] Stage 2 W={} (K={}, M={}, maxerr={:.4}, {:.3}s){}",
                cidx,
                s2_rep.wheel,
                s2_rep.baby_count,
                s2_rep.giant_count,
                s2_rep.maxerr,
                s2_rep.total_sec,
                tag
            );
        } else if s2_rep.result.interrupted {
            eprintln!(
                "[c{}] S2 [INT] W={} cov={} ({:.1}s)",
                cidx, s2_rep.wheel, s2_rep.covered_hi, s2_rep.total_sec
            );
        } else if s2_rep.result.fft_error {
            eprintln!(
                "[c{}] S2 [ERR] {} ({:.1}s)",
                cidx, s2_rep.result.detail, s2_rep.total_sec
            );
        } else if s2_rep.outcome == Stage2Outcome::SaturatedUnresolved {
            eprintln!(
                "[c{}] S2 [SAT] {} ({:.1}s)",
                cidx, s2_rep.result.detail, s2_rep.total_sec
            );
        } else {
            eprintln!(
                "[c{}] S2 [NF] W={} B2={} ({:.1}s)",
                cidx, s2_rep.wheel, s2_rep.covered_hi, s2_rep.total_sec
            );
        }
    }
    s2_rep
}

pub fn run_ecm_pipeline(cfg: &CliConfig) -> Result<RunSummaryJson> {
    let t_run = Instant::now();
    let ring_mod = cfg.target.m_full.clone();

    let stop_all = AtomicBool::new(false);
    let factor_found_all = AtomicBool::new(false);
    let source = if !cfg.resume_paths.is_empty() {
        let mut resumed = Vec::new();
        let resolved = resolve_resume_paths(&cfg.resume_paths)?;
        let mut idx = 0_usize;
        for rpath in resolved {
            if should_stop(Some(&stop_all)) {
                break;
            }
            let records = load_checkpoints(Path::new(&rpath))
                .with_context(|| format!("loading checkpoint {rpath}"))?;
            let rec_count = records.len();
            let mut b1_min = u64::MAX;
            let mut b1_max = 0_u64;
            for rec in records {
                b1_min = b1_min.min(rec.b1_done);
                b1_max = b1_max.max(rec.b1_done);
                if cfg.verbose && !cfg.quiet && !cfg.json {
                    eprintln!(
                        "[resume] loaded curve_id={} param={} B1_done={} from {}",
                        rec.curve.curve_id, rec.curve.curve_param, rec.b1_done, rpath
                    );
                }
                resumed.push(PreparedCurve {
                    curve_index: idx,
                    curve: rec.curve,
                    b1_prev_target: rec.b1_target,
                    b1_done: rec.b1_done,
                    prev_extra_powers: rec.extra_powers,
                    start_q: rec.q,
                    start_ed: rec.ed_point,
                    prior_s1_ffts: rec.stage1_ffts,
                    prior_s1_sec: rec.stage1_seconds,
                    prior_s1_primes: 0,
                    prior_s1_maxerr: 0.0,
                });
                idx += 1;
            }
            if !cfg.verbose && !cfg.quiet && !cfg.json && rec_count > 0 {
                let b1_str = if b1_min == b1_max {
                    format!("{b1_min}")
                } else {
                    format!("{b1_min}..{b1_max}")
                };
                eprintln!(
                    "[resume] loaded {rec_count} curve(s) from {rpath} (M{}, B1_done={b1_str})",
                    cfg.target.p
                );
            }
        }
        CurveSource::Resumed(resumed)
    } else {
        CurveSource::Fresh { count: cfg.curves }
    };

    let sink = OutcomeSink::new(&cfg.target.n, cfg.json);
    let mut s1_plan_sec = 0.0_f64;
    let total_curves = source.len();

    if !should_stop(Some(&stop_all)) && total_curves > 0 {
        let s1_workers = cfg.workers.min(total_curves).max(1);
        let do_stage2 = !cfg.stage1_only && cfg.b2 > cfg.b1.max(cfg.b2_min);
        let s2_workers = if do_stage2 {
            cfg.stage2_workers.min(total_curves).max(1)
        } else {
            0
        };
        let s2_plan_printed = AtomicBool::new(false);
        let s2_prebuilt_cache =
            Stage2PrebuiltCache::new((s2_workers * cfg.stage2_threads).max(s1_workers));
        let s2_opt_base = Stage2Options {
            b1: cfg.b1,
            b2_min: cfg.b2_min,
            b2: cfg.b2,
            stage2_progress_path: cfg.stage2_progress_path.clone(),
            forced_wheel: cfg.wheel,
            stage2_threads: cfg.stage2_threads,
            memory_budget_mib: cfg.memory_budget_mib,
            allow_over_budget: cfg.allow_over_budget,
            force_low_mem: cfg.force_low_mem,
            maxerr_limit: cfg.maxerr_limit,
            concurrent_s2_slots: s2_workers.max(1),
            curve_index: 0,
            quiet: cfg.quiet || cfg.json,
            stop_flag: Some(&stop_all),
            plan_printed: Some(&s2_plan_printed),
            prebuilt: None,
        };

        let full_max_span = source.max_remaining_span(0, total_curves, cfg.b1);
        let force_sliced_stage1 = full_max_span > MAX_UNSAVED_STAGE1_SLICE_SPAN;
        let use_pipelined = do_stage2
            && cfg.save_path.is_none()
            && total_curves > 1
            && s2_workers >= s1_workers
            && !cfg.clear_stage1_cache
            && !force_sliced_stage1;

        if use_pipelined {
            let plan_keys = source.collect_plan_keys_in(0, total_curves, cfg.b1);
            let stage1_plans =
                build_stage1_plans_if_needed(cfg, &plan_keys, s1_workers, &mut s1_plan_sec);
            let plans_ref = &stage1_plans;
            let next_idx = AtomicUsize::new(0);

            let pipelined_stride = choose_stage1_batch_stride(total_curves, s1_workers);
            if source.max_remaining_span(0, total_curves, cfg.b1) > 0 {
                log_stage1_backend(cfg, s1_workers, pipelined_stride);
            }
            if !should_stop(Some(&stop_all)) {
                std::thread::scope(|s| {
                    for _ in 0..s1_workers {
                        let next_ref = &next_idx;
                        let stop_ref = &stop_all;
                        let found_ref = &factor_found_all;
                        let src_ref = &source;
                        let ring_mod_ref = &ring_mod;
                        let opt_ref = &s2_opt_base;
                        let prebuilt_ref = &s2_prebuilt_cache;
                        let sink_ref = &sink;
                        s.spawn(move || {
                            loop {
                                if should_stop(Some(stop_ref)) {
                                    break;
                                }
                                let lo = next_ref.fetch_add(pipelined_stride, Ordering::Relaxed);
                                if lo >= total_curves {
                                    break;
                                }
                                let hi = (lo + pipelined_stride).min(total_curves);
                                let step_results = execute_stage1_chunk(
                                    cfg,
                                    ring_mod_ref,
                                    src_ref,
                                    lo..hi,
                                    plans_ref,
                                    stop_ref,
                                    found_ref,
                                    None,
                                );
                                for (_, step_res) in step_results {
                                    let (task_done, s1_rep) = match step_res {
                                        Stage1StepResult::SetupDone(co) => {
                                            sink_ref.record_outcome(co);
                                            continue;
                                        }
                                        Stage1StepResult::Ready(t, r) => (t, r),
                                    };
                                    if s1_rep.result.found
                                        || s1_rep.result.fft_error
                                        || s1_rep.result.interrupted
                                        || should_stop(Some(stop_ref))
                                    {
                                        let final_res = s1_rep.result.clone();
                                        sink_ref.record_outcome(CurveOutcome {
                                            curve_index: task_done.curve_index,
                                            curve_id: task_done.curve.curve_id,
                                            curve_param: task_done.curve.curve_param,
                                            b_checksum: task_done.curve.b_checksum,
                                            stage1: s1_rep,
                                            stage2: None,
                                            final_result: final_res,
                                        });
                                        continue;
                                    }

                                    let mut item_opt = opt_ref.clone();
                                    item_opt.curve_index = task_done.curve_index;
                                    let s2_rep = execute_stage2_for_curve(
                                        cfg,
                                        ring_mod_ref,
                                        &task_done.curve,
                                        &s1_rep.q,
                                        &item_opt,
                                        prebuilt_ref,
                                        found_ref,
                                    );
                                    let final_res = s2_rep.result.clone();
                                    sink_ref.record_outcome(CurveOutcome {
                                        curve_index: task_done.curve_index,
                                        curve_id: task_done.curve.curve_id,
                                        curve_param: task_done.curve.curve_param,
                                        b_checksum: task_done.curve.b_checksum,
                                        stage1: s1_rep,
                                        stage2: Some(s2_rep),
                                        final_result: final_res,
                                    });
                                }
                            }
                        });
                    }
                });
            }
        } else {
            let streaming_save = cfg.save_path.is_some();
            let wave_size = if do_stage2 {
                (s1_workers * native_simd_lanes()).max(s2_workers)
            } else if !streaming_save && force_sliced_stage1 {
                (s1_workers * native_simd_lanes()).max(1)
            } else {
                total_curves
            };
            let persistent_plans = if !streaming_save && !force_sliced_stage1 && !cfg.clear_stage1_cache {
                let plan_keys = source.collect_plan_keys_in(0, total_curves, cfg.b1);
                build_stage1_plans_if_needed(
                    cfg,
                    &plan_keys,
                    s1_workers,
                    &mut s1_plan_sec,
                )
            } else {
                BTreeMap::new()
            };
            let ckpt_store = cfg.save_path.as_deref().map(|p| {
                let s = CheckpointStore::new(Path::new(p), &source);
                s.init_targets(&cfg.target);
                s
            });

            for wave_lo in (0..total_curves).step_by(wave_size) {
                if should_stop(Some(&stop_all)) {
                    break;
                }
                let wave_hi = (wave_lo + wave_size).min(total_curves);
                let wave_len = wave_hi - wave_lo;
                let wave_s1_workers = s1_workers.min(wave_len).max(1);
                let store_ref = ckpt_store.as_ref();
                let wave_max_rem = source.max_remaining_span(wave_lo, wave_hi, cfg.b1);
                let wave_needs_slicing =
                    streaming_save || wave_max_rem > MAX_UNSAVED_STAGE1_SLICE_SPAN;

                let wave_s1_done = if wave_needs_slicing {
                    run_wave_streaming_slices(
                        cfg,
                        &ring_mod,
                        &source,
                        wave_lo,
                        wave_hi,
                        wave_s1_workers,
                        &stop_all,
                        &factor_found_all,
                        store_ref,
                        &mut s1_plan_sec,
                    )
                } else {
                    let mut temp_wave_plans = if cfg.clear_stage1_cache {
                        let plan_keys = source.collect_plan_keys_in(wave_lo, wave_hi, cfg.b1);
                        build_stage1_plans_if_needed(
                            cfg,
                            &plan_keys,
                            wave_s1_workers,
                            &mut s1_plan_sec,
                        )
                    } else {
                        BTreeMap::new()
                    };
                    if should_stop(Some(&stop_all)) {
                        break;
                    }
                    let plans_ref = if cfg.clear_stage1_cache {
                        &temp_wave_plans
                    } else {
                        &persistent_plans
                    };

                    let wave_stride = choose_stage1_batch_stride(wave_len, wave_s1_workers);
                    if wave_lo == 0 && wave_max_rem > 0 {
                        log_stage1_backend(cfg, wave_s1_workers, wave_stride);
                    }
                    let next_s1 = AtomicUsize::new(0);

                    if !do_stage2 {
                        // Stage-1-only streaming path: drain each finished curve directly into
                        // `OutcomeSink` inside the worker loop so memory stays O(workers * lanes)
                        // even across tens of millions of curves.
                        let skipped_count = AtomicUsize::new(0);
                        std::thread::scope(|s| {
                            for _ in 0..wave_s1_workers {
                                let next_ref = &next_s1;
                                let stop_ref = &stop_all;
                                let found_ref = &factor_found_all;
                                let src_ref = &source;
                                let ring_mod_ref = &ring_mod;
                                let sink_ref = &sink;
                                let skipped_ref = &skipped_count;
                                s.spawn(move || {
                                    loop {
                                        if should_stop(Some(stop_ref)) {
                                            break;
                                        }
                                        let local_lo =
                                            next_ref.fetch_add(wave_stride, Ordering::Relaxed);
                                        if local_lo >= wave_len {
                                            break;
                                        }
                                        let local_hi = (local_lo + wave_stride).min(wave_len);
                                        let step_results = execute_stage1_chunk(
                                            cfg,
                                            ring_mod_ref,
                                            src_ref,
                                            wave_lo + local_lo..wave_lo + local_hi,
                                            plans_ref,
                                            stop_ref,
                                            found_ref,
                                            store_ref,
                                        );
                                        if wave_max_rem == 0 {
                                            skipped_ref
                                                .fetch_add(step_results.len(), Ordering::Relaxed);
                                        }
                                        for (_, step_res) in step_results {
                                            sink_ref.record_stage1_step(step_res);
                                        }
                                    }
                                });
                            }
                        });
                        let skipped_n = skipped_count.into_inner();
                        if wave_max_rem == 0 && !cfg.verbose && !cfg.quiet && !cfg.json && skipped_n > 0
                        {
                            eprintln!(
                                "[stage1] skipped {skipped_n} curve(s) (already >= B1={})",
                                cfg.b1
                            );
                        }
                        if cfg.clear_stage1_cache && !temp_wave_plans.is_empty() {
                            temp_wave_plans.clear();
                            trim_heap_if_linux();
                        }
                        Vec::new()
                    } else {
                        let mut per_worker_s1: Vec<Vec<(usize, Stage1StepResult)>> =
                            (0..wave_s1_workers).map(|_| Vec::new()).collect();

                        std::thread::scope(|s| {
                            for slot in &mut per_worker_s1 {
                                let next_ref = &next_s1;
                                let stop_ref = &stop_all;
                                let found_ref = &factor_found_all;
                                let src_ref = &source;
                                let ring_mod_ref = &ring_mod;
                                s.spawn(move || {
                                    loop {
                                        if should_stop(Some(stop_ref)) {
                                            break;
                                        }
                                        let local_lo =
                                            next_ref.fetch_add(wave_stride, Ordering::Relaxed);
                                        if local_lo >= wave_len {
                                            break;
                                        }
                                        let local_hi = (local_lo + wave_stride).min(wave_len);
                                        let step_results = execute_stage1_chunk(
                                            cfg,
                                            ring_mod_ref,
                                            src_ref,
                                            wave_lo + local_lo..wave_lo + local_hi,
                                            plans_ref,
                                            stop_ref,
                                            found_ref,
                                            store_ref,
                                        );
                                        slot.extend(step_results);
                                    }
                                });
                            }
                        });

                        let mut done: Vec<(usize, Stage1StepResult)> = Vec::new();
                        for list in per_worker_s1 {
                            done.extend(list);
                        }
                        done.sort_by_key(|item| item.0);

                        if wave_max_rem == 0
                            && !cfg.verbose
                            && !cfg.quiet
                            && !cfg.json
                            && !done.is_empty()
                        {
                            eprintln!(
                                "[stage1] skipped {} curve(s) (already >= B1={})",
                                done.len(),
                                cfg.b1
                            );
                        }

                        if cfg.clear_stage1_cache && !temp_wave_plans.is_empty() {
                            temp_wave_plans.clear();
                            trim_heap_if_linux();
                        }
                        done
                    }
                };

                let mut wave_need_s2: Vec<PendingStage2> = Vec::new();
                for (_, step_res) in wave_s1_done {
                    match step_res {
                        Stage1StepResult::SetupDone(co) => sink.record_outcome(co),
                        Stage1StepResult::Ready(task, s1_rep) => {
                            if !do_stage2
                                || s1_rep.result.found
                                || s1_rep.result.fft_error
                                || s1_rep.result.interrupted
                                || should_stop(Some(&stop_all))
                            {
                                let final_res = s1_rep.result.clone();
                                sink.record_outcome(CurveOutcome {
                                    curve_index: task.curve_index,
                                    curve_id: task.curve.curve_id,
                                    curve_param: task.curve.curve_param,
                                    b_checksum: task.curve.b_checksum,
                                    stage1: s1_rep,
                                    stage2: None,
                                    final_result: final_res,
                                });
                            } else {
                                wave_need_s2.push(PendingStage2 {
                                    cidx: task.curve_index,
                                    task,
                                    s1_rep,
                                });
                            }
                        }
                    }
                }

                if !wave_need_s2.is_empty() && !should_stop(Some(&stop_all)) {
                    let wave_s2_workers = s2_workers.min(wave_need_s2.len()).max(1);
                    if wave_s2_workers == 1 {
                        for item in wave_need_s2 {
                            if should_stop(Some(&stop_all)) {
                                break;
                            }
                            let mut item_opt = s2_opt_base.clone();
                            item_opt.curve_index = item.cidx;
                            let s2_rep = execute_stage2_for_curve(
                                cfg,
                                &ring_mod,
                                &item.task.curve,
                                &item.s1_rep.q,
                                &item_opt,
                                &s2_prebuilt_cache,
                                &factor_found_all,
                            );
                            let final_res = s2_rep.result.clone();
                            sink.record_outcome(CurveOutcome {
                                curve_index: item.cidx,
                                curve_id: item.task.curve.curve_id,
                                curve_param: item.task.curve.curve_param,
                                b_checksum: item.task.curve.b_checksum,
                                stage1: item.s1_rep,
                                stage2: Some(s2_rep),
                                final_result: final_res,
                            });
                        }
                    } else {
                        let next_s2 = AtomicUsize::new(0);

                        std::thread::scope(|s| {
                            for _ in 0..wave_s2_workers {
                                let next_ref = &next_s2;
                                let stop_ref = &stop_all;
                                let found_ref = &factor_found_all;
                                let queue_ref = &wave_need_s2;
                                let ring_mod_ref = &ring_mod;
                                let opt_ref = &s2_opt_base;
                                let prebuilt_ref = &s2_prebuilt_cache;
                                let sink_ref = &sink;
                                s.spawn(move || {
                                    loop {
                                        if should_stop(Some(stop_ref)) {
                                            break;
                                        }
                                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                                        if idx >= queue_ref.len() {
                                            break;
                                        }
                                        let item = &queue_ref[idx];
                                        let mut item_opt = opt_ref.clone();
                                        item_opt.curve_index = item.cidx;
                                        let s2_rep = execute_stage2_for_curve(
                                            cfg,
                                            ring_mod_ref,
                                            &item.task.curve,
                                            &item.s1_rep.q,
                                            &item_opt,
                                            prebuilt_ref,
                                            found_ref,
                                        );
                                        let final_res = s2_rep.result.clone();
                                        sink_ref.record_outcome(CurveOutcome {
                                            curve_index: item.cidx,
                                            curve_id: item.task.curve.curve_id,
                                            curve_param: item.task.curve.curve_param,
                                            b_checksum: item.task.curve.b_checksum.clone(),
                                            stage1: item.s1_rep.clone(),
                                            stage2: Some(s2_rep),
                                            final_result: final_res,
                                        });
                                    }
                                });
                            }
                        });
                    }
                }
            }

            drop(persistent_plans);
            if let Some(save_path) = &cfg.save_path
                && let Some(store) = &ckpt_store
                && store.count() > 0
                && !cfg.quiet
                && !cfg.json
            {
                eprintln!("[checkpoint] saved {} curve(s) to {save_path}", store.count());
            }
        }
    }

    let (curves_completed, found_factor, any_interrupted, curves_json) = sink.finish();
    let interrupted =
        (stop_requested() || any_interrupted) && (found_factor.is_none() || cfg.all_curves);

    let summary = RunSummaryJson {
        p: cfg.target.p,
        b1: cfg.b1,
        b2: cfg.b2,
        curve_model: cfg.curve_model,
        total_sec: t_run.elapsed().as_secs_f64(),
        stage1_plan_sec: s1_plan_sec,
        interrupted,
        found_factor,
        curves_completed,
        curves: curves_json,
    };
    Ok(summary)
}

struct PendingStage2 {
    cidx: usize,
    task: PreparedCurve,
    s1_rep: Stage1Report,
}

#[must_use]
pub fn validate_factor(f: &Integer, n: &Integer) -> bool {
    verify_proper_divisor(f, n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::mod_pos;

    fn dummy_cfg(all_curves: bool) -> CliConfig {
        CliConfig {
            target: TargetSpec::from_mersenne(67, Vec::new()),
            curve_model: 16,
            b1: 1_000,
            b2_min: 0,
            b2: 10_000,
            stage2_progress_path: None,
            curves: 2,
            seed_x: None,
            rng_seed: 0,
            wheel: 0,
            stage1_only: false,
            workers: 1,
            stage2_workers: 1,
            stage2_threads: 1,
            memory_budget_mib: 512,
            allow_over_budget: false,
            force_low_mem: false,
            clear_stage1_cache: false,
            safety_margin: 0.0,
            larger_fft: 0,
            maxerr_limit: 0.42,
            save_path: None,
            factor_output: FactorOutput::None,
            resume_paths: Vec::new(),
            all_curves,
            json: true,
            quiet: true,
            verbose: false,
            selftest: false,
        }
    }

    #[test]
    fn factor_hit_triggers_immediate_stop_unless_all_curves() {
        let res = FactorResult {
            found: true,
            factor: Integer::from(193_707_721_u64),
            stage: "stage2".to_string(),
            attribution: "pairing".to_string(),
            detail: "test".to_string(),
            fft_error: false,
            interrupted: false,
        };
        let ctx = FactorHitContext {
            curve_index: 0,
            curve_id: 0,
            curve_param: 1,
            b_checksum: "deadbeef",
            b1_done: 1_000,
            wheel: Some(210),
        };

        let stop_default = AtomicBool::new(false);
        let found_default = AtomicBool::new(false);
        assert!(handle_factor_hit(
            &dummy_cfg(false),
            &ctx,
            &res,
            &stop_default,
            &found_default
        ));
        assert!(stop_default.load(Ordering::Relaxed));
        assert!(found_default.load(Ordering::Relaxed));

        let stop_all = AtomicBool::new(false);
        let found_all = AtomicBool::new(false);
        assert!(handle_factor_hit(
            &dummy_cfg(true),
            &ctx,
            &res,
            &stop_all,
            &found_all
        ));
        assert!(!stop_all.load(Ordering::Relaxed));
        assert!(found_all.load(Ordering::Relaxed));

        // Verify factor file creation & full metadata content
        let fpath = std::env::temp_dir().join(format!("mecm_factor_out_test_{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&fpath);
        let mut cfg_file = dummy_cfg(false);
        cfg_file.factor_output = FactorOutput::File(fpath.to_string_lossy().into_owned());
        let stop_f = AtomicBool::new(false);
        let found_f = AtomicBool::new(false);
        assert!(handle_factor_hit(&cfg_file, &ctx, &res, &stop_f, &found_f));
        let body = std::fs::read_to_string(&fpath).unwrap();
        assert!(body.contains("target           = M67"), "{body}");
        assert!(body.contains("factor           = 193707721"), "{body}");
        assert!(body.contains("divides_m_full   = true"), "{body}");
        assert!(body.contains("divides_cofactor = true"), "{body}");
        assert!(body.contains("wheel            = 210"), "{body}");
        assert!(body.contains("curve_param      = 1"), "{body}");
        let _ = std::fs::remove_file(&fpath);
    }

    #[test]
    fn general_mersenne_scheduler_simd_batch_runs_across_exponents() {
        let lanes = native_simd_lanes();
        for &(p, b1) in &[(521_u64, 250_u64), (1619, 250), (4423, 200)] {
            let mut cfg = dummy_cfg(true);
            cfg.target = TargetSpec::from_mersenne(p, Vec::new());
            cfg.curve_model = 1;
            cfg.b1 = b1;
            cfg.b2 = 0;
            cfg.stage1_only = true;
            cfg.curves = lanes;
            cfg.workers = 1;
            let summary = run_ecm_pipeline(&cfg).unwrap();
            assert_eq!(summary.curves.len(), lanes);
            assert!(!summary.interrupted);
            for c in &summary.curves {
                assert!(c.stage1_ffts > 0, "M{p} expected non-zero Stage 1 FFTs");
                assert!(c.stage1_maxerr < 0.05, "M{p} maxerr={}", c.stage1_maxerr);
            }
        }
    }

    #[test]
    fn save_sliced_stage1_checkpoint_matches_unsliced_and_resumes_exact() {
        let tmp_dir = std::env::temp_dir();
        let save_path = tmp_dir.join(format!("mecm_slice_test_{}.s1", std::process::id()));
        let _ = std::fs::remove_file(&save_path);

        let mut cfg_ref = dummy_cfg(true);
        cfg_ref.target = TargetSpec::from_mersenne(1619, Vec::new());
        cfg_ref.curve_model = 1;
        cfg_ref.b1 = 200_000;
        cfg_ref.b2 = 0;
        cfg_ref.stage1_only = true;
        cfg_ref.curves = 4;
        cfg_ref.workers = 1;
        cfg_ref.save_path = Some(save_path.to_string_lossy().into_owned());
        let sum_saved = run_ecm_pipeline(&cfg_ref).unwrap();
        assert_eq!(sum_saved.curves.len(), 4);
        let saved_recs = load_checkpoints(&save_path).unwrap();
        assert_eq!(saved_recs.len(), 4);
        for rec in &saved_recs {
            assert_eq!(rec.b1_done, 200_000);
            assert!(rec.ed_point.is_some());
        }

        let mut cfg_ext = cfg_ref.clone();
        cfg_ext.b1 = 250_000;
        cfg_ext.resume_paths = vec![save_path.to_string_lossy().into_owned()];
        let save_ext = tmp_dir.join(format!("mecm_slice_ext_{}.s1", std::process::id()));
        cfg_ext.save_path = Some(save_ext.to_string_lossy().into_owned());
        let _ = run_ecm_pipeline(&cfg_ext).unwrap();

        let mut cfg_direct = cfg_ref;
        cfg_direct.b1 = 250_000;
        let save_direct = tmp_dir.join(format!("mecm_slice_dir_{}.s1", std::process::id()));
        cfg_direct.save_path = Some(save_direct.to_string_lossy().into_owned());
        let _ = run_ecm_pipeline(&cfg_direct).unwrap();

        let ring_mod = cfg_direct.target.m_full.clone();
        let r_ext = load_checkpoints(&save_ext).unwrap();
        let r_dir = load_checkpoints(&save_direct).unwrap();
        for i in 0..4 {
            let lhs = mod_pos(&Integer::from(&r_ext[i].q.x * &r_dir[i].q.z), &ring_mod);
            let rhs = mod_pos(&Integer::from(&r_dir[i].q.x * &r_ext[i].q.z), &ring_mod);
            assert_eq!(lhs, rhs, "curve {i} sliced checkpoint Q mismatch");
            assert_eq!(r_ext[i].ed_point, r_dir[i].ed_point, "curve {i} ed_point mismatch");
        }
        let _ = std::fs::remove_file(&save_path);
        let _ = std::fs::remove_file(&save_ext);
        let _ = std::fs::remove_file(&save_direct);
    }

    #[test]
    fn large_b1_resume_slices_stay_bounded_without_save() {
        let mut cur = 4_570_000_000_u64;
        let target = 10_000_000_000_u64;
        let mut slices = 0_usize;
        while cur < target {
            let next = next_stage1_slice_bound(
                cur,
                target,
                None,
                MAX_UNSAVED_STAGE1_SLICE_SPAN,
                true,
            );
            assert!(next > cur);
            assert!(next - cur <= MAX_UNSAVED_STAGE1_SLICE_SPAN + MAX_UNSAVED_STAGE1_SLICE_SPAN / 4);
            cur = next;
            slices += 1;
        }
        assert_eq!(cur, target);
        assert!(slices > 1);
    }

    #[test]
    fn stage1_slice_progress_formats_percent_and_eta() {
        let eta_saved = 22.0 * (173_440_000_000.0 / 320_000_000.0);
        let msg = format_stage1_slice_progress(
            32,
            4_580_000_000,
            10_000_000_000,
            22.0,
            Some(eta_saved),
            Some(32),
        );
        assert!(msg.contains("B1_done=4580000000/10000000000 (45.8%)"), "{msg}");
        assert!(msg.contains("slice=22.000s eta=3h18m44s"), "{msg}");
        assert!(msg.contains("(saved 32 curve(s))"), "{msg}");

        let unsaved = format_stage1_slice_progress(
            8,
            500_000_000,
            1_000_000_000,
            10.5,
            Some(10.5),
            None,
        );
        assert_eq!(
            unsaved,
            "[stage1-slice] wave curves=8 B1_done=500000000/1000000000 (50.0%) slice=10.500s eta=10.5s"
        );
    }
}
