pub mod eds_bgs;

pub use eds_bgs::pipeline::Stage2Prebuilt;

use crate::config::{FactorResult, Point, TargetSpec, should_stop};
use crate::curve_e16::CurveE16;
use rug::Integer;
use std::io::{IsTerminal, Write};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

#[derive(Clone)]
pub struct Stage2Options<'a> {
    pub b1: u64,
    pub b2_min: u64,
    pub b2: u64,
    pub stage2_progress_path: Option<String>,
    pub forced_wheel: u64,
    pub stage2_threads: usize,
    pub memory_budget_mib: u64,
    pub allow_over_budget: bool,
    pub force_low_mem: bool,
    pub maxerr_limit: f64,
    pub concurrent_s2_slots: usize,
    pub curve_index: usize,
    pub quiet: bool,
    pub stop_flag: Option<&'a AtomicBool>,
    pub plan_printed: Option<&'a AtomicBool>,
    pub prebuilt: Option<&'a Stage2Prebuilt>,
}

impl std::fmt::Debug for Stage2Options<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stage2Options")
            .field("b1", &self.b1)
            .field("b2_min", &self.b2_min)
            .field("b2", &self.b2)
            .field("forced_wheel", &self.forced_wheel)
            .field("stage2_threads", &self.stage2_threads)
            .field("memory_budget_mib", &self.memory_budget_mib)
            .field("curve_index", &self.curve_index)
            .field("has_prebuilt", &self.prebuilt.is_some())
            .finish()
    }
}

impl Default for Stage2Options<'_> {
    fn default() -> Self {
        Self {
            b1: 0,
            b2_min: 0,
            b2: 0,
            stage2_progress_path: None,
            forced_wheel: 0,
            stage2_threads: 1,
            memory_budget_mib: 4096,
            allow_over_budget: false,
            force_low_mem: false,
            maxerr_limit: 0.42,
            concurrent_s2_slots: 1,
            curve_index: 0,
            quiet: false,
            stop_flag: None,
            plan_printed: None,
            prebuilt: None,
        }
    }
}

pub(crate) fn format_eta_sec(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "?".to_string();
    }
    if secs < 60.0 {
        format!("{secs:.1}s")
    } else {
        let total_s = secs.round() as u64;
        let d = total_s / 86_400;
        let h = (total_s % 86_400) / 3600;
        let m = (total_s % 3600) / 60;
        let s = total_s % 60;
        if d > 0 {
            format!("{d}d{h:02}h")
        } else if h > 0 {
            format!("{h}h{m:02}m{s:02}s")
        } else {
            format!("{m}m{s:02}s")
        }
    }
}

/// Weighted, throttled Stage-2 progress reporter across EDS-BGS phases.
pub(crate) struct Stage2Progress {
    enabled: bool,
    is_tty: bool,
    curve_index: usize,
    start: Instant,
    step5_start: Option<Instant>,
    step5_start_giant_f: f64,
    step5_conv_seen: bool,
    last_emit: Option<Instant>,
    last_pct: f64,
    w_baby_pts: f64,
    w_baby_tree: f64,
    w_giants: f64,
    w_desc: f64,
    total_w: f64,
}

impl Stage2Progress {
    pub(crate) fn new_weighted(opt: &Stage2Options<'_>, weights: [f64; 4]) -> Self {
        let total_w = weights.iter().copied().sum::<f64>().max(1e-6);
        Self {
            enabled: !opt.quiet,
            is_tty: std::io::stderr().is_terminal() && opt.concurrent_s2_slots <= 1,
            curve_index: opt.curve_index,
            start: Instant::now(),
            step5_start: None,
            step5_start_giant_f: 0.0,
            step5_conv_seen: false,
            last_emit: None,
            last_pct: -1.0,
            w_baby_pts: weights[0],
            w_baby_tree: weights[1],
            w_giants: weights[2],
            w_desc: weights[3],
            total_w,
        }
    }

    /// Marks the start of Step 5 (`giant_f` baseline for resumed or fresh runs) so Step-5 ETA
    /// measures actual Step-5 block throughput instead of blending Tool 3's rate into Step 5.
    pub(crate) fn begin_step5(&mut self, initial_giant_f: f64) {
        if self.step5_start.is_none() {
            self.step5_start = Some(Instant::now());
            self.step5_start_giant_f = initial_giant_f.clamp(0.0, 1.0);
        }
    }

    fn frac_for(&self, baby_pt_f: f64, baby_tree_f: f64, giant_f: f64, desc_f: f64) -> f64 {
        let done = self.w_baby_pts * baby_pt_f.clamp(0.0, 1.0)
            + self.w_baby_tree * baby_tree_f.clamp(0.0, 1.0)
            + self.w_giants * giant_f.clamp(0.0, 1.0)
            + self.w_desc * desc_f.clamp(0.0, 1.0);
        (done / self.total_w).clamp(0.0, 0.999)
    }

    pub(crate) fn update(
        &mut self,
        phase: &str,
        baby_pt_f: f64,
        baby_tree_f: f64,
        giant_f: f64,
        desc_f: f64,
    ) {
        if !self.enabled {
            return;
        }
        let frac = self.frac_for(baby_pt_f, baby_tree_f, giant_f, desc_f);
        let pct = frac * 100.0;
        let now = Instant::now();
        let elapsed = now.duration_since(self.start).as_secs_f64();

        let should_emit = if self.is_tty {
            match self.last_emit {
                None => elapsed >= 0.6,
                Some(prev) => {
                    let dt = now.duration_since(prev).as_secs_f64();
                    dt >= 0.4 && (pct - self.last_pct >= 0.1 || dt >= 1.5)
                }
            }
        } else {
            match self.last_emit {
                None => elapsed >= 3.0 || (elapsed >= 1.5 && pct >= 0.5),
                Some(prev) => {
                    let dt = now.duration_since(prev).as_secs_f64();
                    dt >= 20.0
                        || (dt >= 5.0 && pct >= self.last_pct + 0.5)
                        || (pct >= self.last_pct + 10.0 && dt >= 1.0)
                }
            }
        };

        if phase == "giant-conv" || phase == "gcd" {
            self.step5_conv_seen = true;
        }
        if !should_emit {
            return;
        }

        // During Step 5, switch to measured Step-5 throughput once at least one Step-5
        // convolution block has completed so ETA reflects actual giant-step + FFT speed.
        let giant_clamped = giant_f.clamp(0.0, 1.0);
        let eta_val = if let Some(t5) = self.step5_start
            && self.step5_conv_seen
        {
            let s5_elapsed = now.duration_since(t5).as_secs_f64();
            let s5_done = (giant_clamped - self.step5_start_giant_f).max(0.0);
            if s5_done >= 1e-4 && s5_elapsed >= 0.3 {
                Some(s5_elapsed * (1.0 - giant_clamped) / s5_done)
            } else if frac >= 1e-6 && elapsed >= 0.2 {
                Some(elapsed * (1.0 - frac) / frac)
            } else {
                None
            }
        } else if frac >= 1e-6 && elapsed >= 0.2 {
            Some(elapsed * (1.0 - frac) / frac)
        } else {
            None
        };
        let eta_str = eta_val.map_or_else(|| "?".to_string(), format_eta_sec);
        if self.is_tty {
            eprint!(
                "\r[curve {}] Stage 2 {:5.1}% ({phase}, elapsed {}, eta {eta_str})\x1b[K",
                self.curve_index,
                pct,
                format_eta_sec(elapsed),
            );
            let _ = std::io::stderr().flush();
        } else {
            eprintln!(
                "[curve {}] Stage 2 {:5.1}% ({phase}, elapsed {}, eta {eta_str})",
                self.curve_index,
                pct,
                format_eta_sec(elapsed),
            );
        }
        self.last_emit = Some(now);
        self.last_pct = pct;
    }

    fn clear_tty_line(&mut self) {
        if self.enabled && self.is_tty && self.last_emit.is_some() {
            eprint!("\r\x1b[K");
            let _ = std::io::stderr().flush();
            self.last_emit = None;
        }
    }
}

impl Drop for Stage2Progress {
    fn drop(&mut self) {
        self.clear_tty_line();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Stage2Outcome {
    FactorFound,
    #[default]
    CompletedNoFactor,
    SaturatedUnresolved,
    Interrupted,
    ArithmeticError,
}

#[derive(Debug, Clone, Default)]
pub struct Stage2Report {
    pub result: FactorResult,
    pub outcome: Stage2Outcome,
    pub wheel: u64,
    pub baby_count: u64,
    pub giant_count: u64,
    pub covered_lo: u64,
    pub covered_hi: u64,
    pub point_gen_sec: f64,
    pub normalize_sec: f64,
    pub gcd_sec: f64,
    pub total_sec: f64,
    pub ffts: u64,
    pub maxerr: f64,
    pub fft_len: usize,
    pub fft_desc: String,
    pub low_mem_tree: bool,
    pub est_memory_bytes: u64,
}

/// Runs Direct-Ratio EDS-BGS Stage 2 (FLINT 50-bit `sd_fft` + Mersenne CRT).
pub fn run_stage2_e16(
    target: &TargetSpec,
    ring_mod: &Integer,
    curve: &CurveE16,
    q_in: &Point,
    opt: &Stage2Options<'_>,
) -> Result<Stage2Report, String> {
    if should_stop(opt.stop_flag) {
        let mut r = Stage2Report::default();
        r.result.interrupted = true;
        r.outcome = Stage2Outcome::Interrupted;
        r.result.stage = "stage2".to_string();
        r.result.detail = "Stage 2 interrupted".to_string();
        return Ok(r);
    }
    eds_bgs::pipeline::run_stage2_eds_bgs(target, ring_mod, curve, q_in, opt)
}
