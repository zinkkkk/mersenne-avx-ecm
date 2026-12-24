use anyhow::{Context, Result, bail};
use clap::Parser;
use mersenne_ecm::config::{
    CliConfig, FactorOutput, TargetSpec, lookup_known_factors_file,
};
use mersenne_ecm::scheduler::run_ecm_pipeline;
use mersenne_ecm::sieve::{for_each_prime_in_range, parallel_stage1_exponent, small_primes_up_to};
use mersenne_ecm::system::physical_cores;
use rug::Integer;
use std::str::FromStr;

fn parse_integer_auto(s: &str) -> Result<Integer> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        Integer::from_str_radix(hex, 16)
            .with_context(|| format!("invalid hex integer: {trimmed}"))
    } else {
        Integer::from_str(trimmed).with_context(|| format!("invalid decimal integer: {trimmed}"))
    }
}

fn parse_bound_u64(s: &str) -> Result<u64> {
    let t = s.trim();
    if let Ok(v) = t.parse::<u64>() {
        return Ok(v);
    }
    let f: f64 = t
        .parse()
        .with_context(|| format!("invalid numeric bound: {s}"))?;
    if !f.is_finite() || f < 0.0 || f > (u64::MAX as f64) {
        bail!("bound out of u64 range: {s}");
    }
    Ok(f.round() as u64)
}

#[derive(Parser, Debug)]
#[command(
    name = "mersenne-ecm",
    version,
    about = "Portable SIMD Edwards Stage-1 + FLINT EDS-BGS Stage-2 ECM for Mersenne numbers (Z/2Z x Z/8Z)"
)]
struct RawCli {
    /// Mersenne exponent p (for M_p = 2^p - 1)
    #[arg(short = 'p', long = "p")]
    p: Option<u64>,

    /// Known factor(s) to divide out from modulus before running ECM (validated to divide M_p)
    #[arg(long = "known")]
    known: Vec<String>,

    /// Path to sorted `<p>\t<prime_factor>` known-factors file (read-only; disabled unless specified)
    #[arg(long = "known-file")]
    known_file: Option<String>,

    /// Stage-1 bound B1 (accepts scientific notation like 1e6; defaults to checkpoint B1_target on --resume, else 1000000)
    #[arg(long = "b1", alias = "B1")]
    b1: Option<String>,

    /// Stage-2 exclusive lower bound B2_min (defaults to B1; searches primes in (max(B1, B2_min), B2])
    #[arg(long = "b2-min", aliases = ["B2min", "B2-min"])]
    b2_min: Option<String>,

    /// Stage-2 bound B2 (0 = Stage 1 only; accepts scientific notation like 1e13)
    #[arg(long = "b2", alias = "B2", default_value = "0")]
    b2: String,

    /// Run E_1 (d=49/81, super-2-adic lead curve) alone (--curves 1) or as Curve #1 ahead of E_{16,Mers} (--curves N)
    #[arg(long = "e1", default_value_t = false)]
    e1: bool,

    /// Number of curves to run
    #[arg(long = "curves", default_value_t = 1)]
    curves: usize,

    /// Explicit starting curve parameter (1 = Preset #1 or E_1 with --e1, >=2 = E_gen, or 'e1')
    #[arg(long = "seed-x")]
    seed_x: Option<String>,

    /// Deterministic PRNG seed for curve generation (0 = sequential 1, 2, ...)
    #[arg(long = "rng-seed", default_value_t = 0)]
    rng_seed: u64,

    /// Force specific Stage-2 wheel size D (0 = auto)
    #[arg(long = "wheel", default_value_t = 0)]
    wheel: u64,

    /// Stop after Stage 1 (skip Stage 2)
    #[arg(long = "stage1-only", default_value_t = false)]
    stage1_only: bool,

    /// Number of concurrent Stage-1 SIMD batch workers (0 = physical cores)
    #[arg(long = "workers", default_value_t = 0)]
    workers: usize,

    /// Number of concurrent Stage-2 curves (default 1)
    #[arg(long = "stage2-workers", default_value_t = 1)]
    stage2_workers: usize,

    /// Threads per Stage-2 EDS-BGS worker (0 = physical cores / stage2-workers)
    #[arg(long = "stage2-threads", default_value_t = 0)]
    stage2_threads: usize,

    /// Stage-2 memory budget in MiB (0 = unlimited)
    #[arg(long = "memory-mib", default_value_t = 4096)]
    memory_mib: u64,

    /// Allow running even if planned Stage-2 memory exceeds --memory-mib
    #[arg(long = "allow-over-budget", default_value_t = false)]
    allow_over_budget: bool,

    /// Force low-memory wave-streamed Stage-2 mode
    #[arg(long = "low-mem", default_value_t = false)]
    low_mem: bool,

    /// Free Stage-1 exponent/w-NAF cache and trim heap before Stage 2
    #[arg(long = "clear-stage1-cache", visible_alias = "no-stage1-cache", default_value_t = false)]
    clear_stage1_cache: bool,

    /// Stage-1 SIMD DWT safety margin override
    #[arg(long = "safety-margin", default_value_t = 0.0)]
    safety_margin: f32,

    /// Additional Stage-1 SIMD DWT length steps
    #[arg(long = "larger-fft", default_value_t = 0)]
    larger_fft: i32,

    /// Max FFT roundoff error threshold
    #[arg(long = "maxerr-limit", default_value_t = 0.42)]
    maxerr_limit: f64,

    /// Save Stage-1 checkpoint file (.s1)
    #[arg(long = "save", visible_alias = "checkpoint")]
    save: Option<String>,

    /// File path to save found factor details (defaults to ./factor_M<p>_c<curve>_<digits>d.txt in current directory)
    #[arg(long = "factor-file")]
    factor_file: Option<String>,

    /// Disable writing found factors to a file
    #[arg(long = "no-factor-file", default_value_t = false)]
    no_factor_file: bool,

    /// Opt-in durable Stage-2 progress sidecar file path (pass a path, or omit value to use <save_or_resume>.s2progress)
    #[arg(long = "stage2-progress", num_args = 0..=1, default_missing_value = "")]
    stage2_progress: Option<String>,

    /// Resume checkpoint file(s), directories, or comma-separated paths
    #[arg(long = "resume")]
    resume: Vec<String>,

    /// Continue all curves even after a factor is found
    #[arg(long = "all-curves", default_value_t = false)]
    all_curves: bool,

    /// Emit machine-readable JSON summary to stdout
    #[arg(long = "json", default_value_t = false)]
    json: bool,

    /// Suppress progress output on stderr
    #[arg(long = "quiet", default_value_t = false)]
    quiet: bool,

    /// Emit detailed per-curve resume / Stage-1 / Stage-2 logs
    #[arg(short = 'v', long = "verbose", default_value_t = false)]
    verbose: bool,

    /// Run built-in self-tests (sieve + M67 known-factor Stage 1 + EDS-BGS Stage 2 + M1279 check)
    #[arg(long = "selftest", default_value_t = false)]
    selftest: bool,
}

/// Normalize GMP-ECM style single-dash `-B1`, `-B2`, `-B2min` flags before `clap` parses.
fn normalize_cli_args() -> Vec<String> {
    std::env::args()
        .map(|a| match a.as_str() {
            "-B1" => "--b1".to_string(),
            "-B2" => "--b2".to_string(),
            "-B2min" | "-B2-min" => "--b2-min".to_string(),
            _ => {
                if let Some(rest) = a.strip_prefix("-B1=") {
                    format!("--b1={rest}")
                } else if let Some(rest) = a.strip_prefix("-B2=") {
                    format!("--b2={rest}")
                } else if let Some(rest) = a
                    .strip_prefix("-B2min=")
                    .or_else(|| a.strip_prefix("-B2-min="))
                {
                    format!("--b2-min={rest}")
                } else {
                    a
                }
            }
        })
        .collect()
}

fn run_selftest() -> Result<()> {
    eprintln!("[selftest] 1/3 verifying Wheel-30 segmented prime sieve...");
    let sq = 10_000_u64.isqrt();
    let base = small_primes_up_to(sq);
    let sieving_19: Vec<u64> = base.into_iter().filter(|&p| p >= 19).collect();
    let mut cnt_1k = 0_u64;
    for_each_prime_in_range(0, 1000, &sieving_19, |_| cnt_1k += 1);
    if cnt_1k != 168 {
        bail!("selftest sieve pi(1000) failed: got {cnt_1k}, expected 168");
    }
    let (e20, pc20, lp20) = parallel_stage1_exponent(20, 2);
    if e20 != 232_792_560 || pc20 != 8 || lp20 != 19 {
        bail!("selftest E(20) failed: got ({e20}, {pc20}, {lp20})");
    }

    eprintln!("[selftest] 2/3 verifying M67 = 193707721 * 761838257287 factor discovery (SIMD Stage 1 + EDS-BGS Stage 2)...");
    let target = TargetSpec::from_mersenne(67, Vec::new());
    let cfg = CliConfig {
        target,
        curve_model: 16,
        b1: 15_000,
        b2_min: 0,
        b2: 250_000,
        stage2_progress_path: None,
        curves: 16,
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
        clear_stage1_cache: true,
        safety_margin: 0.0,
        larger_fft: 0,
        maxerr_limit: 0.42,
        save_path: None,
        factor_output: FactorOutput::None,
        resume_paths: Vec::new(),
        all_curves: false,
        json: true,
        quiet: true,
        verbose: false,
        selftest: true,
    };
    let summary = run_ecm_pipeline(&cfg)?;
    let f = summary
        .found_factor
        .as_deref()
        .context("selftest M67 failed to find either factor in 16 curves @ B1=15k, B2=250k")?;
    if f != "193707721" && f != "761838257287" {
        bail!("selftest M67 returned unexpected factor: {f}");
    }

    eprintln!("[selftest] 3/3 verifying M1279 SIMD Stage 1 + FLINT EDS-BGS Stage 2 pipeline...");
    let t1279 = TargetSpec::from_mersenne(1279, Vec::new());
    let cfg1279 = CliConfig {
        target: t1279,
        curve_model: 16,
        b1: 5_000,
        b2_min: 0,
        b2: 200_000,
        stage2_progress_path: None,
        curves: 1,
        seed_x: None,
        rng_seed: 0,
        wheel: 0,
        stage1_only: false,
        workers: 1,
        stage2_workers: 1,
        stage2_threads: 4,
        memory_budget_mib: 512,
        allow_over_budget: false,
        force_low_mem: false,
        clear_stage1_cache: true,
        safety_margin: 0.0,
        larger_fft: 0,
        maxerr_limit: 0.42,
        save_path: None,
        factor_output: FactorOutput::None,
        resume_paths: Vec::new(),
        all_curves: false,
        json: true,
        quiet: true,
        verbose: false,
        selftest: true,
    };
    let sum1279 = run_ecm_pipeline(&cfg1279)?;
    if sum1279.curves.is_empty() || sum1279.curves[0].stage1_maxerr > 0.25 || sum1279.curves[0].stage2_ffts == 0 {
        bail!("selftest M1279 failed Stage-1/Stage-2 verification: {:?}", sum1279);
    }
    println!(
        "[selftest] ALL PASSED (sieve, M67 factor={f}, M1279 S1 maxerr={:.4}, S2 ffts={})",
        sum1279.curves[0].stage1_maxerr, sum1279.curves[0].stage2_ffts
    );
    Ok(())
}

fn main() -> Result<()> {
    mersenne_ecm::config::install_signal_handlers();
    let raw = RawCli::parse_from(normalize_cli_args());
    if raw.selftest {
        return run_selftest();
    }

    let cli_known_factors: Vec<Integer> = raw
        .known
        .iter()
        .flat_map(|s| s.split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(parse_integer_auto)
        .collect::<Result<Vec<_>>>()?;

    let (target_p, resume_known, resume_b1_default) = if !raw.resume.is_empty() {
        let resolved = mersenne_ecm::checkpoint::resolve_resume_paths(&raw.resume)?;
        let first = resolved.first().context("--resume resolved no files")?;
        let recs = mersenne_ecm::checkpoint::load_checkpoints(std::path::Path::new(first))?;
        let first_rec = recs.first().context("empty checkpoint")?;
        if let Some(p_cli) = raw.p
            && p_cli != first_rec.target.p
        {
            bail!(
                "CLI exponent -p {p_cli} does not match resumed checkpoint exponent M{}",
                first_rec.target.p
            );
        }
        (
            first_rec.target.p,
            first_rec.target.known_factors.clone(),
            Some(first_rec.b1_target),
        )
    } else if let Some(p) = raw.p {
        (p, Vec::new(), None)
    } else {
        bail!("Specify -p <P>, --resume <FILE>, or --selftest");
    };

    let mut file_known_factors: Vec<Integer> = Vec::new();
    let mut known_file_used: Option<String> = None;
    if let Some(ref kf_path) = raw.known_file {
        let p_path = std::path::Path::new(kf_path);
        file_known_factors = lookup_known_factors_file(p_path, target_p)
            .map_err(|e| anyhow::anyhow!(e))?;
        known_file_used = Some(kf_path.clone());
    }

    let mut all_known: Vec<Integer> = Vec::with_capacity(
        resume_known.len() + file_known_factors.len() + cli_known_factors.len(),
    );
    all_known.extend(resume_known);
    all_known.extend(file_known_factors);
    all_known.extend(cli_known_factors);

    let target = TargetSpec::from_mersenne_checked(target_p, all_known)
        .map_err(|e| anyhow::anyhow!(e))?;
    if !raw.quiet && !raw.json {
        if !target.known_factors.is_empty() {
            let src = known_file_used
                .as_deref()
                .map(|p| format!(" (file={p})"))
                .unwrap_or_default();
            eprintln!(
                "[known] M{}: divided {} verified factor(s) -> cofactor {} bits{}",
                target.p,
                target.known_factors.len(),
                target.n.significant_bits(),
                src
            );
        } else if raw.verbose
            && let Some(ref p) = known_file_used
        {
            eprintln!("[known] M{}: 0 known factors in {p}", target.p);
        }
    }

    let b1 = match raw.b1.as_deref() {
        Some(s) => parse_bound_u64(s)?,
        None => resume_b1_default.unwrap_or(1_000_000),
    };
    let b2_min = match raw.b2_min.as_deref() {
        Some(s) => parse_bound_u64(s)?,
        None => 0,
    };
    let b2 = parse_bound_u64(&raw.b2)?;
    let stage2_progress_path = if let Some(p) = raw.stage2_progress.clone() {
        if !p.is_empty() {
            Some(p)
        } else if let Some(s) = raw.save.as_ref() {
            Some(format!("{s}.s2progress"))
        } else if !raw.resume.is_empty() {
            let resolved = mersenne_ecm::checkpoint::resolve_resume_paths(&raw.resume)?;
            if resolved.len() == 1 {
                Some(format!("{}.s2progress", resolved[0]))
            } else {
                bail!("--stage2-progress without a path requires --save or a single --resume file");
            }
        } else {
            bail!("--stage2-progress without a path requires --save or a single --resume file");
        }
    } else {
        None
    };

    let phys = physical_cores().max(1);
    let workers = if raw.workers == 0 { phys } else { raw.workers };
    let s2_workers = raw.stage2_workers.max(1);
    let s2_threads = if raw.stage2_threads == 0 {
        (phys / s2_workers).max(1)
    } else {
        raw.stage2_threads
    };

    let seed_is_e1 = raw
        .seed_x
        .as_deref()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("e1"));
    let curve_model = if raw.e1 || seed_is_e1 { 1_u32 } else { 16_u32 };
    let seed_x = if seed_is_e1 {
        None
    } else {
        raw.seed_x.as_deref().map(parse_integer_auto).transpose()?
    };

    let factor_output = if raw.no_factor_file {
        FactorOutput::None
    } else if let Some(path) = raw.factor_file {
        FactorOutput::File(path)
    } else {
        FactorOutput::AutoPerFactor
    };

    let cfg = CliConfig {
        target,
        curve_model,
        b1,
        b2_min,
        b2,
        stage2_progress_path,
        curves: raw.curves,
        seed_x,
        rng_seed: raw.rng_seed,
        wheel: raw.wheel,
        stage1_only: raw.stage1_only,
        workers,
        stage2_workers: s2_workers,
        stage2_threads: s2_threads,
        memory_budget_mib: raw.memory_mib,
        allow_over_budget: raw.allow_over_budget,
        force_low_mem: raw.low_mem,
        clear_stage1_cache: raw.clear_stage1_cache,
        safety_margin: raw.safety_margin,
        larger_fft: raw.larger_fft,
        maxerr_limit: raw.maxerr_limit,
        save_path: raw.save,
        factor_output,
        resume_paths: raw.resume,
        all_curves: raw.all_curves,
        json: raw.json,
        quiet: raw.quiet,
        verbose: raw.verbose,
        selftest: raw.selftest,
    };

    let summary = run_ecm_pipeline(&cfg)?;
    if cfg.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else if !cfg.quiet {
        if summary.found_factor.is_some() && !cfg.all_curves {
            // already printed prominently by handle_factor_hit
        } else if summary.interrupted {
            eprintln!(
                "[interrupted] total={:.1}s curves={}",
                summary.total_sec,
                summary.curves_completed,
            );
        } else {
            eprintln!(
                "[done] total={:.1}s curves={} factor={}",
                summary.total_sec,
                summary.curves_completed,
                summary.found_factor.as_deref().unwrap_or("none")
            );
        }
    }
    if summary.interrupted {
        std::process::exit(130);
    }
    Ok(())
}
