use crate::stage2::eds_bgs::flint_ffi::{
    ensure_flint_thread_cleanup, flint_mpz_gcd, flint_mpz_invert,
};
use rug::Integer;
use rug::integer::Order;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::Path;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
static SIGNAL_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub fn stop_requested() -> bool {
    STOP_REQUESTED.load(Ordering::Relaxed)
}

#[inline]
pub fn should_stop(extra: Option<&AtomicBool>) -> bool {
    STOP_REQUESTED.load(Ordering::Relaxed)
        || extra.is_some_and(|f| f.load(Ordering::Relaxed))
}

pub fn reset_stop_requested() {
    STOP_REQUESTED.store(false, Ordering::Relaxed);
    SIGNAL_COUNT.store(0, Ordering::Relaxed);
}

/// Installs a cross-platform Ctrl-C / SIGTERM handler via `ctrlc`.
pub fn install_signal_handlers() {
    let _ = ctrlc::set_handler(|| {
        STOP_REQUESTED.store(true, Ordering::Relaxed);
        let prev = SIGNAL_COUNT.fetch_add(1, Ordering::Relaxed);
        if prev == 0 {
            eprintln!("\n[interrupt] Ctrl-C / signal received, stopping active curves...");
        } else if prev == 1 {
            eprintln!(
                "\n[interrupt] still stopping active curves (press Ctrl-C once more to force terminate)..."
            );
        } else {
            std::process::exit(130);
        }
    });
}

/// Computes lowercase hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let out = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in out {
        let _ = write!(s, "{b:02x}");
    }
    s
}

#[derive(Debug, Clone)]
pub struct TargetSpec {
    pub p: u64,
    /// Full Mersenne modulus `M_p = 2^p - 1`.
    pub m_full: Integer,
    /// Active composite cofactor `n = M_p / prod(known_factors)`.
    pub n: Integer,
    pub known_factors: Vec<Integer>,
}

impl TargetSpec {
    pub fn from_mersenne(p: u64, known_factors: Vec<Integer>) -> Self {
        Self::from_mersenne_checked(p, known_factors)
            .expect("invalid Mersenne target or known factor")
    }

    /// Construct a Mersenne target `M_p = 2^p - 1` while strictly validating that every
    /// supplied known factor `f` satisfies `1 < f < M_p` and `f | M_p`, and leaves a
    /// non-trivial cofactor `n > 1`. Duplicate identical factors are deduplicated cleanly.
    pub fn from_mersenne_checked(p: u64, known_factors: Vec<Integer>) -> Result<Self, String> {
        if p < 2 {
            return Err(format!("Mersenne exponent p={p} must be >= 2"));
        }
        let m_full: Integer = (Integer::from(1) << (p as u32)) - 1;
        let mut n = m_full.clone();
        let mut applied: Vec<Integer> = Vec::with_capacity(known_factors.len());
        for f in known_factors {
            if f <= 1 {
                return Err(format!("Known factor {f} must be > 1 for M{p}"));
            }
            if f >= m_full {
                return Err(format!(
                    "Known factor {f} is >= M{p} (must be a proper divisor of 2^{p}-1)"
                ));
            }
            if !m_full.is_divisible(&f) {
                return Err(format!("Known factor {f} does NOT divide M{p} = 2^{p}-1"));
            }
            if applied.iter().any(|prev| prev == &f) {
                continue;
            }
            if !n.is_divisible(&f) {
                return Err(format!(
                    "Known factor {f} divides M{p} but not the remaining cofactor (overlaps another known factor)"
                ));
            }
            n /= &f;
            applied.push(f);
        }
        if n <= 1 {
            return Err(format!(
                "Known factors completely factor M{p} (remaining cofactor is 1)"
            ));
        }
        Ok(Self {
            p,
            m_full,
            n,
            known_factors: applied,
        })
    }

    /// Computes canonical `2^(1/4) mod ring_mod` for odd Mersenne targets `M_p` (`p >= 5`).
    pub fn fourth_root2_mod(&self, ring_mod: &Integer) -> Option<Integer> {
        if self.p < 5 || self.p.is_multiple_of(2) {
            return None;
        }
        let e4 = if self.p % 4 == 3 {
            (self.p + 1) / 4
        } else {
            (3 * self.p + 1) / 4
        };
        Integer::from(2).pow_mod(&Integer::from(e4), ring_mod).ok()
    }
}

#[inline]
pub fn mod_pos(x: &Integer, m: &Integer) -> Integer {
    let mut r = Integer::from(x % m);
    if r < 0 {
        r += m;
    }
    r
}

#[inline]
pub fn gcd_val(a: &Integer, b: &Integer) -> Integer {
    ensure_flint_thread_cleanup();
    let mut g = Integer::new();
    unsafe {
        flint_mpz_gcd(g.as_raw_mut(), a.as_raw(), b.as_raw());
    }
    g
}

#[inline]
pub fn verify_proper_divisor(g: &Integer, n: &Integer) -> bool {
    *g > 1 && g < n && n.is_divisible(g)
}

/// Reduces `val` modulo `n_mod` and computes its modular inverse (`Ok(inv)` with `inv < n_mod`),
/// or returns `Err(g)` where `g = gcd(val mod n_mod, n_mod)` (`n_mod` if `val ≡ 0 (mod n_mod)`).
///
/// Using `n_mod` instead of `ring_mod = M_p` ensures `--known` factors vanishing in IBDWT arithmetic
/// never trigger spurious non-invertibility errors during Stage 1 or Stage 2.
#[inline]
pub fn invert_mod_n(val: &Integer, n_mod: &Integer) -> Result<Integer, Integer> {
    let v_n = mod_pos(val, n_mod);
    if v_n == 0 {
        return Err(n_mod.clone());
    }
    ensure_flint_thread_cleanup();
    let mut inv = Integer::new();
    let ok = unsafe { flint_mpz_invert(inv.as_raw_mut(), v_n.as_raw(), n_mod.as_raw()) };
    if ok != 0 {
        Ok(inv)
    } else {
        Err(gcd_val(&v_n, n_mod))
    }
}

pub fn int_to_u64_limbs(x: &Integer) -> Vec<u64> {
    if *x == 0 {
        return Vec::new();
    }
    x.to_digits::<u64>(Order::LsfLe)
}

pub fn u64_limbs_to_int(limbs: &[u64]) -> Integer {
    if limbs.is_empty() {
        Integer::from(0)
    } else {
        Integer::from_digits(limbs, Order::LsfLe)
    }
}

#[derive(Debug, Clone, Default)]
pub struct FactorResult {
    pub found: bool,
    pub factor: Integer,
    pub stage: String,
    pub attribution: String,
    pub detail: String,
    pub fft_error: bool,
    pub interrupted: bool,
}

#[derive(Debug, Clone)]
pub struct Point {
    pub x: Integer,
    pub z: Integer,
}

impl Point {
    #[inline]
    pub fn is_invalid_zero_zero(&self, n: &Integer) -> bool {
        mod_pos(&self.x, n) == 0 && mod_pos(&self.z, n) == 0
    }
}

/// Parse a single `<p>\t<factor>` (or whitespace-separated) line from a sorted known-factors file.
fn parse_known_factor_line(line: &str) -> Result<Option<(u64, Integer)>, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return Ok(None);
    }
    let mut parts = trimmed.split_whitespace();
    let Some(p_str) = parts.next() else {
        return Ok(None);
    };
    let Some(f_str) = parts.next() else {
        return Err(format!("malformed known-factors line (missing factor): {trimmed}"));
    };
    let exp = p_str
        .parse::<u64>()
        .map_err(|_| format!("invalid exponent '{p_str}' in known-factors file"))?;
    let factor = if let Some(hex) = f_str.strip_prefix("0x").or_else(|| f_str.strip_prefix("0X")) {
        Integer::from_str_radix(hex, 16)
            .map_err(|_| format!("invalid hex factor '{f_str}' for M{exp}"))?
    } else {
        Integer::from_str(f_str)
            .map_err(|_| format!("invalid decimal factor '{f_str}' for M{exp}"))?
    };
    Ok(Some((exp, factor)))
}

/// Read the first complete non-empty/non-comment line starting at or after byte offset `pos`.
/// When `pos > 0`, skips the potentially partial line containing `pos` first.
fn read_complete_entry_at(
    file: &mut File,
    pos: u64,
    file_len: u64,
) -> Result<Option<(u64, u64)>, String> {
    if pos >= file_len {
        return Ok(None);
    }
    file.seek(SeekFrom::Start(pos))
        .map_err(|e| format!("seek failed: {e}"))?;
    let mut reader = BufReader::with_capacity(8192, file);
    let mut buf = String::new();
    let mut cur = pos;
    if pos > 0 {
        let skipped = reader
            .read_line(&mut buf)
            .map_err(|e| format!("read failed: {e}"))?;
        if skipped == 0 {
            return Ok(None);
        }
        cur += skipped as u64;
        buf.clear();
    }
    loop {
        let line_start = cur;
        let n = reader
            .read_line(&mut buf)
            .map_err(|e| format!("read failed: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        cur += n as u64;
        if let Some((exp, _)) = parse_known_factor_line(&buf)? {
            return Ok(Some((line_start, exp)));
        }
        buf.clear();
    }
}

/// Look up all prime factors for Mersenne exponent `p` in an exponent-sorted
/// `<p>\t<factor>` file using O(log N) seek-based binary search (read-only, constant RAM).
pub fn lookup_known_factors_file(path: &Path, target_p: u64) -> Result<Vec<Integer>, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("failed to open known-factors file {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("failed to stat known-factors file {}: {e}", path.display()))?
        .len();
    if file_len == 0 {
        return Ok(Vec::new());
    }

    // Binary search for a byte offset `lo` strictly before (or at) the first line with exp >= target_p.
    let mut lo = 0_u64;
    let mut hi = file_len;
    while hi.saturating_sub(lo) > 4096 {
        let mid = lo + (hi - lo) / 2;
        match read_complete_entry_at(&mut file, mid, file_len)? {
            None => hi = mid,
            Some((line_start, exp)) => {
                if exp < target_p {
                    if line_start > lo {
                        lo = line_start;
                    } else {
                        break;
                    }
                } else {
                    hi = mid;
                }
            }
        }
    }

    // Linear scan forward from `lo` until exp > target_p.
    file.seek(SeekFrom::Start(lo))
        .map_err(|e| format!("seek failed: {e}"))?;
    let mut reader = BufReader::with_capacity(32 * 1024, file);
    let mut line = String::new();
    if lo > 0 {
        let _ = reader
            .read_line(&mut line)
            .map_err(|e| format!("read failed: {e}"))?;
        line.clear();
    }

    let mut out = Vec::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read failed: {e}"))?;
        if n == 0 {
            break;
        }
        let Some((exp, factor)) = parse_known_factor_line(&line)? else {
            continue;
        };
        if exp < target_p {
            continue;
        }
        if exp > target_p {
            break;
        }
        if !out.iter().any(|prev| prev == &factor) {
            out.push(factor);
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum FactorOutput {
    /// Do not write a factor file (default for unit tests / `--selftest` / `--no-factor-file`).
    #[default]
    None,
    /// Save each found factor into its own file in the current working directory:
    /// `factor_M<p>_c<curve_id>_<digits>d.txt`.
    AutoPerFactor,
    /// Append found factor details to a specific file path (`--factor-file <PATH>`).
    File(String),
}

#[derive(Debug, Clone)]
pub struct CliConfig {
    pub target: TargetSpec,
    /// Curve family selector: `16` = `E_{16,Mers}` (Z/2Z x Z/8Z, default), `1` = `E_1` lead curve + `E_{16,Mers}`.
    pub curve_model: u32,
    pub b1: u64,
    pub b2_min: u64,
    pub b2: u64,
    pub stage2_progress_path: Option<String>,
    pub curves: usize,
    pub seed_x: Option<Integer>,
    pub rng_seed: u64,
    pub wheel: u64,
    pub stage1_only: bool,
    pub workers: usize,
    pub stage2_workers: usize,
    pub stage2_threads: usize,
    pub memory_budget_mib: u64,
    pub allow_over_budget: bool,
    pub force_low_mem: bool,
    pub clear_stage1_cache: bool,
    pub safety_margin: f32,
    pub larger_fft: i32,
    pub maxerr_limit: f64,
    pub save_path: Option<String>,
    pub factor_output: FactorOutput,
    pub resume_paths: Vec<String>,
    pub all_curves: bool,
    pub json: bool,
    pub quiet: bool,
    pub verbose: bool,
    pub selftest: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn target_spec_checked_rejects_non_divisors_and_validates_known_factors() {
        // Valid proper factor of M67 = 193707721 * 761838257287
        let ok = TargetSpec::from_mersenne_checked(67, vec![Integer::from(193_707_721_u64)]).unwrap();
        assert_eq!(ok.n, Integer::from(761_838_257_287_u64));
        assert_eq!(ok.known_factors.len(), 1);

        // Duplicate identical factor is deduplicated cleanly
        let dup = TargetSpec::from_mersenne_checked(
            67,
            vec![Integer::from(193_707_721_u64), Integer::from(193_707_721_u64)],
        )
        .unwrap();
        assert_eq!(dup.n, Integer::from(761_838_257_287_u64));
        assert_eq!(dup.known_factors.len(), 1);

        // Non-divisor MUST error loudly
        let bad = TargetSpec::from_mersenne_checked(67, vec![Integer::from(193_707_723_u64)]);
        assert!(bad.is_err());
        assert!(bad.unwrap_err().contains("does NOT divide M67"));

        // Completely factoring M67 leaves cofactor 1 -> error
        let full = TargetSpec::from_mersenne_checked(
            67,
            vec![Integer::from(193_707_721_u64), Integer::from(761_838_257_287_u64)],
        );
        assert!(full.is_err());
        assert!(full.unwrap_err().contains("completely factor"));

        // Trivial factor 1 -> error
        assert!(TargetSpec::from_mersenne_checked(67, vec![Integer::from(1)]).is_err());
    }

    #[test]
    fn lookup_known_factors_file_binary_search_handles_boundaries_and_duplicates() {
        let path = std::env::temp_dir().join(format!(
            "mecm_known_lookup_test_{}.txt",
            std::process::id()
        ));
        {
            let mut f = File::create(&path).unwrap();
            writeln!(f, "11\t23").unwrap();
            writeln!(f, "29\t233").unwrap();
            writeln!(f, "29\t1103").unwrap();
            // Pad enough entries (> 8 KiB) to exercise multi-step binary search!
            for idx in 0..400u64 {
                let p_fake = 100 + idx * 10;
                writeln!(f, "{p_fake}\t{}", 1_000_000_000_000_u64 + idx).unwrap();
            }
            writeln!(f, "5001\t12345678901234567890123456789").unwrap();
            writeln!(f, "5001\t98765432109876543210987654321").unwrap();
            writeln!(f, "999999\t424242424242").unwrap();
        }

        // First line
        assert_eq!(
            lookup_known_factors_file(&path, 11).unwrap(),
            vec![Integer::from(23)]
        );
        // Multi-line early entry
        assert_eq!(
            lookup_known_factors_file(&path, 29).unwrap(),
            vec![Integer::from(233), Integer::from(1103)]
        );
        // Middle entry
        assert_eq!(
            lookup_known_factors_file(&path, 2100).unwrap(),
            vec![Integer::from(1_000_000_000_200_u64)]
        );
        // Missing entry
        assert!(lookup_known_factors_file(&path, 1619).unwrap().is_empty());
        assert!(lookup_known_factors_file(&path, 5).unwrap().is_empty());
        assert!(lookup_known_factors_file(&path, 1_000_000).unwrap().is_empty());
        // Multi-line big integer entry
        assert_eq!(
            lookup_known_factors_file(&path, 5001).unwrap(),
            vec![
                Integer::from_str("12345678901234567890123456789").unwrap(),
                Integer::from_str("98765432109876543210987654321").unwrap(),
            ]
        );
        // Last line
        assert_eq!(
            lookup_known_factors_file(&path, 999_999).unwrap(),
            vec![Integer::from(424_242_424_242_u64)]
        );

        let _ = std::fs::remove_file(&path);
    }
}
