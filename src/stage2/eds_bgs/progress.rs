//! Durable, atomic, SHA-256-verified Stage 2 progress sidecar for long-running EDS-BGS jobs.
//!
//! Each curve record is keyed by a cryptographic fingerprint of `(target.p, target.n, b1, aw, bw, xw, yw2)`,
//! so changing Stage 1 `B1` or the Stage 1 output point automatically invalidates stale Stage 2 progress.
//! A block/group is committed ONLY after all CRT primes finish and `gcd == 1` is verified.

use crate::config::{TargetSpec, sha256_hex};
use crate::stage2::eds_bgs::mod_arith::{EdsCurveState, MpSpec};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write as _;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

static SIDECAR_IO_LOCK: Mutex<()> = Mutex::new(());
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage2ProgressRecord {
    pub fingerprint: String,
    pub p: u64,
    pub b1: u64,
    pub b2_min: u64,
    pub b2_target: u64,
    pub wheel_d: u64,
    pub max_abs_z: i128,
    pub conv_depth: usize,
    pub u_start: i128,
    pub last_committed_u: i128,
    pub next_u: i128,
    pub covered_hi: u64,
    pub completed: bool,
}

/// Canonical SHA-256 fingerprint binding target `(p, n)`, Stage 1 bound `b1`, curve `(aw, bw)`,
/// and Stage 1 output point `(xw, yw2)`. Any change in target, known factors, curve, or Stage 1 point
/// produces a distinct fingerprint and therefore never reuses stale Stage 2 progress.
pub fn curve_stage2_fingerprint(
    spec: &MpSpec,
    target: &TargetSpec,
    curve: &EdsCurveState,
    b1: u64,
) -> String {
    let mut h = Sha256::new();
    h.update(b"eds_bgs_s2_fp_v1:");
    h.update(target.p.to_le_bytes());
    h.update(b1.to_le_bytes());
    let n_hex = target.n.to_string_radix(16);
    h.update((n_hex.len() as u64).to_le_bytes());
    h.update(n_hex.as_bytes());
    for slice in [&curve.aw, &curve.bw, &curve.xw, &curve.yw2] {
        debug_assert_eq!(slice.len(), spec.limbs);
        h.update((slice.len() as u64).to_le_bytes());
        for &limb in slice {
            h.update(limb.to_le_bytes());
        }
    }
    let out = h.finalize();
    let mut s = String::with_capacity(64);
    for b in out {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn serialize_records(records: &BTreeMap<String, Stage2ProgressRecord>) -> String {
    let mut body = String::new();
    let _ = writeln!(body, "eds_stage2_progress_version=1");
    let _ = writeln!(body, "record_count={}", records.len());
    for rec in records.values() {
        let _ = writeln!(body, "--- RECORD ---");
        let _ = writeln!(body, "fingerprint={}", rec.fingerprint);
        let _ = writeln!(body, "p={}", rec.p);
        let _ = writeln!(body, "b1={}", rec.b1);
        let _ = writeln!(body, "b2_min={}", rec.b2_min);
        let _ = writeln!(body, "b2_target={}", rec.b2_target);
        let _ = writeln!(body, "wheel_d={}", rec.wheel_d);
        let _ = writeln!(body, "max_abs_z={}", rec.max_abs_z);
        let _ = writeln!(body, "conv_depth={}", rec.conv_depth);
        let _ = writeln!(body, "u_start={}", rec.u_start);
        let _ = writeln!(body, "last_committed_u={}", rec.last_committed_u);
        let _ = writeln!(body, "next_u={}", rec.next_u);
        let _ = writeln!(body, "covered_hi={}", rec.covered_hi);
        let _ = writeln!(body, "completed={}", u8::from(rec.completed));
    }
    let digest = sha256_hex(body.as_bytes());
    let mut full = body;
    let _ = writeln!(full, "sha256={digest}");
    full
}

fn parse_record_block(lines: &[&str], label: &str) -> Result<Stage2ProgressRecord, String> {
    let mut kv: BTreeMap<&str, &str> = BTreeMap::new();
    for &ln in lines {
        if ln.is_empty() {
            continue;
        }
        let Some((k, v)) = ln.split_once('=') else {
            return Err(format!("Malformed Stage 2 progress line in {label}: {ln}"));
        };
        kv.insert(k, v);
    }
    let req = |k: &str| -> Result<&str, String> {
        kv.get(k)
            .copied()
            .ok_or_else(|| format!("Stage 2 progress missing field '{k}' in {label}"))
    };
    let fingerprint = req("fingerprint")?.to_string();
    let p: u64 = req("p")?.parse().map_err(|e| format!("bad p in {label}: {e}"))?;
    let b1: u64 = req("b1")?.parse().map_err(|e| format!("bad b1 in {label}: {e}"))?;
    let b2_min: u64 = req("b2_min")?
        .parse()
        .map_err(|e| format!("bad b2_min in {label}: {e}"))?;
    let b2_target: u64 = req("b2_target")?
        .parse()
        .map_err(|e| format!("bad b2_target in {label}: {e}"))?;
    let wheel_d: u64 = req("wheel_d")?
        .parse()
        .map_err(|e| format!("bad wheel_d in {label}: {e}"))?;
    let max_abs_z: i128 = req("max_abs_z")?
        .parse()
        .map_err(|e| format!("bad max_abs_z in {label}: {e}"))?;
    let conv_depth: usize = req("conv_depth")?
        .parse()
        .map_err(|e| format!("bad conv_depth in {label}: {e}"))?;
    let u_start: i128 = req("u_start")?
        .parse()
        .map_err(|e| format!("bad u_start in {label}: {e}"))?;
    let last_committed_u: i128 = req("last_committed_u")?
        .parse()
        .map_err(|e| format!("bad last_committed_u in {label}: {e}"))?;
    let next_u: i128 = req("next_u")?
        .parse()
        .map_err(|e| format!("bad next_u in {label}: {e}"))?;
    let covered_hi: u64 = req("covered_hi")?
        .parse()
        .map_err(|e| format!("bad covered_hi in {label}: {e}"))?;
    let completed = req("completed")?
        .parse::<u8>()
        .map_err(|e| format!("bad completed in {label}: {e}"))?
        != 0;
    if next_u != last_committed_u.saturating_add(1) {
        return Err(format!(
            "Stage 2 progress invariant violation in {label}: next_u={next_u} != last_committed_u+1 ({})",
            last_committed_u + 1
        ));
    }
    Ok(Stage2ProgressRecord {
        fingerprint,
        p,
        b1,
        b2_min,
        b2_target,
        wheel_d,
        max_abs_z,
        conv_depth,
        u_start,
        last_committed_u,
        next_u,
        covered_hi,
        completed,
    })
}

pub fn load_progress_file(path: &Path) -> Result<BTreeMap<String, Stage2ProgressRecord>, String> {
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read Stage 2 progress {}: {e}", path.display()))?;
    let label = path.display().to_string();

    let mut body = String::new();
    let mut saved_sha: Option<&str> = None;
    let mut header_lines: Vec<&str> = Vec::new();
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut in_record = false;

    for line in raw.lines() {
        if let Some(sha) = line.strip_prefix("sha256=") {
            saved_sha = Some(sha);
            break;
        }
        body.push_str(line);
        body.push('\n');
        if line == "--- RECORD ---" {
            in_record = true;
            blocks.push(Vec::new());
            continue;
        }
        if in_record {
            if let Some(last) = blocks.last_mut() {
                last.push(line);
            }
        } else if !line.is_empty() {
            header_lines.push(line);
        }
    }

    let Some(saved_sha) = saved_sha else {
        return Err(format!(
            "Corrupt Stage 2 progress file {} (missing sha256 trailer)",
            path.display()
        ));
    };
    let calc_sha = sha256_hex(body.as_bytes());
    if calc_sha != saved_sha {
        return Err(format!(
            "Corrupt Stage 2 progress file {} (SHA-256 mismatch: expected {saved_sha}, got {calc_sha})",
            path.display()
        ));
    }

    let mut version_ok = false;
    let mut expected_count: Option<usize> = None;
    for ln in header_lines {
        if ln == "eds_stage2_progress_version=1" {
            version_ok = true;
        } else if let Some(rest) = ln.strip_prefix("record_count=") {
            expected_count = Some(
                rest.parse::<usize>()
                    .map_err(|e| format!("bad record_count in {label}: {e}"))?,
            );
        }
    }
    if !version_ok {
        return Err(format!("Unsupported Stage 2 progress header in {label}"));
    }
    if let Some(exp) = expected_count
        && exp != blocks.len()
    {
        return Err(format!(
            "Stage 2 progress record_count mismatch in {label}: header={exp}, found={}",
            blocks.len()
        ));
    }

    let mut map = BTreeMap::new();
    for (idx, blk) in blocks.iter().enumerate() {
        let rec = parse_record_block(blk, &format!("{label} [record #{idx}]"))?;
        map.insert(rec.fingerprint.clone(), rec);
    }
    Ok(map)
}

pub fn save_progress_file_atomic(
    path: &Path,
    records: &BTreeMap<String, Stage2ProgressRecord>,
) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            format!(
                "Failed to create parent directory for Stage 2 progress {}: {e}",
                path.display()
            )
        })?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        "{}.tmp.{}.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("stage2.s2progress"),
        std::process::id(),
        seq
    );
    let tmp_path = path.with_file_name(tmp_name);
    let payload = serialize_records(records);
    {
        let mut f = File::create(&tmp_path).map_err(|e| {
            format!(
                "Failed to create temp Stage 2 progress {}: {e}",
                tmp_path.display()
            )
        })?;
        f.write_all(payload.as_bytes()).map_err(|e| {
            format!(
                "Failed to write temp Stage 2 progress {}: {e}",
                tmp_path.display()
            )
        })?;
        f.sync_all().map_err(|e| {
            format!(
                "Failed to fsync temp Stage 2 progress {}: {e}",
                tmp_path.display()
            )
        })?;
    }
    fs::rename(&tmp_path, path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "Failed to atomically rename Stage 2 progress to {}: {e}",
            path.display()
        )
    })?;
    Ok(())
}

/// Thread-safe read-modify-write atomic update of one curve's Stage 2 progress record.
pub fn upsert_progress_record_atomic(
    path: &Path,
    rec: Stage2ProgressRecord,
) -> Result<(), String> {
    let _guard = SIDECAR_IO_LOCK.lock().unwrap();
    let mut map = load_progress_file(path)?;
    map.insert(rec.fingerprint.clone(), rec);
    save_progress_file_atomic(path, &map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::mod_pos;
    use rug::Integer;

    fn sample_state(spec: &MpSpec, x0: u64) -> EdsCurveState {
        let x = Integer::from(x0);
        let a = Integer::from(5u64);
        let y = Integer::from(7u64);
        let y2 = mod_pos(&Integer::from(&y * &y), &spec.m_full);
        let x2 = mod_pos(&Integer::from(&x * &x), &spec.m_full);
        let x3 = mod_pos(&Integer::from(&x2 * &x), &spec.m_full);
        let ax = mod_pos(&Integer::from(&a * &x), &spec.m_full);
        let b = mod_pos(&(Integer::from(&y2 + &spec.m_full) - (x3 + ax)), &spec.m_full);
        EdsCurveState::from_weierstrass_parts(spec, &x, &y2, &a, &b, Some(&y))
    }

    #[test]
    fn progress_sidecar_roundtrip_invalidation_and_corruption() {
        let spec = MpSpec::new(41);
        let target = TargetSpec::from_mersenne(41, Vec::new());
        let st1 = sample_state(&spec, 3);
        let st2 = sample_state(&spec, 4);

        let fp1 = curve_stage2_fingerprint(&spec, &target, &st1, 1000);
        let fp1_b1_changed = curve_stage2_fingerprint(&spec, &target, &st1, 2000);
        let fp2 = curve_stage2_fingerprint(&spec, &target, &st2, 1000);
        assert_ne!(fp1, fp1_b1_changed);
        assert_ne!(fp1, fp2);

        let tmp_path = std::env::temp_dir().join(format!(
            "mecm_eds_s2prog_test_{}.s2progress",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp_path);

        assert!(load_progress_file(&tmp_path).unwrap().is_empty());

        let rec1 = Stage2ProgressRecord {
            fingerprint: fp1.clone(),
            p: 41,
            b1: 1000,
            b2_min: 1000,
            b2_target: 50_000,
            wheel_d: 210,
            max_abs_z: 135,
            conv_depth: 10,
            u_start: 4,
            last_committed_u: 100,
            next_u: 101,
            covered_hi: 20_865,
            completed: false,
        };
        let rec2 = Stage2ProgressRecord {
            fingerprint: fp2.clone(),
            p: 41,
            b1: 1000,
            b2_min: 1000,
            b2_target: 50_000,
            wheel_d: 210,
            max_abs_z: 135,
            conv_depth: 10,
            u_start: 4,
            last_committed_u: 239,
            next_u: 240,
            covered_hi: 50_000,
            completed: true,
        };
        upsert_progress_record_atomic(&tmp_path, rec1.clone()).unwrap();
        upsert_progress_record_atomic(&tmp_path, rec2.clone()).unwrap();

        let loaded = load_progress_file(&tmp_path).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.get(&fp1), Some(&rec1));
        assert_eq!(loaded.get(&fp2), Some(&rec2));
        assert!(!loaded.contains_key(&fp1_b1_changed));

        // Corruption test 1: flip a single byte in the body -> SHA-256 mismatch
        let orig = fs::read_to_string(&tmp_path).unwrap();
        let mutated = orig.replacen("covered_hi=20865", "covered_hi=20866", 1);
        fs::write(&tmp_path, mutated).unwrap();
        let err = load_progress_file(&tmp_path).unwrap_err();
        assert!(err.contains("SHA-256 mismatch"), "unexpected err: {err}");

        // Corruption test 2: truncated file -> missing sha256 trailer
        fs::write(&tmp_path, &orig[..orig.len() / 2]).unwrap();
        let err2 = load_progress_file(&tmp_path).unwrap_err();
        assert!(err2.contains("missing sha256"), "unexpected err2: {err2}");

        let _ = fs::remove_file(&tmp_path);
    }
}
