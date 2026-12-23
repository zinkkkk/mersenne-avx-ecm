use crate::config::{FactorResult, Point, TargetSpec, mod_pos, sha256_hex};
use crate::curve_e16::{CurveE16, build_curve};
use anyhow::{Context, Result, bail};
use core::fmt::Write as _;
use rug::Integer;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct CheckpointData {
    pub format_version: i32,
    pub target: TargetSpec,
    pub curve: CurveE16,
    pub b1_target: u64,
    pub b1_done: u64,
    pub extra_powers: Vec<(u64, u64)>,
    pub q: Point,
    pub ed_point: Option<(Integer, Integer)>,
    pub stage1_ffts: u64,
    pub stage1_seconds: f64,
}

fn serialize_body(d: &CheckpointData) -> String {
    let mut s = String::new();
    let fmt_ver = if d.extra_powers.is_empty() { 3 } else { 5 };
    let _ = writeln!(s, "format_version={fmt_ver}");
    let _ = writeln!(s, "project=mersenne-ecm");
    let _ = writeln!(s, "version=0.1.0");
    let _ = writeln!(s, "p={}", d.target.p);
    let _ = writeln!(s, "modulus_hex={}", d.target.m_full.to_string_radix(16));
    let kf_hex: Vec<String> = d
        .target
        .known_factors
        .iter()
        .map(|f| f.to_string_radix(16))
        .collect();
    let _ = writeln!(s, "known_factors_hex={}", kf_hex.join(","));
    let _ = writeln!(s, "curve_model={}", d.curve.curve_model);
    let _ = writeln!(s, "curve_id={}", d.curve.curve_id);
    let _ = writeln!(s, "curve_param={}", d.curve.curve_param);
    let _ = writeln!(s, "seed_x_hex={}", d.curve.seed_x.to_string_radix(16));
    let _ = writeln!(
        s,
        "A_hex={}",
        mod_pos(&d.curve.a, &d.target.n).to_string_radix(16)
    );
    let _ = writeln!(
        s,
        "C_hex={}",
        mod_pos(&d.curve.c, &d.target.n).to_string_radix(16)
    );
    let _ = writeln!(s, "B_checksum={}", d.curve.b_checksum);
    let _ = writeln!(s, "B1_target={}", d.b1_target);
    let _ = writeln!(s, "B1_done={}", d.b1_done);
    if !d.extra_powers.is_empty() {
        let enc: Vec<String> = d
            .extra_powers
            .iter()
            .map(|(p, pw)| format!("{p}:{pw}"))
            .collect();
        let _ = writeln!(s, "stage1_extra_powers={}", enc.join(","));
    }
    let _ = writeln!(
        s,
        "Qx_hex={}",
        mod_pos(&d.q.x, &d.target.n).to_string_radix(16)
    );
    let _ = writeln!(
        s,
        "Qz_hex={}",
        mod_pos(&d.q.z, &d.target.n).to_string_radix(16)
    );
    if let Some((edx, edy)) = &d.ed_point {
        let _ = writeln!(
            s,
            "EdX_hex={}",
            mod_pos(edx, &d.target.n).to_string_radix(16)
        );
        let _ = writeln!(
            s,
            "EdY_hex={}",
            mod_pos(edy, &d.target.n).to_string_radix(16)
        );
    }
    let _ = writeln!(s, "stage1_ffts={}", d.stage1_ffts);
    let _ = writeln!(s, "stage1_seconds={:.6}", d.stage1_seconds);
    s
}

pub fn save_checkpoints_atomic(path: &Path, records: &[CheckpointData]) -> Result<()> {
    if records.is_empty() {
        bail!("Cannot save empty checkpoint list to {}", path.display());
    }
    let tmp_path = path.with_extension(format!(
        "{}.tmp.{}",
        path.extension().and_then(|e| e.to_str()).unwrap_or("s1"),
        std::process::id()
    ));

    let mut content = String::new();
    if records.len() == 1 {
        let body = serialize_body(&records[0]);
        let digest = sha256_hex(body.as_bytes());
        content.push_str(&body);
        let _ = writeln!(content, "sha256={digest}");
    } else {
        let _ = writeln!(content, "mecm_batch_version=4");
        let _ = writeln!(content, "curve_count={}", records.len());
        for rec in records {
            let body = serialize_body(rec);
            let digest = sha256_hex(body.as_bytes());
            let _ = writeln!(content, "--- CURVE ---");
            content.push_str(&body);
            let _ = writeln!(content, "sha256={digest}");
        }
    }

    fs::write(&tmp_path, content.as_bytes())
        .with_context(|| format!("write temp checkpoint {}", tmp_path.display()))?;
    fs::rename(&tmp_path, path)
        .with_context(|| format!("rename checkpoint to {}", path.display()))?;
    Ok(())
}

fn parse_checkpoint_lines(lines: &[&str], label: &str) -> Result<CheckpointData> {
    let mut body = String::new();
    let mut saved_sha = String::new();
    let mut kv: BTreeMap<&str, &str> = BTreeMap::new();

    for &line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            bail!("Malformed checkpoint line in {label}: {line}");
        };
        if k == "sha256" {
            saved_sha = v.to_string();
            break;
        }
        body.push_str(line);
        body.push('\n');
        kv.insert(k, v);
    }

    if saved_sha.is_empty() {
        bail!("Checkpoint missing sha256 checksum: {label}");
    }
    let calc_sha = sha256_hex(body.as_bytes());
    if calc_sha != saved_sha {
        bail!("Checkpoint SHA-256 mismatch in {label}");
    }

    let req = |k: &str| -> Result<&str> {
        kv.get(k)
            .copied()
            .with_context(|| format!("Checkpoint missing required field {k} in {label}"))
    };

    let format_version: i32 = req("format_version")?.parse()?;
    if !matches!(format_version, 1 | 2 | 3 | 5) {
        bail!("Unsupported checkpoint format_version {format_version} in {label}");
    }

    let curve_model: i32 = req("curve_model")?.parse()?;
    if curve_model != 16 && curve_model != 1 {
        bail!("Unsupported curve_model={curve_model} in {label} (expected 1 or 16)");
    }

    let kf_raw = req("known_factors_hex")?;
    let mut known_factors = Vec::new();
    if !kf_raw.is_empty() {
        for part in kf_raw.split(',') {
            if !part.is_empty() {
                let f = Integer::from_str_radix(part, 16)
                    .with_context(|| format!("Invalid hex factor in {label}"))?;
                known_factors.push(f);
            }
        }
    }

    let p: u64 = req("p")?.parse()?;
    let target = TargetSpec::from_mersenne(p, known_factors);
    let mod_chk = Integer::from_str_radix(req("modulus_hex")?, 16)?;
    if mod_chk != target.m_full {
        bail!("Checkpoint modulus_hex disagrees with M_{p} in {label}");
    }

    let curve_id: u64 = req("curve_id")?.parse()?;
    let curve_param: u64 = kv.get("curve_param").map(|s| s.parse()).transpose()?.unwrap_or(0);
    let mut sres = FactorResult::default();
    let curve = build_curve(
        &target,
        curve_model as u32,
        curve_id,
        curve_param,
        &target.m_full,
        &mut sres,
    )
        .map_err(anyhow::Error::msg)?
        .with_context(|| format!("Checkpoint curve setup hit non-unit ({}) in {label}", sres.detail))?;

    let saved_a = Integer::from_str_radix(req("A_hex")?, 16)?;
    if mod_pos(&curve.a, &target.n) != saved_a {
        bail!("Checkpoint A_hex does not match reconstructed E16 curve A in {label}");
    }

    let b1_target: u64 = req("B1_target")?.parse()?;
    let b1_done: u64 = req("B1_done")?.parse()?;
    if b1_done > b1_target {
        bail!("Checkpoint B1_done ({b1_done}) exceeds B1_target ({b1_target}) in {label}");
    }

    let mut extra_powers: Vec<(u64, u64)> = Vec::new();
    if let Some(&enc) = kv.get("stage1_extra_powers")
        && !enc.is_empty()
    {
        let mut prev_p = 0_u64;
        for item in enc.split(',') {
            let Some((p_str, pw_str)) = item.split_once(':') else {
                bail!("Malformed stage1_extra_powers entry '{item}' in {label}");
            };
            let ep: u64 = p_str.parse()?;
            let epw: u64 = pw_str.parse()?;
            if ep < 2 || ep <= prev_p || ep > b1_done || epw < ep {
                bail!("Invalid stage1_extra_powers entry '{item}' in {label}");
            }
            extra_powers.push((ep, epw));
            prev_p = ep;
        }
    }

    let qx = Integer::from_str_radix(req("Qx_hex")?, 16)?;
    let qz = Integer::from_str_radix(req("Qz_hex")?, 16)?;
    let q = Point { x: qx, z: qz };
    if q.is_invalid_zero_zero(&target.n) {
        bail!("Checkpoint contains invalid (0:0) projective point in {label}");
    }

    let ed_point = match (kv.get("EdX_hex"), kv.get("EdY_hex")) {
        (Some(&ex_hex), Some(&ey_hex)) => {
            let ex = mod_pos(&Integer::from_str_radix(ex_hex, 16)?, &target.n);
            let ey = mod_pos(&Integer::from_str_radix(ey_hex, 16)?, &target.n);
            // Verify Edwards curve equation ex^2 + ey^2 == 1 + d*ex^2*ey^2 (mod n)
            // and birational consistency (1 + ey)*Qz == (1 - ey)*Qx (mod n).
            let ex2 = mod_pos(&Integer::from(&ex * &ex), &target.n);
            let ey2 = mod_pos(&Integer::from(&ey * &ey), &target.n);
            let lhs_ed = mod_pos(&Integer::from(&ex2 + &ey2), &target.n);
            let d_n = mod_pos(&curve.ed_d, &target.n);
            let prod_ed = mod_pos(&Integer::from(&ex2 * &ey2), &target.n);
            let rhs_ed = mod_pos(&(Integer::from(1) + d_n * prod_ed), &target.n);
            if lhs_ed != rhs_ed {
                bail!("Checkpoint EdX_hex/EdY_hex does not lie on reconstructed E16 Edwards curve in {label}");
            }
            let lhs_bir = mod_pos(&((Integer::from(1) + &ey) * &q.z), &target.n);
            let rhs_bir = mod_pos(&((Integer::from(1) - &ey) * &q.x), &target.n);
            if lhs_bir != rhs_bir {
                bail!("Checkpoint EdY_hex disagrees with (Qx_hex:Qz_hex) in {label}");
            }
            Some((ex, ey))
        }
        (None, None) => None,
        _ => bail!("Checkpoint has incomplete EdX_hex/EdY_hex pair in {label}"),
    };

    let stage1_ffts: u64 = req("stage1_ffts")?.parse()?;
    let stage1_seconds: f64 = req("stage1_seconds")?.parse()?;

    Ok(CheckpointData {
        format_version,
        target,
        curve,
        b1_target,
        b1_done,
        extra_powers,
        q,
        ed_point,
        stage1_ffts,
        stage1_seconds,
    })
}

pub fn load_checkpoints(path: &Path) -> Result<Vec<CheckpointData>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("Failed to read checkpoint {}", path.display()))?;
    let all_lines: Vec<&str> = raw.lines().collect();
    let Some(first) = all_lines.iter().position(|l| !l.is_empty()) else {
        bail!("Empty checkpoint file: {}", path.display());
    };

    if all_lines[first] == "mecm_batch_version=4" {
        let mut records = Vec::new();
        let mut cur_block: Vec<&str> = Vec::new();
        let mut in_block = false;
        let mut expected_count: Option<usize> = None;

        for &l in &all_lines[first + 1..] {
            if l.is_empty() {
                continue;
            }
            if l == "--- CURVE ---" {
                if in_block && !cur_block.is_empty() {
                    let lbl = format!("{} [record #{}]", path.display(), records.len());
                    records.push(parse_checkpoint_lines(&cur_block, &lbl)?);
                    cur_block.clear();
                }
                in_block = true;
                continue;
            }
            if !in_block {
                if let Some(rest) = l.strip_prefix("curve_count=") {
                    expected_count = Some(rest.parse()?);
                }
                continue;
            }
            cur_block.push(l);
        }
        if in_block && !cur_block.is_empty() {
            let lbl = format!("{} [record #{}]", path.display(), records.len());
            records.push(parse_checkpoint_lines(&cur_block, &lbl)?);
        }
        if records.is_empty() {
            bail!("Batch save file contains no curve records: {}", path.display());
        }
        if let Some(exp) = expected_count
            && records.len() != exp
        {
            bail!(
                "Batch save file curve_count mismatch in {} (expected {}, got {})",
                path.display(),
                exp,
                records.len()
            );
        }
        return Ok(records);
    }

    Ok(vec![parse_checkpoint_lines(&all_lines, &path.display().to_string())?])
}

/// Resolves `--resume` arguments (single files, `.c*` prefixes, comma-separated lists, directories).
pub fn resolve_resume_paths(inputs: &[String]) -> Result<Vec<String>> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for spec in inputs {
        for raw_part in spec.split(',') {
            let item = raw_part.trim();
            if item.is_empty() {
                continue;
            }
            let p = Path::new(item);
            if p.is_dir() {
                let mut entries: Vec<_> = fs::read_dir(p)?
                    .filter_map(Result::ok)
                    .map(|e| e.path())
                    .filter(|ep| ep.is_file())
                    .collect();
                entries.sort();
                for ep in entries {
                    let s = ep.to_string_lossy().into_owned();
                    if seen.insert(s.clone()) {
                        out.push(s);
                    }
                }
            } else if p.exists() {
                if seen.insert(item.to_string()) {
                    out.push(item.to_string());
                }
            } else {
                // Check `<prefix>.c0`, `<prefix>.c1`, ...
                let parent = p.parent().filter(|pp| !pp.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
                let stem = p.file_name().and_then(|f| f.to_str()).unwrap_or("");
                let prefix = format!("{stem}.c");
                let mut matched: Vec<(u64, String)> = Vec::new();
                if let Ok(rd) = fs::read_dir(parent) {
                    for ent in rd.flatten() {
                        let ep = ent.path();
                        if !ep.is_file() {
                            continue;
                        }
                        if let Some(fname) = ep.file_name().and_then(|f| f.to_str())
                            && let Some(suf) = fname.strip_prefix(&prefix)
                            && let Ok(idx) = suf.parse::<u64>()
                        {
                            matched.push((idx, ep.to_string_lossy().into_owned()));
                        }
                    }
                }
                if matched.is_empty() {
                    bail!("Resume path not found: {item}");
                }
                matched.sort_by_key(|m| m.0);
                for (_, s) in matched {
                    if seen.insert(s.clone()) {
                        out.push(s);
                    }
                }
            }
        }
    }
    Ok(out)
}
