use crate::config::{
    FactorResult, TargetSpec, gcd_val, mod_pos, sha256_hex, verify_proper_divisor,
};
use crate::stage2::eds_bgs::flint_ffi::{ensure_flint_thread_cleanup, flint_mpz_invert};
use rug::Integer;

/// Parameters for an `E_{16,Mers}` (Z/2Z x Z/8Z torsion) or super-2-adic `E_1` (`--e1`) curve.
#[derive(Debug, Clone)]
pub struct CurveE16 {
    pub curve_model: u32,
    pub curve_id: u64,
    pub curve_param: u64,
    pub seed_x: Integer,
    pub a: Integer,
    pub c: Integer,
    pub ed_d: Integer,
    pub ed_x0: Integer,
    pub ed_y0: Integer,
    pub b: Integer,
    pub b_checksum: String,
    pub x0: Integer,
    pub z0: Integer,
}

#[derive(Clone)]
struct EgenPt {
    inf: bool,
    x: Integer,
    y: Integer,
}

fn sha256_prefix16(hex_str: &str) -> String {
    let mut full = sha256_hex(hex_str.as_bytes());
    full.truncate(16);
    full
}

#[inline]
fn check_unit(val: &Integer, n: &Integer, label: &str, res: &mut FactorResult) -> bool {
    let r = mod_pos(val, n);
    if r == 0 {
        res.detail = format!("{label} == 0 mod n (saturation)");
        return false;
    }
    let g = gcd_val(&r, n);
    if g == 1 {
        return true;
    }
    if verify_proper_divisor(&g, n) {
        res.found = true;
        res.factor = g;
        res.stage = "setup".to_string();
        res.attribution = "setup".to_string();
        res.detail = format!("Setup unit check factor at {label}");
    } else {
        res.detail = format!("Non-proper gcd at {label}");
    }
    false
}

#[inline]
fn inv_mod(val: &Integer, m: &Integer) -> Option<Integer> {
    let v = mod_pos(val, m);
    if v == 0 {
        return None;
    }
    ensure_flint_thread_cleanup();
    let mut inv = Integer::new();
    let ok = unsafe { flint_mpz_invert(inv.as_raw_mut(), v.as_raw(), m.as_raw()) };
    (ok != 0).then_some(inv)
}

/// Deterministic curve index/param generator (`rng_seed == 0` sequential or SplitMix64).
#[inline]
pub const fn curve_param_for_index(curve_index: u64, rng_seed: u64) -> u64 {
    if rng_seed == 0 {
        curve_index + 1
    } else {
        let mut x = rng_seed.wrapping_add(curve_index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        // Map >= 2 to use E_gen (preserving Preset #1 when index == 0 and rng_seed == 0)
        (x & 0xFFFF_FFFF) + 2
    }
}

/// Constructs an `E_{16,Mers}` (`16`, default Z/2Z x Z/8Z) or `E_1` (`1`, `--e1`) curve mod `ring_mod`.
pub fn build_curve(
    target: &TargetSpec,
    curve_model: u32,
    curve_id: u64,
    curve_param: u64,
    ring_mod: &Integer,
    setup_result: &mut FactorResult,
) -> Result<Option<CurveE16>, String> {
    if curve_model != 1 && curve_model != 16 {
        return Err(format!("Unsupported curve model {curve_model} (expected 1 or 16)"));
    }
    let n = &target.n;
    if !check_unit(&Integer::from(2), n, "2", setup_result) {
        return Ok(None);
    }

    let idx = if curve_param > 0 {
        curve_param - 1
    } else {
        curve_id
    };

    if curve_model == 1 {
        const S: u64 = 7;
        if idx >= 1 {
            return build_curve(target, 16, curve_id, idx, ring_mod, setup_result);
        }
        if target.p < 5 || target.p.is_multiple_of(2) {
            return Err("E_1 (--e1) requires an odd Mersenne exponent -p P >= 5".to_string());
        }
        for (val, label) in [
            (81_u64, "E1 81"),
            (343_u64, "E1 ed_x0 den 343"),
            (4319_u64, "E1 ed_y0 den 4319"),
        ] {
            if !check_unit(&Integer::from(val), n, label, setup_result) {
                return Ok(None);
            }
        }
        let u4 = target
            .fourth_root2_mod(ring_mod)
            .ok_or_else(|| "compute 2^(1/4) mod ring_mod failed for E_1".to_string())?;
        let s2 = mod_pos(&Integer::from(&u4 * &u4), ring_mod);
        if mod_pos(&(Integer::from(&s2 * &s2) - 2), n) != 0 {
            return Err("Internal error: s^2 != 2 (mod n) in E_1 setup".to_string());
        }

        let inv8 = inv_mod(&Integer::from(8), ring_mod)
            .ok_or_else(|| "invert E1 denom 8 failed".to_string())?;
        let inv64 = inv_mod(&Integer::from(64), ring_mod)
            .ok_or_else(|| "invert E1 denom 64 failed".to_string())?;
        let inv81 = inv_mod(&Integer::from(81), ring_mod)
            .ok_or_else(|| "invert E1 denom 81 failed".to_string())?;
        let inv343 = inv_mod(&Integer::from(343), ring_mod)
            .ok_or_else(|| "invert E1 denom 343 failed".to_string())?;
        let inv4319 = inv_mod(&Integer::from(4319), ring_mod)
            .ok_or_else(|| "invert E1 denom 4319 failed".to_string())?;

        let a = mod_pos(&(Integer::from(65) * &inv8), ring_mod);
        let ed_d = mod_pos(&(Integer::from(S * S) * &inv81), ring_mod);
        let ed_y0 = mod_pos(&((Integer::from(2112) * &s2 - 2337) * &inv4319), ring_mod);
        let ed_x0 = mod_pos(&(&u4 * (Integer::from(222) - 360 * &s2) * &inv343), ring_mod);
        let x0_ring = mod_pos(&((Integer::from(40) + 33 * &s2) * &inv64), ring_mod);

        let x0_n = mod_pos(&x0_ring, n);
        for (val, label) in [
            (&ed_x0, "E1 ed_x0"),
            (&ed_y0, "E1 ed_y0"),
            (&x0_n, "E1 x0"),
            (&Integer::from(&x0_n - 1), "E1 x0-1"),
            (&Integer::from(&x0_n + 1), "E1 x0+1"),
        ] {
            if !check_unit(val, n, label, setup_result) {
                return Ok(None);
            }
        }

        let a_n = mod_pos(&a, n);
        let rhs = mod_pos(
            &Integer::from(&x0_n * &mod_pos(&(Integer::from(&x0_n * &x0_n) + Integer::from(&a_n * &x0_n) + 1), n)),
            n,
        );
        if !check_unit(&rhs, n, "E1 rhs", setup_result) {
            return Ok(None);
        }
        let b_checksum = sha256_prefix16(&rhs.to_string_radix(16));

        return Ok(Some(CurveE16 {
            curve_model: 1,
            curve_id,
            curve_param: 1,
            seed_x: x0_n,
            a,
            c: Integer::from(1),
            ed_d,
            ed_x0,
            ed_y0,
            b: rhs,
            b_checksum,
            x0: x0_ring,
            z0: Integer::from(1),
        }));
    }

    if idx == 0 {
        const R: u64 = 289;
        const S: u64 = 287;
        const A24_NUM: u64 = R * R; // 83521
        const A24_DEN: u64 = R * R - S * S; // 1152
        for (val, label) in [
            (R, "E16 r"),
            (S, "E16 s"),
            (A24_DEN, "E16 r^2-s^2"),
            (77, "E16 ed_x0 den 77"),
            (49, "E16 ed_y0 den 49"),
        ] {
            if !check_unit(&Integer::from(val), n, label, setup_result) {
                return Ok(None);
            }
        }
        let inv_den = inv_mod(&Integer::from(A24_DEN), ring_mod)
            .ok_or_else(|| "invert E16 Preset #1 denom failed".to_string())?;
        let inv_num = inv_mod(&Integer::from(A24_NUM), ring_mod)
            .ok_or_else(|| "invert E16 Preset #1 num failed".to_string())?;
        let inv77 =
            inv_mod(&Integer::from(77), ring_mod).ok_or_else(|| "invert 77 failed".to_string())?;
        let inv49 =
            inv_mod(&Integer::from(49), ring_mod).ok_or_else(|| "invert 49 failed".to_string())?;

        let a_num = 2 * (R * R + S * S);
        let a = mod_pos(&(Integer::from(a_num) * &inv_den), ring_mod);
        let ed_d = mod_pos(&(Integer::from(S * S) * &inv_num), ring_mod);
        let ed_x0 = mod_pos(&(Integer::from(85) * &inv77), ring_mod);
        let ed_y0 = mod_pos(&(Integer::from(51) * &inv49), ring_mod);

        let x0_ring = mod_pos(&Integer::from(-50), ring_mod);
        let x0_n = mod_pos(&x0_ring, n);
        if !check_unit(&x0_n, n, "E16 x0", setup_result) {
            return Ok(None);
        }
        if !check_unit(&Integer::from(&x0_n - 1), n, "E16 x0-1", setup_result) {
            return Ok(None);
        }
        if !check_unit(&Integer::from(&x0_n + 1), n, "E16 x0+1", setup_result) {
            return Ok(None);
        }

        let a_n = mod_pos(&a, n);
        let rhs = mod_pos(
            &Integer::from(&x0_n * &mod_pos(&(Integer::from(&x0_n * &x0_n) + Integer::from(&a_n * &x0_n) + 1), n)),
            n,
        );
        if !check_unit(&rhs, n, "E16 rhs", setup_result) {
            return Ok(None);
        }
        let b_checksum = sha256_prefix16(&rhs.to_string_radix(16));

        return Ok(Some(CurveE16 {
            curve_model: 16,
            curve_id,
            curve_param: 1,
            seed_x: x0_n,
            a,
            c: Integer::from(1),
            ed_d,
            ed_x0,
            ed_y0,
            b: rhs,
            b_checksum,
            x0: x0_ring,
            z0: Integer::from(1),
        }));
    }

    // Infinite rank-1 Edwards generator E_gen: Y^2 + 6XY + 16Y = X^3 + X^2 - 16X - 16, G = (-4, 8)
    let inv4_ring = inv_mod(&Integer::from(4), ring_mod)
        .ok_or_else(|| "invert 4 failed mod ring_mod".to_string())?;

    let egen_inv = |den: &Integer,
                    label: &str,
                    res: &mut FactorResult|
     -> Result<Result<Integer, bool>, String> {
        let d = mod_pos(den, ring_mod);
        if let Some(iv) = inv_mod(&d, ring_mod) {
            return Ok(Ok(iv));
        }
        if !check_unit(&d, n, label, res) {
            return Ok(Err(false)); // found factor or saturation mod n
        }
        // Known-factor clash only in M/n; skip to next k
        Ok(Err(true))
    };

    let egen_add = |p: &EgenPt,
                    q: &EgenPt,
                    res: &mut FactorResult|
     -> Result<Result<EgenPt, bool>, String> {
        if p.inf {
            return Ok(Ok(q.clone()));
        }
        if q.inf {
            return Ok(Ok(p.clone()));
        }
        let lam = if p.x == q.x {
            let den = mod_pos(&(Integer::from(&p.y + &q.y) + 6 * &p.x + 16), ring_mod);
            if den == 0 {
                return Ok(Ok(EgenPt {
                    inf: true,
                    x: Integer::from(0),
                    y: Integer::from(0),
                }));
            }
            let inv_d = match egen_inv(&den, "E_gen dbl den", res)? {
                Ok(v) => v,
                Err(clash) => return Ok(Err(clash)),
            };
            let num = mod_pos(
                &(Integer::from(3 * &p.x) * &p.x + 2 * &p.x - 16 - 6 * &p.y),
                ring_mod,
            );
            mod_pos(&(num * inv_d), ring_mod)
        } else {
            let den = mod_pos(&Integer::from(&q.x - &p.x), ring_mod);
            let inv_d = match egen_inv(&den, "E_gen add den", res)? {
                Ok(v) => v,
                Err(clash) => return Ok(Err(clash)),
            };
            let num = mod_pos(&Integer::from(&q.y - &p.y), ring_mod);
            mod_pos(&(num * inv_d), ring_mod)
        };
        let x3 = mod_pos(
            &(Integer::from(&lam * &lam) + 6 * &lam - 1 - &p.x - &q.x),
            ring_mod,
        );
        let y3 = mod_pos(
            &(-(Integer::from(&lam + 6)) * &x3 - (&p.y - Integer::from(&lam * &p.x)) - 16),
            ring_mod,
        );
        Ok(Ok(EgenPt {
            inf: false,
            x: x3,
            y: y3,
        }))
    };

    let mut k_cur = 3 + idx;
    for _ in 0..16 {
        let g_pt = EgenPt {
            inf: false,
            x: mod_pos(&Integer::from(-4), ring_mod),
            y: mod_pos(&Integer::from(8), ring_mod),
        };
        let mut acc = EgenPt {
            inf: true,
            x: Integer::from(0),
            y: Integer::from(0),
        };
        let mut cur = g_pt;
        let mut rem = k_cur;
        let mut clash_skip = false;
        while rem > 0 {
            if (rem & 1) != 0 {
                match egen_add(&acc, &cur, setup_result)? {
                    Ok(nxt) => acc = nxt,
                    Err(true) => {
                        clash_skip = true;
                        break;
                    }
                    Err(false) => return Ok(None),
                }
            }
            rem >>= 1;
            if rem > 0 {
                match egen_add(&cur, &cur, setup_result)? {
                    Ok(nxt) => cur = nxt,
                    Err(true) => {
                        clash_skip = true;
                        break;
                    }
                    Err(false) => return Ok(None),
                }
            }
        }
        if clash_skip || acc.inf {
            k_cur += 1;
            continue;
        }

        let inv_x2m16 = match egen_inv(&(Integer::from(&acc.x * &acc.x) - 16), "E_gen X^2-16", setup_result)? {
            Ok(v) => v,
            Err(true) => {
                k_cur += 1;
                continue;
            }
            Err(false) => return Ok(None),
        };
        let xv = mod_pos(&(Integer::from(-4 * &acc.y) * &inv_x2m16), ring_mod);
        let uv = mod_pos(&(Integer::from(1) + &xv), ring_mod);
        let wv = mod_pos(
            &((Integer::from(&Integer::from(&acc.x * &xv) * &xv) - 12 * &xv - 8) * &inv4_ring),
            ring_mod,
        );
        let u2 = mod_pos(&Integer::from(&uv * &uv), ring_mod);
        let u2p1 = mod_pos(&Integer::from(&u2 + 1), ring_mod);
        let rv = mod_pos(&Integer::from(&u2p1 * &u2p1), ring_mod);
        let sv = mod_pos(&(Integer::from(&u2 * &u2) - 6 * &u2 + 1), ring_mod);
        let r2 = mod_pos(&Integer::from(&rv * &rv), ring_mod);
        let s2 = mod_pos(&Integer::from(&sv * &sv), ring_mod);
        let r2ms2 = mod_pos(&Integer::from(&r2 - &s2), ring_mod);

        let inv_r = match egen_inv(&r2, "E16 r^2", setup_result)? {
            Ok(v) => v,
            Err(true) => {
                k_cur += 1;
                continue;
            }
            Err(false) => return Ok(None),
        };
        let inv_r2ms2 = match egen_inv(&r2ms2, "E16 r^2-s^2", setup_result)? {
            Ok(v) => v,
            Err(true) => {
                k_cur += 1;
                continue;
            }
            Err(false) => return Ok(None),
        };
        let inv_3u2m1 = match egen_inv(&(Integer::from(3 * &u2) - 1), "E16 3u^2-1", setup_result)? {
            Ok(v) => v,
            Err(true) => {
                k_cur += 1;
                continue;
            }
            Err(false) => return Ok(None),
        };
        let inv_w = match egen_inv(&wv, "E16 w", setup_result)? {
            Ok(v) => v,
            Err(true) => {
                k_cur += 1;
                continue;
            }
            Err(false) => return Ok(None),
        };

        let ed_d = mod_pos(&Integer::from(&s2 * &inv_r), ring_mod);
        let ed_x0 = mod_pos(&Integer::from(&u2p1 * &inv_3u2m1), ring_mod);
        let ed_y0 = mod_pos(&Integer::from(&u2p1 * &inv_w), ring_mod);

        let inv_1my0 = match egen_inv(&(Integer::from(1) - &ed_y0), "E16 1-Y0", setup_result)? {
            Ok(v) => v,
            Err(true) => {
                k_cur += 1;
                continue;
            }
            Err(false) => return Ok(None),
        };
        let x0_ring = mod_pos(&((Integer::from(1) + &ed_y0) * &inv_1my0), ring_mod);
        let x0_n = mod_pos(&x0_ring, n);
        if !check_unit(&x0_n, n, "E16 x0", setup_result) {
            return Ok(None);
        }
        if !check_unit(&Integer::from(&x0_n - 1), n, "E16 x0-1", setup_result) {
            return Ok(None);
        }
        if !check_unit(&Integer::from(&x0_n + 1), n, "E16 x0+1", setup_result) {
            return Ok(None);
        }

        let a = mod_pos(&(2 * Integer::from(&r2 + &s2) * &inv_r2ms2), ring_mod);
        let a_n = mod_pos(&a, n);
        let rhs = mod_pos(
            &Integer::from(&x0_n * &mod_pos(&(Integer::from(&x0_n * &x0_n) + Integer::from(&a_n * &x0_n) + 1), n)),
            n,
        );
        if !check_unit(&rhs, n, "E16 rhs", setup_result) {
            return Ok(None);
        }
        let b_checksum = sha256_prefix16(&rhs.to_string_radix(16));

        return Ok(Some(CurveE16 {
            curve_model: 16,
            curve_id,
            curve_param: k_cur - 2,
            seed_x: x0_n,
            a,
            c: Integer::from(1),
            ed_d,
            ed_x0,
            ed_y0,
            b: rhs,
            b_checksum,
            x0: x0_ring,
            z0: Integer::from(1),
        }));
    }

    Err("Failed to construct E16 curve from E_gen after 16 attempts".to_string())
}

/// Constructs an `E_{16,Mers}` (Z/2Z x Z/8Z torsion) curve mod `ring_mod` with setup factor checks mod `n`.
pub fn build_e16_curve(
    target: &TargetSpec,
    curve_id: u64,
    curve_param: u64,
    ring_mod: &Integer,
    setup_result: &mut FactorResult,
) -> Result<Option<CurveE16>, String> {
    build_curve(target, 16, curve_id, curve_param, ring_mod, setup_result)
}
