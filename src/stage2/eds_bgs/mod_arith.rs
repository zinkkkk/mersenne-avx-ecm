//! Packed Mersenne `M_p = 2^p - 1` modular arithmetic, batch inversion, and
//! Short-Weierstrass handoff + reduced division polynomial oracle `psi_single`.

use crate::config::{FactorResult, Point, TargetSpec, gcd_val, mod_pos, verify_proper_divisor};
use crate::curve_e16::CurveE16;
use crate::stage2::eds_bgs::flint_ffi::{
    _flint_mpn_mul_n, _flint_mpn_sqr, ensure_flint_thread_cleanup, flint_mpz_gcd, flint_mpz_invert,
};
use rug::Integer;
use rug::integer::Order;

/// Parameters for fixed-limb arithmetic modulo `M_p = 2^p - 1`.
#[derive(Debug, Clone)]
pub struct MpSpec {
    pub p: usize,
    pub limbs: usize,
    pub word_shift: usize,
    pub bit_shift: u32,
    pub top_bits: u32,
    pub top_mask: u64,
    pub m_full: Integer,
}

impl MpSpec {
    pub fn new(p: usize) -> Self {
        assert!(p >= 2, "Mersenne exponent p must be >= 2");
        let limbs = p.div_ceil(64);
        let word_shift = p / 64;
        let bit_shift = (p % 64) as u32;
        let top_bits = if bit_shift == 0 { 64 } else { bit_shift };
        let top_mask = if top_bits == 64 {
            u64::MAX
        } else {
            (1u64 << top_bits) - 1
        };
        let m_full = (Integer::from(1) << p as u32) - 1;
        Self {
            p,
            limbs,
            word_shift,
            bit_shift,
            top_bits,
            top_mask,
            m_full,
        }
    }

    #[inline]
    pub fn packed_bytes(&self) -> usize {
        self.limbs * 8
    }

    #[inline]
    pub fn zero(&self) -> Vec<u64> {
        vec![0_u64; self.limbs]
    }

    #[inline]
    pub fn one(&self) -> Vec<u64> {
        let mut v = vec![0_u64; self.limbs];
        v[0] = 1;
        v
    }

    pub fn from_u64(&self, x: u64) -> Vec<u64> {
        let mut v = vec![0_u64; self.limbs];
        v[0] = x;
        if self.limbs == 1 {
            self.fold_single_limb(&mut v);
        }
        v
    }

    #[inline]
    fn fold_single_limb(&self, v: &mut [u64]) {
        debug_assert_eq!(self.limbs, 1);
        if self.top_bits < 64 {
            let mut x = v[0];
            while x > self.top_mask {
                x = (x & self.top_mask) + (x >> self.top_bits);
            }
            v[0] = if x == self.top_mask { 0 } else { x };
        } else if v[0] == u64::MAX {
            v[0] = 0;
        }
    }

    /// Convert an arbitrary `Integer` modulo `M_p` into canonical `[u64; limbs]` in `[0, M_p)`.
    pub fn from_integer(&self, x: &Integer) -> Vec<u64> {
        let mut out = vec![0_u64; self.limbs];
        self.write_integer(x, &mut out);
        out
    }

    pub fn write_integer(&self, x: &Integer, out: &mut [u64]) {
        debug_assert_eq!(out.len(), self.limbs);
        let r = mod_pos(x, &self.m_full);
        out.fill(0);
        if r != 0 {
            let digits = r.to_digits::<u64>(Order::Lsf);
            let n = digits.len().min(self.limbs);
            out[..n].copy_from_slice(&digits[..n]);
            self.canonicalize_in_place(out);
        }
    }

    pub fn to_integer(&self, src: &[u64]) -> Integer {
        debug_assert_eq!(src.len(), self.limbs);
        let mut int = Integer::new();
        int.assign_digits(src, Order::Lsf);
        int
    }

    #[inline]
    pub fn is_zero(&self, a: &[u64]) -> bool {
        debug_assert_eq!(a.len(), self.limbs);
        let mut acc = 0u64;
        for &x in a {
            acc |= x;
        }
        acc == 0
    }

    /// Branchless canonical reduction assuming `a` is already `< 2^p`.
    /// Maps `M_p = 2^p - 1 -> 0`.
    #[inline]
    pub fn canonicalize_in_place(&self, out: &mut [u64]) {
        let w = self.limbs;
        let mut all_ones = if w == 1 {
            out[0] | !self.top_mask
        } else {
            let mut m = out[0];
            for &x in &out[1..w - 1] {
                m &= x;
            }
            m & (out[w - 1] | !self.top_mask)
        };
        let is_mp = (all_ones == u64::MAX) as u64;
        let keep = is_mp.wrapping_sub(1);
        for x in out.iter_mut() {
            *x &= keep;
        }
        let _ = &mut all_ones;
    }

    /// Fold `out[0..w]` plus incoming `carry_out` (at bit `64*w`) modulo `2^p - 1` cleanly.
    #[inline]
    fn fold_limbs_carry(&self, out: &mut [u64], carry_out: u64) {
        self.fold_limbs_carry_u128(out, carry_out as u128);
    }

    #[inline]
    fn fold_limbs_carry_u128(&self, out: &mut [u64], carry_out: u128) {
        let w = self.limbs;
        let mut overflow: u128 = if self.top_bits == 64 {
            carry_out
        } else {
            (carry_out << (64 - self.top_bits)) | ((out[w - 1] >> self.top_bits) as u128)
        };
        out[w - 1] &= self.top_mask;
        // Loop until no bits remain >= p (handles arbitrary small p and 64-bit carry_out in mul_u64_mod).
        while overflow != 0 {
            let mut c = overflow;
            for x in out.iter_mut() {
                let s = (*x as u128) + c;
                *x = s as u64;
                c = s >> 64;
            }
            overflow = if self.top_bits == 64 {
                c
            } else {
                (c << (64 - self.top_bits)) | ((out[w - 1] >> self.top_bits) as u128)
            };
            out[w - 1] &= self.top_mask;
        }
        self.canonicalize_in_place(out);
    }

    /// `out = (a + b) mod M_p`. `out` may alias `a` or `b`.
    #[inline]
    pub fn add_mod(&self, a: &[u64], b: &[u64], out: &mut [u64]) {
        let w = self.limbs;
        debug_assert_eq!(a.len(), w);
        debug_assert_eq!(b.len(), w);
        debug_assert_eq!(out.len(), w);
        let mut c = 0u128;
        for i in 0..w {
            let s = (a[i] as u128) + (b[i] as u128) + c;
            out[i] = s as u64;
            c = s >> 64;
        }
        self.fold_limbs_carry(out, c as u64);
    }

    /// `out = (a - b) mod M_p = a + (M_p - b) mod M_p`. `out` may alias `a` or `b`.
    #[inline]
    pub fn sub_mod(&self, a: &[u64], b: &[u64], out: &mut [u64]) {
        let w = self.limbs;
        debug_assert_eq!(a.len(), w);
        debug_assert_eq!(b.len(), w);
        debug_assert_eq!(out.len(), w);
        let mut c = 0u128;
        for i in 0..w - 1 {
            let neg_b = !b[i];
            let s = (a[i] as u128) + (neg_b as u128) + c;
            out[i] = s as u64;
            c = s >> 64;
        }
        let neg_b_top = self.top_mask ^ (b[w - 1] & self.top_mask);
        let s = (a[w - 1] as u128) + (neg_b_top as u128) + c;
        out[w - 1] = s as u64;
        c = s >> 64;
        self.fold_limbs_carry(out, c as u64);
    }

    /// `out = (-a) mod M_p`.
    #[inline]
    pub fn neg_mod(&self, a: &[u64], out: &mut [u64]) {
        let w = self.limbs;
        for i in 0..w - 1 {
            out[i] = !a[i];
        }
        out[w - 1] = self.top_mask ^ (a[w - 1] & self.top_mask);
        self.canonicalize_in_place(out);
    }

    /// `out = (a * b) mod M_p` using caller-provided `prod` buffer of length `>= 2 * self.limbs`.
    /// `out` may alias `a` or `b` because accumulation goes into `prod`.
    #[inline]
    pub fn mul_mod_scratch(&self, a: &[u64], b: &[u64], out: &mut [u64], prod: &mut [u64]) {
        let w = self.limbs;
        debug_assert_eq!(a.len(), w);
        debug_assert_eq!(b.len(), w);
        debug_assert_eq!(out.len(), w);
        debug_assert!(prod.len() >= 2 * w);
        let prod = &mut prod[..2 * w];

        if w == 1 {
            let wide = (a[0] as u128) * (b[0] as u128);
            if self.bit_shift == 0 {
                // p == 64
                let lo = wide as u64;
                let hi = (wide >> 64) as u64;
                let (mut sum, c) = lo.overflowing_add(hi);
                if c {
                    sum = sum.wrapping_add(1);
                }
                out[0] = if sum == u64::MAX { 0 } else { sum };
            } else {
                let lo = (wide as u64) & self.top_mask;
                let hi = (wide >> self.bit_shift) as u64;
                let mut sum = lo + hi;
                sum = (sum & self.top_mask) + (sum >> self.top_bits);
                out[0] = if sum == self.top_mask { 0 } else { sum };
            }
            return;
        }

        if w >= 6 {
            ensure_flint_thread_cleanup();
            unsafe {
                if std::ptr::eq(a.as_ptr(), b.as_ptr()) {
                    _flint_mpn_sqr(prod.as_mut_ptr(), a.as_ptr(), w as isize);
                } else {
                    _flint_mpn_mul_n(prod.as_mut_ptr(), a.as_ptr(), b.as_ptr(), w as isize);
                }
            }
            return self.fold_wide_2w(prod, out);
        }

        prod.fill(0);
        for (i, &ai) in a.iter().enumerate() {
            if ai == 0 {
                continue;
            }
            let ai128 = ai as u128;
            let mut carry = 0u128;
            for (j, &bj) in b.iter().enumerate() {
                let cur = (prod[i + j] as u128) + ai128 * (bj as u128) + carry;
                prod[i + j] = cur as u64;
                carry = cur >> 64;
            }
            prod[i + w] = (prod[i + w] as u128 + carry) as u64;
        }
        self.fold_wide_2w(prod, out);
    }

    /// Fold an arbitrary `2*w`-limb integer `< 2^(64*2*w)` modulo `2^p - 1`.
    #[inline]
    pub fn fold_wide_2w(&self, wide: &[u64], out: &mut [u64]) {
        let w = self.limbs;
        debug_assert!(wide.len() >= 2 * w);
        debug_assert_eq!(out.len(), w);

        let ws = self.word_shift;
        let bs = self.bit_shift;

        out.copy_from_slice(&wide[..w]);
        out[w - 1] &= self.top_mask;

        let mut c = 0u128;
        if bs == 0 {
            for i in 0..w {
                let s = (out[i] as u128) + (wide[ws + i] as u128) + c;
                out[i] = s as u64;
                c = s >> 64;
            }
        } else {
            let rbs = 64 - bs;
            let limit = 2 * w;
            for (i, dst) in out.iter_mut().enumerate() {
                let lo_idx = ws + i;
                let lo_part = if lo_idx < limit { wide[lo_idx] >> bs } else { 0 };
                let hi_idx = lo_idx + 1;
                let hi_part = if hi_idx < limit { wide[hi_idx] << rbs } else { 0 };
                let hi_word = lo_part | hi_part;
                let s = (*dst as u128) + (hi_word as u128) + c;
                *dst = s as u64;
                c = s >> 64;
            }
            // Any bits in wide[2*w - 1] at bit offset >= 64*w + p fold at weight 2^(64*w) mod (2^p - 1).
            c += (wide[2 * w - 1] >> bs) as u128;
        }
        self.fold_limbs_carry_u128(out, c);
    }

    #[inline]
    pub fn mul_mod(&self, a: &[u64], b: &[u64], out: &mut [u64]) {
        let mut prod = vec![0_u64; 2 * self.limbs];
        self.mul_mod_scratch(a, b, out, &mut prod);
    }

    #[inline]
    pub fn mul_mod_alloc(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = vec![0_u64; self.limbs];
        self.mul_mod(a, b, &mut out);
        out
    }

    #[inline]
    pub fn sqr_mod_scratch(&self, a: &[u64], out: &mut [u64], prod: &mut [u64]) {
        let w = self.limbs;
        if w >= 6 {
            debug_assert_eq!(a.len(), w);
            debug_assert_eq!(out.len(), w);
            debug_assert!(prod.len() >= 2 * w);
            ensure_flint_thread_cleanup();
            unsafe {
                _flint_mpn_sqr(prod.as_mut_ptr(), a.as_ptr(), w as isize);
            }
            self.fold_wide_2w(&prod[..2 * w], out);
        } else {
            self.mul_mod_scratch(a, a, out, prod);
        }
    }

    /// Multiply `a` by small `k` in `[0, 2^64)` modulo `M_p`.
    #[inline]
    pub fn mul_u64_mod(&self, a: &[u64], k: u64, out: &mut [u64]) {
        let w = self.limbs;
        let k128 = k as u128;
        let mut c = 0u128;
        for i in 0..w {
            let s = (a[i] as u128) * k128 + c;
            out[i] = s as u64;
            c = s >> 64;
        }
        self.fold_limbs_carry(out, c as u64);
    }

    pub fn pow_u64_mod(&self, base: &[u64], mut exp: u64) -> Vec<u64> {
        let w = self.limbs;
        let mut res = self.one();
        let mut cur = base.to_vec();
        let mut tmp = vec![0_u64; w];
        let mut prod = vec![0_u64; 2 * w];
        while exp > 0 {
            if (exp & 1) != 0 {
                self.mul_mod_scratch(&res, &cur, &mut tmp, &mut prod);
                res.copy_from_slice(&tmp);
            }
            exp >>= 1;
            if exp > 0 {
                self.mul_mod_scratch(&cur, &cur, &mut tmp, &mut prod);
                cur.copy_from_slice(&tmp);
            }
        }
        res
    }

    pub fn pow_i128_mod(&self, base: &[u64], inv_base: &[u64], exp: i128) -> Vec<u64> {
        let (b, e) = if exp >= 0 {
            (base, exp as u128)
        } else {
            (inv_base, exp.unsigned_abs())
        };
        let w = self.limbs;
        let mut res = self.one();
        let mut cur = b.to_vec();
        let mut tmp = vec![0_u64; w];
        let mut prod = vec![0_u64; 2 * w];
        let mut rem = e;
        while rem > 0 {
            if (rem & 1) != 0 {
                self.mul_mod_scratch(&res, &cur, &mut tmp, &mut prod);
                res.copy_from_slice(&tmp);
            }
            rem >>= 1;
            if rem > 0 {
                self.mul_mod_scratch(&cur, &cur, &mut tmp, &mut prod);
                cur.copy_from_slice(&tmp);
            }
        }
        res
    }

    /// Invert `a` modulo `M_p` using FLINT 3.7's FFT half-GCD (`flint_mpz_invert`),
    /// or return `Err(gcd(a, M_p))`.
    pub fn invert_or_gcd(&self, a: &[u64]) -> Result<Vec<u64>, Integer> {
        let a_int = self.to_integer(a);
        if a_int == 0 {
            return Err(self.m_full.clone());
        }
        let mut inv = Integer::new();
        let ok = unsafe {
            flint_mpz_invert(
                inv.as_raw_mut(),
                a_int.as_raw(),
                self.m_full.as_raw(),
            )
        };
        if ok != 0 {
            Ok(self.from_integer(&inv))
        } else {
            let mut g = Integer::new();
            unsafe {
                flint_mpz_gcd(
                    g.as_raw_mut(),
                    a_int.as_raw(),
                    self.m_full.as_raw(),
                );
            }
            Err(g)
        }
    }

    /// Invert `a` modulo `M_p` fast, falling back to `target_n` (`N | M_p`) when `a`
    /// shares a known factor with `M_p / N` so known factors never stall Stage 2.
    pub fn invert_for_target(&self, a: &[u64], target_n: &Integer) -> InversionOutcome {
        if let Ok(inv) = self.invert_or_gcd(a) {
            return InversionOutcome::Inverted(inv);
        }
        let a_int = self.to_integer(a);
        if target_n == &self.m_full {
            let g = flint_gcd_pair(&a_int, target_n);
            if verify_proper_divisor(&g, target_n) {
                return InversionOutcome::ProperFactor(g);
            }
            return InversionOutcome::Saturated;
        }
        let a_mod_n = mod_pos(&a_int, target_n);
        if a_mod_n == 0 {
            return InversionOutcome::Saturated;
        }
        let mut inv_n = Integer::new();
        let ok = unsafe {
            flint_mpz_invert(
                inv_n.as_raw_mut(),
                a_mod_n.as_raw(),
                target_n.as_raw(),
            )
        };
        if ok != 0 {
            InversionOutcome::Inverted(self.from_integer(&inv_n))
        } else {
            let g = flint_gcd_pair(&a_mod_n, target_n);
            if verify_proper_divisor(&g, target_n) {
                InversionOutcome::ProperFactor(g)
            } else {
                InversionOutcome::Saturated
            }
        }
    }

    /// Invert `a` target-aware, mapping `ProperFactor` / `Saturated` into `FactorResult`.
    pub fn invert_for_target_res(
        &self,
        a: &[u64],
        target_n: &Integer,
        label: &str,
        attr: &str,
    ) -> Result<Vec<u64>, FactorResult> {
        match self.invert_for_target(a, target_n) {
            InversionOutcome::Inverted(v) => Ok(v),
            InversionOutcome::ProperFactor(g) => Err(make_gcd_result(&g, target_n, label, attr)),
            InversionOutcome::Saturated => Err(make_gcd_result(target_n, target_n, label, attr)),
        }
    }

    /// Montgomery batch inversion returning `alpha / inputs[i]` modulo `target_n`
    /// packed in `[0, M_p)` for all `i in 0..count`.
    #[allow(clippy::too_many_arguments)]
    pub fn alpha_seeded_batch_inv_for_n(
        &self,
        inputs: &[u64],
        count: usize,
        alpha: &[u64],
        invs_out: &mut [u64],
        pref: &mut [u64],
        prod_scratch: &mut [u64],
        target_n: &Integer,
    ) -> Result<(), Integer> {
        if count == 0 {
            return Ok(());
        }
        let w = self.limbs;
        debug_assert_eq!(inputs.len(), count * w);
        debug_assert_eq!(invs_out.len(), count * w);
        debug_assert!(pref.len() >= count * w);

        pref[..w].copy_from_slice(&inputs[..w]);
        for i in 1..count {
            let (left, right) = pref.split_at_mut(i * w);
            let prev = &left[(i - 1) * w..i * w];
            self.mul_mod_scratch(prev, &inputs[i * w..(i + 1) * w], &mut right[..w], prod_scratch);
        }

        let inv_tot = match self.invert_for_target(&pref[(count - 1) * w..count * w], target_n) {
            InversionOutcome::Inverted(v) => v,
            InversionOutcome::ProperFactor(g) => return Err(g),
            InversionOutcome::Saturated => return Err(target_n.clone()),
        };
        let mut acc = vec![0_u64; w];
        let mut next_acc = vec![0_u64; w];
        self.mul_mod_scratch(&inv_tot, alpha, &mut acc, prod_scratch);

        for i in (1..count).rev() {
            self.mul_mod_scratch(
                &acc,
                &pref[(i - 1) * w..i * w],
                &mut invs_out[i * w..(i + 1) * w],
                prod_scratch,
            );
            self.mul_mod_scratch(&acc, &inputs[i * w..(i + 1) * w], &mut next_acc, prod_scratch);
            acc.copy_from_slice(&next_acc);
        }
        invs_out[..w].copy_from_slice(&acc);
        Ok(())
    }

    /// Target-aware batch inversion that isolates proper factors before declaring saturation.
    #[allow(clippy::too_many_arguments)]
    pub fn alpha_seeded_batch_inv_target(
        &self,
        inputs: &[u64],
        count: usize,
        alpha: &[u64],
        invs_out: &mut [u64],
        pref: &mut [u64],
        prod_scratch: &mut [u64],
        target: &TargetSpec,
        label: &str,
        attr: &str,
    ) -> Result<(), FactorResult> {
        if let Err(g) = self.alpha_seeded_batch_inv_for_n(
            inputs,
            count,
            alpha,
            invs_out,
            pref,
            prod_scratch,
            &target.n,
        ) {
            if verify_proper_divisor(&g, &target.n) {
                return Err(make_gcd_result(&g, &target.n, label, attr));
            }
            return Err(recover_batch_factor(self, target, inputs, count, label, attr));
        }
        Ok(())
    }

    /// Montgomery batch inversion returning `alpha / inputs[i] mod M_p` for all `i in 0..count`.
    /// `inputs` and `invs_out` are flattened `[count * limbs]`.
    /// `pref` is scratch of length `>= count * limbs`.
    pub fn alpha_seeded_batch_inv(
        &self,
        inputs: &[u64],
        count: usize,
        alpha: &[u64],
        invs_out: &mut [u64],
        pref: &mut [u64],
        prod_scratch: &mut [u64],
    ) -> Result<(), Integer> {
        self.alpha_seeded_batch_inv_for_n(
            inputs,
            count,
            alpha,
            invs_out,
            pref,
            prod_scratch,
            &self.m_full,
        )
    }
}

/// Target-aware modular inversion result for packed Mersenne arithmetic modulo cofactor `N | M_p`.
#[derive(Debug, Clone)]
pub enum InversionOutcome {
    Inverted(Vec<u64>),
    ProperFactor(Integer),
    Saturated,
}

#[inline]
fn flint_gcd_pair(a: &Integer, b: &Integer) -> Integer {
    let mut g = Integer::new();
    unsafe {
        flint_mpz_gcd(g.as_raw_mut(), a.as_raw(), b.as_raw());
    }
    g
}

/// Validate target invariants required by EDS-BGS Stage 2 (`N > 1` and `N | M_p`).
pub fn validate_eds_target(spec: &MpSpec, target: &TargetSpec) -> Result<(), String> {
    if target.n <= 1 {
        return Err(format!("Invalid EDS target cofactor N={} (must be > 1)", target.n));
    }
    if !spec.m_full.is_divisible(&target.n) {
        return Err(format!(
            "Invalid EDS target: cofactor N does not divide M_{}",
            spec.p
        ));
    }
    Ok(())
}

/// Invert an arbitrary `Integer` modulo `target_n` (`N | M_p`) returning canonical representative in `[0, M_p)`.
fn invert_integer_for_target(
    val: &Integer,
    m_p: &Integer,
    target_n: &Integer,
    label: &str,
    attr: &str,
) -> Result<Integer, FactorResult> {
    let v_m = mod_pos(val, m_p);
    if v_m != 0 {
        let mut inv = Integer::new();
        let ok = unsafe { flint_mpz_invert(inv.as_raw_mut(), v_m.as_raw(), m_p.as_raw()) };
        if ok != 0 {
            return Ok(mod_pos(&inv, m_p));
        }
    }
    let v_n = mod_pos(val, target_n);
    if v_n == 0 {
        return Err(make_gcd_result(target_n, target_n, label, attr));
    }
    let mut inv_n = Integer::new();
    let ok = unsafe { flint_mpz_invert(inv_n.as_raw_mut(), v_n.as_raw(), target_n.as_raw()) };
    if ok != 0 {
        Ok(mod_pos(&inv_n, m_p))
    } else {
        let g = flint_gcd_pair(&v_n, target_n);
        Err(make_gcd_result(&g, target_n, label, attr))
    }
}

/// Short-Weierstrass curve state `Y^2 = X^3 + a_w X + b_w mod M_p` prepared for EDS-BGS.
///
/// Uses reduced division polynomials `hat_psi_k = psi_k / (2 Y_W)^[k even]` so `Y_W` itself
/// is never needed — only `s4 = 4 * Y_W^2 mod M_p`.
#[derive(Debug, Clone)]
pub struct EdsCurveState {
    pub xw: Vec<u64>,
    pub yw2: Vec<u64>,
    pub s4: Vec<u64>,
    pub s4_sq: Vec<u64>,
    pub aw: Vec<u64>,
    pub bw: Vec<u64>,
    pub hat_psi3: Vec<u64>,
    pub hat_psi4: Vec<u64>,
    /// Optional explicit affine `2 * yw mod M_p` when known (for tests against direct `psi_single`).
    pub two_yw_opt: Option<Vec<u64>>,
}

impl EdsCurveState {
    /// Convert Montgomery `(x_M : z_M)` on `y^2 = x^3 + A_M x^2 + x` (`B_M = 1`) from Stage 1
    /// into Short Weierstrass `(X_W, Y_W^2, a_W, b_W)` mod `M_p`.
    pub fn from_stage1(
        spec: &MpSpec,
        target: &TargetSpec,
        curve: &CurveE16,
        q_in: &Point,
    ) -> Result<Self, FactorResult> {
        let m_p = &spec.m_full;
        let inv_qz = invert_integer_for_target(&q_in.z, m_p, &target.n, "Stage 2 input Z", "stage2-q")?;
        let x_m = mod_pos(&Integer::from(&q_in.x * &inv_qz), m_p);
        let a_m = mod_pos(&curve.a, m_p);

        // inv3 = 3^-1 modulo target.n (represented in [0, M_p)).
        let inv3 = invert_integer_for_target(&Integer::from(3), m_p, &target.n, "3^-1 mod N", "stage2-setup")?;
        let inv9 = mod_pos(&Integer::from(&inv3 * &inv3), m_p);
        let inv27 = mod_pos(&Integer::from(&inv9 * &inv3), m_p);

        // B_M = 1:
        //   X_W = x_M + A_M / 3
        //   a_W = (3 - A_M^2) / 3
        //   b_W = (2 A_M^3 - 9 A_M) / 27
        //   Y_W^2 = x_M^3 + A_M * x_M^2 + x_M
        let x_w = mod_pos(&(&x_m + Integer::from(&a_m * &inv3)), m_p);
        let a_m2 = mod_pos(&Integer::from(&a_m * &a_m), m_p);
        let a_w = mod_pos(&(Integer::from(&(Integer::from(3) + m_p - &a_m2) * &inv3)), m_p);
        let a_m3 = mod_pos(&Integer::from(&a_m2 * &a_m), m_p);
        let b_num = Integer::from(2 * &a_m3) + (9 * Integer::from(m_p - &a_m));
        let b_w = mod_pos(&Integer::from(&b_num * &inv27), m_p);

        let x_m2 = mod_pos(&Integer::from(&x_m * &x_m), m_p);
        let x_m3 = mod_pos(&Integer::from(&x_m2 * &x_m), m_p);
        let ax2 = mod_pos(&Integer::from(&a_m * &x_m2), m_p);
        let y_w2 = mod_pos(&(x_m3 + ax2 + &x_m), m_p);

        // Early check that (4 Y_W^2) and Weierstrass discriminant (4 a_W^3 + 27 b_W^2) are invertible mod N.
        let s4_int = mod_pos(&Integer::from(4 * &y_w2), m_p);
        let g4 = gcd_val(&mod_pos(&s4_int, &target.n), &target.n);
        if g4 != 1 {
            return Err(make_gcd_result(&g4, &target.n, "4 Y_W^2", "stage2-2torsion"));
        }
        let aw2 = mod_pos(&Integer::from(&a_w * &a_w), m_p);
        let aw3 = mod_pos(&Integer::from(&aw2 * &a_w), m_p);
        let bw2 = mod_pos(&Integer::from(&b_w * &b_w), m_p);
        let disc = mod_pos(&(Integer::from(4 * &aw3) + Integer::from(27 * &bw2)), &target.n);
        let g_disc = gcd_val(&disc, &target.n);
        if g_disc != 1 {
            return Err(make_gcd_result(&g_disc, &target.n, "Weierstrass discriminant", "stage2-discriminant"));
        }

        Ok(Self::from_weierstrass_parts(spec, &x_w, &y_w2, &a_w, &b_w, None))
    }

    pub fn from_weierstrass_parts(
        spec: &MpSpec,
        x_w: &Integer,
        y_w2: &Integer,
        a_w: &Integer,
        b_w: &Integer,
        y_w_opt: Option<&Integer>,
    ) -> Self {
        let m_p = &spec.m_full;
        let xw = spec.from_integer(x_w);
        let yw2 = spec.from_integer(y_w2);
        let aw = spec.from_integer(a_w);
        let bw = spec.from_integer(b_w);

        let x2 = mod_pos(&Integer::from(x_w * x_w), m_p);
        let x3 = mod_pos(&Integer::from(&x2 * x_w), m_p);
        let x4 = mod_pos(&Integer::from(&x2 * &x2), m_p);
        let x6 = mod_pos(&Integer::from(&x4 * &x2), m_p);
        let a2 = mod_pos(&Integer::from(a_w * a_w), m_p);
        let a3 = mod_pos(&Integer::from(&a2 * a_w), m_p);
        let b2 = mod_pos(&Integer::from(b_w * b_w), m_p);
        let ab = mod_pos(&Integer::from(a_w * b_w), m_p);

        // hat_psi3 = 3 x^4 + 6 a x^2 + 12 b x - a^2
        let ax2 = mod_pos(&Integer::from(a_w * &x2), m_p);
        let bx = mod_pos(&Integer::from(b_w * x_w), m_p);
        let p3 = mod_pos(
            &(Integer::from(3 * &x4) + Integer::from(6 * &ax2) + Integer::from(12 * &bx) + m_p - &a2),
            m_p,
        );
        // hat_psi4 = 2 * (x^6 + 5 a x^4 + 20 b x^3 - 5 a^2 x^2 - 4 a b x - 8 b^2 - a^3)
        let ax4 = mod_pos(&Integer::from(a_w * &x4), m_p);
        let bx3 = mod_pos(&Integer::from(b_w * &x3), m_p);
        let a2x2 = mod_pos(&Integer::from(&a2 * &x2), m_p);
        let abx = mod_pos(&Integer::from(&ab * x_w), m_p);
        let inner4 = mod_pos(
            &(&x6
                + Integer::from(5 * &ax4)
                + Integer::from(20 * &bx3)
                + (m_p - mod_pos(&Integer::from(5 * &a2x2), m_p))
                + (m_p - mod_pos(&Integer::from(4 * &abx), m_p))
                + (m_p - mod_pos(&Integer::from(8 * &b2), m_p))
                + Integer::from(m_p - &a3)),
            m_p,
        );
        let p4 = mod_pos(&Integer::from(2 * &inner4), m_p);

        let s4_int = mod_pos(&Integer::from(4 * y_w2), m_p);
        let s4_sq_int = mod_pos(&Integer::from(&s4_int * &s4_int), m_p);

        Self {
            xw,
            yw2,
            s4: spec.from_integer(&s4_int),
            s4_sq: spec.from_integer(&s4_sq_int),
            aw,
            bw,
            hat_psi3: spec.from_integer(&p3),
            hat_psi4: spec.from_integer(&p4),
            two_yw_opt: y_w_opt.map(|y| spec.from_integer(&mod_pos(&Integer::from(2 * y), m_p))),
        }
    }

    /// Evaluate reduced division polynomial `hat_psi_k` (`k` signed `i128`) in `O(log |k|)` steps.
    pub fn hat_psi_single(&self, spec: &MpSpec, k: i128) -> Vec<u64> {
        if k == 0 {
            return spec.zero();
        }
        let mut prod = vec![0_u64; 2 * spec.limbs];
        let mut cache: std::collections::HashMap<i128, Vec<u64>> =
            std::collections::HashMap::with_capacity(256);
        self.hat_psi_memo(spec, k, &mut cache, &mut prod)
    }

    /// Evaluate `hat_psi_k` reusing a caller-owned memoization cache across related calls.
    pub fn hat_psi_cached(
        &self,
        spec: &MpSpec,
        k: i128,
        cache: &mut std::collections::HashMap<i128, Vec<u64>>,
        prod: &mut [u64],
    ) -> Vec<u64> {
        self.hat_psi_memo(spec, k, cache, prod)
    }

    fn hat_psi_memo(
        &self,
        spec: &MpSpec,
        n: i128,
        cache: &mut std::collections::HashMap<i128, Vec<u64>>,
        prod: &mut [u64],
    ) -> Vec<u64> {
        if n == 0 {
            return spec.zero();
        }
        if n < 0 {
            let mut u_cache: std::collections::HashMap<u128, Vec<u64>> =
                std::collections::HashMap::with_capacity(256);
            let v = self.hat_psi_memo_pos(spec, n.unsigned_abs(), &mut u_cache, prod);
            let mut neg = spec.zero();
            spec.neg_mod(&v, &mut neg);
            return neg;
        }
        if n <= 4 {
            return match n {
                1 | 2 => spec.one(),
                3 => self.hat_psi3.clone(),
                4 => self.hat_psi4.clone(),
                _ => unreachable!(),
            };
        }
        if let Some(v) = cache.get(&n) {
            return v.clone();
        }
        let w = spec.limbs;
        let m = n / 2;
        let mut out = vec![0_u64; w];
        if (n & 1) == 1 {
            // hat_psi_{2m+1}:
            //   if m even: s4_sq * v(m+2) * v(m)^3 - v(m-1) * v(m+1)^3
            //   if m odd:  v(m+2) * v(m)^3 - s4_sq * v(m-1) * v(m+1)^3
            let vm2 = self.hat_psi_memo(spec, m + 2, cache, prod);
            let vm = self.hat_psi_memo(spec, m, cache, prod);
            let vmm1 = self.hat_psi_memo(spec, m - 1, cache, prod);
            let vmp1 = self.hat_psi_memo(spec, m + 1, cache, prod);

            let mut vm_sq = vec![0_u64; w];
            let mut vm_3 = vec![0_u64; w];
            let mut lhs = vec![0_u64; w];
            spec.mul_mod_scratch(&vm, &vm, &mut vm_sq, prod);
            spec.mul_mod_scratch(&vm_sq, &vm, &mut vm_3, prod);
            spec.mul_mod_scratch(&vm2, &vm_3, &mut lhs, prod);

            let mut vp1_sq = vec![0_u64; w];
            let mut vp1_3 = vec![0_u64; w];
            let mut rhs = vec![0_u64; w];
            spec.mul_mod_scratch(&vmp1, &vmp1, &mut vp1_sq, prod);
            spec.mul_mod_scratch(&vp1_sq, &vmp1, &mut vp1_3, prod);
            spec.mul_mod_scratch(&vmm1, &vp1_3, &mut rhs, prod);

            let mut scaled = vec![0_u64; w];
            if (m & 1) == 0 {
                spec.mul_mod_scratch(&lhs, &self.s4_sq, &mut scaled, prod);
                spec.sub_mod(&scaled, &rhs, &mut out);
            } else {
                spec.mul_mod_scratch(&rhs, &self.s4_sq, &mut scaled, prod);
                spec.sub_mod(&lhs, &scaled, &mut out);
            }
        } else {
            // hat_psi_{2m} = v(m) * (v(m+2) * v(m-1)^2 - v(m-2) * v(m+1)^2)
            let vm = self.hat_psi_memo(spec, m, cache, prod);
            let vp2 = self.hat_psi_memo(spec, m + 2, cache, prod);
            let vm1 = self.hat_psi_memo(spec, m - 1, cache, prod);
            let vm2 = self.hat_psi_memo(spec, m - 2, cache, prod);
            let vp1 = self.hat_psi_memo(spec, m + 1, cache, prod);

            let mut vm1_sq = vec![0_u64; w];
            let mut vp1_sq = vec![0_u64; w];
            let mut lhs = vec![0_u64; w];
            let mut rhs = vec![0_u64; w];
            let mut diff = vec![0_u64; w];
            spec.mul_mod_scratch(&vm1, &vm1, &mut vm1_sq, prod);
            spec.mul_mod_scratch(&vp2, &vm1_sq, &mut lhs, prod);
            spec.mul_mod_scratch(&vp1, &vp1, &mut vp1_sq, prod);
            spec.mul_mod_scratch(&vm2, &vp1_sq, &mut rhs, prod);
            spec.sub_mod(&lhs, &rhs, &mut diff);
            spec.mul_mod_scratch(&vm, &diff, &mut out, prod);
        }
        cache.insert(n, out.clone());
        out
    }

    fn hat_psi_memo_pos(
        &self,
        spec: &MpSpec,
        n: u128,
        cache: &mut std::collections::HashMap<u128, Vec<u64>>,
        prod: &mut [u64],
    ) -> Vec<u64> {
        if n == 0 {
            return spec.zero();
        }
        if n <= 4 {
            return match n {
                1 | 2 => spec.one(),
                3 => self.hat_psi3.clone(),
                4 => self.hat_psi4.clone(),
                _ => unreachable!(),
            };
        }
        if let Some(v) = cache.get(&n) {
            return v.clone();
        }
        let w = spec.limbs;
        let m = n / 2;
        let mut out = vec![0_u64; w];
        if (n & 1) == 1 {
            let vm2 = self.hat_psi_memo_pos(spec, m + 2, cache, prod);
            let vm = self.hat_psi_memo_pos(spec, m, cache, prod);
            let vmm1 = self.hat_psi_memo_pos(spec, m - 1, cache, prod);
            let vmp1 = self.hat_psi_memo_pos(spec, m + 1, cache, prod);

            let mut vm_sq = vec![0_u64; w];
            let mut vm_3 = vec![0_u64; w];
            let mut lhs = vec![0_u64; w];
            spec.mul_mod_scratch(&vm, &vm, &mut vm_sq, prod);
            spec.mul_mod_scratch(&vm_sq, &vm, &mut vm_3, prod);
            spec.mul_mod_scratch(&vm2, &vm_3, &mut lhs, prod);

            let mut vp1_sq = vec![0_u64; w];
            let mut vp1_3 = vec![0_u64; w];
            let mut rhs = vec![0_u64; w];
            spec.mul_mod_scratch(&vmp1, &vmp1, &mut vp1_sq, prod);
            spec.mul_mod_scratch(&vp1_sq, &vmp1, &mut vp1_3, prod);
            spec.mul_mod_scratch(&vmm1, &vp1_3, &mut rhs, prod);

            let mut scaled = vec![0_u64; w];
            if (m & 1) == 0 {
                spec.mul_mod_scratch(&lhs, &self.s4_sq, &mut scaled, prod);
                spec.sub_mod(&scaled, &rhs, &mut out);
            } else {
                spec.mul_mod_scratch(&rhs, &self.s4_sq, &mut scaled, prod);
                spec.sub_mod(&lhs, &scaled, &mut out);
            }
        } else {
            let vm = self.hat_psi_memo_pos(spec, m, cache, prod);
            let vp2 = self.hat_psi_memo_pos(spec, m + 2, cache, prod);
            let vm1 = self.hat_psi_memo_pos(spec, m - 1, cache, prod);
            let vm2 = self.hat_psi_memo_pos(spec, m - 2, cache, prod);
            let vp1 = self.hat_psi_memo_pos(spec, m + 1, cache, prod);

            let mut vm1_sq = vec![0_u64; w];
            let mut vp1_sq = vec![0_u64; w];
            let mut lhs = vec![0_u64; w];
            let mut rhs = vec![0_u64; w];
            let mut diff = vec![0_u64; w];
            spec.mul_mod_scratch(&vm1, &vm1, &mut vm1_sq, prod);
            spec.mul_mod_scratch(&vp2, &vm1_sq, &mut lhs, prod);
            spec.mul_mod_scratch(&vp1, &vp1, &mut vp1_sq, prod);
            spec.mul_mod_scratch(&vm2, &vp1_sq, &mut rhs, prod);
            spec.sub_mod(&lhs, &rhs, &mut diff);
            spec.mul_mod_scratch(&vm, &diff, &mut out, prod);
        }
        cache.insert(n, out.clone());
        out
    }

    /// Reconstruct full unreduced `psi_k` when `two_yw_opt` is known (used in unit parity tests).
    #[cfg(test)]
    pub fn psi_single_with_yw(&self, spec: &MpSpec, k: i128) -> Vec<u64> {
        let mut h = self.hat_psi_single(spec, k);
        if (k & 1) == 0 && k != 0 {
            let two_yw = self.two_yw_opt.as_ref().expect("two_yw_opt required");
            let mut out = vec![0_u64; spec.limbs];
            spec.mul_mod(&h, two_yw, &mut out);
            h = out;
        }
        h
    }
}

pub fn make_gcd_result(g: &Integer, n: &Integer, label: &str, attr: &str) -> FactorResult {
    let gn = flint_gcd_pair(g, n);
    if verify_proper_divisor(&gn, n) {
        FactorResult {
            found: true,
            factor: gn,
            stage: "stage2".to_string(),
            attribution: attr.to_string(),
            detail: format!("Stage 2 factor found at {label}"),
            ..Default::default()
        }
    } else {
        FactorResult {
            found: false,
            stage: "stage2".to_string(),
            attribution: attr.to_string(),
            detail: format!("Stage 2 saturation at {label} (non-proper gcd)"),
            ..Default::default()
        }
    }
}

/// Preferentially pick a proper divisor over errors, interruptions, or saturation across parallel workers.
pub fn pick_preferred_factor_err<I>(errs: I) -> Option<FactorResult>
where
    I: IntoIterator<Item = FactorResult>,
{
    let rank = |r: &FactorResult| -> u8 {
        if r.found {
            3
        } else if r.fft_error {
            2
        } else if r.interrupted {
            1
        } else {
            0
        }
    };
    let mut best: Option<FactorResult> = None;
    for r in errs {
        if r.found {
            return Some(r);
        }
        if best.as_ref().is_none_or(|b| rank(&r) > rank(b)) {
            best = Some(r);
        }
    }
    best
}

fn binary_isolate_elems(
    spec: &MpSpec,
    target: &TargetSpec,
    elems: &[u64],
    lo: usize,
    hi: usize,
    label: &str,
    attr: &str,
) -> Option<FactorResult> {
    let w = spec.limbs;
    if lo >= hi {
        return None;
    }
    if hi - lo == 1 {
        let v = spec.to_integer(&elems[lo * w..(lo + 1) * w]);
        let g = flint_gcd_pair(&v, &target.n);
        if verify_proper_divisor(&g, &target.n) {
            return Some(make_gcd_result(&g, &target.n, label, attr));
        }
        if g != 1 {
            return Some(make_gcd_result(&g, &target.n, label, attr));
        }
        return None;
    }
    let mid = lo + (hi - lo) / 2;
    let mut prod = vec![0_u64; 2 * w];
    let mut tmp = vec![0_u64; w];
    let mut acc_l = spec.one();
    for i in lo..mid {
        spec.mul_mod_scratch(&acc_l, &elems[i * w..(i + 1) * w], &mut tmp, &mut prod);
        acc_l.copy_from_slice(&tmp);
    }
    let gl = flint_gcd_pair(&spec.to_integer(&acc_l), &target.n);
    if verify_proper_divisor(&gl, &target.n) {
        return Some(make_gcd_result(&gl, &target.n, label, attr));
    }
    let mut sat: Option<FactorResult> = None;
    if gl != 1
        && let Some(res) = binary_isolate_elems(spec, target, elems, lo, mid, label, attr)
    {
        if res.found {
            return Some(res);
        }
        sat = Some(res);
    }
    let mut acc_r = spec.one();
    for i in mid..hi {
        spec.mul_mod_scratch(&acc_r, &elems[i * w..(i + 1) * w], &mut tmp, &mut prod);
        acc_r.copy_from_slice(&tmp);
    }
    let gr = flint_gcd_pair(&spec.to_integer(&acc_r), &target.n);
    if verify_proper_divisor(&gr, &target.n) {
        return Some(make_gcd_result(&gr, &target.n, label, attr));
    }
    if gr != 1
        && let Some(res) = binary_isolate_elems(spec, target, elems, mid, hi, label, attr)
    {
        if res.found {
            return Some(res);
        }
        if sat.is_none() {
            sat = Some(res);
        }
    }
    sat
}

/// Isolate a proper divisor across `elems[0..count * w]` after a batch inversion/product failure,
/// ensuring an earlier `gcd == target.n` element never masks a proper factor later in the batch.
pub fn recover_batch_factor(
    spec: &MpSpec,
    target: &TargetSpec,
    elems: &[u64],
    count: usize,
    label: &str,
    attr: &str,
) -> FactorResult {
    binary_isolate_elems(spec, target, elems, 0, count, label, attr)
        .unwrap_or_else(|| make_gcd_result(&target.n, &target.n, label, attr))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_psi_single(k: i64, x: &Integer, y: &Integer, a: &Integer, b: &Integer, m: &Integer) -> Integer {
        if k == 0 {
            return Integer::from(0);
        }
        if k < 0 {
            return mod_pos(&(-ref_psi_single(-k, x, y, a, b, m)), m);
        }
        let inv2y = mod_pos(&Integer::from(2 * y), m).invert(m).unwrap();
        let mut memo = std::collections::HashMap::new();
        memo.insert(0i64, Integer::from(0));
        memo.insert(1, Integer::from(1));
        memo.insert(2, mod_pos(&Integer::from(2 * y), m));
        let x2 = mod_pos(&Integer::from(x * x), m);
        let x3 = mod_pos(&Integer::from(&x2 * x), m);
        let x4 = mod_pos(&Integer::from(&x2 * &x2), m);
        let x6 = mod_pos(&Integer::from(&x4 * &x2), m);
        let a2 = mod_pos(&Integer::from(a * a), m);
        let a3 = mod_pos(&Integer::from(&a2 * a), m);
        let b2 = mod_pos(&Integer::from(b * b), m);
        let ax2 = mod_pos(&Integer::from(a * &x2), m);
        let bx = mod_pos(&Integer::from(b * x), m);
        memo.insert(
            3,
            mod_pos(&(Integer::from(3 * &x4) + Integer::from(6 * &ax2) + Integer::from(12 * &bx) + m - &a2), m),
        );
        let ax4 = mod_pos(&Integer::from(a * &x4), m);
        let bx3 = mod_pos(&Integer::from(b * &x3), m);
        let a2x2 = mod_pos(&Integer::from(&a2 * &x2), m);
        let ab = mod_pos(&Integer::from(a * b), m);
        let abx = mod_pos(&Integer::from(&ab * x), m);
        let inner4 = mod_pos(
            &(&x6 + Integer::from(5 * &ax4) + Integer::from(20 * &bx3)
                + (m - mod_pos(&Integer::from(5 * &a2x2), m))
                + (m - mod_pos(&Integer::from(4 * &abx), m))
                + (m - mod_pos(&Integer::from(8 * &b2), m))
                + Integer::from(m - &a3)),
            m,
        );
        let y_inner = mod_pos(&Integer::from(y * &inner4), m);
        memo.insert(4, mod_pos(&Integer::from(4 * &y_inner), m));
        fn get(
            n: i64,
            inv2y: &Integer,
            m_mod: &Integer,
            memo: &mut std::collections::HashMap<i64, Integer>,
        ) -> Integer {
            if n < 0 {
                return mod_pos(&(-get(-n, inv2y, m_mod, memo)), m_mod);
            }
            if let Some(v) = memo.get(&n) {
                return v.clone();
            }
            let half = n / 2;
            let val = if n % 2 == 1 {
                let a = get(half + 2, inv2y, m_mod, memo);
                let b = get(half, inv2y, m_mod, memo);
                let c = get(half - 1, inv2y, m_mod, memo);
                let d = get(half + 1, inv2y, m_mod, memo);
                let b2 = mod_pos(&Integer::from(&b * &b), m_mod);
                let b3 = mod_pos(&Integer::from(&b2 * &b), m_mod);
                let t1 = mod_pos(&Integer::from(&a * &b3), m_mod);
                let d2 = mod_pos(&Integer::from(&d * &d), m_mod);
                let d3 = mod_pos(&Integer::from(&d2 * &d), m_mod);
                let t2 = mod_pos(&Integer::from(&c * &d3), m_mod);
                mod_pos(&(t1 + m_mod - t2), m_mod)
            } else {
                let a = get(half, inv2y, m_mod, memo);
                let b = get(half + 2, inv2y, m_mod, memo);
                let c = get(half - 1, inv2y, m_mod, memo);
                let d = get(half - 2, inv2y, m_mod, memo);
                let e = get(half + 1, inv2y, m_mod, memo);
                let c2 = mod_pos(&Integer::from(&c * &c), m_mod);
                let t1 = mod_pos(&Integer::from(&b * &c2), m_mod);
                let e2 = mod_pos(&Integer::from(&e * &e), m_mod);
                let t2 = mod_pos(&Integer::from(&d * &e2), m_mod);
                let diff = mod_pos(&(t1 + m_mod - t2), m_mod);
                let ad = mod_pos(&Integer::from(&a * &diff), m_mod);
                mod_pos(&Integer::from(&ad * inv2y), m_mod)
            };
            memo.insert(n, val.clone());
            val
        }
        get(k, &inv2y, m, &mut memo)
    }

    #[test]
    fn mp_spec_and_reduced_psi_match_exact_across_edge_cases() {
        for p in [41usize, 64, 67, 127, 128, 1619] {
            let spec = MpSpec::new(p);
            let m = &spec.m_full;
            let x_w = mod_pos(&Integer::from(123456789u64), m);
            let y_w = mod_pos(&Integer::from(1000000007u64), m);
            let a_w = mod_pos(&Integer::from(3u64), m);
            let y_w2 = mod_pos(&Integer::from(&y_w * &y_w), m);
            let x_w2 = mod_pos(&Integer::from(&x_w * &x_w), m);
            let x_w3 = mod_pos(&Integer::from(&x_w2 * &x_w), m);
            let ax = mod_pos(&Integer::from(&a_w * &x_w), m);
            let rhs = mod_pos(&(x_w3 + ax), m);
            let b_w = mod_pos(&(Integer::from(&y_w2 + m) - rhs), m);

            let curve = EdsCurveState::from_weierstrass_parts(&spec, &x_w, &y_w2, &a_w, &b_w, Some(&y_w));

            // Check arithmetic identities including M_p -> 0 canonicalization and mul/sub.
            let a_l = spec.from_integer(&x_w);
            let b_l = spec.from_integer(&y_w);
            let mut prod = vec![0_u64; spec.limbs];
            spec.mul_mod(&a_l, &b_l, &mut prod);
            assert_eq!(spec.to_integer(&prod), mod_pos(&Integer::from(&x_w * &y_w), m));

            let mut sub = vec![0_u64; spec.limbs];
            spec.sub_mod(&a_l, &a_l, &mut sub);
            assert!(spec.is_zero(&sub), "a - a must canonicalize M_p -> 0 for p={p}");

            spec.sub_mod(&b_l, &a_l, &mut sub);
            assert_eq!(spec.to_integer(&sub), mod_pos(&(Integer::from(&y_w + m) - &x_w), m));

            for &k in &[0i128, 1, 2, 3, 4, 5, 6, 7, 15, 16, 45, 90, 180, -37] {
                let got = spec.to_integer(&curve.psi_single_with_yw(&spec, k));
                let exp = ref_psi_single(k as i64, &x_w, &y_w, &a_w, &b_w, m);
                assert_eq!(got, exp, "psi mismatch at p={p} k={k}");
            }
        }
    }

    #[test]
    fn p0_target_aware_inversion_and_mixed_batch_recovery() {
        // M_41 = 13367 * 164511353
        let p = 41usize;
        let spec = MpSpec::new(p);
        let p1 = Integer::from(13367u64);
        let p2 = Integer::from(164511353u64);
        let target_cof = TargetSpec::from_mersenne(41, vec![p1.clone()]);
        assert_eq!(target_cof.n, p2);

        // Construct element divisible by known factor `p1` and coprime to active cofactor `N = p2`.
        let val = mod_pos(&Integer::from(&p1 * 17u64), &spec.m_full);
        let limbs = spec.from_integer(&val);
        assert!(spec.invert_or_gcd(&limbs).is_err(), "full M_p inversion must fail on known factor multiple");
        let inv = match spec.invert_for_target(&limbs, &target_cof.n) {
            InversionOutcome::Inverted(v) => v,
            other => panic!("expected InversionOutcome::Inverted mod N, got {other:?}"),
        };
        let mut prod = spec.zero();
        spec.mul_mod(&limbs, &inv, &mut prod);
        assert_eq!(mod_pos(&spec.to_integer(&prod), &target_cof.n), 1);

        // Batch inversion with known-factor multiples must succeed cleanly mod N.
        let e1 = spec.from_integer(&Integer::from(&p1 * 19u64));
        let e2 = spec.from_integer(&Integer::from(23u64));
        let mut batch = Vec::new();
        batch.extend_from_slice(&limbs);
        batch.extend_from_slice(&e1);
        batch.extend_from_slice(&e2);
        let one = spec.one();
        let mut invs = vec![0_u64; 3 * spec.limbs];
        let mut pref = vec![0_u64; 3 * spec.limbs];
        let mut scratch = vec![0_u64; 2 * spec.limbs];
        spec.alpha_seeded_batch_inv_target(
            &batch,
            3,
            &one,
            &mut invs,
            &mut pref,
            &mut scratch,
            &target_cof,
            "known-cof-batch",
            "test",
        )
        .unwrap();
        for (i, inp) in [limbs.as_slice(), e1.as_slice(), e2.as_slice()].into_iter().enumerate() {
            spec.mul_mod(inp, &invs[i * spec.limbs..(i + 1) * spec.limbs], &mut prod);
            assert_eq!(mod_pos(&spec.to_integer(&prod), &target_cof.n), 1);
        }

        // Mixed batch on full M_41: element 0 is fully saturated (0 mod M_41), element 1 is a proper factor!
        let target_full = TargetSpec::from_mersenne(41, Vec::new());
        let mut mixed = Vec::new();
        mixed.extend_from_slice(&spec.zero());
        mixed.extend_from_slice(&spec.from_integer(&Integer::from(&p1 * 3u64)));
        mixed.extend_from_slice(&spec.from_integer(&Integer::from(5u64)));
        let err = spec
            .alpha_seeded_batch_inv_target(
                &mixed,
                3,
                &one,
                &mut invs,
                &mut pref,
                &mut scratch,
                &target_full,
                "mixed-sat-batch",
                "test",
            )
            .unwrap_err();
        assert!(err.found, "proper factor after saturation must still be recovered");
        assert_eq!(err.factor, p1);

        // `make_gcd_result` must normalize `g` against `N` even if caller passes `known * p2`!
        let g_with_known = Integer::from(&p1 * 1u64);
        let g_normalized = make_gcd_result(&g_with_known, &target_cof.n, "known-only", "test");
        assert!(!g_normalized.found, "pure known factor must not claim proper factor of N");
    }

    #[test]
    fn p0_small_p_and_full_2w_limb_folding_matches_rug() {
        for &p in &[2usize, 3, 5, 17, 31, 41, 64, 89, 127, 1619] {
            let spec = MpSpec::new(p);
            let w = spec.limbs;
            let m = &spec.m_full;
            let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ (p as u64);
            for case in 0..8 {
                let mut wide = vec![0_u64; 2 * w];
                for (i, dst) in wide.iter_mut().enumerate() {
                    *dst = if case == 0 {
                        u64::MAX
                    } else if case == 1 {
                        u64::MAX - (i as u64)
                    } else {
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        rng
                    };
                }
                let mut got = vec![0_u64; w];
                spec.fold_wide_2w(&wide, &mut got);
                let wide_int = Integer::from_digits(&wide, Order::Lsf);
                assert_eq!(spec.to_integer(&got), mod_pos(&wide_int, m), "fold_wide_2w failed p={p} case={case}");

                let k_u64 = match case {
                    0 => u64::MAX,
                    1 => 1u64 << 63,
                    _ => rng,
                };
                let mut a = vec![0_u64; w];
                a.copy_from_slice(&got);
                let mut got_mul = vec![0_u64; w];
                spec.mul_u64_mod(&a, k_u64, &mut got_mul);
                let exp_mul = mod_pos(&(Integer::from(&spec.to_integer(&a) * k_u64)), m);
                assert_eq!(spec.to_integer(&got_mul), exp_mul, "mul_u64_mod failed p={p} case={case}");

                let u_from = spec.from_u64(k_u64);
                assert_eq!(spec.to_integer(&u_from), mod_pos(&Integer::from(k_u64), m), "from_u64 failed p={p}");
            }
        }
    }

    fn ref_hat_psi_scalar_oracle(
        n: i128,
        s4_sq: &Integer,
        p3: &Integer,
        p4: &Integer,
        m_mod: &Integer,
        memo: &mut std::collections::HashMap<i128, Integer>,
    ) -> Integer {
        if n == 0 {
            return Integer::from(0);
        }
        if n < 0 {
            let v = ref_hat_psi_scalar_oracle(-n, s4_sq, p3, p4, m_mod, memo);
            return mod_pos(&(m_mod - v), m_mod);
        }
        if n <= 4 {
            return match n {
                1 | 2 => Integer::from(1),
                3 => p3.clone(),
                4 => p4.clone(),
                _ => unreachable!(),
            };
        }
        if let Some(v) = memo.get(&n) {
            return v.clone();
        }
        let m = n / 2;
        let res = if (n & 1) == 1 {
            let vm2 = ref_hat_psi_scalar_oracle(m + 2, s4_sq, p3, p4, m_mod, memo);
            let vm = ref_hat_psi_scalar_oracle(m, s4_sq, p3, p4, m_mod, memo);
            let vmm1 = ref_hat_psi_scalar_oracle(m - 1, s4_sq, p3, p4, m_mod, memo);
            let vmp1 = ref_hat_psi_scalar_oracle(m + 1, s4_sq, p3, p4, m_mod, memo);
            let vm_sq = mod_pos(&Integer::from(&vm * &vm), m_mod);
            let vm_3 = mod_pos(&Integer::from(&vm_sq * &vm), m_mod);
            let lhs = mod_pos(&Integer::from(&vm2 * &vm_3), m_mod);
            let vp1_sq = mod_pos(&Integer::from(&vmp1 * &vmp1), m_mod);
            let vp1_3 = mod_pos(&Integer::from(&vp1_sq * &vmp1), m_mod);
            let rhs = mod_pos(&Integer::from(&vmm1 * &vp1_3), m_mod);
            if (m & 1) == 0 {
                mod_pos(&(Integer::from(&lhs * s4_sq) - rhs), m_mod)
            } else {
                mod_pos(&(lhs - Integer::from(&rhs * s4_sq)), m_mod)
            }
        } else {
            let vm = ref_hat_psi_scalar_oracle(m, s4_sq, p3, p4, m_mod, memo);
            let vp2 = ref_hat_psi_scalar_oracle(m + 2, s4_sq, p3, p4, m_mod, memo);
            let vm1 = ref_hat_psi_scalar_oracle(m - 1, s4_sq, p3, p4, m_mod, memo);
            let vm2 = ref_hat_psi_scalar_oracle(m - 2, s4_sq, p3, p4, m_mod, memo);
            let vp1 = ref_hat_psi_scalar_oracle(m + 1, s4_sq, p3, p4, m_mod, memo);
            let vm1_sq = mod_pos(&Integer::from(&vm1 * &vm1), m_mod);
            let vp1_sq = mod_pos(&Integer::from(&vp1 * &vp1), m_mod);
            let diff = Integer::from(&vp2 * &vm1_sq) - Integer::from(&vm2 * &vp1_sq);
            mod_pos(&Integer::from(&vm * &diff), m_mod)
        };
        memo.insert(n, res.clone());
        res
    }

    #[test]
    fn p0_signed_i128_hat_psi_indices_near_2_63_and_10_19() {
        let p = 61usize;
        let spec = MpSpec::new(p);
        let m = &spec.m_full;
        let x_w = Integer::from(1234567u64);
        let y_w = Integer::from(89101112u64);
        let a_w = Integer::from(5u64);
        let y_w2 = mod_pos(&Integer::from(&y_w * &y_w), m);
        let x2 = mod_pos(&Integer::from(&x_w * &x_w), m);
        let x3 = mod_pos(&Integer::from(&x2 * &x_w), m);
        let ax = mod_pos(&Integer::from(&a_w * &x_w), m);
        let b_w = mod_pos(&(Integer::from(&y_w2 + m) - (x3 + ax)), m);
        let curve = EdsCurveState::from_weierstrass_parts(&spec, &x_w, &y_w2, &a_w, &b_w, Some(&y_w));

        let s4_sq_i = spec.to_integer(&curve.s4_sq);
        let p3_i = spec.to_integer(&curve.hat_psi3);
        let p4_i = spec.to_integer(&curve.hat_psi4);
        let mut memo = std::collections::HashMap::new();

        for &k in &[
            (i64::MAX as i128) - 3,
            i64::MAX as i128,
            (i64::MAX as i128) + 17,
            -((i64::MAX as i128) + 17),
            10_000_000_000_000_000_000_i128,
            -10_000_000_000_000_000_007_i128,
        ] {
            let got = spec.to_integer(&curve.hat_psi_single(&spec, k));
            let exp = ref_hat_psi_scalar_oracle(k, &s4_sq_i, &p3_i, &p4_i, m, &mut memo);
            assert_eq!(got, exp, "hat_psi i128 mismatch at k={k}");
        }

        // Verify i128::MIN does not overflow/panic on pow_i128_mod.
        let base = spec.from_integer(&Integer::from(12345u64));
        let inv_base = spec.invert_or_gcd(&base).unwrap();
        let pmin = spec.pow_i128_mod(&base, &inv_base, i128::MIN);
        let pmin1 = spec.pow_i128_mod(&base, &inv_base, i128::MIN + 1);
        let mut chk = spec.zero();
        spec.mul_mod(&pmin, &base, &mut chk);
        assert_eq!(chk, pmin1);
    }
}
