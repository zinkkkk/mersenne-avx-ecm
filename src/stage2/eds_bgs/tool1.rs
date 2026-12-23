//! Direct-Ratio Tool 1 streaming engine (`r_{u+1} = r_{u-2} * (r_u - r_{u-1}) * (alpha / r_u)`).

use crate::config::{FactorResult, TargetSpec};
use crate::stage2::eds_bgs::mod_arith::{EdsCurveState, MpSpec, pick_preferred_factor_err};

/// Precomputed invariant gauge constants for Direct-Ratio recurrence at even step `D`.
#[derive(Debug, Clone)]
pub struct DirectRatioParams {
    pub step: u64,
    pub c1: Vec<u64>,      // (psi_{2*step} / psi_{step})^2
    pub c2: Vec<u64>,      // psi_{3*step} / psi_{step}
    pub lam: Vec<u64>,     // c1 / c2
    pub inv_lam: Vec<u64>, // c2 / c1
    pub alpha: Vec<u64>,   // c1^4 / c2^3
    pub psi_s: Vec<u64>,   // hat_psi_{step}
    pub psi_2s: Vec<u64>,  // hat_psi_{2*step}
    pub psi_3s: Vec<u64>,  // hat_psi_{3*step}
}

impl DirectRatioParams {
    /// Initialize Direct-Ratio parameters for any **even** step `D`.
    /// Because `D`, `2D`, `3D` are all even, the `2*Y_W` normalization factor cancels identically
    /// in `c1`, `c2`, `lam`, `alpha`, and every consecutive progression ratio `psi_{a+D}/psi_a`.
    pub fn new_even_step(
        spec: &MpSpec,
        curve: &EdsCurveState,
        target: &TargetSpec,
        step: u64,
    ) -> Result<Self, FactorResult> {
        debug_assert!(step >= 2 && step.is_multiple_of(2));
        let psi_s = curve.hat_psi_single(spec, step as i128);
        let psi_2s = curve.hat_psi_single(spec, 2 * (step as i128));
        let psi_3s = curve.hat_psi_single(spec, 3 * (step as i128));

        let inv_psi_s = spec.invert_for_target_res(&psi_s, &target.n, "hat_psi_D", "stage2-setup")?;
        let inv_psi_2s =
            spec.invert_for_target_res(&psi_2s, &target.n, "hat_psi_2D", "stage2-setup")?;
        let inv_psi_3s =
            spec.invert_for_target_res(&psi_3s, &target.n, "hat_psi_3D", "stage2-setup")?;

        let w = spec.limbs;
        let mut prod = vec![0_u64; 2 * w];

        // ratio_21 = psi_{2D} / psi_D
        let mut ratio_21 = vec![0_u64; w];
        spec.mul_mod_scratch(&psi_2s, &inv_psi_s, &mut ratio_21, &mut prod);
        // c1 = ratio_21^2
        let mut c1 = vec![0_u64; w];
        spec.mul_mod_scratch(&ratio_21, &ratio_21, &mut c1, &mut prod);

        // c2 = psi_{3D} / psi_D
        let mut c2 = vec![0_u64; w];
        spec.mul_mod_scratch(&psi_3s, &inv_psi_s, &mut c2, &mut prod);

        // inv_c1 = (psi_D / psi_{2D})^2, inv_c2 = psi_D / psi_{3D}
        let mut ratio_12 = vec![0_u64; w];
        spec.mul_mod_scratch(&psi_s, &inv_psi_2s, &mut ratio_12, &mut prod);
        let mut inv_c1 = vec![0_u64; w];
        spec.mul_mod_scratch(&ratio_12, &ratio_12, &mut inv_c1, &mut prod);

        let mut inv_c2 = vec![0_u64; w];
        spec.mul_mod_scratch(&psi_s, &inv_psi_3s, &mut inv_c2, &mut prod);

        // lam = c1 * inv_c2, inv_lam = c2 * inv_c1
        let mut lam = vec![0_u64; w];
        let mut inv_lam = vec![0_u64; w];
        spec.mul_mod_scratch(&c1, &inv_c2, &mut lam, &mut prod);
        spec.mul_mod_scratch(&c2, &inv_c1, &mut inv_lam, &mut prod);

        // alpha = c1^4 / c2^3 = c1 * lam^3
        let mut lam2 = vec![0_u64; w];
        let mut lam3 = vec![0_u64; w];
        let mut alpha = vec![0_u64; w];
        spec.mul_mod_scratch(&lam, &lam, &mut lam2, &mut prod);
        spec.mul_mod_scratch(&lam2, &lam, &mut lam3, &mut prod);
        spec.mul_mod_scratch(&c1, &lam3, &mut alpha, &mut prod);

        Ok(Self {
            step,
            c1,
            c2,
            lam,
            inv_lam,
            alpha,
            psi_s,
            psi_2s,
            psi_3s,
        })
    }

    /// Compute exact `r_u = lam^u * hat_psi_{a_0 + (u+1)*D} / hat_psi_{a_0 + u*D}` directly
    /// for seeding a chain at start index `u_idx`.
    /// Note: all progression elements `a_0 + k*D` have identical parity modulo 2, so `(2*Y_W)` cancels!
    pub fn seed_ratio_at(
        &self,
        spec: &MpSpec,
        curve: &EdsCurveState,
        target: &TargetSpec,
        a0: i128,
        u_idx: i128,
    ) -> Result<Vec<u64>, FactorResult> {
        let idx_cur = a0 + u_idx * (self.step as i128);
        let idx_nxt = idx_cur + (self.step as i128);
        let num = curve.hat_psi_single(spec, idx_nxt);
        let den = curve.hat_psi_single(spec, idx_cur);
        let inv_den =
            spec.invert_for_target_res(&den, &target.n, "Direct-Ratio seed", "stage2-t1-seed")?;
        let mut raw = vec![0_u64; spec.limbs];
        let mut prod = vec![0_u64; 2 * spec.limbs];
        spec.mul_mod_scratch(&num, &inv_den, &mut raw, &mut prod);
        let lam_u = spec.pow_i128_mod(&self.lam, &self.inv_lam, u_idx);
        let mut out = vec![0_u64; spec.limbs];
        spec.mul_mod_scratch(&raw, &lam_u, &mut out, &mut prod);
        Ok(out)
    }

    /// Multi-threaded Direct-Ratio stream across `workers` threads, each running 64-chain
    /// Montgomery batch inversion (`alpha_seeded_batch_inv`) regardless of worker count.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_progression_parallel(
        &self,
        spec: &MpSpec,
        curve: &EdsCurveState,
        target: &TargetSpec,
        a0: i128,
        u_start: i128,
        count: usize,
        workers: usize,
        out: &mut [u64],
    ) -> Result<(), FactorResult> {
        let w = spec.limbs;
        assert!(out.len() >= count * w);
        if count == 0 {
            return Ok(());
        }
        const CHAINS_PER_WORKER: usize = 64;
        let per_w_min = (8192 / w.max(1)).clamp(32, 512);
        let n_threads = workers.max(1).min(count.div_ceil(per_w_min).max(1));
        if n_threads <= 1 {
            return self.stream_progression(
                spec,
                curve,
                target,
                a0,
                u_start,
                count,
                CHAINS_PER_WORKER,
                out,
            );
        }

        let slice_len = count.div_ceil(n_threads);
        let mut errs: Vec<FactorResult> = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut offset = 0usize;
            for ch in out[..count * w].chunks_mut(slice_len * w) {
                let cnt = ch.len() / w;
                let sub_u = u_start + offset as i128;
                offset += cnt;
                handles.push(scope.spawn(move || {
                    self.stream_progression(
                        spec,
                        curve,
                        target,
                        a0,
                        sub_u,
                        cnt,
                        CHAINS_PER_WORKER,
                        ch,
                    )
                }));
            }
            for h in handles {
                if let Err(res) = h.join().unwrap() {
                    errs.push(res);
                }
            }
        });
        if let Some(res) = pick_preferred_factor_err(errs) {
            return Err(res);
        }
        Ok(())
    }

    /// Generate `count` consecutive ratios `[r(u_start), ..., r(u_start + count - 1)]`
    /// along progression `a_u = a0 + u * D` in `K` parallel SIMD-friendly batched chains.
    ///
    /// Layout: `out` receives `count * spec.limbs` words in canonical `[0, M_p)`.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_progression(
        &self,
        spec: &MpSpec,
        curve: &EdsCurveState,
        target: &TargetSpec,
        a0: i128,
        u_start: i128,
        count: usize,
        num_chains: usize,
        out: &mut [u64],
    ) -> Result<(), FactorResult> {
        let w = spec.limbs;
        assert!(out.len() >= count * w);
        if count == 0 {
            return Ok(());
        }

        // Guard `a0 == 0` near `u = 0`: `seed_ratio_at` at `uc - 1` / `uc - 2` would touch `psi_0 = 0`
        // if a chain started at `uc == 1` or `uc == 2`. Seed `u = 1, 2` directly and chain from `u >= 3`.
        let mut head_skip = 0usize;
        if a0 == 0 && (1..=2).contains(&u_start) {
            while head_skip < count && (u_start + head_skip as i128) < 3 {
                let s = self.seed_ratio_at(spec, curve, target, a0, u_start + head_skip as i128)?;
                out[head_skip * w..(head_skip + 1) * w].copy_from_slice(&s);
                head_skip += 1;
            }
            if head_skip >= count {
                return Ok(());
            }
        }
        let u_start = u_start + head_skip as i128;
        let count = count - head_skip;
        let out = &mut out[head_skip * w..];

        // Choose balanced chain count k ~ sqrt(count * C_inv / C_seed) scaled by limb width `w`,
        // batching ALL seeds into ONE single `alpha_seeded_batch_inv`.
        let seed_div = if w >= 256 {
            6
        } else if w >= 64 {
            4
        } else {
            3
        };
        let k_chains = if count < 18 || (w >= 256 && count < 60) {
            1
        } else {
            let sq = (count as f64).sqrt() as usize;
            (sq / seed_div).clamp(2, num_chains.max(1)).min(count / 2)
        };

        let chunk_len = count.div_ceil(k_chains);
        let active_k = count.div_ceil(chunk_len);

        let mut r_m2 = vec![0_u64; active_k * w];
        let mut r_m1 = vec![0_u64; active_k * w];
        let mut r_cur = vec![0_u64; active_k * w];
        let mut lens = vec![0usize; active_k];
        let mut offsets = vec![0usize; active_k];

        // Collect all seed indices across active chains: 1 point (uc, uc+1) if len==1, else 4 consecutive (uc-2..=uc+1).
        let mut prod = vec![0_u64; 2 * w];
        let mut psi_cache: std::collections::HashMap<i128, Vec<u64>> =
            std::collections::HashMap::with_capacity(active_k * 16);
        let step_d = self.step as i128;

        // Precompute `dens` and `nums` for every needed `(c, sub)` so we invert ALL denominators in ONE call!
        let mut seed_dens: Vec<u64> = Vec::with_capacity(active_k * 3 * w);
        let mut seed_nums: Vec<u64> = Vec::with_capacity(active_k * 3 * w);
        let mut seed_u_idx: Vec<i128> = Vec::with_capacity(active_k * 3);
        let mut chain_seed_pos: Vec<(usize, usize)> = Vec::with_capacity(active_k); // (start_in_seed_list, n_seeds_1_or_3)

        for c in 0..active_k {
            let off = c * chunk_len;
            let len = (count - off).min(chunk_len);
            offsets[c] = off;
            lens[c] = len;
            let uc = u_start + off as i128;
            let start_pos = seed_u_idx.len();
            if len > 1 {
                let p_m2 = curve.hat_psi_cached(spec, a0 + (uc - 2) * step_d, &mut psi_cache, &mut prod);
                let p_m1 = curve.hat_psi_cached(spec, a0 + (uc - 1) * step_d, &mut psi_cache, &mut prod);
                let p_0 = curve.hat_psi_cached(spec, a0 + uc * step_d, &mut psi_cache, &mut prod);
                let p_1 = curve.hat_psi_cached(spec, a0 + (uc + 1) * step_d, &mut psi_cache, &mut prod);

                // Slot 0: r(uc) -> num=p_1, den=p_0
                seed_nums.extend_from_slice(&p_1);
                seed_dens.extend_from_slice(&p_0);
                seed_u_idx.push(uc);
                // Slot 1: r(uc - 1) -> num=p_0, den=p_m1
                seed_nums.extend_from_slice(&p_0);
                seed_dens.extend_from_slice(&p_m1);
                seed_u_idx.push(uc - 1);
                // Slot 2: r(uc - 2) -> num=p_m1, den=p_m2
                seed_nums.extend_from_slice(&p_m1);
                seed_dens.extend_from_slice(&p_m2);
                seed_u_idx.push(uc - 2);
                chain_seed_pos.push((start_pos, 3));
            } else {
                let p_0 = curve.hat_psi_cached(spec, a0 + uc * step_d, &mut psi_cache, &mut prod);
                let p_1 = curve.hat_psi_cached(spec, a0 + (uc + 1) * step_d, &mut psi_cache, &mut prod);
                seed_nums.extend_from_slice(&p_1);
                seed_dens.extend_from_slice(&p_0);
                seed_u_idx.push(uc);
                chain_seed_pos.push((start_pos, 1));
            }
        }

        let total_seeds = seed_u_idx.len();
        let mut seed_inv_dens = vec![0_u64; total_seeds * w];
        let mut seed_pref = vec![0_u64; total_seeds * w];
        let one = spec.one();
        spec.alpha_seeded_batch_inv_target(
            &seed_dens,
            total_seeds,
            &one,
            &mut seed_inv_dens,
            &mut seed_pref,
            &mut prod,
            target,
            "Direct-Ratio seed",
            "stage2-t1-seed",
        )?;

        // Compute `lam^{uc}` via ONE `pow_i128_mod` at c=0 plus O(active_k) chunk-step muls!
        let mut lam_uc = spec.pow_i128_mod(&self.lam, &self.inv_lam, u_start);
        let lam_chunk = spec.pow_i128_mod(&self.lam, &self.inv_lam, chunk_len as i128);
        let mut lam_m1 = vec![0_u64; w];
        let mut lam_m2 = vec![0_u64; w];
        let mut raw = vec![0_u64; w];
        let mut scaled = vec![0_u64; w];
        let mut tmp_lam = vec![0_u64; w];

        for c in 0..active_k {
            let (base_idx, n_s) = chain_seed_pos[c];
            let off = offsets[c];
            // r(uc)
            spec.mul_mod_scratch(
                &seed_nums[base_idx * w..(base_idx + 1) * w],
                &seed_inv_dens[base_idx * w..(base_idx + 1) * w],
                &mut raw,
                &mut prod,
            );
            spec.mul_mod_scratch(&raw, &lam_uc, &mut scaled, &mut prod);
            out[off * w..(off + 1) * w].copy_from_slice(&scaled);
            r_cur[c * w..(c + 1) * w].copy_from_slice(&scaled);

            if n_s == 3 {
                spec.mul_mod_scratch(&lam_uc, &self.inv_lam, &mut lam_m1, &mut prod);
                spec.mul_mod_scratch(&lam_m1, &self.inv_lam, &mut lam_m2, &mut prod);

                // r(uc - 1)
                let i1 = base_idx + 1;
                spec.mul_mod_scratch(&seed_nums[i1 * w..(i1 + 1) * w], &seed_inv_dens[i1 * w..(i1 + 1) * w], &mut raw, &mut prod);
                spec.mul_mod_scratch(&raw, &lam_m1, &mut r_m1[c * w..(c + 1) * w], &mut prod);

                // r(uc - 2)
                let i2 = base_idx + 2;
                spec.mul_mod_scratch(&seed_nums[i2 * w..(i2 + 1) * w], &seed_inv_dens[i2 * w..(i2 + 1) * w], &mut raw, &mut prod);
                spec.mul_mod_scratch(&raw, &lam_m2, &mut r_m2[c * w..(c + 1) * w], &mut prod);
            }
            if c + 1 < active_k {
                spec.mul_mod_scratch(&lam_uc, &lam_chunk, &mut tmp_lam, &mut prod);
                lam_uc.copy_from_slice(&tmp_lam);
            }
        }

        let max_len = lens.iter().copied().max().unwrap_or(0);
        if max_len <= 1 {
            return Ok(());
        }

        let mut invs = vec![0_u64; active_k * w];
        let mut pref = vec![0_u64; active_k * w];
        let mut diff = vec![0_u64; w];
        let mut t1 = vec![0_u64; w];
        let mut r_next = vec![0_u64; w];
        let mut batch_inputs = vec![0_u64; active_k * w];
        let mut active_chains = Vec::with_capacity(active_k);

        for step in 1..max_len {
            active_chains.clear();
            for c in 0..active_k {
                if step < lens[c] {
                    let dst = active_chains.len() * w;
                    batch_inputs[dst..dst + w].copy_from_slice(&r_cur[c * w..(c + 1) * w]);
                    active_chains.push(c);
                }
            }
            let act_n = active_chains.len();
            if act_n == 0 {
                break;
            }

            spec.alpha_seeded_batch_inv_target(
                &batch_inputs[..act_n * w],
                act_n,
                &self.alpha,
                &mut invs[..act_n * w],
                &mut pref[..act_n * w],
                &mut prod,
                target,
                "Direct-Ratio step",
                "stage2-t1",
            )?;

            for (bi, &c) in active_chains.iter().enumerate() {
                let base = c * w;
                let cur_s = &r_cur[base..base + w];
                let m1_s = &r_m1[base..base + w];
                let m2_s = &r_m2[base..base + w];
                let inv_s = &invs[bi * w..(bi + 1) * w];

                // r_next = r_{u-2} * (r_u - r_{u-1}) * (alpha / r_u)
                spec.sub_mod(cur_s, m1_s, &mut diff);
                spec.mul_mod_scratch(m2_s, &diff, &mut t1, &mut prod);
                spec.mul_mod_scratch(&t1, inv_s, &mut r_next, &mut prod);

                let dst_u = (offsets[c] + step) * w;
                out[dst_u..dst_u + w].copy_from_slice(&r_next);

                r_m2[base..base + w].copy_from_slice(&r_m1[base..base + w]);
                r_m1[base..base + w].copy_from_slice(&r_cur[base..base + w]);
                r_cur[base..base + w].copy_from_slice(&r_next);
            }
        }

        Ok(())
    }
}

/// Persistent multi-chain state for incremental block-by-block Tool 1 streaming in Step 5
/// (avoids storing all `(u_end - u_start)` ratios in memory at once).
pub struct DirectRatioMultiChain {
    w: usize,
    k_chains: usize,
    alpha: Vec<u64>,
    r_m2: Vec<u64>,
    r_m1: Vec<u64>,
    r_cur: Vec<u64>,
    u_starts: Vec<i128>,
    lengths: Vec<usize>,
    emitted: usize,
    invs: Vec<u64>,
    pref: Vec<u64>,
    batch_inputs: Vec<u64>,
    active_map: Vec<usize>,
}

impl DirectRatioMultiChain {
    /// Partition global progression `[u_start .. u_start + total_len)` into `k_chains` independent chains.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spec: &MpSpec,
        curve: &EdsCurveState,
        target: &TargetSpec,
        params: &DirectRatioParams,
        a0: i128,
        u_start: i128,
        total_len: usize,
        num_chains: usize,
    ) -> Result<Self, FactorResult> {
        let w = spec.limbs;
        let k_chains = if total_len < num_chains * 4 {
            1
        } else {
            num_chains.max(1)
        };
        let chunk = total_len.div_ceil(k_chains);
        let active_k = total_len.div_ceil(chunk).max(1);

        let mut r_m2 = vec![0_u64; active_k * w];
        let mut r_m1 = vec![0_u64; active_k * w];
        let mut r_cur = vec![0_u64; active_k * w];
        let mut u_starts = Vec::with_capacity(active_k);
        let mut lengths = Vec::with_capacity(active_k);

        for c in 0..active_k {
            let off = c * chunk;
            let len = total_len.saturating_sub(off).min(chunk);
            let uc = u_start + off as i128;
            u_starts.push(uc);
            lengths.push(len);
            if len > 0 {
                let s0 = params.seed_ratio_at(spec, curve, target, a0, uc)?;
                let sm1 = params.seed_ratio_at(spec, curve, target, a0, uc - 1)?;
                let sm2 = params.seed_ratio_at(spec, curve, target, a0, uc - 2)?;
                r_cur[c * w..(c + 1) * w].copy_from_slice(&s0);
                r_m1[c * w..(c + 1) * w].copy_from_slice(&sm1);
                r_m2[c * w..(c + 1) * w].copy_from_slice(&sm2);
            }
        }

        Ok(Self {
            w,
            k_chains: active_k,
            alpha: params.alpha.clone(),
            r_m2,
            r_m1,
            r_cur,
            u_starts,
            lengths,
            emitted: 0,
            invs: vec![0_u64; active_k * w],
            pref: vec![0_u64; active_k * w],
            batch_inputs: vec![0_u64; active_k * w],
            active_map: Vec::with_capacity(active_k),
        })
    }

    pub fn chain_count(&self) -> usize {
        self.k_chains
    }

    pub fn chain_offsets(&self) -> &[i128] {
        &self.u_starts
    }

    pub fn chain_lengths(&self) -> &[usize] {
        &self.lengths
    }

    /// Generate up to `steps` simultaneous steps per chain across all chains,
    /// or even simpler: advance a contiguous global slice of ONE chain at a time?
    /// Note: per superbatch of width `SB` across chains, Step 5 processes contiguous `[u_start..u_end]`
    /// directly via per-chain independent windows!
    pub fn step_all_chains(&mut self, spec: &MpSpec, target: &TargetSpec, step_idx: usize) -> Result<(), FactorResult> {
        if step_idx == 0 {
            return Ok(());
        }
        let w = self.w;
        self.active_map.clear();
        for c in 0..self.k_chains {
            if step_idx < self.lengths[c] {
                let dst = self.active_map.len() * w;
                self.batch_inputs[dst..dst + w].copy_from_slice(&self.r_cur[c * w..(c + 1) * w]);
                self.active_map.push(c);
            }
        }
        let act_n = self.active_map.len();
        if act_n == 0 {
            return Ok(());
        }
        let mut prod = vec![0_u64; 2 * w];
        spec.alpha_seeded_batch_inv_target(
            &self.batch_inputs[..act_n * w],
            act_n,
            &self.alpha,
            &mut self.invs[..act_n * w],
            &mut self.pref[..act_n * w],
            &mut prod,
            target,
            "Direct-Ratio stream",
            "stage2-t1",
        )?;

        let mut diff = vec![0_u64; w];
        let mut t1 = vec![0_u64; w];
        let mut r_next = vec![0_u64; w];
        for (bi, &c) in self.active_map.iter().enumerate() {
            let base = c * w;
            spec.sub_mod(&self.r_cur[base..base + w], &self.r_m1[base..base + w], &mut diff);
            spec.mul_mod_scratch(&self.r_m2[base..base + w], &diff, &mut t1, &mut prod);
            spec.mul_mod_scratch(&t1, &self.invs[bi * w..(bi + 1) * w], &mut r_next, &mut prod);
            self.r_m2[base..base + w].copy_from_slice(&self.r_m1[base..base + w]);
            self.r_m1[base..base + w].copy_from_slice(&self.r_cur[base..base + w]);
            self.r_cur[base..base + w].copy_from_slice(&r_next);
        }
        self.emitted += 1;
        Ok(())
    }

    #[inline]
    pub fn current_chain_ratio(&self, chain: usize) -> &[u64] {
        let base = chain * self.w;
        &self.r_cur[base..base + self.w]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::mod_pos;
    use rug::Integer;

    fn test_curve_for_p(p: usize) -> (MpSpec, TargetSpec, EdsCurveState) {
        let spec = MpSpec::new(p);
        let m = spec.m_full.clone();
        let target = TargetSpec::from_mersenne(p as u64, Vec::new());
        let x_w = mod_pos(&Integer::from(1234567u64), &m);
        let y_w = mod_pos(&Integer::from(89101112u64), &m);
        let a_w = mod_pos(&Integer::from(5u64), &m);
        let y_w2 = mod_pos(&Integer::from(&y_w * &y_w), &m);
        let x2 = mod_pos(&Integer::from(&x_w * &x_w), &m);
        let x3 = mod_pos(&Integer::from(&x2 * &x_w), &m);
        let ax = mod_pos(&Integer::from(&a_w * &x_w), &m);
        let rhs = mod_pos(&(x3 + ax), &m);
        let b_w = mod_pos(&(Integer::from(&y_w2 + &m) - rhs), &m);
        let curve = EdsCurveState::from_weierstrass_parts(&spec, &x_w, &y_w2, &a_w, &b_w, Some(&y_w));
        (spec, target, curve)
    }

    #[test]
    fn gate1_direct_ratio_matches_psi_oracle_across_p_and_chains() {
        for &(p, d, a0, count, chains) in &[
            (41usize, 30u64, 17i64, 64usize, 8usize),
            (127usize, 210u64, 100i64, 128usize, 16usize),
            (1619usize, 210u64, 300i64, 200usize, 32usize),
        ] {
            let (spec, target, curve) = test_curve_for_p(p);
            let params = DirectRatioParams::new_even_step(&spec, &curve, &target, d).unwrap();
            let u_start = 10i128;
            let mut out = vec![0_u64; count * spec.limbs];
            params
                .stream_progression(&spec, &curve, &target, a0 as i128, u_start, count, chains, &mut out)
                .unwrap();

            // Check sample points across all chains against exact psi oracle!
            let mut prod = vec![0_u64; 2 * spec.limbs];
            for idx in [0usize, 1, 2, 17, count / 2, count - 2, count - 1] {
                let u = u_start + idx as i128;
                let got = &out[idx * spec.limbs..(idx + 1) * spec.limbs];
                let num = curve.psi_single_with_yw(&spec, (a0 as i128) + (u + 1) * (d as i128));
                let den = curve.psi_single_with_yw(&spec, (a0 as i128) + u * (d as i128));
                let inv_den = spec.invert_or_gcd(&den).unwrap();
                let mut raw = vec![0_u64; spec.limbs];
                spec.mul_mod_scratch(&num, &inv_den, &mut raw, &mut prod);
                let lam_u = spec.pow_i128_mod(&params.lam, &params.inv_lam, u);
                let mut exp = vec![0_u64; spec.limbs];
                spec.mul_mod_scratch(&raw, &lam_u, &mut exp, &mut prod);
                assert_eq!(got, exp.as_slice(), "Gate 1 mismatch at p={p} idx={idx}");
            }
        }
    }

    #[test]
    fn p0_direct_ratio_i128_indices_above_2_63_and_known_cofactor() {
        let (spec, target, curve) = test_curve_for_p(61);
        let d = 210u64;
        let params = DirectRatioParams::new_even_step(&spec, &curve, &target, d).unwrap();
        let u_start: i128 = 50_000_000_000_000_000_i128; // u * D > 1.05e19 > i64::MAX
        let count = 24usize;
        let mut out = vec![0_u64; count * spec.limbs];
        params
            .stream_progression(&spec, &curve, &target, 105i128, u_start, count, 4, &mut out)
            .unwrap();

        let mut prod = vec![0_u64; 2 * spec.limbs];
        for idx in [0usize, 1, 5, 12, count - 1] {
            let u = u_start + idx as i128;
            let got = &out[idx * spec.limbs..(idx + 1) * spec.limbs];
            let num = curve.psi_single_with_yw(&spec, 105i128 + (u + 1) * (d as i128));
            let den = curve.psi_single_with_yw(&spec, 105i128 + u * (d as i128));
            let inv_den = spec.invert_or_gcd(&den).unwrap();
            let mut raw = vec![0_u64; spec.limbs];
            spec.mul_mod_scratch(&num, &inv_den, &mut raw, &mut prod);
            let lam_u = spec.pow_i128_mod(&params.lam, &params.inv_lam, u);
            let mut exp = vec![0_u64; spec.limbs];
            spec.mul_mod_scratch(&raw, &lam_u, &mut exp, &mut prod);
            assert_eq!(got, exp.as_slice(), "DirectRatio i128 oracle mismatch idx={idx}");
        }
    }
}
