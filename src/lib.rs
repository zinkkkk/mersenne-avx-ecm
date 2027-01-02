pub mod checkpoint;
pub mod config;
pub mod curve_e16;
pub mod scheduler;
pub mod sieve;
pub mod stage1;
pub mod stage2;
pub mod system;
pub mod work_pool;

#[cfg(test)]
mod tests {
    use crate::checkpoint::{CheckpointData, load_checkpoints, save_checkpoints_atomic};
    use crate::config::{CliConfig, FactorOutput, Point, TargetSpec, invert_mod_n, mod_pos};
    use crate::curve_e16::build_curve;
    use crate::scheduler::run_ecm_pipeline;
    use crate::sieve::{
        for_each_prime_in_range, parallel_stage1_exponent, small_primes_up_to,
        stage1_delta_exponent,
    };
    use crate::stage1::Stage1Options;
    use crate::stage1::cache::Stage1Plan;
    use crate::stage1::simd_edwards::{
        SimdBatchCurveInput, SimdCurveOutcome, run_stage1_edwards_wnaf_simd_batch,
        simd_batch_slot_bytes,
    };
    use rug::Integer;

    #[test]
    fn sieve_counts_and_stage1_exponent_exact() {
        let sq = 100_000_u64.isqrt();
        let sieving: Vec<u64> = small_primes_up_to(sq)
            .into_iter()
            .filter(|&p| p >= 19)
            .collect();
        let mut count = 0_u64;
        for_each_prime_in_range(0, 100_000, &sieving, |_| count += 1);
        assert_eq!(count, 9_592);

        let sq_m = 1_000_000_u64.isqrt();
        let sieving_m: Vec<u64> = small_primes_up_to(sq_m)
            .into_iter()
            .filter(|&p| p >= 19)
            .collect();
        let mut count_m = 0_u64;
        for_each_prime_in_range(0, 1_000_000, &sieving_m, |_| count_m += 1);
        assert_eq!(count_m, 78_498);

        let (e997, cnt997, lp997) = parallel_stage1_exponent(997, 2);
        let (e1000, cnt1000, lp1000) = parallel_stage1_exponent(1000, 2);
        assert_eq!(cnt997, 168);
        assert_eq!(lp997, 997);
        assert_eq!(cnt1000, 168);
        assert_eq!(lp1000, 997);
        assert_eq!(e997, e1000);

        let (e20, cnt, lp) = parallel_stage1_exponent(20, 4);
        assert_eq!(e20, 232_792_560);
        assert_eq!(cnt, 8);
        assert_eq!(lp, 19);
    }

    fn m67_test_config() -> CliConfig {
        CliConfig {
            target: TargetSpec::from_mersenne(67, Vec::new()),
            curve_model: 16,
            b1: 500,
            b2_min: 0,
            b2: 500_000,
            stage2_progress_path: None,
            curves: 1,
            seed_x: None,
            rng_seed: 0,
            wheel: 0,
            stage1_only: true,
            workers: 1,
            stage2_workers: 1,
            stage2_threads: 2,
            memory_budget_mib: 256,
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
            selftest: false,
        }
    }

    #[test]
    fn m67_e16_checkpoint_roundtrip() {
        let mut cfg = m67_test_config();
        let tmp_s1 = std::env::temp_dir().join(format!("mecm_test_{}.s1", std::process::id()));
        cfg.save_path = Some(tmp_s1.to_string_lossy().into_owned());
        let s1 = run_ecm_pipeline(&cfg).expect("stage1 save");
        assert_eq!(s1.curves.len(), 1);
        let loaded = load_checkpoints(&tmp_s1).expect("load saved checkpoint");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].b1_target, 500);
        assert_eq!(loaded[0].b1_done, 500);
        let save2 = std::env::temp_dir().join(format!("mecm_test2_{}.s1", std::process::id()));
        save_checkpoints_atomic(&save2, &loaded).expect("resave");
        let _ = std::fs::remove_file(&tmp_s1);
        let _ = std::fs::remove_file(&save2);
    }

    #[test]
    fn m67_e16_factor_discovery() {
        // Full known-factor discovery on M67 (SIMD Stage 1 + EDS-BGS Stage 2)
        let mut cfg = m67_test_config();
        cfg.stage1_only = false;
        cfg.b1 = 15_000;
        cfg.curves = 16;
        cfg.workers = 2;
        let res = run_ecm_pipeline(&cfg).expect("m67 ecm");
        let fac = res.found_factor.expect("M67 factor expected");
        assert!(
            fac == "193707721" || fac == "761838257287",
            "unexpected factor {fac}"
        );
    }

    #[test]
    fn m67_e1_stage1_batch() {
        // Verify E_1 (--e1) batch pipeline runs cleanly (E_1 as curve 0, Preset #1 as curve 1, E_gen as curve 2)
        let mut cfg = m67_test_config();
        cfg.curve_model = 1;
        cfg.curves = 3;
        cfg.all_curves = true;
        let res_e1 = run_ecm_pipeline(&cfg).expect("m67 e1 batch");
        assert_eq!(res_e1.curve_model, 1);
        assert_eq!(res_e1.curves.len(), 3);
        assert!(
            res_e1.curves.iter().all(|c| c.stage1_ffts > 0),
            "expected all E_1 + E_16 batch curves to execute Stage 1: {:?}",
            res_e1.curves
        );
    }

    #[test]
    fn m67_known_factor_stage2_cofactor() {
        // Regression test: `--known` factor divides out cleanly and EDS-BGS completes Stage 2 on cofactor.
        let mut cfg = m67_test_config();
        cfg.target = TargetSpec::from_mersenne(67, vec![Integer::from(193_707_721_u64)]);
        cfg.stage1_only = false;
        cfg.b1 = 15_000;
        cfg.curves = 2;
        cfg.workers = 2;
        let known_res = run_ecm_pipeline(&cfg).expect("m67 with --known ecm");
        assert!(!known_res.curves.is_empty());
        assert!(
            known_res
                .curves
                .iter()
                .all(|c| c.stage2_ffts > 0 && !c.detail.contains("normalizing")),
            "expected full EDS-BGS Stage 2 execution with --known factor, got {:?}",
            known_res.curves
        );
    }

    #[test]
    fn stage1_delta_exponent_and_simd_edwards_resume_parity() {
        let (e100, _, _) = parallel_stage1_exponent(100, 1);
        let (e300, _, _) = parallel_stage1_exponent(300, 1);
        let (delta_100_300, _, lp_300, extra_empty) =
            stage1_delta_exponent(100, 100, 300, &[], 1);
        assert!(extra_empty.is_empty());
        assert_eq!(lp_300, 293);
        assert_eq!(Integer::from(&e100 * &delta_100_300), e300);

        let (e_old, _, _) = parallel_stage1_exponent(50_000, 2);
        let (e_new, _, _) = parallel_stage1_exponent(1_200_000, 2);
        let (e_delta_mt, _, _, extra_mt) =
            stage1_delta_exponent(50_000, 50_000, 1_200_000, &[], 2);
        assert!(extra_mt.is_empty());
        assert_eq!(Integer::from(&e_old * &e_delta_mt), e_new);

        let (d_shrink, _, _, extra_shrink) = stage1_delta_exponent(500, 50, 300, &[], 1);
        assert!(extra_shrink.contains(&(19, 361)));
        let mut expected_from_500_to_300 = Integer::from(1);
        let sq = 300_u64.isqrt();
        let sv: Vec<u64> = small_primes_up_to(sq)
            .into_iter()
            .filter(|&p| p >= 19)
            .collect();
        for_each_prime_in_range(50, 300, &sv, |p| {
            expected_from_500_to_300 *= crate::sieve::max_prime_power_le(p, 300);
        });
        assert_eq!(d_shrink, expected_from_500_to_300);

        let target = TargetSpec::from_mersenne(1279, Vec::new());
        let ring_mod = &target.m_full;
        let slot_b = simd_batch_slot_bytes(1279, 0.0, 0).unwrap();

        let pt_ratio = |q: &Point| -> Integer {
            let qz = mod_pos(&q.z, &target.n);
            let inv = invert_mod_n(&qz, &target.n).expect("Qz invertible mod M_1279");
            mod_pos(&(mod_pos(&q.x, &target.n) * inv), &target.n)
        };

        let plan_300 = Stage1Plan::build(300, 1, slot_b, 8 * 1024 * 1024, 1);
        let plan_100 = Stage1Plan::build(100, 1, slot_b, 8 * 1024 * 1024, 1);
        let plan_ext = Stage1Plan::build_range(100, 100, 300, &[], 1, slot_b, 8 * 1024 * 1024, 1);

        for &(curve_model, curve_id, param) in &[(1_u32, 0_u64, 1_u64), (16_u32, 0_u64, 1_u64), (16_u32, 1_u64, 2_u64)] {
            let mut sres = crate::config::FactorResult::default();
            let curve = build_curve(&target, curve_model, curve_id, param, ring_mod, &mut sres)
                .expect("curve setup")
                .expect("valid curve");
            assert_eq!(curve.curve_model, curve_model);
            let x2 = mod_pos(&Integer::from(&curve.ed_x0 * &curve.ed_x0), &target.n);
            let y2 = mod_pos(&Integer::from(&curve.ed_y0 * &curve.ed_y0), &target.n);
            let lhs = mod_pos(&Integer::from(&x2 + &y2), &target.n);
            let rhs = mod_pos(&(Integer::from(1) + Integer::from(&curve.ed_d * &x2) * &y2), &target.n);
            assert_eq!(lhs, rhs, "Edwards curve equation failed on curve_model={curve_model} curve_id={curve_id}");
            let inv_1my = invert_mod_n(&(Integer::from(1) - &curve.ed_y0), &target.n).expect("1-ed_y0 invertible");
            let x_from_ed = mod_pos(&((Integer::from(1) + &curve.ed_y0) * inv_1my), &target.n);
            assert_eq!(x_from_ed, mod_pos(&curve.x0, &target.n), "Birational x0 map failed on curve_model={curve_model}");

            let run_one = |plan: &Stage1Plan, opt: &Stage1Options<'_>, start_ed: Option<&(Integer, Integer)>| {
                let inputs = [SimdBatchCurveInput {
                    curve: &curve,
                    start_ed,
                }];
                match run_stage1_edwards_wnaf_simd_batch(&target, ring_mod, &inputs, plan, opt, 0.0, 0)
                    .into_iter()
                    .next()
                    .unwrap()
                {
                    SimdCurveOutcome::Report(r) => *r,
                    SimdCurveOutcome::Fallback(msg) => panic!("unexpected fallback: {msg}"),
                }
            };

            let opt_300 = Stage1Options {
                b1: 300,
                b1_prev_target: 0,
                resume_from_prime: 0,
                prev_extra_powers: Vec::new(),
                start_ed: None,
                stop_flag: None,
            };
            let rep_fresh_300 = run_one(&plan_300, &opt_300, None);
            assert!(rep_fresh_300.ed_point.is_some());
            let x_fresh = pt_ratio(&rep_fresh_300.q);

            let opt_100 = Stage1Options {
                b1: 100,
                b1_prev_target: 0,
                resume_from_prime: 0,
                prev_extra_powers: Vec::new(),
                start_ed: None,
                stop_flag: None,
            };
            let rep_100 = run_one(&plan_100, &opt_100, None);
            assert!(rep_100.ed_point.is_some());

            let tmp_ckpt = std::env::temp_dir().join(format!("mecm_ext_{curve_id}_{}.s1", std::process::id()));
            let ckpt = CheckpointData {
                format_version: 3,
                target: target.clone(),
                curve: curve.clone(),
                b1_target: 100,
                b1_done: 100,
                extra_powers: Vec::new(),
                q: rep_100.q.clone(),
                ed_point: rep_100.ed_point.clone(),
                stage1_ffts: rep_100.ffts,
                stage1_seconds: rep_100.elapsed_sec,
            };
            save_checkpoints_atomic(&tmp_ckpt, &[ckpt]).expect("save ckpt");
            let loaded = load_checkpoints(&tmp_ckpt).expect("load ckpt");
            let _ = std::fs::remove_file(&tmp_ckpt);
            assert_eq!(loaded[0].ed_point, rep_100.ed_point);

            let opt_ed = Stage1Options {
                b1: 300,
                b1_prev_target: 100,
                resume_from_prime: 100,
                prev_extra_powers: Vec::new(),
                start_ed: loaded[0].ed_point.clone(),
                stop_flag: None,
            };
            let rep_ed = run_one(&plan_ext, &opt_ed, loaded[0].ed_point.as_ref());
            assert_eq!(pt_ratio(&rep_ed.q), x_fresh, "Edwards resume parity failed on curve_id={curve_id}");
            assert_eq!(rep_ed.ed_point, rep_fresh_300.ed_point, "Edwards final affine parity failed on curve_id={curve_id}");
        }
    }
}
