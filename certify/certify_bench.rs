//! Claim: the expanded `scs-certify` pipeline adds four verified capabilities:
//!   1. `W_sam` computes a linear-memory O(L) forced-count lower bound (matching `W_max`
//!      on 435 of 1,000 small random instances while scaling to 10^6 bytes and >180M distinct substrings).
//!   2. `LB_Rauzy` runs in O(N alpha(n)) time and O(N) memory without enumerating substrings,
//!      and strictly separates from `W_max`, `W_comp`, and `AP_open` on multi-scale periodic
//!      staircases (`DualStair(M)`).
//!   3. `M_0` Multi-Cut recovers the exact optimum directly on the `3/2` local-search trap
//!      (`k = 3..8`) and `U5(r)` tandem-repeat flank traps (`r = 10, 20, 50`) where Greedy
//!      and local search stall.
//!   4. Pure-Rust exact Carpaneto-Toth ATSP Branch-and-Bound (`--exact`) closes every
//!      remaining gap on all 1,000 small random instances and the `3/2` trap.
//!
//! Deterministic outputs go to stdout; wall-clock timings go to stderr.

use std::time::Instant;

use scs2approx::bnb::solve_exact_bnb;
use scs2approx::counts::compute_w_comp;
use scs2approx::exact::solve_exact_dp;
use scs2approx::greedy::{solve_greedy, solve_greedy_fast};
use scs2approx::improve::{best_cyclic_rotation, improve_or_opt, improve_or_opt_plus, merge_order, trim_superstring};
use scs2approx::instances::random_instance;
use scs2approx::linear::{preprocess_linear, solve_greedy_linear, verify_all_contained_linear};
use scs2approx::multicut::solve_m0_multicut;
use scs2approx::rauzy::compute_lb_rauzy;
use scs2approx::rng::Rng;
use scs2approx::sam::compute_w_sam_preprocessed;
use scs2approx::solver::solve_scs_2approx;
use scs2approx::strings::preprocess;

fn word(parts: &[(u8, usize)]) -> Vec<u8> {
    parts.iter().flat_map(|&(c, n)| std::iter::repeat(c).take(n)).collect()
}

fn dual_stair(m: usize) -> Vec<Vec<u8>> {
    let mut s = Vec::new();
    for j in 0..=m {
        s.push(format!("{}1{}", "0".repeat(m - j), "0".repeat(j)).into_bytes());
    }
    for j in 0..=2 * m {
        s.push(format!("{}0{}", "1".repeat(2 * m - j), "1".repeat(j)).into_bytes());
    }
    preprocess(&s)
}

fn trap_3_2(k: usize) -> Vec<Vec<u8>> {
    let (z, o) = (b'0', b'1');
    preprocess(&[
        word(&[(z, 1), (o, k), (z, 1)]),
        word(&[(o, 1), (z, 1), (o, k - 1), (z, 1)]),
        word(&[(o, k - 1), (z, 1), (o, 2 * k)]),
        word(&[(o, k), (z, 1), (o, 2 * k - 1)]),
        word(&[(o, 2 * k - 2), (z, 1), (o, k - 1)]),
        word(&[(o, 2 * k - 1), (z, 1), (o, k - 2)]),
    ])
}

fn u5_instance(r: usize) -> Vec<Vec<u8>> {
    let w = "0000001".repeat(r);
    let u5: Vec<Vec<u8>> = [
        format!("001{}0000", w),
        format!("01{}000000", w),
        format!("01{}0001", w),
        format!("1{}00011", w),
        format!("101{}000", w),
    ]
    .iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();
    preprocess(&u5)
}

fn synth_random_reads(n: usize, len: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = Rng::new(seed);
    let dna = b"ACGT";
    (0..n)
        .map(|_| (0..len).map(|_| dna[rng.gen_range(4)]).collect())
        .collect()
}

fn synth_vntr_reads(genome_len: usize, repeat_unit: usize, repeat_copies: usize, read_len: usize, n_reads: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = Rng::new(seed);
    let dna = b"ACGT";
    let rep_len = repeat_unit * repeat_copies;
    let flank_left = (genome_len - rep_len) / 2;
    let flank_right = genome_len - rep_len - flank_left;
    let motif: Vec<u8> = (0..repeat_unit).map(|_| dna[rng.gen_range(4)]).collect();
    let mut genome = Vec::with_capacity(genome_len);
    for _ in 0..flank_left {
        genome.push(dna[rng.gen_range(4)]);
    }
    for _ in 0..repeat_copies {
        genome.extend_from_slice(&motif);
    }
    for _ in 0..flank_right {
        genome.push(dna[rng.gen_range(4)]);
    }
    let mut reads = Vec::with_capacity(n_reads);
    let max_start = genome.len() - read_len;
    for i in 0..n_reads {
        let pos = if i < n_reads / 2 {
            (i * max_start) / ((n_reads / 2).saturating_sub(1).max(1))
        } else {
            rng.gen_range(max_start + 1)
        };
        reads.push(genome[pos..pos + read_len].to_vec());
    }
    reads
}

fn main() {
    let t_all = Instant::now();
    println!("CERTIFY PIPELINE BENCHMARK (W_sam, LB_Rauzy, AP_open, M_0 Multi-Cut, Exact BnB)");
    println!("Every output is verified in O(L + |T|) time to contain every input string.\n");

    // -----------------------------------------------------------------------
    // 1. 1,000 random small instances (same Rng(42) draw as exact_dp/)
    // -----------------------------------------------------------------------
    let t1 = Instant::now();
    let mut rng = Rng::new(42);
    let mut drawn = 0usize;
    let mut count = 0usize;
    let mut w_sam_eq_wmax = 0usize;
    let mut opt_2a = 0usize;
    let mut opt_greedy = 0usize;
    let mut opt_m0 = 0usize;
    let mut opt_best = 0usize;
    let mut cert_wmax_only = 0usize;
    let mut cert_all_fast_lb = 0usize;
    let mut cert_bnb = 0usize;
    let mut total_bnb_nodes = 0usize;
    let mut lb_rauzy_beats_wmax = 0usize;
    let mut ap_open_beats_wmax = 0usize;

    while count < 1000 {
        let alpha: &[u8] = match drawn % 3 {
            0 => b"01",
            1 => b"abc",
            _ => b"ACGT",
        };
        drawn += 1;
        let inst = random_instance(&mut rng, alpha, 3, 10, 3, 9);
        if inst.len() < 2 {
            continue;
        }
        count += 1;

        let opt = solve_exact_dp(&inst);
        let res = solve_scs_2approx(&inst);
        let w_comp = compute_w_comp(&inst);
        let sam = compute_w_sam_preprocessed(&inst);
        let rauzy = compute_lb_rauzy(&inst);
        let mc = solve_m0_multicut(&inst, 25);

        assert!(res.w_bound <= res.w_max && res.w_max <= opt);
        assert!(w_comp <= opt);
        assert!(sam.w_sam <= res.w_max && sam.w_sam <= opt);
        assert!(rauzy.lb_rauzy <= opt);
        assert!(mc.ap_open_lb <= opt);

        if sam.w_sam == res.w_max {
            w_sam_eq_wmax += 1;
        }
        if rauzy.lb_rauzy > res.w_max {
            lb_rauzy_beats_wmax += 1;
        }
        if mc.ap_open_lb > res.w_max {
            ap_open_beats_wmax += 1;
        }

        let (_, ord_2a) = trim_superstring(&res.superstring, &inst);
        let rot_2a = best_cyclic_rotation(&ord_2a);
        let (sup_2a, _) = improve_or_opt(&rot_2a, 3, 50);

        let sup_g = solve_greedy_fast(&inst);
        let (_, ord_g) = trim_superstring(&sup_g, &inst);
        let rot_g = best_cyclic_rotation(&ord_g);
        let (sup_groo, _) = improve_or_opt(&rot_g, 3, 50);

        verify_all_contained_linear(&sup_2a, &inst).unwrap();
        verify_all_contained_linear(&sup_groo, &inst).unwrap();
        verify_all_contained_linear(&mc.superstring, &inst).unwrap();

        let l2a = sup_2a.len();
        let lg = sup_groo.len();
        let lm0 = mc.superstring.len();
        let best_len = l2a.min(lg).min(lm0);
        assert!(best_len >= opt);

        if l2a == opt {
            opt_2a += 1;
        }
        if lg == opt {
            opt_greedy += 1;
        }
        if lm0 == opt {
            opt_m0 += 1;
        }
        if best_len == opt {
            opt_best += 1;
        }
        if best_len == res.w_max {
            cert_wmax_only += 1;
        }
        let fast_lb = res.w_max.max(w_comp).max(rauzy.lb_rauzy).max(mc.ap_open_lb);
        if best_len == fast_lb {
            cert_all_fast_lb += 1;
        }
        let best_witness = if l2a <= lg && l2a <= lm0 {
            &sup_2a
        } else if lg <= lm0 {
            &sup_groo
        } else {
            &mc.superstring
        };
        let bnb = solve_exact_bnb(&inst, Some(best_witness), 50_000, 5_000.0);
        assert!(bnb.proven_optimal && bnb.best_len == opt && bnb.final_lb == opt);
        if let Some(ref s) = bnb.superstring {
            verify_all_contained_linear(s, &inst).unwrap();
        }
        cert_bnb += 1;
        total_bnb_nodes += bnb.nodes;
    }
    eprintln!("part1_exact_dp_1000_ms={:.1}", t1.elapsed().as_secs_f64() * 1000.0);

    println!("1. 1,000 RANDOM INSTANCES (n=3..10, exact OPT by Held-Karp)");
    println!("  All bounds <= OPT:        1000 / 1000 (W, W_max, W_comp, W_sam, LB_Rauzy, AP_open)");
    println!("  W_sam == W_max:           {:4} / 1000", w_sam_eq_wmax);
    println!("  LB_Rauzy > W_max:         {:4} / 1000", lb_rauzy_beats_wmax);
    println!("  AP_open  > W_max:         {:4} / 1000", ap_open_beats_wmax);
    println!("  2a+rot+Or-Opt == OPT:     {:4} / 1000", opt_2a);
    println!("  Greedy+rot+Or-Opt == OPT: {:4} / 1000", opt_greedy);
    println!("  M0-MultiCut == OPT:       {:4} / 1000", opt_m0);
    println!("  Best heuristic == OPT:    {:4} / 1000", opt_best);
    println!("  Certified 0% (W_max):     {:4} / 1000", cert_wmax_only);
    println!("  Certified 0% (all fast):  {:4} / 1000", cert_all_fast_lb);
    println!("  Certified 0% (+BnB):      {:4} / 1000 (total BnB nodes: {})\n", cert_bnb, total_bnb_nodes);

    // -----------------------------------------------------------------------
    // 2. DualStair(M): LB_Rauzy == OPT strictly beating W_max, W_comp, AP_open
    // -----------------------------------------------------------------------
    let t2 = Instant::now();
    println!("2. MULTI-SCALE PERIODIC STAIRCASE DualStair(M): LB_Rauzy == OPT > W_max, W_comp, AP_open");
    println!(
        "  {:>2}  {:>3}  {:>4}  {:>5}  {:>6}  {:>7}  {:>8}  {:>7}  {:>8}  {:>10}",
        "M", "n", "W", "W_max", "W_comp", "AP_open", "LB_Rauzy", "Gr+OrO", "M0-Multi", "cert_gap"
    );
    for &m in &[5usize, 8, 12, 15] {
        let req = dual_stair(m);
        let res = solve_scs_2approx(&req);
        let w_comp = compute_w_comp(&req);
        let rauzy = compute_lb_rauzy(&req);
        let mc = solve_m0_multicut(&req, 25);
        let sup_g = solve_greedy_fast(&req);
        let (_, ord_g) = trim_superstring(&sup_g, &req);
        let rot_g = best_cyclic_rotation(&ord_g);
        let (sup_groo, _) = improve_or_opt(&rot_g, 3, 50);
        verify_all_contained_linear(&mc.superstring, &req).unwrap();
        assert_eq!(rauzy.lb_rauzy, 6 * m);
        assert_eq!(res.w_max, 4 * m + 2);
        assert_eq!(w_comp, 4 * m + 2);
        assert_eq!(mc.ap_open_lb, 4 * m + 2);
        assert_eq!(mc.superstring.len(), 6 * m);
        if m == 5 {
            assert_eq!(solve_exact_dp(&req), 6 * m);
        }
        println!(
            "  {:>2}  {:>3}  {:>4}  {:>5}  {:>6}  {:>7}  {:>8}  {:>7}  {:>8}  {:>10}",
            m,
            req.len(),
            res.w_bound,
            res.w_max,
            w_comp,
            mc.ap_open_lb,
            rauzy.lb_rauzy,
            sup_groo.len(),
            mc.superstring.len(),
            "0% (OPT)"
        );
    }
    eprintln!("part2_dual_stair_ms={:.1}", t2.elapsed().as_secs_f64() * 1000.0);
    println!();

    // -----------------------------------------------------------------------
    // 3. Local-search and single-cut traps: 3/2 trap and U5(r)
    // -----------------------------------------------------------------------
    let t3 = Instant::now();
    println!("3. LOCAL-SEARCH & SINGLE-CUT TRAPS");
    println!("  3a. 3/2 local-search trap (6 binary strings, OPT = 4k + 3):");
    println!(
        "  {:>2}  {:>4}  {:>5}  {:>9}  {:>9}  {:>8}  {:>7}  {:>9}",
        "k", "OPT", "W_max", "2a+OrOpt+", "Gr+OrOpt+", "M0-Multi", "BnB_OPT", "BnB_nodes"
    );
    for k in 3usize..=8 {
        let req = trap_3_2(k);
        let opt = solve_exact_dp(&req);
        let res = solve_scs_2approx(&req);
        let (_, o2a) = trim_superstring(&res.superstring, &req);
        let (s2a, _) = improve_or_opt_plus(&o2a, 3, 50);
        let g = solve_greedy(&req, 0);
        let (_, og) = trim_superstring(&g, &req);
        let (sg, _) = improve_or_opt_plus(&og, 3, 50);
        let mc = solve_m0_multicut(&req, 25);
        verify_all_contained_linear(&mc.superstring, &req).unwrap();
        let trap_witness = if s2a.len() <= sg.len() { &s2a } else { &sg };
        let bnb = solve_exact_bnb(&req, Some(trap_witness), 20_000, 2_000.0);
        assert_eq!(opt, 4 * k + 3);
        assert_eq!(s2a.len(), 6 * k + 2);
        assert_eq!(sg.len(), 6 * k + 2);
        assert_eq!(mc.superstring.len(), opt);
        assert!(bnb.proven_optimal && bnb.best_len == opt && bnb.nodes > 0);
        println!(
            "  {:>2}  {:>4}  {:>5}  {:>9}  {:>9}  {:>8}  {:>7}  {:>9}",
            k, opt, res.w_max, s2a.len(), sg.len(), mc.superstring.len(), bnb.best_len, bnb.nodes
        );
    }

    println!("\n  3b. U5(r) tandem-repeat flank trap (5 strings, M0-Multi run with 0 local-search passes):");
    println!(
        "  {:>3}  {:>4}  {:>5}  {:>8}  {:>7}  {:>12}  {:>7}",
        "r", "OPT", "W_max", "LB_Rauzy", "Greedy", "M0-Multi(0)", "BnB_OPT"
    );
    for &r in &[10usize, 20, 50] {
        let req = u5_instance(r);
        let opt = solve_exact_dp(&req);
        let res = solve_scs_2approx(&req);
        let rauzy = compute_lb_rauzy(&req);
        let g = solve_greedy_fast(&req);
        let mc = solve_m0_multicut(&req, 0);
        verify_all_contained_linear(&mc.superstring, &req).unwrap();
        let bnb = solve_exact_bnb(&req, Some(&g), 20_000, 2_000.0);
        assert_eq!(mc.raw_multicut_len, opt);
        assert_eq!(mc.superstring.len(), opt);
        assert!(bnb.proven_optimal && bnb.best_len == opt);
        println!(
            "  {:>3}  {:>4}  {:>5}  {:>8}  {:>7}  {:>12}  {:>7}",
            r, opt, res.w_max, rauzy.lb_rauzy, g.len(), mc.superstring.len(), bnb.best_len
        );
    }
    eprintln!("part3_traps_ms={:.1}", t3.elapsed().as_secs_f64() * 1000.0);
    println!();

    // -----------------------------------------------------------------------
    // 4. Compact O(L) linear-memory scaling up to N = 1,000,000 bytes
    // -----------------------------------------------------------------------
    let t4 = Instant::now();
    println!("4. COMPACT O(L) LINEAR-MEMORY SCALING (W_sam + LB_Rauzy + Aho-Corasick Greedy + Verify)");
    println!(
        "  {:<20}  {:>5}  {:>9}  {:>11}  {:>9}  {:>7}  {:>8}  {:>8}  {:>7}",
        "instance", "n_req", "bytes", "substrings", "sam_st", "W_sam", "LB_Rauzy", "Gr+rot", "ratio"
    );
    let large_cases: Vec<(&str, Vec<Vec<u8>>)> = vec![
        ("rand_n1000_L100", synth_random_reads(1000, 100, 101)),
        ("rand_n10000_L100", synth_random_reads(10000, 100, 102)),
        ("vntr_n200_L1000", synth_vntr_reads(20_000, 40, 30, 1000, 200, 201)),
        ("vntr_n500_L2000", synth_vntr_reads(100_000, 60, 40, 2000, 500, 202)),
        ("vntr_n1000_L1000", synth_vntr_reads(100_000, 40, 40, 1000, 1000, 203)),
    ];
    for (name, raw) in &large_cases {
        let tc = Instant::now();
        let req = preprocess_linear(raw);
        let t_pre = tc.elapsed().as_secs_f64() * 1000.0;

        let ts = Instant::now();
        let sam = compute_w_sam_preprocessed(&req);
        let t_sam = ts.elapsed().as_secs_f64() * 1000.0;

        let tr = Instant::now();
        let rauzy = compute_lb_rauzy(&req);
        let t_rauzy = tr.elapsed().as_secs_f64() * 1000.0;

        let tg = Instant::now();
        let (_, ord) = solve_greedy_linear(&req);
        let rot = best_cyclic_rotation(&ord);
        let sup = merge_order(&rot);
        let t_gr = tg.elapsed().as_secs_f64() * 1000.0;

        let tv = Instant::now();
        verify_all_contained_linear(&sup, raw).unwrap();
        let t_ver = tv.elapsed().as_secs_f64() * 1000.0;

        let bytes: usize = req.iter().map(|s| s.len()).sum();
        let best_lb = sam.w_sam.max(rauzy.lb_rauzy);
        assert!(best_lb <= sup.len(), "bound {} > sup {} on {}", best_lb, sup.len(), name);
        let ratio = sup.len() as f64 / best_lb as f64;
        println!(
            "  {:<20}  {:>5}  {:>9}  {:>11}  {:>9}  {:>7}  {:>8}  {:>8}  {:>6.4}x",
            name,
            req.len(),
            bytes,
            rauzy.total_substrings,
            sam.n_states,
            sam.w_sam,
            rauzy.lb_rauzy,
            sup.len(),
            ratio
        );
        eprintln!(
            "part4_{}: pre={:.1}ms sam={:.1}ms rauzy={:.1}ms greedy={:.1}ms verify={:.1}ms total={:.1}ms",
            name,
            t_pre,
            t_sam,
            t_rauzy,
            t_gr,
            t_ver,
            tc.elapsed().as_secs_f64() * 1000.0
        );
    }
    eprintln!("part4_large_ms={:.1}", t4.elapsed().as_secs_f64() * 1000.0);
    eprintln!("total_ms={:.1}", t_all.elapsed().as_secs_f64() * 1000.0);
}
