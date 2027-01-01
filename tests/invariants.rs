//! Checks that need no benchmark run: string helpers, the paper's own example,
//! the chain of inequalities against the exact optimum, and Theorem 4.1's formula.

use scs2approx::exact::solve_exact_dp;
use scs2approx::greedy::{greedy_adversarial_ties, solve_greedy};
use scs2approx::improve::{improve_or_opt, improve_or_opt_plus, merge_order, trim_superstring};
use scs2approx::instances::{counterexample_instance, gap_word, random_instance};
use scs2approx::rng::Rng;
use scs2approx::solver::solve_scs_2approx;
use scs2approx::strings::{contains_subslice, least_period, overlap, preprocess};

fn inst(words: &[&str]) -> Vec<Vec<u8>> {
    words.iter().map(|w| w.as_bytes().to_vec()).collect()
}

#[test]
fn string_helpers() {
    assert_eq!(overlap(b"abcab", b"cabxx"), 3);
    assert_eq!(overlap(b"abc", b"xyz"), 0);
    assert_eq!(least_period(b"abababab"), 2);
    assert_eq!(least_period(b"aaaa"), 1);
    assert_eq!(least_period(b"abcd"), 4);
    // Duplicates and strings contained in another string are dropped.
    assert_eq!(preprocess(&inst(&["abc", "bc", "abc", "xbcx"])), inst(&["abc", "xbcx"]));
    assert_eq!(gap_word(2, &[3, 2], 1), b"001001010".to_vec());
}

#[test]
fn single_periodic_string() {
    // One string a^h: the optimum is a^h itself. Both bounds are tight, the raw output
    // is allowed up to 2W, and the pipeline returns the optimum with its certificate.
    for h in 1..=12 {
        let s = vec![vec![b'a'; h]];
        let res = solve_scs_2approx(&s);
        assert_eq!((res.w_bound, res.w_max), (h, h));
        assert!(res.superstring.len() <= 2 * h);
        let sol = scs2approx::solve(&s);
        assert_eq!(sol.superstring, s[0]);
        assert!(sol.is_certified_optimal());
    }
}

#[test]
fn hand_checked_instance() {
    // OPT is 8: "abcdeabc" contains all three.
    let s = inst(&["abcde", "cdeab", "eabc"]);
    assert_eq!(solve_exact_dp(&s), 8);
    let sol = scs2approx::solve(&s);
    assert_eq!(sol.superstring.len(), 8);
    assert!(sol.w <= sol.lower_bound && sol.lower_bound <= 8);
}

#[test]
fn inequalities_hold_against_the_exact_optimum() {
    let mut rng = Rng::new(7);
    let mut checked = 0;
    while checked < 300 {
        let alpha: &[u8] = [&b"01"[..], &b"abc"[..], &b"ACGT"[..]][checked % 3];
        let s = random_instance(&mut rng, alpha, 3, 9, 3, 9);
        if s.len() < 2 {
            continue;
        }
        checked += 1;
        let res = solve_scs_2approx(&s);
        let opt = solve_exact_dp(&s);
        let (trim, order) = trim_superstring(&res.superstring, &s);
        let (oo, oo_order) = improve_or_opt(&order, 3, 50);
        let (oop, _) = improve_or_opt_plus(&oo_order, 3, 50);
        let gr = solve_greedy(&s, 0);
        assert!(res.w_bound <= res.w_max, "{:?}", s);
        assert!(res.w_max <= opt, "{:?}", s);
        assert!(opt <= oop.len() && oop.len() <= oo.len(), "{:?}", s);
        assert!(oo.len() <= trim.len() && trim.len() <= res.superstring.len(), "{:?}", s);
        assert!(res.superstring.len() <= 2 * res.w_bound, "{:?}", s);
        assert!(opt <= gr.len());
        for x in &s {
            for t in [&res.superstring, &trim, &oo, &oop, &gr] {
                assert!(contains_subslice(t, x));
            }
        }
    }
}

#[test]
fn solver_is_deterministic() {
    let mut rng = Rng::new(99);
    for _ in 0..50 {
        let s = random_instance(&mut rng, b"ab", 4, 10, 4, 10);
        assert_eq!(solve_scs_2approx(&s).superstring, solve_scs_2approx(&s).superstring);
    }
}

#[test]
fn greedy_counterexample_matches_theorem_4_1() {
    for &(r, p) in &[(1usize, 1usize), (2, 1), (2, 4), (3, 6)] {
        let (s, ub, greedy_len) = counterexample_instance(r, p);
        assert_eq!(s.len(), 5 * r);
        let gr = greedy_adversarial_ties(&s, r, p);
        assert_eq!(gr.len(), greedy_len, "(r,P)=({},{})", r, p);
        let sol = scs2approx::solve(&s);
        assert!(sol.lower_bound <= ub);
        assert!(sol.superstring.len() <= gr.len());
        for x in &s {
            assert!(contains_subslice(&sol.superstring, x) && contains_subslice(&gr, x));
        }
    }
}

#[test]
fn cyclic_rotation_fixes_rotated_kmer_path() {
    use scs2approx::improve::{best_cyclic_rotation, merge_order};
    let genome = b"ACGTTGCATGTCGCATGATGCATGAGAGCT";
    let kmers: Vec<Vec<u8>> = genome.windows(10).map(|w| w.to_vec()).collect();
    // Rotate the optimal order by half so Or-Opt(1..3) alone would stall
    let mid = kmers.len() / 2;
    let mut rotated = Vec::new();
    rotated.extend_from_slice(&kmers[mid..]);
    rotated.extend_from_slice(&kmers[..mid]);
    assert!(merge_order(&rotated).len() > genome.len());
    let fixed = best_cyclic_rotation(&rotated);
    assert_eq!(merge_order(&fixed).len(), genome.len());
}

#[test]
fn greedy_fast_matches_reference_byte_for_byte() {
    use scs2approx::greedy::solve_greedy_fast;
    let mut rng = Rng::new(123);
    for i in 0..200 {
        let alpha: &[u8] = [&b"01"[..], &b"abc"[..], &b"ACGT"[..]][i % 3];
        let s = random_instance(&mut rng, alpha, 3, 12, 3, 10);
        if s.len() < 2 {
            continue;
        }
        assert_eq!(solve_greedy_fast(&s), solve_greedy(&s, 0), "mismatch on inst {}", i);
    }
}

#[test]
fn sam_linear_lower_bound_invariants() {
    use scs2approx::counts::compute_forced_counts;
    use scs2approx::sam::compute_w_sam;
    use scs2approx::vocab::Vocab;
    let mut rng = Rng::new(456);
    let mut checked = 0usize;
    let mut eq_wmax = 0usize;
    while checked < 300 {
        let alpha: &[u8] = [&b"01"[..], &b"abc"[..], &b"ACGT"[..]][checked % 3];
        let s = random_instance(&mut rng, alpha, 3, 10, 3, 9);
        if s.len() < 2 {
            continue;
        }
        checked += 1;
        let req = preprocess(&s);
        let vocab = Vocab::build(&req);
        let fc = compute_forced_counts(&vocab);
        let opt = solve_exact_dp(&req);
        let sam = compute_w_sam(&req);
        // Exact GSAM substring-count invariant: every single distinct substring accounted for!
        assert_eq!(sam.n_substrings, vocab.size() - 1, "GSAM substring count mismatch on {:?}", req);
        assert!(sam.w_sam_1 <= sam.w_sam, "w_sam_1 > w_sam");
        assert!(sam.w_sam <= fc.w_max, "W_sam {} > W_max {} on {:?}", sam.w_sam, fc.w_max, req);
        assert!(sam.w_sam <= opt, "W_sam {} > OPT {} on {:?}", sam.w_sam, opt, req);
        if sam.w_sam == fc.w_max {
            eq_wmax += 1;
        }
    }
    // Also check larger shotgun reads (r=24, n=120) and long reads (r=100, n=250)
    for &(g, n, r, rep) in &[(500usize, 120usize, 24usize, 7usize), (2000, 320, 30, 8), (6250, 250, 100, 12)] {
        let (reads, _) = scs2approx::instances::dna_shotgun_reads(g, n, r, rep, 1000);
        let req = preprocess(&reads);
        let vocab = Vocab::build(&req);
        let fc = compute_forced_counts(&vocab);
        let sam = compute_w_sam(&req);
        assert_eq!(sam.n_substrings, vocab.size() - 1);
        assert!(sam.w_sam <= fc.w_max);
        assert_eq!(sam.w_sam, fc.w_max, "W_sam differed from W_max on shotgun G={} r={}", g, r);
    }
    assert!(eq_wmax >= 100, "W_sam matched W_max on only {}/300", eq_wmax);
}

#[test]
fn linear_preprocess_and_greedy_invariants() {
    use scs2approx::linear::{preprocess_linear, solve_greedy_linear};
    let mut rng = Rng::new(789);
    for i in 0..250 {
        let alpha: &[u8] = [&b"01"[..], &b"abc"[..], &b"ACGT"[..]][i % 3];
        // Build raw strings WITH duplicates and substrings before preprocess
        let n = 4 + rng.gen_range(12);
        let mut raw = Vec::with_capacity(n);
        for _ in 0..n {
            let ln = 2 + rng.gen_range(9);
            raw.push((0..ln).map(|_| alpha[rng.gen_range(alpha.len())]).collect::<Vec<u8>>());
        }
        let p_ref = preprocess(&raw);
        let p_lin = preprocess_linear(&raw);
        assert_eq!(p_lin, p_ref, "preprocess_linear mismatch on case {}", i);
        let (sup, ord) = solve_greedy_linear(&p_lin);
        assert_eq!(ord.len(), p_lin.len());
        for s in &raw {
            assert!(contains_subslice(&sup, s), "linear greedy missing input string");
        }
        assert!(scs2approx::linear::verify_all_contained_linear(&sup, &raw).is_ok());
        if sup.len() > 1 {
            // Negative control: dropping the last byte must fail AC containment unless all strings still occur
            let trunc = &sup[..sup.len() - 1];
            let ref_ok = raw.iter().all(|s| contains_subslice(trunc, s));
            assert_eq!(scs2approx::linear::verify_all_contained_linear(trunc, &raw).is_ok(), ref_ok);
        }
        if p_lin.len() <= 14 && !p_lin.is_empty() {
            let opt = solve_exact_dp(&p_lin);
            assert!(sup.len() >= opt);
        }
    }
}

#[test]
fn exact_bnb_matches_held_karp_and_rejects_corrupted_dual() {
    use scs2approx::bnb::{hungarian_full, solve_exact_bnb, verify_ap_dual};
    let mut rng = Rng::new(321);
    let mut checked = 0usize;
    while checked < 200 {
        let alpha: &[u8] = [&b"01"[..], &b"abc"[..], &b"ACGT"[..]][checked % 3];
        let s = random_instance(&mut rng, alpha, 3, 10, 3, 9);
        if s.len() < 2 {
            continue;
        }
        checked += 1;
        let opt = solve_exact_dp(&s);
        let bnb = solve_exact_bnb(&s, None, 20_000, 2000.0);
        assert!(bnb.proven_optimal, "BnB did not prove optimal on small inst {:?}", s);
        assert_eq!(bnb.best_len, opt, "BnB best_len {} != OPT {} on {:?}", bnb.best_len, opt, s);
        assert_eq!(bnb.final_lb, opt, "BnB final_lb {} != OPT {}", bnb.final_lb, opt);
        let sup = bnb.superstring.expect("missing superstring");
        assert_eq!(sup.len(), opt);
        for x in &s {
            assert!(contains_subslice(&sup, x));
        }
    }
    // Also solve the 3/2 local-search trap k=6 (where both 2-approx+Or-Opt and Greedy+Or-Opt stall at 38)
    let trap = inst(&[
        "01111110",
        "10111110",
        "111110111111111111",
        "111111011111111111",
        "1111111111011111",
        "1111111111101111",
    ]);
    let res = solve_exact_bnb(&trap, None, 10_000, 1000.0);
    assert!(res.proven_optimal && res.best_len == 27 && res.final_lb == 27);

    // Negative control: corrupted AP dual potential must fail verify_ap_dual
    let cost = vec![vec![1i64 << 45, 0, 0], vec![4, 1i64 << 45, 2], vec![5, 3, 1i64 << 45]];
    let (val, _, _, mut u, v) = hungarian_full(&cost).unwrap();
    assert!(verify_ap_dual(&cost, &u, &v, val).is_ok());
    u[0] += 1;
    assert!(verify_ap_dual(&cost, &u, &v, val).is_err());
}


#[test]
fn lb_rauzy_and_apsp_invariants() {
    use scs2approx::rauzy::{all_pairs_overlaps, compute_lb_rauzy};
    use scs2approx::vocab::Vocab;
    let mut rng = Rng::new(2026);
    let mut checked = 0usize;
    while checked < 250 {
        let alpha: &[u8] = [&b"01"[..], &b"abc"[..], &b"ACGT"[..]][checked % 3];
        let s = random_instance(&mut rng, alpha, 3, 10, 3, 9);
        if s.len() < 2 {
            continue;
        }
        checked += 1;
        let req = preprocess(&s);
        let vocab = Vocab::build(&req);
        let opt = solve_exact_dp(&req);
        let r = compute_lb_rauzy(&req);
        assert_eq!(r.total_substrings as usize, vocab.size() - 1, "substring count mismatch");
        assert!(r.lb_rauzy <= opt, "LB_Rauzy {} > OPT {} on {:?}", r.lb_rauzy, opt, req);
        let (ov, _) = all_pairs_overlaps(&req);
        let n = req.len();
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    assert_eq!(ov[i * n + j] as usize, overlap(&req[i], &req[j]));
                }
            }
        }
    }
    // DualStair(M=5, 8): LB_Rauzy == exact OPT == 6M, strictly exceeding W_max = 4M + 2
    for &m in &[5usize, 8usize] {
        let mut s = Vec::new();
        for j in 0..=m {
            s.push(format!("{}1{}", "0".repeat(m - j), "0".repeat(j)).into_bytes());
        }
        for j in 0..=2 * m {
            s.push(format!("{}0{}", "1".repeat(2 * m - j), "1".repeat(j)).into_bytes());
        }
        let req = preprocess(&s);
        let r = compute_lb_rauzy(&req);
        let res = solve_scs_2approx(&req);
        assert_eq!(res.w_max, 4 * m + 2);
        assert_eq!(r.lb_rauzy, 6 * m);
    }
}

#[test]
fn m0_multicut_invariants_and_u5_recovery() {
    use scs2approx::multicut::solve_m0_multicut;
    let mut rng = Rng::new(2027);
    let mut checked = 0usize;
    while checked < 200 {
        let alpha: &[u8] = [&b"01"[..], &b"abc"[..], &b"ACGT"[..]][checked % 3];
        let s = random_instance(&mut rng, alpha, 3, 10, 3, 9);
        if s.len() < 2 {
            continue;
        }
        checked += 1;
        let req = preprocess(&s);
        let opt = solve_exact_dp(&req);
        let mc = solve_m0_multicut(&req, 25);
        assert!(mc.ap_open_lb <= opt, "AP_open {} > OPT {}", mc.ap_open_lb, opt);
        assert!(opt <= mc.final_len && mc.final_len <= mc.raw_multicut_len);
        for x in &req {
            assert!(contains_subslice(&mc.superstring, x));
        }
    }
    // U5(r=5, 20) & U5_eq(r=5): M0-MultiCut recovers exact OPT (57, 162, 61)
    for &(rv, exp_opt) in &[(5usize, 57usize), (20, 162)] {
        let w = "0000001".repeat(rv);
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
        let req = preprocess(&u5);
        let mc = solve_m0_multicut(&req, 0);
        assert_eq!(mc.raw_multicut_len, exp_opt);
        for x in &u5 {
            assert!(contains_subslice(&mc.superstring, x));
        }
    }
    let w5 = "0000001".repeat(5);
    let u5_eq: Vec<Vec<u8>> = [
        format!("0001{}0000", w5),
        format!("01{}000000", w5),
        format!("01{}000110", w5),
        format!("1{}0001101", w5),
        format!("10101{}000", w5),
    ]
    .iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();
    let mc_eq = solve_m0_multicut(&preprocess(&u5_eq), 0);
    assert_eq!(mc_eq.raw_multicut_len, 61);
}

#[test]
fn non_substring_free_and_edge_case_audit_regressions() {
    use scs2approx::bnb::solve_exact_bnb;
    use scs2approx::multicut::{compute_ap_open, solve_m0_multicut, solve_min_cycle_cover};

    // Non-substring-free inputs must return true OPT (not inflated bounds).
    let sub_case = inst(&["abc", "b"]);
    assert_eq!(compute_ap_open(&sub_case), 3);
    let mc1 = solve_m0_multicut(&sub_case, 10);
    assert_eq!(mc1.ap_open_lb, 3);
    assert_eq!(mc1.final_len, 3);
    let bnb1 = solve_exact_bnb(&sub_case, None, 1000, 1000.0);
    assert!(bnb1.proven_optimal && bnb1.best_len == 3 && bnb1.final_lb == 3);

    let dup_case = inst(&["a", "a"]);
    assert_eq!(compute_ap_open(&dup_case), 1);
    let mc2 = solve_m0_multicut(&dup_case, 10);
    assert_eq!(mc2.ap_open_lb, 1);
    assert_eq!(mc2.final_len, 1);
    let bnb2 = solve_exact_bnb(&dup_case, None, 1000, 1000.0);
    assert!(bnb2.proven_optimal && bnb2.best_len == 1 && bnb2.final_lb == 1);

    // n == 1 with allow_self_loops == false is infeasible.
    let single = inst(&["abc"]);
    let (assign, cost) = solve_min_cycle_cover(&single, &[0u32], false);
    assert!(assign.is_empty() && cost == i64::MAX);

    // Exact merged-cycle min-overlap check on {aab, aba, baa} (OPT = 5).
    let cyc_case = inst(&["aab", "aba", "baa"]);
    let mc3 = solve_m0_multicut(&cyc_case, 0);
    assert_eq!(mc3.final_len, 5);
}

#[test]
#[should_panic(expected = "initial_witness does not contain all input strings")]
fn bnb_rejects_invalid_initial_witness() {
    use scs2approx::bnb::solve_exact_bnb;
    let s = inst(&["ab", "cd"]);
    let _ = solve_exact_bnb(&s, Some(b"ab"), 1000, 1000.0);
}

#[test]
fn sam_euler_and_equal_len_fastpath_invariants() {
    use scs2approx::improve::improve_or_opt_preprocessed;
    use scs2approx::linear::{preprocess_linear, verify_all_contained_linear};
    use scs2approx::sam::build_sam_model;

    let mut rng = Rng::new(2028);
    let mut checked = 0usize;
    while checked < 500 {
        let alpha: &[u8] = [&b"01"[..], &b"abc"[..], &b"ACGT"[..]][checked % 3];
        let s = random_instance(&mut rng, alpha, 3, 10, 3, 9);
        if s.len() < 2 {
            continue;
        }
        checked += 1;
        let req = preprocess_linear(&s);
        let opt = solve_exact_dp(&req);
        let model = build_sam_model(&req);
        let euler = model.solve_euler(&req);
        assert_eq!(euler.total_up_edges, model.bounds.w_sam_1);
        assert!(euler.superstring.len() >= opt, "euler < OPT on {:?}", req);
        assert_eq!(euler.order.len(), req.len());
        assert!(verify_all_contained_linear(&euler.superstring, &s).is_ok());

        // Fast SA-IS Or-Opt must match naive Or-Opt length and stay valid.
        let (oo_fast, _) = improve_or_opt_preprocessed(&euler.order, 3, 10);
        let (oo_ref, _) = improve_or_opt(&euler.order, 3, 10);
        assert_eq!(oo_fast.len(), oo_ref.len());
        assert!(verify_all_contained_linear(&oo_fast, &s).is_ok());
    }

    // Equal-length k-mer De Bruijn genome with repeats: Euler SAM hits exact OPT == W_sam!
    let mut genome = Vec::new();
    let motif = b"ACGTTGCATGCA";
    genome.extend_from_slice(b"GGCTAACGTA");
    genome.extend_from_slice(motif);
    genome.extend_from_slice(b"TTACGGATCC");
    genome.extend_from_slice(motif);
    genome.extend_from_slice(b"CGATAGCTAG");
    let kmers: Vec<Vec<u8>> = genome.windows(11).map(|w| w.to_vec()).collect();
    let req_k = preprocess_linear(&kmers);
    assert_eq!(req_k, preprocess(&kmers));
    let model_k = build_sam_model(&req_k);
    let euler_k = model_k.solve_euler(&req_k);
    assert_eq!(euler_k.superstring.len(), model_k.bounds.w_sam);
    assert!(verify_all_contained_linear(&euler_k.superstring, &kmers).is_ok());

    // Equal-length negative control: dropping the last byte must be caught by exact window verifier.
    let trunc = &euler_k.superstring[..euler_k.superstring.len() - 1];
    assert!(verify_all_contained_linear(trunc, &kmers).is_err());

    // Chukhin (r=4, P=8): Euler SAM recovers exact OPT = 698 (<= paper ub 701) without full trie!
    let (chuk, ub, _) = counterexample_instance(4, 8);
    let req_c = preprocess_linear(&chuk);
    let euler_c = build_sam_model(&req_c).solve_euler(&req_c);
    assert_eq!(euler_c.superstring.len(), 698);
    assert!(euler_c.superstring.len() <= ub);
    assert!(verify_all_contained_linear(&euler_c.superstring, &chuk).is_ok());

    // U5(r=20): O(L) Euler SAM 2-cut splicing recovers exact OPT = 162 directly (zero M0-MultiCut)!
    let w20 = "0000001".repeat(20);
    let u5: Vec<Vec<u8>> = [
        format!("001{}0000", w20),
        format!("01{}000000", w20),
        format!("01{}0001", w20),
        format!("1{}00011", w20),
        format!("101{}000", w20),
    ]
    .iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();
    let req_u5 = preprocess_linear(&u5);
    let euler_u5 = build_sam_model(&req_u5).solve_euler(&req_u5);
    assert!(verify_all_contained_linear(&euler_u5.superstring, &u5).is_ok());
    assert!(euler_u5.superstring.len() <= 162, "U5(20) euler_sam got {}", euler_u5.superstring.len());

    // solve_m0_multicut_preprocessed early-exit when best_ub == ap_open_lb
    let mc_skip = scs2approx::multicut::solve_m0_multicut_preprocessed(&req_k, 10, Some(euler_k.superstring.len()));
    assert!(mc_skip.ap_open_lb <= euler_k.superstring.len());
}

#[test]
fn sam_period_rule_matches_exact_vocab_and_dp() {
    use scs2approx::counts::compute_forced_counts;
    use scs2approx::linear::{preprocess_linear, verify_all_contained_linear};
    use scs2approx::sam::build_sam_model;
    use scs2approx::vocab::Vocab;

    // Example where non-least primitive period fires: {"aabaa", "baaab"} -> W=6, OPT=7.
    let ex = inst(&["aabaa", "baaab"]);
    let req_ex = preprocess_linear(&ex);
    let fc_ex = compute_forced_counts(&Vocab::build(&req_ex));
    let mut sam_ex = build_sam_model(&req_ex);
    assert!(sam_ex.bounds.w_sam_1 < fc_ex.w_bound);
    let raised = sam_ex.apply_period_rule(&req_ex);
    assert!(raised);
    assert_eq!(sam_ex.bounds.w_sam_1, fc_ex.w_bound);
    assert_eq!(sam_ex.bounds.w_sam, fc_ex.w_max);
    assert_eq!(sam_ex.bounds.w_sam_1, 6);

    // Exhaustive differential fuzz: 3,000 random binary/ternary/DNA + periodic instances.
    // Must match O(L^2) full-vocabulary OpenAI W and W_max BIT-FOR-BIT and satisfy <= OPT.
    let mut rng = Rng::new(2029);
    let mut checked = 0usize;
    let mut period_fired = 0usize;
    while checked < 3000 {
        let mode = checked % 4;
        let s = if mode == 3 {
            // Periodic/tandem biased binary instance to trigger period rules frequently
            let n = 2 + rng.gen_range(6);
            let mut v = Vec::with_capacity(n);
            let motifs = [&b"01"[..], &b"001"[..], &b"010"[..], &b"0001"[..]];
            let m = motifs[rng.gen_range(motifs.len())];
            for _ in 0..n {
                let mut w = Vec::new();
                if rng.gen_range(2) == 0 {
                    w.push(b'0' + (rng.gen_range(2) as u8));
                }
                let reps = 1 + rng.gen_range(3);
                for _ in 0..reps {
                    w.extend_from_slice(m);
                }
                let cut = rng.gen_range(m.len());
                w.extend_from_slice(&m[..cut]);
                if rng.gen_range(2) == 0 {
                    w.push(b'0' + (rng.gen_range(2) as u8));
                }
                v.push(w);
            }
            v
        } else {
            let alpha: &[u8] = [&b"01"[..], &b"abc"[..], &b"ACGT"[..]][mode];
            random_instance(&mut rng, alpha, 2, 9, 2, 10)
        };
        let req = preprocess_linear(&s);
        if req.len() < 2 {
            continue;
        }
        checked += 1;
        let vocab = Vocab::build(&req);
        let fc = compute_forced_counts(&vocab);
        let mut sam = build_sam_model(&req);
        let w_before = sam.bounds.w_sam;
        let raised = sam.apply_period_rule(&req);
        if raised {
            period_fired += 1;
        }
        assert_eq!(
            sam.bounds.w_sam_1, fc.w_bound,
            "W mismatch on req={:?}: sam={} vocab={}",
            req, sam.bounds.w_sam_1, fc.w_bound
        );
        assert_eq!(
            sam.bounds.w_sam, fc.w_max,
            "W_max mismatch on req={:?}: sam={} vocab={}",
            req, sam.bounds.w_sam, fc.w_max
        );
        assert!(sam.bounds.w_sam >= w_before);
        if req.len() <= 10 {
            let opt = solve_exact_dp(&req);
            assert!(
                sam.bounds.w_sam <= opt,
                "W_max ({}) > OPT ({}) on {:?}",
                sam.bounds.w_sam, opt, req
            );
        }
        if raised {
            let e = sam.solve_euler(&req);
            assert_eq!(e.total_up_edges, sam.bounds.w_sam_1);
            assert!(verify_all_contained_linear(&e.superstring, &s).is_ok());
        }
    }
    assert!(
        period_fired >= 50,
        "Expected period rule to fire frequently in fuzz, fired only {} times",
        period_fired
    );
}

#[test]
fn kmer_dbg_matches_sam_and_dp_invariants() {
    use scs2approx::kmer::{solve_kmer_dbg, verify_kmer_contained_2bit};
    use scs2approx::linear::{preprocess_linear, verify_all_contained_linear};
    use scs2approx::sam::build_sam_model;

    let mut rng = Rng::new(2031);
    let dna = b"ACGT";
    // 1. Differential test across 500 random equal-length DNA k-mer sets (k = 2..10):
    //    W_sam_1 and W_sam must match build_sam_model bit-for-bit and stay <= exact DP OPT.
    for case in 0..500 {
        let k = 2 + (case % 9);
        let n_raw = 2 + rng.gen_range(8);
        let mut s = Vec::with_capacity(n_raw);
        // Half from a random genome (high overlap), half independent random k-mers
        if case % 2 == 0 {
            let glen = k + 2 + rng.gen_range(20);
            let genome: Vec<u8> = (0..glen).map(|_| dna[rng.gen_range(4)]).collect();
            for _ in 0..n_raw {
                let p = rng.gen_range(glen - k + 1);
                s.push(genome[p..p + k].to_vec());
            }
        } else {
            for _ in 0..n_raw {
                s.push((0..k).map(|_| dna[rng.gen_range(4)]).collect());
            }
        }
        let req = preprocess_linear(&s);
        if req.len() < 2 {
            continue;
        }
        let sam = build_sam_model(&req);
        let dbg = solve_kmer_dbg(&req).expect("ACGT k-mer set should trigger kmer DBG fast path");
        assert_eq!(dbg.w_sam_1, sam.bounds.w_sam_1, "w_sam_1 mismatch on {:?}", req);
        assert_eq!(dbg.w_sam, sam.bounds.w_sam, "w_sam mismatch on {:?}", req);
        assert!(dbg.superstring.len() >= dbg.w_sam);
        assert!(verify_all_contained_linear(&dbg.superstring, &s).is_ok());
        assert!(verify_kmer_contained_2bit(&dbg.superstring, &s).unwrap().is_ok());
        if req.len() <= 10 {
            let opt = solve_exact_dp(&req);
            assert!(dbg.w_sam <= opt);
            assert!(dbg.superstring.len() >= opt);
        }
    }

    // 2. Boundary k values: k = 31, 32 (u64), k = 33, 63, 64 (u128).
    for &k in &[31usize, 32, 33, 63, 64] {
        let glen = k + 40;
        let genome: Vec<u8> = (0..glen).map(|_| dna[rng.gen_range(4)]).collect();
        let kms: Vec<Vec<u8>> = genome.windows(k).map(|w| w.to_vec()).collect();
        let req = preprocess_linear(&kms);
        let sam = build_sam_model(&req);
        let dbg = solve_kmer_dbg(&req).expect("boundary k should run kmer DBG");
        assert_eq!(dbg.w_sam_1, sam.bounds.w_sam_1);
        assert_eq!(dbg.w_sam, sam.bounds.w_sam);
        assert_eq!(dbg.superstring.len(), dbg.w_sam);
        assert!(verify_all_contained_linear(&dbg.superstring, &kms).is_ok());
        // Negative control: truncating 1 byte must be caught
        let trunc = &dbg.superstring[..dbg.superstring.len() - 1];
        assert!(verify_all_contained_linear(trunc, &kms).is_err());
    }
}

#[test]
fn cyclic_scs_exact_dp_bnb_and_negative_controls() {
    use scs2approx::counts::compute_forced_counts;
    use scs2approx::linear::preprocess_linear;
    use scs2approx::variants::{
        certify_cyclic, solve_exact_bnb_cyclic, solve_exact_dp_cyclic, verify_all_contained_cyclic,
    };
    use scs2approx::vocab::Vocab;

    // 1. Hand-checked cyclic wrap strictly beats open SCS: {AB, BC, CA} -> OPT_cyc = 8 < OPT_open = 10.
    let tri = inst(&["AAACC", "CCGGG", "GGGAA"]);
    let opt_open = solve_exact_dp(&tri);
    let opt_cyc = solve_exact_dp_cyclic(&tri);
    assert_eq!(opt_open, 10);
    assert_eq!(opt_cyc, 8);
    let c = certify_cyclic(&tri, true, true).expect("cyclic tri failed");
    assert_eq!(c.superstring.len(), 8);
    assert_eq!(c.lb, 8);

    // 2. Period-rule negative control: {"aabaa", "baaab"} has open W_period = 6 > OPT_cyc = 4!
    //    ("aaab" wraps cyclically as "aaabaaab", containing both "aabaa" and "baaab").
    //    Verifies why cyclic mode uses W_sam_1 (<= OPT_cyc), NOT W_period.
    let per_case = inst(&["aabaa", "baaab"]);
    let fc = compute_forced_counts(&Vocab::build(&preprocess_linear(&per_case)));
    let opt_per_cyc = solve_exact_dp_cyclic(&per_case);
    assert_eq!(fc.w_bound, 6);
    assert_eq!(opt_per_cyc, 4);
    let cp = certify_cyclic(&per_case, true, true).expect("cyclic period case failed");
    assert_eq!(cp.superstring.len(), 4);
    assert_eq!(cp.lb, 4);
    assert!(cp.w_sam_1 <= 4);

    // 3. Single periodic string: {"ababa"} -> OPT_cyc = 2 ("ab").
    let single_per = inst(&["ababa"]);
    assert_eq!(solve_exact_dp_cyclic(&single_per), 2);
    let cs = certify_cyclic(&single_per, true, true).expect("single periodic cyclic failed");
    assert_eq!(cs.superstring.len(), 2);
    assert_eq!(cs.lb, 2);

    // 4. Differential fuzz: 250 random binary/DNA instances verified against exact Cyclic Held-Karp DP.
    let mut rng = Rng::new(2032);
    for case in 0..250 {
        let alpha: &[u8] = if case % 2 == 0 { b"01" } else { b"ACGT" };
        let s = random_instance(&mut rng, alpha, 2, 8, 3, 9);
        let opt = solve_exact_dp_cyclic(&s);
        let cert = certify_cyclic(&s, true, true).expect("cyclic certify failed");
        assert!(cert.w_sam_1 <= opt, "W_sam_1 ({}) > OPT_cyc ({}) on {:?}", cert.w_sam_1, opt, s);
        assert!(cert.lb <= opt, "LB_cyc ({}) > OPT_cyc ({}) on {:?}", cert.lb, opt, s);
        assert_eq!(cert.superstring.len(), opt, "exact cyclic BnB != DP on {:?}", s);
        assert_eq!(cert.lb, opt, "exact cyclic BnB did not prove OPT on {:?}", s);
        assert!(verify_all_contained_cyclic(&cert.superstring, &s).is_ok());

        // Also test standalone solve_exact_bnb_cyclic without initial witness on first 60 cases.
        if case < 60 {
            let bnb = solve_exact_bnb_cyclic(&s, None, 20_000, 5000.0);
            assert!(bnb.proven_optimal && bnb.best_len == opt && bnb.final_lb == opt);
        }
    }
}

#[test]
fn dna_scs_rc_exact_dp_bnb_and_negative_controls() {
    use scs2approx::variants::{
        certify_rc, compute_ap_rc_lb, compute_w_sam_rc, preprocess_rc, reverse_complement,
        solve_exact_bnb_rc, solve_exact_dp_rc, verify_all_contained_rc,
    };

    // 1. Cross-strand RC strictly beats open SCS: {AAAACCCC, AAAAGGGG} (rc(AAAAGGGG)=CCCCTTTT)
    //    OPT_open = 16, OPT_RC = 12 ("AAAACCCCTTTT").
    let cross = inst(&["AAAACCCC", "AAAAGGGG"]);
    assert_eq!(solve_exact_dp(&cross), 16);
    assert_eq!(solve_exact_dp_rc(&cross).unwrap(), 12);
    let cr = certify_rc(&cross, true, true).expect("rc cross failed");
    assert_eq!(cr.superstring.len(), 12);
    assert_eq!(cr.lb, 12);
    assert!(verify_all_contained_rc(&cr.superstring, &cross).is_ok());

    // 2. Palindrome + duplicate RC handling:
    //    {"ACGT", "ACGTTT", "AAACGT"} -> "ACGT" == rc("ACGT"), "ACGTTT" == rc("AAACGT"), OPT_RC = 6.
    //    Adding distinct palindrome "TGCA" gives OPT_RC = 9 ("ACGTTTGCA").
    let pal = inst(&["ACGT", "ACGTTT", "AAACGT"]);
    assert_eq!(solve_exact_dp_rc(&pal).unwrap(), 6);
    let cp = certify_rc(&pal, true, true).expect("rc palindrome failed");
    assert_eq!(cp.superstring.len(), 6);
    assert_eq!(cp.lb, 6);
    let pal2 = inst(&["ACGT", "TGCA", "ACGTTT", "AAACGT"]);
    assert_eq!(solve_exact_dp_rc(&pal2).unwrap(), 9);
    let cp2 = certify_rc(&pal2, true, true).expect("rc two-palindrome failed");
    assert_eq!(cp2.superstring.len(), 9);
    assert_eq!(cp2.lb, 9);

    // 3. Non-ACGT byte rejected cleanly (negative control).
    assert!(certify_rc(&inst(&["ACGTN"]), true, false).is_err());
    assert!(reverse_complement(b"ACGTZ").is_err());

    // 4. Differential fuzz: 200 random DNA instances (including cross-strand & palindromes)
    //    verified against exact Held-Karp SCS-RC DP!
    let mut rng = Rng::new(2033);
    let mut strict_rc_wins = 0usize;
    for _ in 0..200 {
        let s = random_instance(&mut rng, b"ACGT", 2, 7, 3, 8);
        let opt_open = solve_exact_dp(&s);
        let opt_rc = solve_exact_dp_rc(&s).unwrap();
        assert!(opt_rc <= opt_open);
        if opt_rc < opt_open {
            strict_rc_wins += 1;
        }
        let req = preprocess_rc(&s).unwrap();
        let w_rc = compute_w_sam_rc(&req);
        let ap_rc = compute_ap_rc_lb(&req);
        assert!(w_rc <= opt_rc, "W_sam_RC ({}) > OPT_RC ({}) on {:?}", w_rc, opt_rc, s);
        assert!(ap_rc <= opt_rc, "AP_RC ({}) > OPT_RC ({}) on {:?}", ap_rc, opt_rc, s);

        let cert = certify_rc(&s, true, true).expect("rc certify failed");
        assert!(cert.lb <= opt_rc);
        assert_eq!(cert.superstring.len(), opt_rc, "exact RC BnB != DP on {:?}", s);
        assert_eq!(cert.lb, opt_rc, "exact RC BnB did not prove OPT on {:?}", s);
        assert!(verify_all_contained_rc(&cert.superstring, &s).is_ok());
    }
    assert!(strict_rc_wins >= 40, "Expected >= 40 strict RC < open wins, got {}", strict_rc_wins);

    // Standalone exact RC BnB without initial witness on a non-trivial 6-read cross-strand set.
    let hard = inst(&["AACCTT", "AAGGTT", "CCTTGG", "TTGGCC", "GGCCAA", "TTAACC"]);
    let opt_h = solve_exact_dp_rc(&hard).unwrap();
    let bnb_h = solve_exact_bnb_rc(&hard, None, 20_000, 5000.0).unwrap();
    assert!(bnb_h.proven_optimal && bnb_h.best_len == opt_h && bnb_h.final_lb == opt_h);
}

#[test]
fn sparse_milp_matches_exact_dp_across_open_cyclic_rc() {
    use scs2approx::linear::verify_all_contained_linear;
    use scs2approx::milp::{solve_exact_milp_cyclic, solve_exact_milp_open, solve_exact_milp_rc};
    use scs2approx::variants::{
        solve_exact_dp_cyclic, solve_exact_dp_rc, verify_all_contained_cyclic,
        verify_all_contained_rc,
    };

    // 1. 120 random Open SCS instances vs Held-Karp exact DP (no initial witness!).
    let mut rng = Rng::new(2041);
    for _ in 0..120 {
        let s = random_instance(&mut rng, b"ab", 2, 9, 3, 9);
        let opt = solve_exact_dp(&s);
        let res = solve_exact_milp_open(&s, None, 600, 10_000, 5000.0).unwrap();
        assert!(res.proven_optimal, "Open MILP did not prove OPT on {:?}", s);
        assert_eq!(res.best_len, opt, "Open MILP len != DP on {:?}", s);
        assert_eq!(res.final_lb, opt, "Open MILP lb != DP on {:?}", s);
        assert!(verify_all_contained_linear(res.superstring.as_ref().unwrap(), &s).is_ok());
    }

    // 2. 120 random Cyclic SCS instances vs Held-Karp Cyclic exact DP (no initial witness!).
    let mut rng_c = Rng::new(2042);
    for _ in 0..120 {
        let s = random_instance(&mut rng_c, b"abc", 2, 9, 3, 9);
        let opt = solve_exact_dp_cyclic(&s);
        let res = solve_exact_milp_cyclic(&s, None, 600, 10_000, 5000.0).unwrap();
        assert!(res.proven_optimal, "Cyclic MILP did not prove OPT on {:?}", s);
        assert_eq!(res.best_len, opt, "Cyclic MILP len != DP on {:?}", s);
        assert_eq!(res.final_lb, opt, "Cyclic MILP lb != DP on {:?}", s);
        assert!(verify_all_contained_cyclic(res.superstring.as_ref().unwrap(), &s).is_ok());
    }

    // 3. 120 random DNA SCS-RC instances (cross-strand + palindromes) vs exact RC DP (no witness!).
    let mut rng_r = Rng::new(2043);
    for _ in 0..120 {
        let s = random_instance(&mut rng_r, b"ACGT", 2, 7, 3, 8);
        let opt = solve_exact_dp_rc(&s).unwrap();
        let res = solve_exact_milp_rc(&s, None, 600, 10_000, 5000.0).unwrap().unwrap();
        assert!(res.proven_optimal, "RC MILP did not prove OPT on {:?}", s);
        assert_eq!(res.best_len, opt, "RC MILP len != DP on {:?}", s);
        assert_eq!(res.final_lb, opt, "RC MILP lb != DP on {:?}", s);
        assert!(verify_all_contained_rc(res.superstring.as_ref().unwrap(), &s).is_ok());
    }
}

#[test]
fn kmer_rc_fastpath_and_fmsi_mask_invariants() {
    use scs2approx::kmer_rc::{format_masked_superstring, solve_kmer_dbg_rc, MaskMode};
    use scs2approx::variants::{
        compute_w_sam_rc, preprocess_rc, reverse_complement, solve_exact_dp_rc,
        verify_all_contained_rc,
    };
    use std::collections::HashSet;

    let decode_masked = |masked: &[u8], k: usize, is_rc: bool| -> HashSet<Vec<u8>> {
        let mut set = HashSet::new();
        // Trailing k - 1 chars must all be lowercase.
        for &b in &masked[masked.len() - (k - 1)..] {
            assert!(b.is_ascii_lowercase(), "trailing mask char must be lowercase");
        }
        let up: Vec<u8> = masked.iter().map(|b| b.to_ascii_uppercase()).collect();
        for i in 0..=masked.len() - k {
            if masked[i].is_ascii_uppercase() {
                let km = up[i..i + k].to_vec();
                let key = if is_rc {
                    let rc = reverse_complement(&km).unwrap();
                    if km <= rc { km } else { rc }
                } else {
                    km
                };
                set.insert(key);
            }
        }
        set
    };

    // 1. 400 random DNA k-mer sets (k = 2..=8, including even-k palindromes) checked against
    //    compute_w_sam_rc, exact RC DP, independent Aho-Corasick RC verify, and FMSI mask round-trip.
    let mut rng = Rng::new(2051);
    for _ in 0..400 {
        let k = 2 + (rng.next_u64() as usize % 7); // 2..=8
        let n = 2 + (rng.next_u64() as usize % 7); // 2..=8
        let mut s = Vec::with_capacity(n);
        for _ in 0..n {
            let mut km = Vec::with_capacity(k);
            for _ in 0..k {
                km.push(b"ACGT"[(rng.next_u64() as usize) & 3]);
            }
            s.push(km);
        }
        let req = preprocess_rc(&s).unwrap();
        let w_sam_ref = compute_w_sam_rc(&req);
        let opt_rc = solve_exact_dp_rc(&s).unwrap();

        let krc = solve_kmer_dbg_rc(&s).expect("solve_kmer_dbg_rc failed");
        assert_eq!(krc.n_canon, req.len());
        assert!(
            krc.w_sam_rc >= w_sam_ref && krc.w_sam_rc <= opt_rc,
            "2-bit W_sam_RC ({}) out of [ref={}, opt={}] on {:?}",
            krc.w_sam_rc,
            w_sam_ref,
            opt_rc,
            s
        );
        assert!(krc.superstring.len() >= opt_rc);
        assert!(verify_all_contained_rc(&krc.superstring, &s).is_ok());

        // Round-trip FMSI case-masked superstring (MinOnes and MaxOnes, RC mode).
        let expected_rc: HashSet<Vec<u8>> = req
            .iter()
            .map(|km| {
                let rc = reverse_complement(km).unwrap();
                if *km <= rc { km.clone() } else { rc }
            })
            .collect();
        let (m_min, ones_min) =
            format_masked_superstring(&krc.superstring, &s, true, MaskMode::MinOnes).unwrap();
        assert_eq!(ones_min, expected_rc.len());
        assert_eq!(decode_masked(&m_min, k, true), expected_rc);

        let (m_max, ones_max) =
            format_masked_superstring(&krc.superstring, &s, true, MaskMode::MaxOnes).unwrap();
        assert!(ones_max >= ones_min);
        assert_eq!(decode_masked(&m_max, k, true), expected_rc);

        // Negative control: flipping any uppercase char in MinOnes mask breaks exact set recovery.
        if let Some(pos) = m_min.iter().position(|b| b.is_ascii_uppercase()) {
            let mut corrupted = m_min.clone();
            corrupted[pos] = corrupted[pos].to_ascii_lowercase();
            assert_ne!(decode_masked(&corrupted, k, true), expected_rc);
        }
    }

    // 2. Boundary k = 31 (u64 max), k = 32 (u128 min), k = 33, and k = 63 (u128 max) with palindromes.
    let mut rng_b = Rng::new(2052);
    for &k in &[31usize, 32, 33, 63] {
        let mut g = Vec::with_capacity(k + 80);
        for _ in 0..(k + 80) {
            g.push(b"ACGT"[(rng_b.next_u64() as usize) & 3]);
        }
        let mut kmers: Vec<Vec<u8>> = (0..=80)
            .map(|i| {
                let km = g[i..i + k].to_vec();
                if i % 2 == 0 { km } else { reverse_complement(&km).unwrap() }
            })
            .collect();
        // Add an explicit even-k palindrome for k = 32.
        if k == 32 {
            let half = b"ACGTACGTACGTACGT";
            let mut pal = half.to_vec();
            pal.extend_from_slice(&reverse_complement(half).unwrap());
            kmers.push(pal);
        }
        let krc = solve_kmer_dbg_rc(&kmers).expect("boundary kmer_dbg_rc failed");
        let req = preprocess_rc(&kmers).unwrap();
        assert_eq!(krc.w_sam_rc, compute_w_sam_rc(&req).max((k - 1) + req.len()));
        assert!(verify_all_contained_rc(&krc.superstring, &kmers).is_ok());
        // On a contiguous genome (k=31,33,63), 2-bit BiGreedy must recover exact OPT!
        if k != 32 {
            assert_eq!(krc.superstring.len(), g.len());
            assert_eq!(krc.w_sam_rc, g.len());
        }
        let (masked, ones) =
            format_masked_superstring(&krc.superstring, &kmers, true, MaskMode::MinOnes).unwrap();
        assert_eq!(ones, req.len());
        assert_eq!(masked.len(), krc.superstring.len());
    }
}

#[test]
fn streaming_2bit_kmer_ingestion_matches_extracted_exact() {
    use scs2approx::kmer::{solve_kmer_dbg, solve_kmer_dbg_from_seqs};
    use scs2approx::kmer_rc::{
        format_masked_superstring, format_masked_superstring_from_seqs, solve_kmer_dbg_rc,
        solve_kmer_dbg_rc_from_seqs, MaskMode,
    };
    use scs2approx::linear::preprocess_linear;
    use scs2approx::variants::verify_all_contained_rc;

    let mut rng = Rng::new(2061);
    for &k in &[4usize, 15, 31, 32, 33, 63] {
        // Multi-contig sequence with lowercase bases and 'N' gaps to exercise acgt_only streaming.
        let mut seqs: Vec<Vec<u8>> = Vec::new();
        for c in 0..3 {
            let mut s = Vec::with_capacity(k + 50);
            for i in 0..(k + 45) {
                if i == k + 10 && c == 1 {
                    s.push(b'N');
                } else {
                    let b = b"ACGTacgt"[(rng.next_u64() as usize) & 7];
                    s.push(b);
                }
            }
            seqs.push(s);
        }

        // Reference extraction (acgt_only = true).
        let mut extracted: Vec<Vec<u8>> = Vec::new();
        for s in &seqs {
            let up: Vec<u8> = s.iter().map(|b| b.to_ascii_uppercase()).collect();
            let mut run = 0usize;
            for (i, &b) in up.iter().enumerate() {
                if matches!(b, b'A' | b'C' | b'G' | b'T') {
                    run += 1;
                    if run >= k {
                        extracted.push(up[i + 1 - k..=i].to_vec());
                    }
                } else {
                    run = 0;
                }
            }
        }
        extracted.sort();
        extracted.dedup();
        let req = preprocess_linear(&extracted);

        // Unidirectional streaming vs extracted.
        let st_u = solve_kmer_dbg_from_seqs(&seqs, k, true).expect("streaming u failed");
        let ex_u = solve_kmer_dbg(&req).expect("extracted u failed");
        assert_eq!(st_u.n_unique, req.len());
        assert_eq!(st_u.w_sam, ex_u.w_sam);
        assert_eq!(st_u.w_sam_1, ex_u.w_sam_1);
        assert_eq!(st_u.superstring.len(), ex_u.superstring.len());
        let (mu_s, ones_us) = format_masked_superstring_from_seqs(
            &st_u.superstring, &seqs, k, true, false, MaskMode::MinOnes,
        ).unwrap();
        let (mu_e, ones_ue) = format_masked_superstring(
            &st_u.superstring, &req, false, MaskMode::MinOnes,
        ).unwrap();
        assert_eq!(mu_s, mu_e);
        assert_eq!(ones_us, ones_ue);

        // Bidirectional RC streaming vs extracted.
        let st_r = solve_kmer_dbg_rc_from_seqs(&seqs, k, true).expect("streaming rc failed");
        let ex_r = solve_kmer_dbg_rc(&req).expect("extracted rc failed");
        assert_eq!(st_r.n_canon, ex_r.n_canon);
        assert_eq!(st_r.w_sam_rc, ex_r.w_sam_rc);
        assert_eq!(st_r.w_sam_rc_cyc, ex_r.w_sam_rc_cyc);
        assert!(verify_all_contained_rc(&st_r.superstring, &req).is_ok());
        let (mr_s, ones_rs) = format_masked_superstring_from_seqs(
            &st_r.superstring, &seqs, k, true, true, MaskMode::MinOnes,
        ).unwrap();
        let (mr_e, ones_re) = format_masked_superstring(
            &st_r.superstring, &req, true, MaskMode::MinOnes,
        ).unwrap();
        assert_eq!(mr_s, mr_e);
        assert_eq!(ones_rs, ones_re);

        // Negative control: `!acgt_only` on a sequence containing 'N' MUST return None!
        assert!(solve_kmer_dbg_from_seqs(&seqs, k, false).is_none());
        assert!(solve_kmer_dbg_rc_from_seqs(&seqs, k, false).is_none());
    }
}

#[test]
fn sam_substring_complexity_matches_naive_exact() {
    use scs2approx::linear::preprocess_linear;
    use scs2approx::sam::build_sam_model;
    use std::collections::HashSet;

    let mut rng = Rng::new(2062);
    for trial in 0..100 {
        let sigma = if trial % 3 == 0 {
            2
        } else if trial % 3 == 1 {
            4
        } else {
            8
        };
        let n = 1 + (rng.next_u64() as usize % 12);
        let mut raw = Vec::with_capacity(n);
        for _ in 0..n {
            let len = 2 + (rng.next_u64() as usize % 14);
            let mut s = Vec::with_capacity(len);
            for _ in 0..len {
                s.push(b'A' + ((rng.next_u64() as usize % sigma) as u8));
            }
            raw.push(s);
        }
        let max_len = raw.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut naive_v = vec![0usize; max_len + 1];
        for m in 1..=max_len {
            let mut set: HashSet<&[u8]> = HashSet::new();
            for s in &raw {
                if s.len() >= m {
                    for w in s.windows(m) {
                        set.insert(w);
                    }
                }
            }
            naive_v[m] = set.len();
        }
        let req = preprocess_linear(&raw);
        let spec = build_sam_model(&req).substring_complexity_spectrum();
        assert_eq!(spec.v_counts, naive_v, "trial {} |V_m| mismatch", trial);
        let exp_tot: usize = naive_v[1..].iter().sum();
        assert_eq!(spec.total_distinct, exp_tot);
        let exp_dsup = naive_v[1..].iter().copied().max().unwrap_or(0);
        assert_eq!(spec.delta_sup, exp_dsup);
        let exp_lb = (1..=max_len).map(|m| naive_v[m] + m - 1).max().unwrap_or(0);
        assert_eq!(spec.lb_from_v, exp_lb);
        // Exact rational Kempa-Prezza check: delta_kp >= |V_m| / m for every m.
        for m in 1..=max_len {
            assert!(
                spec.delta_kp_num * (m as u128) >= (naive_v[m] as u128) * spec.delta_kp_den,
                "trial {} delta_kp violated at m={}",
                trial,
                m
            );
        }
    }
}

#[test]
fn cyclic_dna_rc_bounds_and_exact_milp_match_dp() {
    use scs2approx::milp::solve_exact_milp_cyclic_rc;
    use scs2approx::variants::{
        certify_cyclic_rc, compute_w_sam_rc_cyc, preprocess_rc, reverse_complement,
        solve_exact_dp_cyclic_rc, verify_all_contained_cyclic_rc,
    };

    let mut rng = Rng::new(2063);
    // 1. Explicit edge cases: single periodic palindrome, tandem pair, exact circular RC fold.
    let edge_cases: Vec<Vec<Vec<u8>>> = vec![
        vec![b"ATATAT".to_vec()],
        vec![b"ATAT".to_vec(), b"TATA".to_vec()],
        vec![b"AAAACCCC".to_vec(), b"TTTTGGGG".to_vec()],
        vec![b"ACGTAC".to_vec(), b"CGTACG".to_vec(), b"GTACGT".to_vec()],
    ];
    for reads in edge_cases {
        let opt = solve_exact_dp_cyclic_rc(&reads).unwrap();
        let cert = certify_cyclic_rc(&reads, true, true).unwrap();
        assert_eq!(cert.superstring.len(), opt);
        assert_eq!(cert.lb, opt);
        assert!(verify_all_contained_cyclic_rc(&cert.superstring, &reads).is_ok());
        // Negative control: deleting 1 byte must fail cyclic RC containment when OPT >= 2.
        if opt >= 2 {
            assert!(
                verify_all_contained_cyclic_rc(&cert.superstring[..opt - 1], &reads).is_err(),
                "1-byte truncated optimal circular RC string must fail containment"
            );
        }
    }

    // 2. 200 random DNA instances (mixed-length + equal-length k-mers + palindromes) vs Exact DP.
    for trial in 0..200 {
        let n = 1 + (rng.next_u64() as usize % 6);
        let eq_mode = trial % 2 == 0;
        let eq_k = 4 + (rng.next_u64() as usize % 5);
        let mut reads = Vec::with_capacity(n);
        for _ in 0..n {
            let len = if eq_mode {
                eq_k
            } else {
                4 + (rng.next_u64() as usize % 6)
            };
            let mut s = Vec::with_capacity(len);
            for _ in 0..len {
                s.push(b"ACGT"[(rng.next_u64() as usize) & 3]);
            }
            // Inject occasional palindrome on even lengths.
            if len % 2 == 0 && (rng.next_u64() & 7) == 0 {
                let half = s[..len / 2].to_vec();
                let mut pal = half.clone();
                pal.extend_from_slice(&reverse_complement(&half).unwrap());
                s = pal;
            }
            reads.push(s);
        }

        let opt = solve_exact_dp_cyclic_rc(&reads).unwrap();
        let req = preprocess_rc(&reads).unwrap();
        let w_cyc = compute_w_sam_rc_cyc(&req);
        assert!(
            w_cyc <= opt,
            "trial {}: W_sam_RC_cyc ({}) > OPT_cyc_RC ({})",
            trial,
            w_cyc,
            opt
        );

        let cert = certify_cyclic_rc(&reads, true, true).unwrap();
        assert!(
            verify_all_contained_cyclic_rc(&cert.superstring, &reads).is_ok(),
            "trial {}: cyclic_rc containment failed",
            trial
        );
        assert!(
            cert.lb <= opt && opt <= cert.superstring.len(),
            "trial {}: invalid bracket LB={} OPT={} |W|={}",
            trial,
            cert.lb,
            opt,
            cert.superstring.len()
        );
        assert_eq!(
            cert.superstring.len(),
            opt,
            "trial {}: exact cyclic_rc did not hit OPT ({} != {})",
            trial,
            cert.superstring.len(),
            opt
        );
        assert_eq!(
            cert.lb,
            opt,
            "trial {}: exact cyclic_rc LB did not certify OPT ({} != {})",
            trial,
            cert.lb,
            opt
        );

        // Direct MILP verification as well.
        if let Some(milp) = solve_exact_milp_cyclic_rc(&reads, None, 600, 10_000, 5_000.0).unwrap() {
            assert!(milp.proven_optimal, "trial {}: MILP not proven optimal", trial);
            assert_eq!(milp.best_len, opt, "trial {}: MILP best_len != OPT", trial);
            assert_eq!(milp.final_lb, opt, "trial {}: MILP final_lb != OPT", trial);
        }
    }
}

#[test]
fn sparse_or3opt_reaches_a_true_segment_swap_optimum() {
    use scs2approx::linear::{preprocess_linear, solve_greedy_candidates};
    use scs2approx::sparse3opt::improve_order_sparse;

    let len_of = |req: &[Vec<u8>], idx: &[usize]| {
        merge_order(&idx.iter().map(|&i| req[i].clone()).collect::<Vec<_>>()).len()
    };
    let mut rng = Rng::new(20261231);
    let mut moved = 0;
    for _ in 0..400 {
        let k = 2 + rng.gen_range(3) as u8;
        let raw: Vec<Vec<u8>> = (0..3 + rng.gen_range(12))
            .map(|_| (0..3 + rng.gen_range(8)).map(|_| b'a' + rng.gen_range(k as usize) as u8).collect())
            .collect();
        let req = preprocess_linear(&raw);
        let n = req.len();
        let (_, succ) = solve_greedy_candidates(&req, n);
        for (u, list) in succ.iter().enumerate() {
            let want = (0..n).filter(|&v| v != u && overlap(&req[u], &req[v]) > 0).count();
            assert_eq!(list.len(), want);
            assert!(list.windows(2).all(|w| w[0].1 >= w[1].1));
            assert!(list.iter().all(|&(v, o)| overlap(&req[u], &req[v as usize]) == o as usize));
        }
        // Start from the sorted order, which is usually poor.
        let start: Vec<usize> = (0..n).collect();
        let (got, saved) = improve_order_sparse(&req, &start, &succ);
        let mut perm = got.clone();
        perm.sort_unstable();
        assert_eq!(perm, start);
        let best = len_of(&req, &got);
        assert_eq!(best + saved, len_of(&req, &start));
        moved += (saved > 0) as usize;
        // No exchange of two adjacent runs may shorten the result, unless only one of its new
        // joins overlaps: the candidate lists cannot point at the other two cuts.
        let join = |x: Option<&usize>, y: Option<&usize>| match (x, y) {
            (Some(&x), Some(&y)) => overlap(&req[x], &req[y]),
            _ => 0,
        };
        for a in 0..n {
            for b in a + 1..n {
                for c in b + 1..=n {
                    let mut alt = got.clone();
                    alt[a..c].rotate_left(b - a);
                    let before = a.checked_sub(1).map(|i| &got[i]);
                    let joins = [
                        join(before, Some(&got[b])),
                        join(Some(&got[c - 1]), Some(&got[a])),
                        join(Some(&got[b - 1]), got.get(c)),
                    ];
                    if joins.iter().filter(|&&o| o > 0).count() >= 2 {
                        assert!(len_of(&req, &alt) >= best, "missed a move: {joins:?}");
                    }
                }
            }
        }
        // A truncated candidate list must still never lengthen the result.
        let (_, short) = solve_greedy_candidates(&req, 2);
        let (idx, saved) = improve_order_sparse(&req, &start, &short);
        assert_eq!(len_of(&req, &idx) + saved, len_of(&req, &start));
    }
    assert!(moved > 200);
}

#[test]
fn pack_index_emit_and_mutation_invariants() {
    use scs2approx::linear::{preprocess_linear, solve_greedy_linear};
    use scs2approx::pack::{
        build_packed_index, emit_packed, validate_prefix, verify_packed_index, PackFormat, PackMeta,
    };

    // 1. Special characters, duplicates, substrings, and empty string handling
    let tricky: Vec<Vec<u8>> = [
        "hello \"world\"",
        "world",
        "path\\to\\file",
        "to\\file",
        "hello \"world\"", // duplicate
        "file_ext",
        "",
    ]
    .iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();
    let non_empty: Vec<Vec<u8>> = tricky.iter().filter(|s| !s.is_empty()).cloned().collect();
    let req = preprocess_linear(&non_empty);
    let (pool, _) = solve_greedy_linear(&req);
    let idx = build_packed_index(&pool, &tricky).expect("tricky pack index failed");
    assert_eq!(idx.len(), tricky.len());
    assert_eq!(idx[0], idx[4], "duplicates must share exact (off, len)");
    assert_eq!(idx[6], (0, 0), "empty string maps to (0, 0)");
    verify_packed_index(&pool, &tricky, &idx).expect("round-trip failed");

    // Gate 2 negative controls: 1-byte mutation & bad prefix must fail loudly
    let mut bad_pool = pool.clone();
    bad_pool[idx[0].0 as usize + 1] ^= 0x01;
    assert!(verify_packed_index(&bad_pool, &tricky, &idx).is_err());
    assert!(validate_prefix("123bad").is_err());
    assert!(validate_prefix("bad-name").is_err());
    assert!(validate_prefix("").is_err());
    assert!(validate_prefix("GOOD_PREFIX_1").is_ok());

    let meta = PackMeta {
        raw_bytes: tricky.iter().map(|s| s.len()).sum(),
        n_req: req.len(),
        lb: pool.len(),
        lb_source: "W_max",
        gap_pct: 0.0,
        winner: "euler_sam",
        ms: 0.1,
    };
    for fmt in [
        PackFormat::Rust,
        PackFormat::C,
        PackFormat::Ts,
        PackFormat::Js,
        PackFormat::Json,
    ] {
        let out = emit_packed(fmt, "VOCAB", &pool, &idx, &meta).expect("emit failed");
        assert!(!out.is_empty());
    }

    // PackFormat::parse coverage
    assert_eq!(PackFormat::parse("rust"), Ok(PackFormat::Rust));
    assert_eq!(PackFormat::parse("rs"), Ok(PackFormat::Rust));
    assert_eq!(PackFormat::parse("c"), Ok(PackFormat::C));
    assert_eq!(PackFormat::parse("h"), Ok(PackFormat::C));
    assert_eq!(PackFormat::parse("ts"), Ok(PackFormat::Ts));
    assert_eq!(PackFormat::parse("typescript"), Ok(PackFormat::Ts));
    assert_eq!(PackFormat::parse("js"), Ok(PackFormat::Js));
    assert_eq!(PackFormat::parse("javascript"), Ok(PackFormat::Js));
    assert_eq!(PackFormat::parse("json"), Ok(PackFormat::Json));
    assert!(PackFormat::parse("python").is_err());

    // u16 length boundary: 65535 accepted, 65536 rejected; empty set & containment error
    let ok_max = vec![vec![b'a'; u16::MAX as usize]];
    let idx_max = build_packed_index(&ok_max[0], &ok_max).expect("65535 len must succeed");
    assert_eq!(idx_max, vec![(0, u16::MAX)]);
    let too_long = vec![vec![b'a'; u16::MAX as usize + 1]];
    assert!(build_packed_index(&too_long[0], &too_long).is_err());
    assert!(build_packed_index(b"", &[]).unwrap().is_empty());
    assert!(build_packed_index(b"abc", &[b"xyz".to_vec()]).is_err());

    // 2. 100 random variable-length ASCII collections with duplicates & substrings
    let mut rng = Rng::new(0x5A17_9AC0);
    for _ in 0..100 {
        let n = 3 + rng.gen_range(22);
        let mut reads = Vec::with_capacity(n);
        for _ in 0..n {
            let l = 2 + rng.gen_range(10);
            let s: Vec<u8> = (0..l).map(|_| b'a' + rng.gen_range(4) as u8).collect();
            reads.push(s);
        }
        let req_r = preprocess_linear(&reads);
        let (sup, _) = solve_greedy_linear(&req_r);
        let p_idx = build_packed_index(&sup, &reads).expect("random pack failed");
        verify_packed_index(&sup, &reads, &p_idx).expect("random verify failed");
        let mut mut_sup = sup.clone();
        mut_sup[0] ^= 0x01;
        assert!(verify_packed_index(&mut_sup, &reads, &p_idx).is_err());
    }
}

fn run_scs_certify(args: &[&str], stdin_bytes: &[u8]) -> std::process::Output {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let bin = env!("CARGO_BIN_EXE_scs-certify");
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn scs-certify");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stdin_bytes)
        .expect("failed to write stdin");
    child.wait_with_output().expect("failed to wait on scs-certify")
}

fn make_temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "scs_certify_test_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn tool_exists(name: &str) -> bool {
    std::process::Command::new(name)
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok()
}

#[test]
fn pack_non_ascii_utf8_roundtrip_all_targets() {
    use std::process::Command;
    let dir = make_temp_dir("utf8");
    let items = ["é", "naïve", "日本語", "a\u{2028}b", "😀", "x😀y"];
    let input = format!("{}\n", items.join("\n"));

    // 1. Rust: zero-relocation static array + exact UTF-8 round-trip under -D warnings
    let out_rs = run_scs_certify(&["--pack", "rust", "--prefix", "uni"], input.as_bytes());
    assert!(out_rs.status.success(), "stderr: {}", String::from_utf8_lossy(&out_rs.stderr));
    let rs_src = String::from_utf8(out_rs.stdout).unwrap();
    assert!(rs_src.contains("pub static UNI_POOL: [u8; "), "expected [u8; N] array");
    assert!(!rs_src.contains("pub static UNI_POOL: &[u8; "), "must not emit pointer relocation");
    assert!(rs_src.contains("pub fn uni_get(i: usize) -> &'static str"));
    if tool_exists("rustc") {
        let mut harness = rs_src.clone();
        harness.push_str(
            r#"
fn main() {
    let expected = ["é", "naïve", "日本語", "a\u{2028}b", "😀", "x😀y"];
    assert_eq!(UNI_COUNT, expected.len());
    for (i, &want) in expected.iter().enumerate() {
        assert_eq!(uni_get(i), want, "mismatch at {}", i);
        assert_eq!(uni_get_bytes(i), want.as_bytes());
    }
}
"#,
        );
        let rs_file = dir.join("uni_test.rs");
        let rs_bin = dir.join("uni_test_bin");
        std::fs::write(&rs_file, &harness).unwrap();
        let comp = Command::new("rustc")
            .args(["-D", "warnings", "-o"])
            .arg(&rs_bin)
            .arg(&rs_file)
            .output()
            .unwrap();
        assert!(comp.status.success(), "rustc failed: {}", String::from_utf8_lossy(&comp.stderr));
        let run = Command::new(&rs_bin).output().unwrap();
        assert!(run.status.success(), "uni_test_bin failed: {}", String::from_utf8_lossy(&run.stderr));
    }

    // 2. C: header guard allows double #include under -std=c99 -Wall -Wextra -Werror
    let out_c = run_scs_certify(&["--pack", "c", "--prefix", "uni"], input.as_bytes());
    assert!(out_c.status.success());
    let c_hdr = String::from_utf8(out_c.stdout).unwrap();
    assert!(c_hdr.contains("#ifndef UNI_PACK_H\n#define UNI_PACK_H"));
    assert!(c_hdr.contains("#endif /* UNI_PACK_H */"));
    if tool_exists("cc") {
        let h_file = dir.join("uni_pack.h");
        let c_file = dir.join("uni_main.c");
        let c_bin = dir.join("uni_c_bin");
        std::fs::write(&h_file, &c_hdr).unwrap();
        let c_main = r#"
#include "uni_pack.h"
#include "uni_pack.h"
#include <string.h>
#include <stdio.h>
int main(void) {
    const char *exp[6] = { "\xc3\xa9", "na\xc3\xafve", "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", "a\xe2\x80\xa8\x62", "\xf0\x9f\x98\x80", "x\xf0\x9f\x98\x80y" };
    if (UNI_COUNT != 6u) return 1;
    for (size_t i = 0; i < 6; i++) {
        size_t len = 0;
        const char *p = uni_get(i, &len);
        if (len != strlen(exp[i]) || memcmp(p, exp[i], len) != 0) {
            fprintf(stderr, "mismatch at %zu\n", i);
            return 2;
        }
    }
    return 0;
}
"#;
        std::fs::write(&c_file, c_main).unwrap();
        let comp = Command::new("cc")
            .args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-I"])
            .arg(&dir)
            .arg(&c_file)
            .arg("-o")
            .arg(&c_bin)
            .output()
            .unwrap();
        assert!(comp.status.success(), "cc failed: {}", String::from_utf8_lossy(&comp.stderr));
        let run = Command::new(&c_bin).output().unwrap();
        assert!(run.status.success(), "uni_c_bin failed: {}", String::from_utf8_lossy(&run.stderr));
    }

    // 3. JS: pure valid JS (zero TS annotations), executes cleanly in node, 100% Unicode round-trip
    let out_js = run_scs_certify(&["--pack", "js", "--prefix", "uni"], input.as_bytes());
    assert!(out_js.status.success());
    let js_src = String::from_utf8(out_js.stdout).unwrap();
    assert!(!js_src.contains(": string"));
    assert!(!js_src.contains(": number"));
    assert!(!js_src.contains("\\u00c3"), "must not mojibake UTF-8 bytes");
    if tool_exists("node") {
        let js_mod = dir.join("uni_pack.mjs");
        let js_drv = dir.join("uni_driver.mjs");
        std::fs::write(&js_mod, &js_src).unwrap();
        std::fs::write(
            &js_drv,
            r#"
import { UNI_COUNT, uniGet } from './uni_pack.mjs';
const expected = ["é", "naïve", "日本語", "a\u2028b", "😀", "x😀y"];
if (UNI_COUNT !== expected.length) process.exit(1);
for (let i = 0; i < expected.length; i++) {
  if (uniGet(i) !== expected[i]) {
    console.error("mismatch", i, JSON.stringify(uniGet(i)), JSON.stringify(expected[i]));
    process.exit(2);
  }
}
"#,
        )
        .unwrap();
        let run = Command::new("node").arg(&js_drv).output().unwrap();
        assert!(run.status.success(), "node js failed: {}", String::from_utf8_lossy(&run.stderr));
    }

    // 4. TS: valid UTF-16 indices & clean TypeScript types (no mojibake)
    let out_ts = run_scs_certify(&["--pack", "ts", "--prefix", "uni"], input.as_bytes());
    assert!(out_ts.status.success());
    let ts_src = String::from_utf8(out_ts.stdout).unwrap();
    assert!(ts_src.contains("export const UNI_POOL: string = "));
    assert!(ts_src.contains("export function uniGet(i: number): string"));
    assert!(!ts_src.contains("\\u00c3"), "must not mojibake UTF-8 bytes");
    if tool_exists("node") {
        let ts_mod = dir.join("uni_pack.ts");
        let ts_drv = dir.join("uni_ts_driver.mjs");
        std::fs::write(&ts_mod, &ts_src).unwrap();
        std::fs::write(
            &ts_drv,
            r#"
import { UNI_COUNT, uniGet } from './uni_pack.ts';
const expected = ["é", "naïve", "日本語", "a\u2028b", "😀", "x😀y"];
if (UNI_COUNT !== expected.length) process.exit(1);
for (let i = 0; i < expected.length; i++) {
  if (uniGet(i) !== expected[i]) {
    console.error("ts mismatch", i, JSON.stringify(uniGet(i)), JSON.stringify(expected[i]));
    process.exit(2);
  }
}
"#,
        )
        .unwrap();
        let run = Command::new("node")
            .arg("--experimental-strip-types")
            .arg(&ts_drv)
            .output()
            .unwrap();
        assert!(run.status.success(), "node ts failed: {}", String::from_utf8_lossy(&run.stderr));
    }

    // 5. JSON: valid UTF-8 string pool, exact pool_bytes, byte & UTF-16 round-trip
    let out_json = run_scs_certify(&["--pack", "json"], input.as_bytes());
    assert!(out_json.status.success());
    let json_src = String::from_utf8(out_json.stdout).unwrap();
    assert!(!json_src.contains("\\u00c3"), "JSON must not mojibake UTF-8 bytes");
    if tool_exists("python3") {
        let py = Command::new("python3")
            .args([
                "-c",
                r#"
import json, sys
d = json.loads(sys.argv[1])
expected = ["é", "naïve", "日本語", "a\u2028b", "😀", "x😀y"]
assert d["encoding"] == "utf-8", d["encoding"]
raw = d["pool"].encode("utf-8")
assert len(raw) == d["pool_bytes"], (len(raw), d["pool_bytes"])
got = [raw[o:o+l].decode("utf-8") for o, l in d["index"]]
assert got == expected, (got, expected)
u16 = d["pool"].encode("utf-16-le")
assert len(u16) // 2 == d["pool_utf16_len"]
got16 = [u16[2*o:2*(o+l)].decode("utf-16-le") for o, l in d["index_utf16"]]
assert got16 == expected, (got16, expected)
"#,
                &json_src,
            ])
            .output()
            .unwrap();
        assert!(py.status.success(), "python json check failed: {}", String::from_utf8_lossy(&py.stderr));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pack_non_utf8_slice_ub_prevented_and_binary_fallback() {
    use std::process::Command;
    let dir = make_temp_dir("ub");
    // "éa\n" has bytes [0xc3, 0xa9, 0x61]; 2-mers are [0xa9, 0x61] (invalid UTF-8!) and [0xc3, 0xa9]
    let input = "éa\n".as_bytes();

    // Rust must emit &'static [u8] and ZERO from_utf8_unchecked
    let out_rs = run_scs_certify(&["--kmers", "2", "--pack", "rust", "--prefix", "ub"], input);
    assert!(out_rs.status.success(), "stderr: {}", String::from_utf8_lossy(&out_rs.stderr));
    let rs_src = String::from_utf8(out_rs.stdout).unwrap();
    assert!(!rs_src.contains("from_utf8_unchecked"), "must not emit UB from_utf8_unchecked");
    assert!(rs_src.contains("pub fn ub_get(i: usize) -> &'static [u8]"));
    if tool_exists("rustc") {
        let mut harness = rs_src.clone();
        harness.push_str(
            r#"
fn main() {
    assert_eq!(UB_COUNT, 2);
    assert_eq!(ub_get(0), &[0xa9u8, 0x61u8]);
    assert_eq!(ub_get(1), &[0xc3u8, 0xa9u8]);
}
"#,
        );
        let rs_file = dir.join("ub_test.rs");
        let rs_bin = dir.join("ub_bin");
        std::fs::write(&rs_file, &harness).unwrap();
        let comp = Command::new("rustc")
            .args(["-D", "warnings", "-o"])
            .arg(&rs_bin)
            .arg(&rs_file)
            .output()
            .unwrap();
        assert!(comp.status.success(), "rustc failed: {}", String::from_utf8_lossy(&comp.stderr));
        assert!(Command::new(&rs_bin).status().unwrap().success());
    }

    // JS must emit Uint8Array byte pool and round-trip exact bytes in node
    let out_js = run_scs_certify(&["--kmers", "2", "--pack", "js", "--prefix", "ub"], input);
    assert!(out_js.status.success());
    let js_src = String::from_utf8(out_js.stdout).unwrap();
    assert!(js_src.contains("new Uint8Array(["));
    assert!(js_src.contains(".subarray("));
    if tool_exists("node") {
        let js_mod = dir.join("ub_pack.mjs");
        let js_drv = dir.join("ub_drv.mjs");
        std::fs::write(&js_mod, &js_src).unwrap();
        std::fs::write(
            &js_drv,
            r#"
import { ubGet } from './ub_pack.mjs';
const a = Array.from(ubGet(0));
const b = Array.from(ubGet(1));
if (a.join(',') !== '169,97' || b.join(',') !== '195,169') process.exit(1);
"#,
        )
        .unwrap();
        let run = Command::new("node").arg(&js_drv).output().unwrap();
        assert!(run.status.success(), "node ub failed: {}", String::from_utf8_lossy(&run.stderr));
    }

    // JSON must emit encoding="bytes" with pool_bytes_arr and round-trip exact bytes
    let out_json = run_scs_certify(&["--kmers", "2", "--pack", "json"], input);
    assert!(out_json.status.success());
    let json_src = String::from_utf8(out_json.stdout).unwrap();
    if tool_exists("python3") {
        let py = Command::new("python3")
            .args([
                "-c",
                r#"
import json, sys
d = json.loads(sys.argv[1])
assert d["encoding"] == "bytes"
assert d["pool"] is None
raw = bytes(d["pool_bytes_arr"])
assert len(raw) == d["pool_bytes"]
got = [raw[o:o+l] for o, l in d["index"]]
assert got == [b"\xa9a", b"\xc3\xa9"], got
"#,
                &json_src,
            ])
            .output()
            .unwrap();
        assert!(py.status.success(), "python ub json failed: {}", String::from_utf8_lossy(&py.stderr));
    }

    // TS must also emit Uint8Array byte pool and round-trip exact bytes
    let out_ts = run_scs_certify(&["--kmers", "2", "--pack", "ts", "--prefix", "ub"], input);
    assert!(out_ts.status.success());
    let ts_src = String::from_utf8(out_ts.stdout).unwrap();
    assert!(ts_src.contains("export const UB_POOL: Uint8Array = new Uint8Array(["));
    assert!(ts_src.contains("export function ubGet(i: number): Uint8Array"));
    if tool_exists("node") {
        let ts_mod = dir.join("ub_pack.ts");
        let ts_drv = dir.join("ub_ts_drv.mjs");
        std::fs::write(&ts_mod, &ts_src).unwrap();
        std::fs::write(
            &ts_drv,
            r#"
import { ubGet } from './ub_pack.ts';
const a = Array.from(ubGet(0));
const b = Array.from(ubGet(1));
if (a.join(',') !== '169,97' || b.join(',') !== '195,169') process.exit(1);
"#,
        )
        .unwrap();
        let run = Command::new("node")
            .arg("--experimental-strip-types")
            .arg(&ts_drv)
            .output()
            .unwrap();
        assert!(run.status.success(), "node ts ub failed: {}", String::from_utf8_lossy(&run.stderr));
    }

    // Raw binary pool via library API (NUL, 0x80, 0xfe, 0xff) across all 5 formats
    {
        use scs2approx::pack::{build_packed_index, emit_packed, PackFormat, PackMeta};
        let raw_reads = vec![vec![0x00u8, 0xff, 0x80], vec![0x80, 0xfe, 0x00]];
        let pool = vec![0x00u8, 0xff, 0x80, 0xfe, 0x00];
        let idx = build_packed_index(&pool, &raw_reads).unwrap();
        let meta = PackMeta {
            raw_bytes: 6,
            n_req: 2,
            lb: 5,
            lb_source: "W_max",
            gap_pct: 0.0,
            winner: "test",
            ms: 0.1,
        };
        let rs = emit_packed(PackFormat::Rust, "BIN", &pool, &idx, &meta).unwrap();
        assert!(!rs.contains("from_utf8_unchecked") && rs.contains("pub fn bin_get(i: usize) -> &'static [u8]"));
        let ch = emit_packed(PackFormat::C, "BIN", &pool, &idx, &meta).unwrap();
        assert!(ch.contains("#ifndef BIN_PACK_H"));
        let ts = emit_packed(PackFormat::Ts, "BIN", &pool, &idx, &meta).unwrap();
        assert!(ts.contains("Uint8Array"));
        let js = emit_packed(PackFormat::Js, "BIN", &pool, &idx, &meta).unwrap();
        assert!(js.contains("new Uint8Array([0,255,128,254,0])"));
        let js_json = emit_packed(PackFormat::Json, "BIN", &pool, &idx, &meta).unwrap();
        assert!(js_json.contains("\"encoding\":\"bytes\"") && js_json.contains("\"pool_bytes_arr\":[0,255,128,254,0]"));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pack_prefix_strict_warnings_and_meta_sanitization() {
    use scs2approx::pack::{build_packed_index, emit_packed, PackFormat, PackMeta};
    use std::process::Command;

    let dir = make_temp_dir("prefix");
    if tool_exists("rustc") {
        for pref in ["A__B", "V_", "_"] {
            let out = run_scs_certify(&["--pack", "rust", "--prefix", pref], b"alpha\nbeta\n");
            assert!(out.status.success());
            let rs_file = dir.join(format!("p_{}.rs", pref));
            let rlib = dir.join(format!("lib_p_{}.rlib", pref));
            std::fs::write(&rs_file, &out.stdout).unwrap();
            let comp = Command::new("rustc")
                .args(["--crate-type", "lib", "-D", "warnings", "-o"])
                .arg(&rlib)
                .arg(&rs_file)
                .output()
                .unwrap();
            assert!(
                comp.status.success(),
                "rustc -D warnings failed for prefix {}: {}",
                pref,
                String::from_utf8_lossy(&comp.stderr)
            );
        }
    }

    // F10: untrusted PackMeta fields cannot break JSON or inject Rust/C code
    let reads = vec![b"abc".to_vec(), b"bcd".to_vec()];
    let pool = b"abcd";
    let idx = build_packed_index(pool, &reads).unwrap();
    let bad_meta = PackMeta {
        raw_bytes: 6,
        n_req: 2,
        lb: 4,
        lb_source: "x\"\n*/pub const EVIL: u8 = 1;",
        gap_pct: f64::NAN,
        winner: "w\"\\n",
        ms: f64::INFINITY,
    };
    let j = emit_packed(PackFormat::Json, "SAFE", pool, &idx, &bad_meta).unwrap();
    if tool_exists("python3") {
        let py = Command::new("python3")
            .args(["-c", "import json, sys; d=json.loads(sys.argv[1]); assert d['lb']==4", &j])
            .output()
            .unwrap();
        assert!(py.status.success(), "sanitized JSON invalid: {}", j);
    }
    let rs = emit_packed(PackFormat::Rust, "SAFE", pool, &idx, &bad_meta).unwrap();
    assert!(!rs.contains("\npub const EVIL"));
    let ch = emit_packed(PackFormat::C, "SAFE", pool, &idx, &bad_meta).unwrap();
    assert!(!ch.contains("*/pub const EVIL"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pack_kmers_acgt_fasta_honors_pack() {
    use std::process::Command;
    let dir = make_temp_dir("dna_pack");
    let fa_path = dir.join("dna.fa");
    let out_rs = dir.join("dna_pack.rs");
    std::fs::write(&fa_path, ">s1\nTACGTACG\n").unwrap();

    let out = run_scs_certify(
        &[
            "--pack",
            "rust",
            "--kmers",
            "5",
            "--acgt",
            "--fasta",
            "--prefix",
            "dna",
            "--out",
            out_rs.to_str().unwrap(),
            fa_path.to_str().unwrap(),
        ],
        b"",
    );
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let emitted = std::fs::read_to_string(&out_rs).expect("dna_pack.rs missing");
    assert!(emitted.contains("pub static DNA_POOL: [u8; "), "expected Rust code, got: {}", emitted);
    assert!(emitted.contains("pub fn dna_get("));
    assert!(!emitted.trim().eq("TACGTACG"), "must not silently write raw DNA");

    if tool_exists("rustc") {
        let mut harness = emitted;
        harness.push_str(
            r#"
fn main() {
    let want = ["ACGTA", "CGTAC", "GTACG", "TACGT"];
    assert_eq!(DNA_COUNT, want.len());
    for (i, &w) in want.iter().enumerate() {
        assert_eq!(dna_get(i), w);
    }
}
"#,
        );
        let rs_file = dir.join("dna_harness.rs");
        let bin = dir.join("dna_bin");
        std::fs::write(&rs_file, &harness).unwrap();
        let comp = Command::new("rustc")
            .args(["-D", "warnings", "-o"])
            .arg(&bin)
            .arg(&rs_file)
            .output()
            .unwrap();
        assert!(comp.status.success(), "rustc failed: {}", String::from_utf8_lossy(&comp.stderr));
        assert!(Command::new(&bin).status().unwrap().success());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pack_preserves_blank_lines_and_keeps_default_cli_behavior() {
    use std::process::Command;

    // --pack json preserves blank line at index 1
    let out = run_scs_certify(&["--pack", "json"], b"foo\n\nbar\n");
    assert!(out.status.success());
    let json_src = String::from_utf8(out.stdout).unwrap();
    assert!(json_src.contains("\"n_raw\":3"), "expected n_raw:3 in {}", json_src);
    if tool_exists("python3") {
        let py = Command::new("python3")
            .args([
                "-c",
                r#"
import json, sys
d = json.loads(sys.argv[1])
assert d["n_raw"] == 3 and d["n_req"] == 2
raw = d["pool"].encode("utf-8")
got = [raw[o:o+l].decode("utf-8") for o, l in d["index"]]
assert got == ["foo", "", "bar"], got
"#,
                &json_src,
            ])
            .output()
            .unwrap();
        assert!(py.status.success(), "blank line check failed: {}", String::from_utf8_lossy(&py.stderr));
    }

    // All-blank input in --pack json
    let out_empty = run_scs_certify(&["--pack", "json"], b"\n\n");
    assert!(out_empty.status.success());
    let empty_json = String::from_utf8(out_empty.stdout).unwrap();
    assert!(empty_json.contains("\"n_raw\":2") && empty_json.contains("\"index\":[[0,0],[0,0]]"));

    // Non---pack CLI still filters blank lines
    let out_default = run_scs_certify(&["--json"], b"foo\n\nbar\n");
    assert!(out_default.status.success());
    let def_json = String::from_utf8(out_default.stdout).unwrap();
    assert!(def_json.contains("\"n_raw\":2"), "non-pack CLI should still filter blank lines: {}", def_json);
}

#[test]
fn pack_index_linear_time_nested_patterns() {
    use scs2approx::pack::{build_packed_index, verify_packed_index};
    use std::time::Instant;

    let mut reads: Vec<Vec<u8>> = Vec::with_capacity(1200);
    for k in 1..=1000usize {
        reads.push(vec![b'a'; k]);
    }
    let prefix_a = vec![b'a'; 1000];
    let mut pool = Vec::with_capacity(200 * 1005);
    for i in 0..200usize {
        let mut s = prefix_a.clone();
        s.extend_from_slice(format!("b{:03}c", i).as_bytes());
        pool.extend_from_slice(&s);
        reads.push(s);
    }

    let t0 = Instant::now();
    let idx = build_packed_index(&pool, &reads).expect("nested pack index failed");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    verify_packed_index(&pool, &reads, &idx).expect("nested verify failed");
    for k in 1..=1000usize {
        assert_eq!(idx[k - 1], (0, k as u16), "first occurrence of a^{} must be 0", k);
    }
    assert!(
        elapsed_ms < 1000.0,
        "build_packed_index took {:.1} ms (expected linear time)",
        elapsed_ms
    );
}

#[test]
fn escalation_skip_triggers_above_200_and_respects_exact_flag() {
    // Construct > 400 non-ACGT strings that fit easily in FULL_TRIE_BUDGET (sum l(l+1)/2 << 2.5M)
    // and leave a 1-byte gap after compact fast-path when --no-multicut is used:
    //   - 400 disjoint 3-char tokens over digits/letters (not ACGT)
    //   - plus the 6-string local-search trap (or 1-byte gap gadget)
    // First include a 1-byte gap gadget where W_sam < OPT by 1 byte, plus 405 disjoint 4-byte strings.
    // Gadget: ["01110", "10110", "11010", "11100"]? Let's use the known 6-string trap scaled so
    // compact+no-multicut has gap > 0, or a 1-byte gap gadget:
    // Specifically: 405 unique 4-byte strings "k000".."k404" (pairwise overlap 0, est_sub = 405*10 = 4050)
    // plus 4 strings ["xyza", "zabc", "bcxy", "abcy"] where W_sam = 12? Let's check with a small gadget:
    // ["abca", "bcab", "cabc"] -> optimal is "abcabc" (len 6), W_sam = 6.
    // Use ["01111110", "10111110", "111110111111111111", "111111011111111111",
    //      "1111111111011111", "1111111111101111"] (6 strings, OPT=27) -> euler_sam hits 27.
    // Instead, use a classic 1-byte W_max < OPT instance:
    //   ["p1234", "p2345", "p3451", "p4512", "p5123"] -> cyclic symmetry gives W_sam < OPT!
    // Wait: let's add 5 strings ["abxcd", "cdyef", "efzab", "xcdye", "yzabx"] -> even simpler,
    // use 405 strings ["m000".."m404"] plus the DualStair(M=3) strings ["0001","0010","0100","1000",...]
    // or a 1-byte gap cycle: ["ab12", "12cd", "cd34", "34ab"] (4 strings, open OPT = 10, W_sam = 8 -> gap 2!).
    // Wait: with 405 disjoint 4-byte strings (lb >= 1620), gap <= 2 satisfies `gap <= 2` AND `gap * 2000 < lb`?
    // Yes! `gap <= 2` is true for gap = 1 or 2!
    let mut lines: Vec<String> = Vec::with_capacity(410);
    // 4-cycle over disjoint 2-char bridges: ["ab12", "12cd", "cd34", "34ab"]
    // W_sam = 8 (balanced cycle of length 8), open SCS OPT = 10 (needs +2 to break cycle),
    // Wait: LB_Rauzy also gives +1? Let's verify exact gap!
    lines.push("ab12".into());
    lines.push("12cd".into());
    lines.push("cd34".into());
    lines.push("34ab".into());
    for i in 0..405usize {
        // Unique tokens using letters/digits that have zero overlap with each other or the cycle
        lines.push(format!("q{:03}z", i));
    }
    let input = format!("{}\n", lines.join("\n"));

    // Without --exact: n_req = 409 > 200 and gap <= 2 -> tiny_gap_skip triggers -> compact_fast_path
    let out_fast = run_scs_certify(&["--no-multicut", "--json"], input.as_bytes());
    assert!(out_fast.status.success(), "stderr: {}", String::from_utf8_lossy(&out_fast.stderr));
    let j_fast = String::from_utf8(out_fast.stdout).unwrap();
    assert!(
        j_fast.contains("\"mode\":\"compact_fast_path\""),
        "expected tiny_gap_skip without --exact, got: {}",
        j_fast
    );
    assert!(j_fast.contains("\"len_2a\":null"), "expected len_2a=null when skipped: {}", j_fast);

    // With --exact: tiny_gap_skip MUST NOT fire -> escalates to full_2approx_escalated!
    let out_exact = run_scs_certify(&["--exact", "--no-multicut", "--json"], input.as_bytes());
    assert!(out_exact.status.success(), "stderr: {}", String::from_utf8_lossy(&out_exact.stderr));
    let j_exact = String::from_utf8(out_exact.stdout).unwrap();
    assert!(
        j_exact.contains("\"mode\":\"full_2approx_escalated\""),
        "expected --exact to disable escalation skip, got: {}",
        j_exact
    );
    assert!(!j_exact.contains("\"len_2a\":null"), "expected full_2approx_escalated to run 2a: {}", j_exact);
}
