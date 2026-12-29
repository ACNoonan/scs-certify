//! Checks that need no benchmark run: string helpers, the paper's own example,
//! the chain of inequalities against the exact optimum, and Theorem 4.1's formula.

use scs2approx::exact::solve_exact_dp;
use scs2approx::greedy::{greedy_adversarial_ties, solve_greedy};
use scs2approx::improve::{improve_or_opt, improve_or_opt_plus, trim_superstring};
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
