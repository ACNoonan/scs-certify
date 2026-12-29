//! Instance families with known closed forms. Each test checks a formula on
//! small members of the family; none of them is a proof.

use scs2approx::exact::solve_exact_dp;
use scs2approx::greedy::solve_greedy;
use scs2approx::improve::{improve_or_opt, improve_or_opt_plus, trim_superstring};
use scs2approx::instances::counterexample_instance;
use scs2approx::solver::solve_scs_2approx;

fn word(parts: &[(u8, usize)]) -> Vec<u8> {
    parts.iter().flat_map(|&(c, n)| std::iter::repeat(c).take(n)).collect()
}

/// On the Greedy counterexample family the optimum has a closed form, r - 1
/// below the superstring length used as an upper bound in arXiv:2609.01365.
#[test]
fn counterexample_family_closed_form() {
    for &(r, p) in &[(1usize, 1usize), (2, 1), (2, 4), (3, 6), (4, 8)] {
        let (s, ub, _) = counterexample_instance(r, p);
        let sol = scs2approx::solve(&s);
        assert_eq!(sol.w, 5 * p * r + 27 * r * r + r, "W at ({},{})", r, p);
        let opt = 5 * p * r + 27 * r * r + 4 * p + 18 * r + 2;
        assert_eq!(opt, ub - (r - 1));
        assert_eq!(sol.lower_bound, opt, "W_max at ({},{})", r, p);
        assert_eq!(sol.superstring.len(), opt, "output at ({},{})", r, p);
    }
}

/// Two binary strings on which the raw algorithm and trim both return
/// 2k + 3 characters against an optimum of k + 3: the factor 2 is tight for
/// the algorithm without local search.
#[test]
fn raw_algorithm_factor_two_is_tight() {
    for k in [2usize, 3, 5, 8, 16, 32, 64] {
        let s = vec![word(&[(b'0', 1), (b'1', 1), (b'0', k)]), word(&[(b'1', 1), (b'0', k + 1)])];
        assert_eq!(solve_exact_dp(&s), k + 3);
        let raw = solve_scs_2approx(&s);
        let (trim, order) = trim_superstring(&raw.superstring, &s);
        assert_eq!(raw.superstring.len(), 2 * k + 3, "raw at k={}", k);
        assert_eq!(trim.len(), 2 * k + 3, "trim at k={}", k);
        let (oropt, _) = improve_or_opt(&order, 3, 50);
        assert_eq!(oropt.len(), k + 3, "or-opt repairs it at k={}", k);
    }
}

/// Six binary strings on which local search stalls at 6k + 2 against an
/// optimum of 4k + 3, from either starting order.
#[test]
fn local_search_trap_three_halves() {
    for k in 3usize..=8 {
        let (z, o) = (b'0', b'1');
        let s = vec![
            word(&[(z, 1), (o, k), (z, 1)]),
            word(&[(o, 1), (z, 1), (o, k - 1), (z, 1)]),
            word(&[(o, k - 1), (z, 1), (o, 2 * k)]),
            word(&[(o, k), (z, 1), (o, 2 * k - 1)]),
            word(&[(o, 2 * k - 2), (z, 1), (o, k - 1)]),
            word(&[(o, 2 * k - 1), (z, 1), (o, k - 2)]),
        ];
        assert_eq!(solve_exact_dp(&s), 4 * k + 3, "OPT at k={}", k);
        let raw = solve_scs_2approx(&s);
        let (_, order) = trim_superstring(&raw.superstring, &s);
        let g = solve_greedy(&s, 0);
        let (_, g_order) = trim_superstring(&g, &s);
        for (name, ord) in [("2-approx", &order), ("greedy", &g_order)] {
            assert_eq!(improve_or_opt(ord, 3, 50).0.len(), 6 * k + 2, "or-opt from {} at k={}", name, k);
            assert_eq!(improve_or_opt_plus(ord, 3, 50).0.len(), 6 * k + 2, "or-opt+ from {} at k={}", name, k);
        }
        assert_eq!(scs2approx::solve(&s).lower_bound, 4 * k + 3, "W_max at k={}", k);
    }
}

/// `W_max` needs only the up-edge multiplicities `u(s) = m(s) - sum_c m(cs)`, summed by length:
/// the level sum at length `l` equals the number of up edges into lengths `>= l`. So an
/// implementation that never stores every substring can still report `W_max`.
#[test]
fn w_max_from_up_edge_counts() {
    use scs2approx::counts::compute_forced_counts;
    use scs2approx::strings::preprocess;
    use scs2approx::vocab::Vocab;
    let mut rng = scs2approx::rng::Rng::new(7);
    let mut inputs: Vec<Vec<Vec<u8>>> = vec![
        scs2approx::instances::counterexample_instance(2, 4).0,
        scs2approx::instances::dna_shotgun_reads(250, 70, 20, 6, 1000).0,
    ];
    for _ in 0..300 {
        inputs.push(scs2approx::instances::random_instance(&mut rng, b"ab", 3, 10, 3, 9));
        inputs.push(scs2approx::instances::random_instance(&mut rng, b"abc", 3, 10, 3, 9));
    }
    for strings in &inputs {
        let req = preprocess(strings);
        if req.is_empty() {
            continue;
        }
        let vocab = Vocab::build(&req);
        let fc = compute_forced_counts(&vocab);
        let mut up = vec![0usize; vocab.max_len + 2];
        for vid in 1..vocab.size() {
            up[vocab.len[vid] as usize] += (fc.m[vid] - fc.left_sum[vid]) as usize;
        }
        let (mut acc, mut best) = (0usize, 0usize);
        for l in (1..=vocab.max_len).rev() {
            acc += up[l];
            best = best.max(acc + l - 1);
        }
        assert_eq!(best, fc.w_max);
    }
}
