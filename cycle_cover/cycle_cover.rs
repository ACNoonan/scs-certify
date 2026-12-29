//! Claim: the forced-count bounds are not the classical cycle cover bound.
//! W is never below CC here. W_max and CC+ are incomparable: W_max is at least CC+ on
//! all 1,000 random instances and above it on most, but one hand-picked instance has CC+ above W_max.
//!
//! CC  = minimum weight of a cycle cover of the prefix graph, with self-loops
//!       (a string s may close on itself at a cost of its least period).
//!       Closing an optimal superstring into one cycle shows CC <= OPT.
//! CC+ = CC + the smallest overlap between two different strings: an optimal
//!       ordering plus its closing edge is a cycle cover, and the closing edge
//!       overlaps by at least that much. So CC+ <= OPT.

use scs2approx::exact::solve_exact_dp;
use scs2approx::instances::{counterexample_instance, dna_shotgun_reads, random_instance};
use scs2approx::rng::Rng;
use scs2approx::solver::solve_scs_2approx;
use scs2approx::strings::{overlap, preprocess};

/// Minimum-cost assignment (Hungarian algorithm, O(n^3)).
fn assignment(cost: &[Vec<i64>]) -> i64 {
    let n = cost.len();
    let inf = i64::MAX / 4;
    let (mut u, mut v) = (vec![0i64; n + 1], vec![0i64; n + 1]);
    let (mut p, mut way) = (vec![0usize; n + 1], vec![0usize; n + 1]);
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![inf; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let (mut delta, mut j1) = (inf, 0usize);
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    (1..=n).map(|j| cost[p[j] - 1][j - 1]).sum()
}

/// Returns (CC, CC+).
fn cycle_cover(s: &[Vec<u8>]) -> (usize, usize) {
    let n = s.len();
    let mut cost = vec![vec![0i64; n]; n];
    let mut min_ov = usize::MAX;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                // Self-loop: the string minus its longest proper border.
                let w = &s[i];
                let border = (1..w.len()).rev().find(|&k| w[w.len() - k..] == w[..k]).unwrap_or(0);
                cost[i][j] = (w.len() - border) as i64;
            } else {
                let ov = overlap(&s[i], &s[j]);
                min_ov = min_ov.min(ov);
                cost[i][j] = (s[i].len() - ov) as i64;
            }
        }
    }
    let cc = assignment(&cost) as usize;
    (cc, cc + if n >= 2 { min_ov } else { 0 })
}

fn word(parts: &[(u8, usize)]) -> Vec<u8> {
    parts.iter().flat_map(|&(c, n)| std::iter::repeat(c).take(n)).collect()
}

#[derive(Default)]
struct Tally {
    n: usize,
    w_lt: usize,
    w_eq: usize,
    w_gt: usize,
    wm_lt: usize,
    wm_eq: usize,
    wm_gt: usize,
    wm_opt: usize,
    ccp_opt: usize,
    best_opt: usize,
    sum_wm: f64,
    sum_ccp: f64,
}

fn main() {
    let t0 = std::time::Instant::now();
    println!("FORCED-COUNT BOUNDS AGAINST THE CYCLE COVER BOUND");
    println!("CC = min cycle cover with self-loops; CC+ = CC + min pairwise overlap. Both are <= OPT.\n");

    // 1. Random small instances with the exact optimum.
    let mut rng = Rng::new(42);
    let mut t = Tally::default();
    let mut drawn = 0usize;
    let mut worst_for_wm: Option<(f64, String)> = None;
    let mut worst_for_cc: Option<(f64, String)> = None;
    while t.n < 1000 {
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
        let res = solve_scs_2approx(&inst);
        let opt = solve_exact_dp(&inst);
        let (cc, ccp) = cycle_cover(&inst);
        assert!(cc <= opt && ccp <= opt, "cycle cover bound exceeds OPT");
        t.n += 1;
        match res.w_bound.cmp(&cc) {
            std::cmp::Ordering::Less => t.w_lt += 1,
            std::cmp::Ordering::Equal => t.w_eq += 1,
            std::cmp::Ordering::Greater => t.w_gt += 1,
        }
        match res.w_max.cmp(&ccp) {
            std::cmp::Ordering::Less => t.wm_lt += 1,
            std::cmp::Ordering::Equal => t.wm_eq += 1,
            std::cmp::Ordering::Greater => t.wm_gt += 1,
        }
        t.wm_opt += (res.w_max == opt) as usize;
        t.ccp_opt += (ccp == opt) as usize;
        t.best_opt += (res.w_max.max(ccp) == opt) as usize;
        t.sum_wm += res.w_max as f64 / opt as f64;
        t.sum_ccp += ccp as f64 / opt as f64;
        let show = |i: &Vec<Vec<u8>>| format!("{:?}", i.iter().map(|x| String::from_utf8_lossy(x).to_string()).collect::<Vec<_>>());
        let d = res.w_max as f64 - ccp as f64;
        if worst_for_cc.as_ref().map_or(true, |(b, _)| d > *b) {
            worst_for_cc = Some((d, format!("W={} W_max={} CC={} CC+={} OPT={} {}", res.w_bound, res.w_max, cc, ccp, opt, show(&inst))));
        }
        if worst_for_wm.as_ref().map_or(true, |(b, _)| -d > *b) {
            worst_for_wm = Some((-d, format!("W={} W_max={} CC={} CC+={} OPT={} {}", res.w_bound, res.w_max, cc, ccp, opt, show(&inst))));
        }
    }
    println!("== 1,000 random instances (same draw as exact_dp) ==");
    println!("  W  vs CC :  W < CC on {:4}   W = CC on {:4}   W > CC on {:4}", t.w_lt, t.w_eq, t.w_gt);
    println!("  W_max vs CC+: W_max < CC+ on {:4}   equal on {:4}   W_max > CC+ on {:4}", t.wm_lt, t.wm_eq, t.wm_gt);
    println!("  mean W_max/OPT {:.4}   mean CC+/OPT {:.4}", t.sum_wm / t.n as f64, t.sum_ccp / t.n as f64);
    println!("  equals OPT:  W_max on {:4}   CC+ on {:4}   max(W_max, CC+) on {:4}", t.wm_opt, t.ccp_opt, t.best_opt);
    println!("  largest W_max - CC+: {}", worst_for_cc.unwrap().1);
    println!("  largest CC+ - W_max: {}", worst_for_wm.unwrap().1);

    // 2. Structured families.
    println!("\n== structured instances ==");
    println!("{:<34} {:>4} {:>7} {:>7} {:>7} {:>7} {:>9}", "instance", "n", "W", "W_max", "CC", "CC+", "reference");
    let row = |name: &str, s: &[Vec<u8>], reference: String| {
        let res = solve_scs_2approx(s);
        let (cc, ccp) = cycle_cover(s);
        println!("{:<34} {:>4} {:>7} {:>7} {:>7} {:>7} {:>9}", name, s.len(), res.w_bound, res.w_max, cc, ccp, reference);
    };
    for &(r, p) in &[(2usize, 4usize), (3, 6), (4, 8), (5, 15), (6, 21)] {
        let (s, _, _) = counterexample_instance(r, p);
        let opt = 5 * p * r + 27 * r * r + 4 * p + 18 * r + 2;
        row(&format!("greedy counterexample ({},{})", r, p), &s, format!("OPT {}", opt));
    }
    for k in [4usize, 8, 16] {
        let s = vec![word(&[(b'0', 1), (b'1', 1), (b'0', k)]), word(&[(b'1', 1), (b'0', k + 1)])];
        row(&format!("tight pair k={}", k), &s, format!("OPT {}", k + 3));
    }
    for k in [3usize, 6, 8] {
        let (z, o) = (b'0', b'1');
        let s = vec![
            word(&[(z, 1), (o, k), (z, 1)]),
            word(&[(o, 1), (z, 1), (o, k - 1), (z, 1)]),
            word(&[(o, k - 1), (z, 1), (o, 2 * k)]),
            word(&[(o, k), (z, 1), (o, 2 * k - 1)]),
            word(&[(o, 2 * k - 2), (z, 1), (o, k - 1)]),
            word(&[(o, 2 * k - 1), (z, 1), (o, k - 2)]),
        ];
        row(&format!("local-search trap k={}", k), &s, format!("OPT {}", 4 * k + 3));
    }
    for k in [2usize, 5, 10] {
        let (z, o) = (b'0', b'1');
        let s = preprocess(&[
            word(&[(z, k + 1), (o, 1), (z, k)]),
            word(&[(z, k), (o, 1), (z, k + 2)]),
            word(&[(z, 1), (o, 1), (z, k), (o, 1)]),
            b"101".to_vec(),
        ]);
        row(&format!("LP-gap family k={}", k), &s, format!("OPT {}", solve_exact_dp(&s)));
    }
    // CC+ can exceed W_max: the string 111001 has border 1, below the smallest pairwise overlap 2.
    let s: Vec<Vec<u8>> = vec![b"0111011".to_vec(), b"011110111".to_vec(), b"111001".to_vec()];
    row("CC+ above W_max", &s, format!("OPT {}", solve_exact_dp(&s)));
    for &(g, n, rl, rep) in &[(100usize, 35usize, 16usize, 5usize), (250, 70, 20, 6), (500, 120, 24, 7), (1000, 180, 28, 8), (2000, 320, 30, 8), (5000, 600, 32, 9)] {
        let (reads, _) = dna_shotgun_reads(g, n, rl, rep, 1000);
        row(&format!("dna shotgun G={} seed 1000", g), &reads, "-".to_string());
    }
    eprintln!("cycle_cover: all instances in {:.1} ms", t0.elapsed().as_secs_f64() * 1000.0);
}
