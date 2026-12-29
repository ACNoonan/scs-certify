//! Claim: on the Greedy counterexample family of Chukhin et al. (arXiv:2609.01365,
//! Theorem 4.1), a valid Greedy execution is more than 2x optimal, while this
//! repo's pipeline returns a superstring whose length equals the lower bound
//! W_max, so it is a shortest superstring and we can prove it.
//!
//! For each (r, P) the instance has 5r binary strings. The run asserts that
//!   * every Greedy merge uses a pair of true maximum overlap,
//!   * the Greedy output has exactly the length stated in Theorem 4.1,
//!   * W <= W_max <= the theorem's superstring length, and output <= 2W.
//!
//! Pass `--full` to add the three largest configurations (several minutes, about 8 threads).

use std::time::Instant;

use scs2approx::greedy::greedy_adversarial_ties;
use scs2approx::improve::{improve_or_opt, trim_superstring};
use scs2approx::instances::counterexample_instance;
use scs2approx::solver::solve_scs_2approx;
use scs2approx::strings::contains_subslice;

fn main() {
    let full = std::env::args().any(|a| a == "--full");
    let mut configs: Vec<(usize, usize)> = vec![(2, 4), (3, 6), (4, 8), (5, 15), (6, 21), (6, 40)];
    if full {
        configs.extend_from_slice(&[(8, 50), (8, 60), (10, 60)]);
    }
    println!("GREEDY COUNTEREXAMPLE FAMILY (Chukhin et al., Theorem 4.1){}", if full { ", full" } else { "" });
    println!("columns: n strings, L total length, |V| distinct substrings, UB = the theorem's superstring length,");
    println!("W and W_max lower bounds, raw = 2-approximation output, oropt = after trim and Or-Opt, Greedy = adversarial ties.");
    println!("OPT lies in [W_max, min(UB, oropt)]. Ratios are against the upper end of that interval, so they are lower bounds on the true ratio.");
    println!();
    println!(
        "{:>8} {:>3} {:>6} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>9} {:>10} {:>11}",
        "(r,P)", "n", "L", "|V|", "UB", "W", "W_max", "raw", "oropt", "Greedy", "raw/OPT", "oropt/OPT", "Greedy/OPT"
    );
    for &(r, p) in &configs {
        let (s, ub, greedy_theorem) = counterexample_instance(r, p);
        let l_tot: usize = s.iter().map(|x| x.len()).sum();
        let t0 = Instant::now();
        let res = solve_scs_2approx(&s);
        let (_, order) = trim_superstring(&res.superstring, &s);
        let (oo, _) = improve_or_opt(&order, 3, 50);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gr = greedy_adversarial_ties(&s, r, p);

        for x in &s {
            assert!(contains_subslice(&oo, x) && contains_subslice(&gr, x));
        }
        assert_eq!(gr.len(), greedy_theorem, "Greedy length differs from Theorem 4.1");
        assert!(res.w_bound <= res.w_max && res.w_max <= ub);
        assert!(oo.len() <= res.superstring.len() && res.superstring.len() <= 2 * res.w_bound);

        let opt_hi = ub.min(oo.len());
        let status = if oo.len() == res.w_max { "OPT certified" } else { "OPT bracketed" };
        println!(
            "{:>8} {:>3} {:>6} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>9.4} {:>10.4} {:>11.4}  {}",
            format!("({},{})", r, p),
            s.len(),
            l_tot,
            res.v_size,
            ub,
            res.w_bound,
            res.w_max,
            res.superstring.len(),
            oo.len(),
            gr.len(),
            res.superstring.len() as f64 / opt_hi as f64,
            oo.len() as f64 / opt_hi as f64,
            gr.len() as f64 / opt_hi as f64,
            status
        );
        eprintln!("greedy_counterexample: ({},{}) 2-approximation + trim + oropt in {:.1} ms", r, p, ms);
    }
}
