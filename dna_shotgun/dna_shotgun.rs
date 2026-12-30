//! Claim: on synthetic repeat-rich shotgun reads, the pipeline lands within 0.2% to
//! 3.5% of the lower bound W_max, in milliseconds, without an exact solver.
//!
//! Each genome mixes random DNA with 2 to 5 tandem copies of one motif (35% of
//! segments). Reads are evenly tiled. Every row is the mean over 5 seeds.
//! Ratios are against W_max <= OPT, so they are upper bounds on the true ratio.

use std::time::Instant;

use scs2approx::greedy::solve_greedy;
use scs2approx::improve::{improve_or_opt, trim_superstring};
use scs2approx::instances::dna_shotgun_reads;
use scs2approx::solver::solve_scs_2approx;
use scs2approx::strings::preprocess;

fn main() {
    println!("REPEAT-RICH DNA SHOTGUN READS (mean of 5 seeds per row)");
    println!("columns: G genome length, n reads, r read length, L total read length, |V| distinct substrings,");
    println!("then each output length divided by the lower bound W_max.");
    println!();
    println!(
        "{:>6} {:>4} {:>3} {:>7} {:>8} {:>8} {:>10} {:>11} {:>12} {:>10}",
        "G", "n", "r", "L", "|V|", "W/W_max", "raw/W_max", "trim/W_max", "oropt/W_max", "Gr/W_max"
    );
    for &(g_len, n_reads, r_len, rep_len) in &[
        (100usize, 35usize, 16usize, 5usize),
        (250, 70, 20, 6),
        (500, 120, 24, 7),
        (1000, 180, 28, 8),
        (2000, 320, 30, 8),
        (5000, 600, 32, 9),
    ] {
        let seeds = 5u64;
        let (mut s_l, mut s_v, mut s_w, mut s_raw, mut s_trim, mut s_oo, mut s_gr, mut s_ms) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        for sd in 0..seeds {
            let (reads, _) = dna_shotgun_reads(g_len, n_reads, r_len, rep_len, 1000 + sd);
            let req = preprocess(&reads);
            s_l += req.iter().map(|x| x.len()).sum::<usize>() as f64;
            let t0 = Instant::now();
            let res = solve_scs_2approx(&req);
            let (trim, order) = trim_superstring(&res.superstring, &req);
            let (oo, _) = improve_or_opt(&order, 3, 20);
            s_ms += t0.elapsed().as_secs_f64() * 1000.0;
            let gr = solve_greedy(&req, 0);
            assert!(res.w_bound <= res.w_max && res.w_max <= oo.len() && res.w_max <= gr.len());
            assert!(oo.len() <= trim.len() && trim.len() <= res.superstring.len());
            assert!(res.superstring.len() <= 2 * res.w_bound);
            let wm = res.w_max as f64;
            s_v += res.v_size as f64;
            s_w += res.w_bound as f64 / wm;
            s_raw += res.superstring.len() as f64 / wm;
            s_trim += trim.len() as f64 / wm;
            s_oo += oo.len() as f64 / wm;
            s_gr += gr.len() as f64 / wm;
        }
        let k = seeds as f64;
        println!(
            "{:>6} {:>4} {:>3} {:>7.0} {:>8.0} {:>8.4} {:>10.4} {:>11.4} {:>12.4} {:>10.4}",
            g_len, n_reads, r_len, s_l / k, s_v / k, s_w / k, s_raw / k, s_trim / k, s_oo / k, s_gr / k
        );
        eprintln!("dna_shotgun: G={} n={} mean {:.1} ms per instance (2-approximation + trim + oropt)", g_len, n_reads, s_ms / k);
    }
}
