//! Claim: on every small instance, W <= W_max <= OPT <= |output| <= 2W,
//! where OPT comes from an exact Held-Karp solver.
//!
//! Checks 1,000 instances (3 to 10 strings of length 3 to 9, over the alphabets
//! {0,1}, {a,b,c} and {A,C,G,T}; 45% are built from short repeated motifs).
//! An instance that collapses to fewer than 2 strings after preprocessing is
//! redrawn and counted as skipped. Any violated inequality aborts the run.

use std::time::Instant;

use scs2approx::exact::solve_exact_dp;
use scs2approx::greedy::solve_greedy;
use scs2approx::improve::{improve_or_opt, trim_superstring};
use scs2approx::instances::random_instance;
use scs2approx::rng::Rng;
use scs2approx::solver::solve_scs_2approx;
use scs2approx::strings::contains_subslice;

fn main() {
    let target = 1000usize;
    let mut rng = Rng::new(42);
    let t0 = Instant::now();
    let (mut checked, mut skipped, mut drawn) = (0usize, 0usize, 0usize);
    let (mut max_raw, mut max_trim, mut max_oo, mut max_gr, mut max_hyb) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let (mut sum_w, mut sum_wm, mut sum_raw, mut sum_oo, mut sum_gr) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let (mut wm_tight, mut wm_beats_w, mut oo_opt, mut gr_opt, mut raw_opt, mut certified) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);

    while checked < target {
        let alpha: &[u8] = match drawn % 3 {
            0 => b"01",
            1 => b"abc",
            _ => b"ACGT",
        };
        drawn += 1;
        let inst = random_instance(&mut rng, alpha, 3, 10, 3, 9);
        if inst.len() < 2 {
            skipped += 1;
            continue;
        }
        let res = solve_scs_2approx(&inst);
        let opt = solve_exact_dp(&inst);
        let raw = res.superstring.len();
        let (trim, order) = trim_superstring(&res.superstring, &inst);
        let (oo, _) = improve_or_opt(&order, 3, 50);
        let gr = solve_greedy(&inst, 0);
        let (_, gr_order) = trim_superstring(&gr, &inst);
        let (gr_oo, _) = improve_or_opt(&gr_order, 3, 50);

        assert!(res.w_bound <= res.w_max, "W > W_max on {:?}", inst);
        assert!(res.w_max <= opt, "W_max > OPT on {:?}", inst);
        assert!(opt <= oo.len() && oo.len() <= trim.len() && trim.len() <= raw, "ordering broken on {:?}", inst);
        assert!(raw <= 2 * res.w_bound, "output > 2W on {:?}", inst);
        assert!(opt <= gr.len());
        for s in &inst {
            assert!(contains_subslice(&oo, s) && contains_subslice(&gr, s));
        }

        let o = opt as f64;
        max_raw = max_raw.max(raw as f64 / o);
        max_trim = max_trim.max(trim.len() as f64 / o);
        max_oo = max_oo.max(oo.len() as f64 / o);
        max_gr = max_gr.max(gr.len() as f64 / o);
        max_hyb = max_hyb.max(oo.len().min(gr_oo.len()) as f64 / o);
        sum_w += res.w_bound as f64 / o;
        sum_wm += res.w_max as f64 / o;
        sum_raw += raw as f64 / o;
        sum_oo += oo.len() as f64 / o;
        sum_gr += gr.len() as f64 / o;
        wm_tight += (res.w_max == opt) as usize;
        wm_beats_w += (res.w_max > res.w_bound) as usize;
        raw_opt += (raw == opt) as usize;
        oo_opt += (oo.len() == opt) as usize;
        gr_opt += (gr.len() == opt) as usize;
        certified += (oo.len() == res.w_max) as usize;
        checked += 1;
    }

    let n = checked as f64;
    println!("EXACT-DP VERIFICATION");
    println!("instances checked            {}", checked);
    println!("degenerate draws skipped     {}", skipped);
    println!("assertion failures           0");
    println!("checked on every instance    W <= W_max <= OPT <= oropt <= trim <= raw <= 2W");
    println!();
    println!("lower bounds                 mean/OPT   equal to OPT");
    println!("  W      (paper)             {:.4}     -", sum_w / n);
    println!("  W_max  (this repo)         {:.4}     {} of {}", sum_wm / n, wm_tight, checked);
    println!("  W_max > W on               {} of {}", wm_beats_w, checked);
    println!();
    println!("outputs                      mean/OPT   max/OPT   optimal");
    println!("  raw 2-approximation        {:.4}     {:.4}    {} of {}", sum_raw / n, max_raw, raw_opt, checked);
    println!("  trim                       -          {:.4}    -", max_trim);
    println!("  oropt(trim)                {:.4}     {:.4}    {} of {}", sum_oo / n, max_oo, oo_opt, checked);
    println!("  Greedy (lex ties)          {:.4}     {:.4}    {} of {}", sum_gr / n, max_gr, gr_opt, checked);
    println!("  min(oropt, oropt(Greedy))  -          {:.4}    -", max_hyb);
    println!();
    println!("certified optimal without the exact solver (oropt == W_max): {} of {}", certified, checked);
    eprintln!("exact_dp: {} instances in {:.1} ms", checked, t0.elapsed().as_secs_f64() * 1000.0);
}
