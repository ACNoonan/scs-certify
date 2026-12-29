//! Claim: an adversarial search for bad instances, scored against the exact optimum,
//! does not find anything near the factor-2 limit for the full pipeline.
//!
//! Eight threads each evolve a population of small instances (3 to 13 strings,
//! total length <= 130) toward a worse score, using the exact Held-Karp optimum.
//! Seeds are fixed per thread, so the search is deterministic.
//!
//! Objectives:
//!   oropt      max  oropt(trim(2-approx)) / OPT
//!   hybrid     max  min(oropt(trim(2-approx)), oropt(Greedy)) / OPT
//!   bound      min  W_comp / OPT   (how loose the lower bound can get)
//! and the same first two against the stronger local search Or-Opt+.

use std::collections::HashSet;
use std::time::Instant;

use scs2approx::counts::compute_w_comp;
use scs2approx::exact::solve_exact_dp;
use scs2approx::greedy::solve_greedy;
use scs2approx::improve::{improve_or_opt, improve_or_opt_plus, trim_superstring};
use scs2approx::instances::{mutate, random_instance};
use scs2approx::rng::Rng;
use scs2approx::solver::solve_scs_2approx;

type Inst = Vec<Vec<u8>>;

#[derive(Clone, Copy)]
struct Eval {
    score: f64,
    opt: usize,
    w: usize,
    w_max: usize,
    w_comp: usize,
    raw: usize,
    oo: usize,
    gr_oo: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Objective {
    Oropt,
    Hybrid,
    Bound,
}

fn evaluate(inst: &[Vec<u8>], obj: Objective, plus: bool) -> Eval {
    let res = solve_scs_2approx(inst);
    let opt = solve_exact_dp(inst);
    let w_comp = if obj == Objective::Bound { compute_w_comp(inst) } else { res.w_max };
    let search = |order: &[Vec<u8>]| if plus { improve_or_opt_plus(order, 3, 40).0 } else { improve_or_opt(order, 3, 40).0 };
    let (_, order) = trim_superstring(&res.superstring, inst);
    let oo = search(&order).len();
    let gr = solve_greedy(inst, 0);
    let (_, gr_order) = trim_superstring(&gr, inst);
    let gr_oo = search(&gr_order).len();
    assert!(res.w_bound <= res.w_max && res.w_max <= opt && w_comp <= opt, "bound broken on {:?}", inst);
    assert!(opt <= oo && oo <= res.superstring.len() && res.superstring.len() <= 2 * res.w_bound, "ordering broken on {:?}", inst);
    let score = match obj {
        Objective::Oropt => oo as f64 / opt as f64,
        Objective::Hybrid => oo.min(gr_oo) as f64 / opt as f64,
        Objective::Bound => -(w_comp as f64 / opt as f64),
    };
    Eval { score, opt, w: res.w_bound, w_max: res.w_max, w_comp, raw: res.superstring.len(), oo, gr_oo }
}

/// One thread's evolutionary search. Returns the worst instance found and the number of evaluations.
fn evolve(seed: u64, alpha: &[u8], obj: Objective, plus: bool, generations: usize) -> (Eval, Inst, usize) {
    let mut rng = Rng::new(seed);
    let mut evals = 0usize;
    let mut pop: Vec<(Eval, Inst)> = Vec::new();
    for _ in 0..80 {
        let inst = random_instance(&mut rng, alpha, 5, 11, 4, 12);
        if inst.len() >= 3 && inst.len() <= 12 {
            pop.push((evaluate(&inst, obj, plus), inst));
            evals += 1;
        }
    }
    pop.sort_by(|a, b| b.0.score.partial_cmp(&a.0.score).unwrap());
    pop.truncate(25);
    for _ in 0..generations {
        let mut children = Vec::new();
        for p in pop.iter().take(12) {
            for _ in 0..4 {
                let c = mutate(&p.1, &mut rng, alpha, 13, 15);
                if c.len() >= 3 && c.len() <= 13 && c.iter().map(|x| x.len()).sum::<usize>() <= 130 {
                    children.push((evaluate(&c, obj, plus), c));
                    evals += 1;
                }
            }
        }
        pop.extend(children);
        pop.sort_by(|a, b| b.0.score.partial_cmp(&a.0.score).unwrap());
        let mut seen: HashSet<Inst> = HashSet::new();
        let mut next = Vec::with_capacity(25);
        for item in pop {
            if seen.insert(item.1.clone()) {
                next.push(item);
                if next.len() >= 25 {
                    break;
                }
            }
        }
        pop = next;
    }
    let (best, inst) = pop.into_iter().next().unwrap();
    (best, inst, evals)
}

fn run(name: &str, alpha: &'static [u8], obj: Objective, plus: bool, base_seed: u64) -> usize {
    let t0 = Instant::now();
    let (generations, salt) = if plus { (140, 17) } else { (120, 13) };
    let results: Vec<(Eval, Inst, usize)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..8u64)
            .map(|tid| s.spawn(move || evolve(base_seed * 1000 + tid * 7919 + salt, alpha, obj, plus, generations)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let evals: usize = results.iter().map(|r| r.2).sum();
    let (e, inst, _) = results.into_iter().max_by(|a, b| a.0.score.partial_cmp(&b.0.score).unwrap()).unwrap();
    let strs: Vec<String> = inst.iter().map(|s| String::from_utf8_lossy(s).to_string()).collect();
    let o = e.opt as f64;
    println!("{}", name);
    println!("  evaluations   {}", evals);
    println!("  worst score   {:.4}", e.score.abs());
    println!(
        "  OPT={} W={} W_max={} W_comp={} raw={} ({:.4}x) oropt={} ({:.4}x) oropt(Greedy)={} ({:.4}x) min={} ({:.4}x)",
        e.opt, e.w, e.w_max, e.w_comp, e.raw, e.raw as f64 / o, e.oo, e.oo as f64 / o, e.gr_oo, e.gr_oo as f64 / o,
        e.oo.min(e.gr_oo), e.oo.min(e.gr_oo) as f64 / o
    );
    println!("  instance      {:?}", strs);
    println!();
    eprintln!("fuzz: {} | {} evaluations in {:.2} s", name, evals, t0.elapsed().as_secs_f64());
    evals
}

fn main() {
    println!("ADVERSARIAL FUZZING AGAINST THE EXACT OPTIMUM (8 threads, fixed seeds)");
    println!("Every evaluation also asserts W <= W_max <= OPT <= oropt <= raw <= 2W, and W_comp <= OPT on the bound objective.");
    println!();
    let mut total = 0usize;
    println!("== local search: Or-Opt(1..3) ==");
    total += run("max oropt(trim(2-approx)) / OPT, alphabet {0,1}", b"01", Objective::Oropt, false, 901);
    total += run("max oropt(trim(2-approx)) / OPT, alphabet {a,b,c}", b"abc", Objective::Oropt, false, 905);
    total += run("max min(oropt(trim), oropt(Greedy)) / OPT, alphabet {0,1}", b"01", Objective::Hybrid, false, 902);
    total += run("max min(oropt(trim), oropt(Greedy)) / OPT, alphabet {a,b,c}", b"abc", Objective::Hybrid, false, 903);
    total += run("min W_comp / OPT, alphabet {0,1}", b"01", Objective::Bound, false, 904);
    println!("== local search: Or-Opt+ (Or-Opt, pair swap, segment reversal) ==");
    total += run("max oropt+(trim(2-approx)) / OPT, alphabet {0,1}", b"01", Objective::Oropt, true, 1901);
    total += run("max oropt+(trim(2-approx)) / OPT, alphabet {a,b,c}", b"abc", Objective::Oropt, true, 1905);
    total += run("max min(oropt+(trim), oropt+(Greedy)) / OPT, alphabet {0,1}", b"01", Objective::Hybrid, true, 1902);
    total += run("max min(oropt+(trim), oropt+(Greedy)) / OPT, alphabet {a,b,c}", b"abc", Objective::Hybrid, true, 1903);
    println!("total evaluations {}, assertion failures 0", total);
}
