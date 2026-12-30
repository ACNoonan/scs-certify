//! `scs-certify`: zero-dependency Shortest Common Superstring solver with exact per-instance
//! optimality certificate, linear-memory O(L) compact mode, and pure-Rust exact branch-and-bound.
//!
//! Pipeline:
//!   - Small/medium instances (`sum |s_i|^2 / 2 <= 2.5M` and `n_req <= 3500`):
//!     `2-approx + trim + O(n) cyclic cut + Or-Opt`, plus fast `O(n^2)` `Greedy + Or-Opt` and
//!     `W_comp` fallback when `|T| > W_max`.
//!   - Large/long instances (`--compact`, `sum |s_i|(|s_i|+1)/2 > 2.5M`, or `n_req > 3500`):
//!     linear-memory `O(L)` bounds and solver (`preprocess_linear` + `W_sam` + `LB_Rauzy`
//!     + `solve_greedy_linear` + `O(n)` cyclic cut), plus `Or-Opt` (`O(n^2)`) when
//!     `n_req <= 1500` and `M_0` Multi-Cut / `AP_open` (`O(n^2)`) when a gap remains and
//!     `n_req <= 1000` (unless `--no-multicut` is passed).
//!   - Optional `--exact`: zero-dependency exact-integer Carpaneto-Toth ATSP Branch-and-Bound
//!     (`solve_exact_bnb`) when `|T| > lb` and `n_req <= 400`, tightening `lb` AND upgrading
//!     `superstring` whenever a strictly shorter tour is found.
//!   - Every output is verified in O(L + |T|) time (`verify_all_contained_linear`) to contain
//!     100% of raw input strings, and gap ratios are computed in exact `u128` arithmetic.

use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;
use std::time::Instant;

use scs2approx::bnb::solve_exact_bnb;
use scs2approx::counts::compute_w_comp;
use scs2approx::exact::solve_exact_dp;
use scs2approx::greedy::{solve_greedy, solve_greedy_fast};
use scs2approx::improve::{best_cyclic_rotation, improve_or_opt, merge_order, trim_superstring};
use scs2approx::linear::{preprocess_linear, solve_greedy_linear, verify_all_contained_linear};
use scs2approx::multicut::solve_m0_multicut;
use scs2approx::rauzy::compute_lb_rauzy;
use scs2approx::sam::compute_w_sam_preprocessed;
use scs2approx::solver::solve_scs_2approx;

const FULL_TRIE_BUDGET: u128 = 2_500_000;

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn parse_input(raw: &str, is_fasta: bool) -> Vec<Vec<u8>> {
    if is_fasta {
        let mut out = Vec::new();
        let mut cur = Vec::new();
        for line in raw.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if t.starts_with('>') {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            } else {
                cur.extend_from_slice(t.as_bytes());
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        out
    } else {
        raw.lines()
            .filter(|l| !l.is_empty())
            .map(|l| l.as_bytes().to_vec())
            .collect()
    }
}

fn json_escape(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() + 2);
    s.push('"');
    if let Ok(text) = std::str::from_utf8(b) {
        for ch in text.chars() {
            match ch {
                '"' => s.push_str("\\\""),
                '\\' => s.push_str("\\\\"),
                '\n' => s.push_str("\\n"),
                '\r' => s.push_str("\\r"),
                '\t' => s.push_str("\\t"),
                c if (c as u32) < 0x20 => s.push_str(&format!("\\u{:04x}", c as u32)),
                c => s.push(c),
            }
        }
    } else {
        for &c in b {
            match c {
                b'"' => s.push_str("\\\""),
                b'\\' => s.push_str("\\\\"),
                b'\n' => s.push_str("\\n"),
                b'\r' => s.push_str("\\r"),
                b'\t' => s.push_str("\\t"),
                0x20..=0x7e => s.push(c as char),
                _ => s.push_str(&format!("\\u{:04x}", c)),
            }
        }
    }
    s.push('"');
    s
}

struct CertResult {
    superstring: Vec<u8>,
    mode: &'static str,
    winner: &'static str,
    lb_source: &'static str,
    n_raw: usize,
    n_req: usize,
    v_or_sam_size: usize,
    w: usize,
    w_max: Option<usize>,
    w_comp: Option<usize>,
    w_sam: Option<usize>,
    lb_rauzy: usize,
    ap_open_lb: usize,
    lb: usize,
    len_2a: Option<usize>,
    len_groo: Option<usize>,
    len_m0_multi: Option<usize>,
    bnb_nodes: usize,
    bnb_ms: f64,
    ms: f64,
    req: Vec<Vec<u8>>,
}

fn verify_exact(
    superstring: &[u8],
    raw_reads: &[Vec<u8>],
    w: usize,
    lb: usize,
    raw_2a_len: Option<usize>,
) -> Result<(), String> {
    if let Err(idx) = verify_all_contained_linear(superstring, raw_reads) {
        return Err(format!("Containment check failed: input string #{} missing", idx));
    }
    if w > lb {
        return Err(format!("Invalid bound: W ({}) > LB ({})", w, lb));
    }
    if lb > superstring.len() {
        return Err(format!("Invalid bound: LB ({}) > |superstring| ({})", lb, superstring.len()));
    }
    if let Some(r2) = raw_2a_len {
        if r2 > 2 * w {
            return Err(format!("2-approx invariant violated: raw ({}) > 2*W ({})", r2, 2 * w));
        }
    }
    Ok(())
}

fn certify_reads(
    raw_reads: &[Vec<u8>],
    run_greedy: bool,
    run_multicut: bool,
    force_compact: bool,
    use_exact: bool,
) -> Result<CertResult, String> {
    let t0 = Instant::now();
    let req = preprocess_linear(raw_reads);
    if req.is_empty() {
        return Ok(CertResult {
            superstring: Vec::new(),
            mode: "empty",
            winner: "empty",
            lb_source: "empty",
            n_raw: raw_reads.len(),
            n_req: 0,
            v_or_sam_size: 0,
            w: 0,
            w_max: Some(0),
            w_comp: Some(0),
            w_sam: None,
            lb_rauzy: 0,
            ap_open_lb: 0,
            lb: 0,
            len_2a: Some(0),
            len_groo: Some(0),
            len_m0_multi: Some(0),
            bnb_nodes: 0,
            bnb_ms: 0.0,
            ms: 0.0,
            req,
        });
    }

    let est_sub: u128 = req
        .iter()
        .map(|s| (s.len() as u128) * (s.len() as u128 + 1) / 2)
        .sum();
    let use_compact = force_compact || est_sub > FULL_TRIE_BUDGET || req.len() > 3500;

    let (
        mut best_s,
        mode,
        mut winner,
        v_or_sam_size,
        w,
        w_max,
        w_comp,
        w_sam,
        mut lb_rauzy,
        mut lb,
        mut lb_source,
        len_2a,
        len_groo,
        raw_2a_len,
    ) = if use_compact {
        let sam = compute_w_sam_preprocessed(&req);
        let lbr = compute_lb_rauzy(&req).lb_rauzy;
        let (init_lb, init_src) = if lbr > sam.w_sam {
            (lbr, "LB_Rauzy")
        } else {
            (sam.w_sam, "W_sam")
        };
        let (_, gord) = solve_greedy_linear(&req);
        let grot = best_cyclic_rotation(&gord);
        let sol = if req.len() <= 1500 {
            let (oo, _) = improve_or_opt(&grot, 3, 20);
            oo
        } else {
            merge_order(&grot)
        };
        let sl = sol.len();
        (
            sol,
            "compact_linear_sam",
            if req.len() <= 1500 { "linear_greedy+rot+oropt" } else { "linear_greedy+rot" },
            sam.n_states,
            sam.w_sam_1,
            None,
            None,
            Some(sam.w_sam),
            lbr,
            init_lb,
            init_src,
            None,
            Some(sl),
            None,
        )
    } else {
        let res = solve_scs_2approx(&req);
        let (_, ord2a) = trim_superstring(&res.superstring, &req);
        let rot2a = best_cyclic_rotation(&ord2a);
        let oo_passes = if req.len() > 2000 { 2 } else { 50 };
        let (sol_2a, _) = improve_or_opt(&rot2a, 3, oo_passes);

        let mut best = sol_2a.clone();
        let mut win = "2approx+rot+oropt";
        let mut lg = None;

        if run_greedy && best.len() > res.w_max {
            let gr = solve_greedy_fast(&req);
            let (_, gord) = trim_superstring(&gr, &req);
            let grot = best_cyclic_rotation(&gord);
            let (groo, _) = improve_or_opt(&grot, 3, oo_passes);
            lg = Some(groo.len());
            if groo.len() < best.len() {
                best = groo;
                win = "greedy+rot+oropt";
            }
        }

        let wc_opt = if best.len() > res.w_max {
            Some(compute_w_comp(&req))
        } else {
            None
        };
        let mut best_lb = res.w_max.max(wc_opt.unwrap_or(0));
        let mut src = if wc_opt.unwrap_or(0) > res.w_max { "W_comp" } else { "W_max" };
        let mut lbr = 0usize;
        if best.len() > best_lb {
            lbr = compute_lb_rauzy(&req).lb_rauzy;
            if lbr > best_lb {
                best_lb = lbr;
                src = "LB_Rauzy";
            }
        }
        (
            best,
            "full_2approx",
            win,
            res.v_size,
            res.w_bound,
            Some(res.w_max),
            wc_opt,
            None,
            lbr,
            best_lb,
            src,
            Some(sol_2a.len()),
            lg,
            Some(res.superstring.len()),
        )
    };

    // Fast M_0 Multi-Cut heuristic + dual-verified AP_open when a non-zero gap remains (n <= 1000)
    let mut ap_open_lb = 0usize;
    let mut len_m0_multi = None;
    if run_multicut && best_s.len() > lb && req.len() <= 1000 {
        let mc = solve_m0_multicut(&req, 25);
        ap_open_lb = mc.ap_open_lb;
        len_m0_multi = Some(mc.final_len);
        if ap_open_lb > lb {
            lb = ap_open_lb;
            lb_source = "AP_open";
        }
        if mc.final_len < best_s.len() {
            best_s = mc.superstring;
            winner = "m0_multicut+ls";
        }
    }
    let _ = &mut lb_rauzy;

    // Optional zero-dependency pure-Rust exact Carpaneto-Toth ATSP Branch-and-Bound
    let mut bnb_nodes = 0usize;
    let mut bnb_ms = 0.0f64;
    if use_exact && best_s.len() > lb && req.len() <= 400 {
        let bnb = solve_exact_bnb(&req, Some(&best_s), 50_000, 5000.0);
        bnb_nodes = bnb.nodes;
        bnb_ms = bnb.ms;
        if let Some(sup) = bnb.superstring {
            if sup.len() < best_s.len() {
                best_s = sup;
                winner = "exact_bnb";
            }
        }
        if bnb.final_lb > lb {
            lb = bnb.final_lb;
            lb_source = if bnb.proven_optimal { "exact_bnb" } else { "bnb_dual_lb" };
        }
    }

    verify_exact(&best_s, raw_reads, w, lb, raw_2a_len)?;

    Ok(CertResult {
        superstring: best_s,
        mode,
        winner,
        lb_source,
        n_raw: raw_reads.len(),
        n_req: req.len(),
        v_or_sam_size,
        w,
        w_max,
        w_comp,
        w_sam,
        lb_rauzy,
        ap_open_lb,
        lb,
        len_2a,
        len_groo,
        len_m0_multi,
        bnb_nodes,
        bnb_ms,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
        req,
    })
}

fn self_test() {
    let reads: Vec<Vec<u8>> = ["GATTACA", "TACAGA", "AGATT", "CAGATT"]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
    let req = preprocess_linear(&reads);
    let opt = solve_exact_dp(&req);
    let c = certify_reads(&reads, true, true, false, false).expect("full self-test failed");
    let c_sam = certify_reads(&reads, true, true, true, false).expect("compact SAM self-test failed");
    assert_eq!(c.superstring.len(), opt);
    assert_eq!(c.lb, opt);
    assert_eq!(c_sam.superstring.len(), opt);
    assert_eq!(c_sam.lb, opt);
    assert_eq!(c_sam.w_sam, Some(opt));
    assert!(c_sam.w_max.is_none() && c_sam.w_comp.is_none());
    assert_eq!(solve_greedy_fast(&req), solve_greedy(&req, 0));

    // 3/2 local-search trap k=6 (2a=38, gr+oo=38, OPT=27):
    //   (a) M0-MultiCut alone solves it to exact OPT=27 without --exact!
    //   (b) --no-multicut --exact exercises Carpaneto-Toth BnB (bnb_nodes > 0).
    let trap: Vec<Vec<u8>> = [
        "01111110", "10111110", "111110111111111111",
        "111111011111111111", "1111111111011111", "1111111111101111",
    ]
    .iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();
    let c_trap_mc = certify_reads(&trap, true, true, false, false).expect("M0-MultiCut trap self-test failed");
    assert_eq!(c_trap_mc.superstring.len(), 27);
    let c_exact = certify_reads(&trap, true, false, false, true).expect("exact BnB self-test failed");
    assert_eq!(c_exact.superstring.len(), 27);
    assert_eq!(c_exact.lb, 27);
    assert!(c_exact.bnb_nodes > 0, "Expected exact BnB to branch when multicut disabled");

    // DualStair(M=8): LB_Rauzy = 48 == OPT strictly beats W_max = 34 without --exact!
    let mut dual_reads: Vec<Vec<u8>> = Vec::new();
    let m = 8usize;
    for j in 0..=m {
        dual_reads.push(format!("{}1{}", "0".repeat(m - j), "0".repeat(j)).into_bytes());
    }
    for j in 0..=2 * m {
        dual_reads.push(format!("{}0{}", "1".repeat(2 * m - j), "1".repeat(j)).into_bytes());
    }
    let c_dual = certify_reads(&dual_reads, true, true, false, false).expect("DualStair self-test failed");
    assert_eq!(c_dual.w_max, Some(34));
    assert_eq!(c_dual.lb_rauzy, 48);
    assert_eq!(c_dual.lb, 48);
    assert_eq!(c_dual.superstring.len(), 48);

    // U5(r=20) in compact mode: M0-MultiCut recovers exact OPT=162!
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
    let c_u5 = certify_reads(&u5, true, true, true, false).expect("U5 compact self-test failed");
    assert_eq!(c_u5.superstring.len(), 162);

    // Negative controls
    assert!(verify_exact(&c.superstring, &reads, c.w, c.lb + 1, c.len_2a).is_err());
    assert!(verify_exact(&c.superstring[..c.superstring.len() - 1], &reads, c.w, c.lb, c.len_2a).is_err());
    eprintln!(
        "[scs-certify SELF-TEST PASS] full OPT={}, compact SAM LB={}, DualStair LB_Rauzy={} (> W_max={}), U5(20) compact={}, exact BnB trap=27 ({} nodes, {:.2}ms), negative controls rejected.",
        opt, c_sam.lb, c_dual.lb_rauzy, c_dual.w_max.unwrap(), c_u5.superstring.len(), c_exact.bnb_nodes, c_exact.bnb_ms
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut is_fasta = false;
    let mut is_json = false;
    let mut run_greedy = true;
    let mut run_multicut = true;
    let mut force_compact = false;
    let mut use_exact = false;
    let mut input_path: Option<String> = None;
    let mut out_path: Option<String> = None;

    let mut idx = 0usize;
    while idx < args.len() {
        let a = &args[idx];
        match a.as_str() {
            "--self-test" => {
                self_test();
                return;
            }
            "--fasta" => is_fasta = true,
            "--json" => is_json = true,
            "--no-greedy" => run_greedy = false,
            "--no-multicut" => run_multicut = false,
            "--compact" => force_compact = true,
            "--exact" => use_exact = true,
            "-o" | "--out" => {
                idx += 1;
                if idx >= args.len() {
                    eprintln!("Missing path after {}", a);
                    process::exit(2);
                }
                out_path = Some(args[idx].clone());
            }
            "-h" | "--help" => {
                eprintln!("Usage: scs-certify [--exact] [--compact] [--fasta] [--json] [--out <file>] [--no-greedy] [--no-multicut] [--self-test] [file]");
                return;
            }
            _ if a.starts_with('-') => {
                eprintln!("Unknown flag: {}", a);
                process::exit(2);
            }
            _ => input_path = Some(a.clone()),
        }
        idx += 1;
    }

    let raw = match input_path {
        Some(ref p) => fs::read_to_string(p).unwrap_or_else(|e| {
            eprintln!("Failed to read {}: {}", p, e);
            process::exit(1);
        }),
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf).expect("failed to read stdin");
            buf
        }
    };

    let reads = parse_input(&raw, is_fasta);
    let cert = certify_reads(&reads, run_greedy, run_multicut, force_compact, use_exact).unwrap_or_else(|e| {
        eprintln!("CERTIFICATION FAILED: {}", e);
        process::exit(1);
    });

    let len = cert.superstring.len() as u128;
    let lb = cert.lb as u128;
    let (r_num, r_den, g_num, g_den, gap_pct) = if lb == 0 {
        (1u128, 1u128, 0u128, 1u128, 0.0)
    } else {
        let g1 = gcd_u128(len, lb);
        let diff = len - lb;
        let g2 = gcd_u128(diff, lb);
        (len / g1, lb / g1, diff / g2, lb / g2, 100.0 * (diff as f64) / (lb as f64))
    };

    if let Some(ref p) = out_path {
        fs::write(p, &cert.superstring).unwrap_or_else(|e| {
            eprintln!("Failed to write {}: {}", p, e);
            process::exit(1);
        });
    }

    let opt_json = |v: Option<usize>| v.map(|x| x.to_string()).unwrap_or_else(|| "null".into());
    let opt_txt = |v: Option<usize>| v.map(|x| x.to_string()).unwrap_or_else(|| "n/a".into());
    if is_json {
        let req_json: Vec<String> = cert.req.iter().map(|s| json_escape(s)).collect();
        println!(
            "{{\"mode\":\"{}\",\"n_raw\":{},\"n_req\":{},\"v_size\":{},\"w\":{},\"w_max\":{},\"w_comp\":{},\"w_sam\":{},\"lb_rauzy\":{},\"ap_open_lb\":{},\"lb\":{},\"lb_source\":\"{}\",\"length\":{},\"len_2a\":{},\"len_groo\":{},\"len_m0_multi\":{},\"winner\":\"{}\",\"bnb_nodes\":{},\"bnb_ms\":{:.3},\"certified_optimal\":{},\"exact_ratio\":\"{}/{}\",\"exact_gap\":\"{}/{}\",\"gap_pct\":{:.6},\"ms\":{:.3},\"superstring\":{},\"req\":[{}]}}",
            cert.mode,
            cert.n_raw,
            cert.n_req,
            cert.v_or_sam_size,
            cert.w,
            opt_json(cert.w_max),
            opt_json(cert.w_comp),
            opt_json(cert.w_sam),
            cert.lb_rauzy,
            cert.ap_open_lb,
            cert.lb,
            cert.lb_source,
            cert.superstring.len(),
            opt_json(cert.len_2a),
            opt_json(cert.len_groo),
            opt_json(cert.len_m0_multi),
            cert.winner,
            cert.bnb_nodes,
            cert.bnb_ms,
            cert.superstring.len() == cert.lb,
            r_num,
            r_den,
            g_num,
            g_den,
            gap_pct,
            cert.ms,
            json_escape(&cert.superstring),
            req_json.join(","),
        );
    } else {
        if out_path.is_none() {
            println!("{}", String::from_utf8_lossy(&cert.superstring));
        }
        let status = if cert.superstring.len() == cert.lb {
            "CERTIFIED OPTIMAL (0% gap)".to_string()
        } else {
            format!("CERTIFIED <= {:.4}% above OPT (exact gap {}/{}, ratio {}/{})", gap_pct, g_num, g_den, r_num, r_den)
        };
        eprintln!("status:       {} [mode={}]", status, cert.mode);
        eprintln!(
            "length:       {} (winner: {}, 2a={}, gr+oo={}, m0_mc={})",
            cert.superstring.len(),
            cert.winner,
            cert.len_2a.map(|x| x.to_string()).unwrap_or_else(|| "skipped".into()),
            cert.len_groo.map(|x| x.to_string()).unwrap_or_else(|| "skipped".into()),
            cert.len_m0_multi.map(|x| x.to_string()).unwrap_or_else(|| "skipped".into()),
        );
        let bnb_note = if cert.bnb_nodes > 0 {
            format!(", BnB={}n/{:.2}ms", cert.bnb_nodes, cert.bnb_ms)
        } else {
            String::new()
        };
        eprintln!(
            "lower_bound:  {} via {} (W={}, W_max={}, W_comp={}, W_sam={}, LB_Rauzy={}, AP_open={}{})",
            cert.lb,
            cert.lb_source,
            cert.w,
            opt_txt(cert.w_max),
            opt_txt(cert.w_comp),
            opt_txt(cert.w_sam),
            cert.lb_rauzy,
            cert.ap_open_lb,
            bnb_note
        );
        eprintln!("instance:     n_raw={}, n_req={}, states={}, time={:.2} ms", cert.n_raw, cert.n_req, cert.v_or_sam_size, cert.ms);
        eprintln!("verified:     all {} raw input strings contained (O(L+|T|) AC check); exact integer bounds hold.", cert.n_raw);
    }
}
