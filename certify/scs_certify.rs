//! `scs-certify`: zero-dependency Shortest Common Superstring solver with exact per-instance
//! optimality certificate.
//!
//! Uses a verified portfolio: `2-approx + trim + O(n) cyclic cut + Or-Opt` plus fast `O(n^2)`
//! `Greedy + Or-Opt` fallback when `|T| > W_max`, and switches automatically to linear-memory
//! `O(L)` Suffix-Automaton `W_sam` + `Greedy + Or-Opt` when `sum |s_i|^2` exceeds the full
//! substring trie budget (so long reads / large string pools never blow RAM).

use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;
use std::time::Instant;

use scs2approx::counts::compute_w_comp;
use scs2approx::exact::solve_exact_dp;
use scs2approx::greedy::{solve_greedy, solve_greedy_fast};
use scs2approx::improve::{best_cyclic_rotation, improve_or_opt, trim_superstring};
use scs2approx::sam::compute_w_sam;
use scs2approx::solver::solve_scs_2approx;
use scs2approx::strings::{contains_subslice, preprocess};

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
    s.push('"');
    s
}

struct CertResult {
    superstring: Vec<u8>,
    mode: &'static str,
    winner: &'static str,
    n_raw: usize,
    n_req: usize,
    v_or_sam_size: usize,
    w: usize,
    w_max: usize,
    w_comp: usize,
    lb: usize,
    len_2a: Option<usize>,
    len_groo: Option<usize>,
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
    for (i, r) in raw_reads.iter().enumerate() {
        if !contains_subslice(superstring, r) {
            return Err(format!("Containment check failed: input string #{} missing", i));
        }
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

fn certify_reads(raw_reads: &[Vec<u8>], run_greedy: bool, force_compact: bool) -> Result<CertResult, String> {
    let t0 = Instant::now();
    let req = preprocess(raw_reads);
    if req.is_empty() {
        return Ok(CertResult {
            superstring: Vec::new(),
            mode: "empty",
            winner: "empty",
            n_raw: raw_reads.len(),
            n_req: 0,
            v_or_sam_size: 0,
            w: 0,
            w_max: 0,
            w_comp: 0,
            lb: 0,
            len_2a: Some(0),
            len_groo: Some(0),
            ms: 0.0,
            req,
        });
    }

    let est_sub: u128 = req
        .iter()
        .map(|s| (s.len() as u128) * (s.len() as u128 + 1) / 2)
        .sum();
    let use_compact = force_compact || est_sub > FULL_TRIE_BUDGET;

    if use_compact {
        let sam = compute_w_sam(&req);
        let gr = solve_greedy_fast(&req);
        let (_, gord) = trim_superstring(&gr, &req);
        let grot = best_cyclic_rotation(&gord);
        let oo_passes = if req.len() > 2500 { 2 } else { 20 };
        let (groo, _) = improve_or_opt(&grot, 3, oo_passes);
        verify_exact(&groo, raw_reads, sam.w_sam_1, sam.w_sam, None)?;
        return Ok(CertResult {
            superstring: groo.clone(),
            mode: "compact_sam",
            winner: "greedy+rot+oropt",
            n_raw: raw_reads.len(),
            n_req: req.len(),
            v_or_sam_size: sam.n_states,
            w: sam.w_sam_1,
            w_max: sam.w_sam,
            w_comp: sam.w_sam,
            lb: sam.w_sam,
            len_2a: None,
            len_groo: Some(groo.len()),
            ms: t0.elapsed().as_secs_f64() * 1000.0,
            req,
        });
    }

    let res = solve_scs_2approx(&req);
    let (_, ord2a) = trim_superstring(&res.superstring, &req);
    let rot2a = best_cyclic_rotation(&ord2a);
    let oo_passes = if req.len() > 2500 { 2 } else { 50 };
    let (sol_2a, _) = improve_or_opt(&rot2a, 3, oo_passes);

    let (mut best_s, mut winner) = (sol_2a.clone(), "2approx+rot+oropt");
    let mut len_groo = None;

    if run_greedy && req.len() <= 3500 && best_s.len() > res.w_max {
        let gr = solve_greedy_fast(&req);
        let (_, gord) = trim_superstring(&gr, &req);
        let grot = best_cyclic_rotation(&gord);
        let (groo, _) = improve_or_opt(&grot, 3, oo_passes);
        len_groo = Some(groo.len());
        if groo.len() < best_s.len() {
            best_s = groo;
            winner = "greedy+rot+oropt";
        }
    }

    let w_comp = if best_s.len() > res.w_max {
        compute_w_comp(&req)
    } else {
        res.w_max
    };
    let lb = res.w_max.max(w_comp);
    verify_exact(&best_s, raw_reads, res.w_bound, lb, Some(res.superstring.len()))?;

    Ok(CertResult {
        superstring: best_s,
        mode: "full_2approx",
        winner,
        n_raw: raw_reads.len(),
        n_req: req.len(),
        v_or_sam_size: res.v_size,
        w: res.w_bound,
        w_max: res.w_max,
        w_comp,
        lb,
        len_2a: Some(sol_2a.len()),
        len_groo,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
        req,
    })
}

fn self_test() {
    let reads: Vec<Vec<u8>> = ["GATTACA", "TACAGA", "AGATT", "CAGATT"]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
    let req = preprocess(&reads);
    let opt = solve_exact_dp(&req);
    let c = certify_reads(&reads, true, false).expect("full self-test failed");
    let c_sam = certify_reads(&reads, true, true).expect("compact SAM self-test failed");
    assert_eq!(c.superstring.len(), opt);
    assert_eq!(c.lb, opt);
    assert_eq!(c_sam.superstring.len(), opt);
    assert_eq!(c_sam.lb, opt);
    assert_eq!(solve_greedy_fast(&req), solve_greedy(&req, 0));

    // Negative controls
    assert!(verify_exact(&c.superstring, &reads, c.w, c.lb + 1, c.len_2a).is_err());
    assert!(verify_exact(&c.superstring[..c.superstring.len() - 1], &reads, c.w, c.lb, c.len_2a).is_err());
    eprintln!("[scs-certify SELF-TEST PASS] full OPT={}, compact SAM LB={}, negative controls rejected.", opt, c_sam.lb);
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut is_fasta = false;
    let mut is_json = false;
    let mut run_greedy = true;
    let mut force_compact = false;
    let mut input_path: Option<String> = None;

    for a in &args {
        match a.as_str() {
            "--self-test" => {
                self_test();
                return;
            }
            "--fasta" => is_fasta = true,
            "--json" => is_json = true,
            "--no-greedy" => run_greedy = false,
            "--compact" => force_compact = true,
            "-h" | "--help" => {
                eprintln!("Usage: scs-certify [--fasta] [--json] [--no-greedy] [--compact] [--self-test] [file]");
                return;
            }
            _ if a.starts_with('-') => {
                eprintln!("Unknown flag: {}", a);
                process::exit(2);
            }
            _ => input_path = Some(a.clone()),
        }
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
    let cert = certify_reads(&reads, run_greedy, force_compact).unwrap_or_else(|e| {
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

    if is_json {
        let req_json: Vec<String> = cert.req.iter().map(|s| json_escape(s)).collect();
        println!(
            "{{\"mode\":\"{}\",\"n_raw\":{},\"n_req\":{},\"v_size\":{},\"w\":{},\"w_max\":{},\"w_comp\":{},\"lb\":{},\"length\":{},\"len_2a\":{},\"len_groo\":{},\"winner\":\"{}\",\"certified_optimal\":{},\"exact_ratio\":\"{}/{}\",\"exact_gap\":\"{}/{}\",\"gap_pct\":{:.6},\"ms\":{:.3},\"superstring\":{},\"req\":[{}]}}",
            cert.mode,
            cert.n_raw,
            cert.n_req,
            cert.v_or_sam_size,
            cert.w,
            cert.w_max,
            cert.w_comp,
            cert.lb,
            cert.superstring.len(),
            cert.len_2a.map(|x| x.to_string()).unwrap_or_else(|| "null".into()),
            cert.len_groo.map(|x| x.to_string()).unwrap_or_else(|| "null".into()),
            cert.winner,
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
        println!("{}", String::from_utf8_lossy(&cert.superstring));
        let status = if cert.superstring.len() == cert.lb {
            "CERTIFIED OPTIMAL (0% gap)".to_string()
        } else {
            format!("CERTIFIED <= {:.4}% above OPT (exact gap {}/{}, ratio {}/{})", gap_pct, g_num, g_den, r_num, r_den)
        };
        eprintln!("status:       {} [mode={}]", status, cert.mode);
        eprintln!(
            "length:       {} (winner: {}, 2a={}, gr+oo={})",
            cert.superstring.len(),
            cert.winner,
            cert.len_2a.map(|x| x.to_string()).unwrap_or_else(|| "skipped".into()),
            cert.len_groo.map(|x| x.to_string()).unwrap_or_else(|| "skipped".into()),
        );
        eprintln!("lower_bound:  {} (W={}, W_max={}, W_comp={})", cert.lb, cert.w, cert.w_max, cert.w_comp);
        eprintln!("instance:     n_raw={}, n_req={}, states={}, time={:.2} ms", cert.n_raw, cert.n_req, cert.v_or_sam_size, cert.ms);
        eprintln!("verified:     all {} raw input strings contained; exact integer bounds hold.", cert.n_raw);
    }
}
