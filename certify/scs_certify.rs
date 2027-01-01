//! `scs-certify`: zero-dependency Shortest Common Superstring solver with exact per-instance
//! optimality certificate, linear-memory O(L) compact mode, and pure-Rust exact branch-and-bound.
//!
//! Pipeline:
//!   - Small/medium instances (`sum |s_i|^2 / 2 <= 2.5M` and `n_req <= 3500`):
//!     `2-approx + trim + O(n) cyclic cut + Or-Opt`, plus fast `O(n^2)` `Greedy + Or-Opt` and
//!     `W_comp` fallback when `|T| > W_max`.
//!   - Large/long instances (`--compact`, `sum |s_i|(|s_i|+1)/2 > 2.5M`, or `n_req > 3500`):
//!     linear-memory `O(L)` bounds and solver (`preprocess_linear` + `W_sam` + `LB_Rauzy`
//!     + Greedy + `O(n)` cyclic cut), then sparse Or-3opt (`improve_order_sparse`) at any size
//!     when a gap remains, plus `Or-Opt` (`O(n^2)`) when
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
use scs2approx::improve::{
    best_cyclic_rotation, improve_or_opt, improve_or_opt_preprocessed, merge_order, trim_superstring,
};
use scs2approx::kmer::{detect_acgt_kmer_len, solve_kmer_dbg, solve_kmer_dbg_from_seqs};
use scs2approx::linear::{preprocess_linear, solve_greedy_candidates, verify_all_contained_linear};
use scs2approx::multicut::solve_m0_multicut_preprocessed;
use scs2approx::pack::{build_packed_index, emit_packed, validate_prefix, verify_packed_index, PackFormat, PackMeta};
use scs2approx::rauzy::compute_lb_rauzy;
use scs2approx::sam::{build_sam_model, SubstringComplexity};
use scs2approx::solver::solve_scs_2approx;
use scs2approx::sparse3opt::improve_order_sparse;
use scs2approx::variants::{
    certify_cyclic, certify_cyclic_rc, certify_rc, verify_all_contained_cyclic,
    verify_all_contained_cyclic_rc, verify_all_contained_rc,
};

const FULL_TRIE_BUDGET: u128 = 2_500_000;
/// Successors per string that the sparse Or-3opt considers.
const SPARSE_CANDIDATES: usize = 16;

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputFormat {
    Lines,
    Fasta,
    Fastq,
}

fn parse_input(raw: &str, fmt: InputFormat, keep_empty_lines: bool) -> Vec<Vec<u8>> {
    match fmt {
        InputFormat::Fasta => {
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
        }
        InputFormat::Fastq => {
            let mut out = Vec::new();
            let mut lines = raw.lines();
            while let Some(h) = lines.next() {
                let ht = h.trim();
                if ht.is_empty() {
                    continue;
                }
                if let Some(seq) = lines.next() {
                    let st = seq.trim();
                    if !st.is_empty() {
                        out.push(st.as_bytes().to_vec());
                    }
                }
                let _ = lines.next(); // '+'
                let _ = lines.next(); // quality
            }
            out
        }
        InputFormat::Lines => {
            if keep_empty_lines {
                raw.lines().map(|l| l.as_bytes().to_vec()).collect()
            } else {
                raw.lines()
                    .filter(|l| !l.is_empty())
                    .map(|l| l.as_bytes().to_vec())
                    .collect()
            }
        }
    }
}

fn extract_kmers(seqs: &[Vec<u8>], k: usize, acgt_only: bool) -> Vec<Vec<u8>> {
    if k == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for s in seqs {
        if s.len() < k {
            continue;
        }
        if acgt_only {
            let up: Vec<u8> = s.iter().map(|b| b.to_ascii_uppercase()).collect();
            let mut run = 0usize;
            for (i, &b) in up.iter().enumerate() {
                if matches!(b, b'A' | b'C' | b'G' | b'T') {
                    run += 1;
                    if run >= k {
                        out.push(up[i + 1 - k..=i].to_vec());
                    }
                } else {
                    run = 0;
                }
            }
        } else {
            for w in s.windows(k) {
                out.push(w.to_vec());
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

fn format_fasta(header: &str, seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(header.len() + seq.len() + seq.len() / 80 + 4);
    out.push(b'>');
    out.extend_from_slice(header.as_bytes());
    out.push(b'\n');
    for chunk in seq.chunks(80) {
        out.extend_from_slice(chunk);
        out.push(b'\n');
    }
    out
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

/// Decide whether Stage 6b should skip full-trie exact 2-approx escalation.
/// Never skips when `--exact` (`use_exact`) is requested, and guards subtraction
/// against `lb > best_len` so invalid bounds reach `verify_exact` without underflow.
fn should_skip_full_trie(
    n_req: usize,
    best_len: usize,
    lb: usize,
    is_acgt_kmer_set: bool,
    use_exact: bool,
) -> bool {
    if use_exact || n_req <= 200 {
        return false;
    }
    if is_acgt_kmer_set {
        return true;
    }
    if lb == 0 || best_len <= lb {
        return false;
    }
    let gap = best_len - lb;
    gap <= 2 || gap.saturating_mul(2000) < lb
}

fn certify_reads(
    raw_reads: &[Vec<u8>],
    run_greedy: bool,
    run_multicut: bool,
    force_compact: bool,
    use_exact: bool,
) -> Result<CertResult, String> {
    let t0 = Instant::now();

    // Pre-stage 0: If raw_reads is already an equal-length ACGT k-mer set (2 <= k <= 63)
    // and greedy/compact fast path is allowed, run 2-bit streaming De Bruijn + exact W_sam
    // BEFORE building an O(L) Aho-Corasick trie in `preprocess_linear` (equal-length k-mers
    // are already substring-free, so deduplication + Euler + 2-bit containment runs in O(n)).
    if run_greedy {
        if let Some(k) = detect_acgt_kmer_len(raw_reads) {
            if k <= 63 {
                if let Some(dbg) = solve_kmer_dbg_from_seqs(raw_reads, k, false) {
                    if dbg.superstring.len() == dbg.w_sam {
                        if dbg.w_sam_1 > dbg.w_sam || dbg.w_sam > dbg.superstring.len() {
                            return Err("Invalid 2-bit k-mer DBG bound".to_string());
                        }
                        return Ok(CertResult {
                            superstring: dbg.superstring,
                            mode: "kmer_dbg_fast_path",
                            winner: "euler_dbg",
                            lb_source: "W_sam",
                            n_raw: raw_reads.len(),
                            n_req: dbg.n_unique,
                            v_or_sam_size: dbg.n_nodes,
                            w: dbg.w_sam_1,
                            w_max: None,
                            w_comp: None,
                            w_sam: Some(dbg.w_sam),
                            lb_rauzy: 0,
                            ap_open_lb: 0,
                            lb: dbg.w_sam,
                            len_2a: None,
                            len_groo: None,
                            len_m0_multi: None,
                            bnb_nodes: 0,
                            bnb_ms: 0.0,
                            ms: t0.elapsed().as_secs_f64() * 1000.0,
                            req: if dbg.n_unique <= 5_000 {
                                preprocess_linear(raw_reads)
                            } else {
                                Vec::new()
                            },
                        });
                    }
                }
            }
        }
    }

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
    let is_acgt_kmer_set = detect_acgt_kmer_len(&req).is_some();
    let allow_full_trie = !force_compact && est_sub <= FULL_TRIE_BUDGET && req.len() <= 3500;

    let mut mode: &'static str;
    let mut winner: &'static str;
    let mut lb_source: &'static str;
    let mut v_or_sam_size: usize;
    let mut w: usize;
    let mut w_max: Option<usize> = None;
    let mut w_comp: Option<usize> = None;
    let mut w_sam: Option<usize> = None;
    let mut lb_rauzy: usize = 0;
    let mut lb: usize;
    let mut len_2a: Option<usize> = None;
    let mut len_groo: Option<usize> = None;
    let mut raw_2a_len: Option<usize> = None;
    let mut best_s: Vec<u8>;

    if run_greedy || !allow_full_trie {
        // Stage 0: Ultra-fast 2-bit packed De Bruijn + contracted G_c fast path for
        // equal-length ACGT k-mer sets (2 <= k <= 64). Returns immediately whenever
        // |superstring| == W_sam (0.000% certified optimal) without building a SAM!
        let mut dbg_best: Option<Vec<u8>> = None;
        if let Some(dbg) = solve_kmer_dbg(&req) {
            if dbg.superstring.len() == dbg.w_sam {
                verify_exact(&dbg.superstring, raw_reads, dbg.w_sam_1, dbg.w_sam, None)?;
                return Ok(CertResult {
                    superstring: dbg.superstring,
                    mode: "kmer_dbg_fast_path",
                    winner: "euler_dbg",
                    lb_source: "W_sam",
                    n_raw: raw_reads.len(),
                    n_req: req.len(),
                    v_or_sam_size: dbg.n_nodes,
                    w: dbg.w_sam_1,
                    w_max: None,
                    w_comp: None,
                    w_sam: Some(dbg.w_sam),
                    lb_rauzy: 0,
                    ap_open_lb: 0,
                    lb: dbg.w_sam,
                    len_2a: None,
                    len_groo: None,
                    len_m0_multi: None,
                    bnb_nodes: 0,
                    bnb_ms: 0.0,
                    ms: t0.elapsed().as_secs_f64() * 1000.0,
                    req,
                });
            }
            dbg_best = Some(dbg.superstring);
        }

        // Stage 1: Compact-first O(L) fast path — build SAM once, compute W_sam and extract
        // the O(L) balanced-SAM Eulerian tour directly on G(m_0) without building an extra
        // Aho-Corasick trie. Returns immediately whenever |T| == W_sam (0.000% optimal).
        let mut sam_model = build_sam_model(&req);
        let sam = sam_model.bounds;
        mode = "compact_fast_path";
        v_or_sam_size = sam.n_states;
        w = sam.w_sam_1;
        w_sam = Some(sam.w_sam);
        lb = sam.w_sam;
        lb_source = "W_sam";

        let euler = sam_model.solve_euler(&req);
        best_s = euler.superstring;
        let mut best_ord = euler.order;
        winner = "euler_sam";
        if let Some(ds) = dbg_best {
            if ds.len() < best_s.len() {
                best_s = ds;
                winner = "euler_dbg";
            }
        }

        // Stage 1b: If a gap remains, apply the exact OpenAI Section 2 period rule in place
        // on the already-built O(L) SAM, yielding exact W and W_max without O(L^2) memory.
        // If the period rule tightens the counts and a gap still remains, re-extract the
        // Euler tour on the strengthened balanced multigraph G(m).
        if best_s.len() > lb {
            let raised = sam_model.apply_period_rule(&req);
            if sam_model.bounds.w_sam_1 > w {
                w = sam_model.bounds.w_sam_1;
            }
            w_max = Some(sam_model.bounds.w_sam);
            if sam_model.bounds.w_sam > lb {
                lb = sam_model.bounds.w_sam;
                lb_source = "W_max";
            }
            if raised && best_s.len() > lb {
                let euler_p = sam_model.solve_euler(&req);
                if euler_p.superstring.len() < best_s.len() {
                    best_s = euler_p.superstring;
                    best_ord = euler_p.order;
                    winner = "euler_sam_period";
                }
            }
        }
        drop(sam_model);

        // Stage 2: O(L) Aho-Corasick Greedy + cyclic rotation ONLY if a gap remains.
        if best_s.len() > lb {
            let (gidx, succ) = solve_greedy_candidates(&req, SPARSE_CANDIDATES);
            let gord: Vec<Vec<u8>> = gidx.iter().map(|&i| req[i].clone()).collect();
            let grot = best_cyclic_rotation(&gord);
            let gsup = merge_order(&grot);
            len_groo = Some(gsup.len());
            let euler_idx: Vec<usize> = best_ord
                .iter()
                .map(|s| req.binary_search(s).expect("order holds only required strings"))
                .collect();
            if gsup.len() < best_s.len() {
                best_s = gsup;
                best_ord = grot;
                winner = "linear_greedy+rot";
            }

            // Stage 2b: Or-3opt over sparse candidate lists, from both orders. No size limit.
            for (start, name) in [(&euler_idx, "euler_sam+or3opt"), (&gidx, "linear_greedy+or3opt")] {
                if best_s.len() == lb {
                    break;
                }
                let (idx, _) = improve_order_sparse(&req, start, &succ);
                let ord: Vec<Vec<u8>> = idx.into_iter().map(|i| req[i].clone()).collect();
                let sup = merge_order(&ord);
                if sup.len() < best_s.len() {
                    best_s = sup;
                    best_ord = ord;
                    winner = name;
                }
            }
        }

        // Stage 3: O(N alpha(n)) Component-Rauzy lower bound ONLY if a gap remains.
        if best_s.len() > lb {
            lb_rauzy = compute_lb_rauzy(&req).lb_rauzy;
            if lb_rauzy > lb {
                lb = lb_rauzy;
                lb_source = "LB_Rauzy";
            }
        }

        // Stage 4: Fast SA-IS Or-Opt on medium n (only when M0-MultiCut won't run, since
        // M0-MultiCut already runs sparse Or-Opt(1..4) + 3-opt + AP_open for n <= 1000).
        if best_s.len() > lb
            && (!run_multicut || req.len() > 1000)
            && req.len() <= 1500
            && best_ord.len() == req.len()
        {
            let (oo, _) = improve_or_opt_preprocessed(&best_ord, 3, 20);
            if oo.len() < best_s.len() {
                best_s = oo;
                winner = if winner.starts_with("euler") {
                    "euler_sam+oropt"
                } else {
                    "linear_greedy+rot+oropt"
                };
                len_groo = Some(best_s.len());
            }
        }
    } else {
        // Explicit --no-greedy on small/medium instances: go straight to full 2-approx.
        let res = solve_scs_2approx(&req);
        let (_, ord2a) = trim_superstring(&res.superstring, &req);
        let rot2a = best_cyclic_rotation(&ord2a);
        let oo_passes = if req.len() > 2000 { 2 } else { 50 };
        let (sol_2a, _) = improve_or_opt(&rot2a, 3, oo_passes);
        mode = "full_2approx";
        winner = "2approx+rot+oropt";
        v_or_sam_size = res.v_size;
        w = res.w_bound;
        w_max = Some(res.w_max);
        lb = res.w_max;
        lb_source = "W_max";
        len_2a = Some(sol_2a.len());
        raw_2a_len = Some(res.superstring.len());
        best_s = sol_2a;
        if best_s.len() > lb {
            let wc = compute_w_comp(&req);
            w_comp = Some(wc);
            if wc > lb {
                lb = wc;
                lb_source = "W_comp";
            }
        }
        if best_s.len() > lb {
            lb_rauzy = compute_lb_rauzy(&req).lb_rauzy;
            if lb_rauzy > lb {
                lb = lb_rauzy;
                lb_source = "LB_Rauzy";
            }
        }
    }

    // Stage 5: Fast M_0 Multi-Cut heuristic + dual-verified AP_open when a gap remains (n <= 1000).
    let mut ap_open_lb = 0usize;
    let mut len_m0_multi = None;
    if run_multicut && best_s.len() > lb && req.len() <= 1000 {
        let mc_passes = if is_acgt_kmer_set && req.len() > 200 && best_s.len() - lb <= 8 {
            5
        } else {
            25
        };
        let mc = solve_m0_multicut_preprocessed(&req, mc_passes, Some(best_s.len()));
        ap_open_lb = mc.ap_open_lb;
        if ap_open_lb > lb {
            lb = ap_open_lb;
            lb_source = "AP_open";
        }
        if mc.final_len < usize::MAX {
            len_m0_multi = Some(mc.final_len);
            if mc.final_len < best_s.len() {
                best_s = mc.superstring;
                winner = "m0_multicut+ls";
            }
        }
    }

    // Stage 6a (when --exact): Try zero-dependency pure-Rust exact Sparse Branch-and-Cut MILP
    // (|E_+| <= 600, exact i128 dual verified) BEFORE HK-BnB or a full substring trie.
    let mut bnb_nodes = 0usize;
    let mut bnb_ms = 0.0f64;
    let mut bnb_ran = false;
    if use_exact && best_s.len() > lb && req.len() <= 400 {
        bnb_ran = true;
        let mut solved_opt = false;
        if let Some(milp) =
            scs2approx::milp::solve_exact_milp_open(&req, Some(&best_s), 600, 10_000, 5000.0)
        {
            bnb_nodes += milp.nodes;
            bnb_ms += milp.ms;
            if let Some(sup) = milp.superstring {
                if sup.len() < best_s.len() {
                    best_s = sup;
                    winner = "exact_milp";
                }
            }
            if milp.final_lb > lb {
                lb = milp.final_lb;
                lb_source = if milp.proven_optimal {
                    "exact_milp"
                } else {
                    "milp_dual_lb"
                };
            }
            solved_opt = milp.proven_optimal || best_s.len() == lb;
        }
        if !solved_opt && best_s.len() > lb {
            let bnb = solve_exact_bnb(&req, Some(&best_s), 50_000, 5000.0);
            bnb_nodes += bnb.nodes;
            bnb_ms += bnb.ms;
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
    }

    // Stage 6b: Escalate to full-trie exact 2-approx + W_max + W_comp ONLY if a gap still remains
    // and the instance fits within the full-trie budget. When `--exact` is NOT set, skip full-trie
    // escalation on medium/large inputs (n_req > 200) when either (a) the input is an ACGT k-mer
    // set (already covered by euler_dbg + SAM period + M0), or (b) compact fast-path already closed
    // the gap to <= 2 bytes or < 0.05% (avoids ~40x O(L^2) trie overhead chasing tiny gaps).
    let skip_full_trie =
        should_skip_full_trie(req.len(), best_s.len(), lb, is_acgt_kmer_set, use_exact);
    if best_s.len() > lb && allow_full_trie && len_2a.is_none() && !skip_full_trie {
        let res = solve_scs_2approx(&req);
        mode = "full_2approx_escalated";
        v_or_sam_size = res.v_size;
        if res.w_bound > w {
            w = res.w_bound;
        }
        w_max = Some(res.w_max);
        raw_2a_len = Some(res.superstring.len());
        if res.w_max > lb {
            lb = res.w_max;
            lb_source = "W_max";
        }
        let (_, ord2a) = trim_superstring(&res.superstring, &req);
        let rot2a = best_cyclic_rotation(&ord2a);
        let oo_passes = if req.len() > 2000 { 2 } else { 50 };
        let (sol_2a, _) = improve_or_opt(&rot2a, 3, oo_passes);
        len_2a = Some(sol_2a.len());
        if sol_2a.len() < best_s.len() {
            best_s = sol_2a;
            winner = "2approx+rot+oropt";
        }
        if best_s.len() > lb {
            let wc = compute_w_comp(&req);
            w_comp = Some(wc);
            if wc > lb {
                lb = wc;
                lb_source = "W_comp";
            }
        }
    }

    // Stage 6c: If --exact didn't run yet or full-trie tightened UB, run BnB if gap still remains.
    if use_exact && !bnb_ran && best_s.len() > lb && req.len() <= 400 {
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
    //   (a) O(L) euler_sam (cycle-into-cycle 2-cut splicing) alone hits exact OPT=27!
    //   (b) --no-greedy --no-multicut --exact starts from 2a=38 and exercises Carpaneto-Toth BnB (bnb_nodes > 0).
    let trap: Vec<Vec<u8>> = [
        "01111110", "10111110", "111110111111111111",
        "111111011111111111", "1111111111011111", "1111111111101111",
    ]
    .iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();
    let c_trap_mc = certify_reads(&trap, true, true, false, false).expect("trap self-test failed");
    assert_eq!(c_trap_mc.superstring.len(), 27);
    let c_exact = certify_reads(&trap, false, false, false, true).expect("exact BnB self-test failed");
    assert_eq!(c_exact.superstring.len(), 27);
    assert_eq!(c_exact.lb, 27);
    assert!(c_exact.bnb_nodes > 0, "Expected exact BnB to branch from 2-approx UB=38");

    // DualStair(M=8): compact-first path closes OPT=48 via LB_Rauzy without full trie,
    // strictly beating W_max = 34 (verified directly via solve_scs_2approx).
    let mut dual_reads: Vec<Vec<u8>> = Vec::new();
    let m = 8usize;
    for j in 0..=m {
        dual_reads.push(format!("{}1{}", "0".repeat(m - j), "0".repeat(j)).into_bytes());
    }
    for j in 0..=2 * m {
        dual_reads.push(format!("{}0{}", "1".repeat(2 * m - j), "1".repeat(j)).into_bytes());
    }
    let dual_w_max = solve_scs_2approx(&dual_reads).w_max;
    assert_eq!(dual_w_max, 34);
    let c_dual = certify_reads(&dual_reads, true, true, false, false).expect("DualStair self-test failed");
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

    // Bioinformatics parser self-tests: FASTQ + k-mer extraction + ACGT filtering + FASTA formatting
    let fq = "@r1\nGATTACA\n+\nIIIIIII\n@r2\nTACAGA\n+\nIIIIII\n@r3\nAGATT\n+\nIIIII\n";
    let fq_reads = parse_input(fq, InputFormat::Fastq, false);
    assert_eq!(fq_reads.len(), 3);
    let c_fq = certify_reads(&fq_reads, true, true, false, false).expect("FASTQ self-test failed");
    assert_eq!(c_fq.superstring.len(), 10);
    assert_eq!(c_fq.lb, 10);

    // Blank-line preservation in pack mode vs filtering in default line mode
    assert_eq!(parse_input("foo\n\nbar\n", InputFormat::Lines, false).len(), 2);
    assert_eq!(
        parse_input("foo\n\nbar\n", InputFormat::Lines, true),
        vec![b"foo".to_vec(), Vec::new(), b"bar".to_vec()]
    );
    // Escalation-skip predicate: disabled under --exact, safe when lb > best_len
    assert!(should_skip_full_trie(250, 1002, 1000, false, false));
    assert!(!should_skip_full_trie(250, 1002, 1000, false, true));
    assert!(!should_skip_full_trie(250, 999, 1000, false, false));
    assert!(!should_skip_full_trie(200, 1001, 1000, false, false));

    let fa_n = ">seq1\nacgtNNacgtac\n";
    let fa_seqs = parse_input(fa_n, InputFormat::Fasta, false);
    let km = extract_kmers(&fa_seqs, 4, true);
    assert_eq!(km, vec![b"ACGT".to_vec(), b"CGTA".to_vec(), b"GTAC".to_vec()]);
    let c_km = certify_reads(&km, true, true, false, false).expect("k-mer self-test failed");
    assert_eq!(c_km.superstring.len(), 6);
    assert_eq!(c_km.lb, 6);
    let fa_out = format_fasta("scs-certify length=6 lb=6 gap=0.0000%", &c_km.superstring);
    assert!(fa_out.starts_with(b">scs-certify "));

    // Variant self-tests: Cyclic SCS (--cyclic) and DNA SCS-RC (--rc) + negative controls
    let tri_cyc: Vec<Vec<u8>> = ["AAACC", "CCGGG", "GGGAA"]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
    let cc = certify_cyclic(&tri_cyc, true, true).expect("cyclic self-test failed");
    assert_eq!(cc.superstring.len(), 8); // AAACCGGG wraps cyclically with OPT_cyc=8 < OPT_open=10
    assert_eq!(cc.lb, 8);
    assert!(verify_all_contained_cyclic(&cc.superstring[..cc.superstring.len() - 1], &tri_cyc).is_err());

    let rc_reads: Vec<Vec<u8>> = ["AAAACCCC", "AAAAGGGG"] // rc(AAAAGGGG) = CCCCTTTT -> OPT_RC = 12 < OPT_open = 16
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
    let cr = certify_rc(&rc_reads, true, true).expect("rc self-test failed");
    assert_eq!(cr.superstring.len(), 12);
    assert_eq!(cr.lb, 12);
    assert!(verify_all_contained_rc(&cr.superstring[..cr.superstring.len() - 1], &rc_reads).is_err());

    // Combined Circular + DNA-RC (--cyclic --rc) self-test + negative control:
    // ["AAAACCCC", "TTTTGGGG"] -> rc("TTTTGGGG") = "CCCCAAAA", cyclic wrap = "AAAACCCC" (OPT=8 < 12 open RC!)
    let crc_reads: Vec<Vec<u8>> = ["AAAACCCC", "TTTTGGGG"]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
    let c_crc = certify_cyclic_rc(&crc_reads, true, true).expect("cyclic_rc self-test failed");
    assert_eq!(c_crc.superstring.len(), 8);
    assert_eq!(c_crc.lb, 8);
    assert!(verify_all_contained_cyclic_rc(&c_crc.superstring[..c_crc.superstring.len() - 1], &crc_reads).is_err());

    // Exact SAM substring-complexity (--delta) self-test:
    // ["GATTACA", "TACAGA", "AGATT", "CAGATT"] has max |V_m| = 7 and LB_V = 11 == OPT.
    let delta_s = build_sam_model(&req).substring_complexity_spectrum();
    assert_eq!(delta_s.delta_sup, 7);
    assert_eq!(delta_s.lb_from_v, opt);

    // Streaming 2-bit k-mer ingestion self-test:
    let s_dbg = solve_kmer_dbg_from_seqs(&fa_seqs, 4, true).expect("streaming k-mer DBG failed");
    assert_eq!(s_dbg.n_unique, 3);
    assert_eq!(s_dbg.superstring.len(), 6);
    assert_eq!(s_dbg.w_sam, 6);
    let s_rc = scs2approx::kmer_rc::solve_kmer_dbg_rc_from_seqs(&fa_seqs, 4, true)
        .expect("streaming k-mer RC failed");
    assert_eq!(s_rc.superstring.len(), s_rc.w_sam_rc);

    // Negative controls
    // Masked superstring (FMSI/kmercamel format) self-test + negative control.
    let rc_kmers: Vec<Vec<u8>> = ["ACGTA", "CGTAC", "TGCAA"]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
    let krc = scs2approx::kmer_rc::solve_kmer_dbg_rc(&rc_kmers).expect("kmer_dbg_rc failed");
    let (masked_min, ones_min) = scs2approx::kmer_rc::format_masked_superstring(
        &krc.superstring,
        &rc_kmers,
        true,
        scs2approx::kmer_rc::MaskMode::MinOnes,
    )
    .expect("masked min-one failed");
    assert_eq!(ones_min, krc.n_canon);
    assert_eq!(masked_min.len(), krc.superstring.len());
    // Negative control: truncating 1 byte must fail masked verification.
    assert!(scs2approx::kmer_rc::format_masked_superstring(
        &krc.superstring[..krc.superstring.len() - 1],
        &rc_kmers,
        true,
        scs2approx::kmer_rc::MaskMode::MinOnes,
    )
    .is_err());
    // Zero-copy `(offset, len)` string-table packer (`--pack`) self-test + 1-byte mutation negative control.
    let pack_idx = build_packed_index(&c.superstring, &reads).expect("pack index build failed");
    assert_eq!(pack_idx.len(), reads.len());
    let mut bad_pool = c.superstring.clone();
    let mid = bad_pool.len() / 2;
    bad_pool[mid] ^= 0x01;
    assert!(verify_packed_index(&bad_pool, &reads, &pack_idx).is_err());
    let pack_meta = PackMeta {
        raw_bytes: reads.iter().map(|s| s.len()).sum(),
        n_req: c.n_req,
        lb: c.lb,
        lb_source: c.lb_source,
        gap_pct: 0.0,
        winner: c.winner,
        ms: c.ms,
    };
    let rs_emit = emit_packed(PackFormat::Rust, "TEST", &c.superstring, &pack_idx, &pack_meta)
        .expect("rust pack emit failed");
    assert!(rs_emit.contains("TEST_POOL") && rs_emit.contains("test_get"));

    assert!(verify_exact(&c.superstring, &reads, c.w, c.lb + 1, c.len_2a).is_err());
    assert!(verify_exact(&c.superstring[..c.superstring.len() - 1], &reads, c.w, c.lb, c.len_2a).is_err());
    eprintln!(
        "[scs-certify SELF-TEST PASS] full OPT={}, compact SAM LB={}, DualStair LB_Rauzy={} (> W_max={}), U5(20) compact={}, exact BnB trap=27 ({} nodes, {:.2}ms), Cyclic=8, DNA-RC=12, Cyclic-RC=8, delta_sup={}, Masked-RC={}/{}, pack OK, streaming 2-bit OK, negative controls rejected.",
        opt, c_sam.lb, c_dual.lb_rauzy, dual_w_max, c_u5.superstring.len(), c_exact.bnb_nodes, c_exact.bnb_ms, delta_s.delta_sup, krc.superstring.len(), krc.w_sam_rc
    );
}

fn detect_format_from_path(path: &str) -> InputFormat {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".fa") || lower.ends_with(".fna") || lower.ends_with(".fasta") {
        InputFormat::Fasta
    } else if lower.ends_with(".fq") || lower.ends_with(".fastq") {
        InputFormat::Fastq
    } else {
        InputFormat::Lines
    }
}

fn format_delta_json(inp: &SubstringComplexity, out: &SubstringComplexity) -> String {
    let kp_in = (inp.delta_kp_num as f64) / (inp.delta_kp_den as f64);
    let kp_out = (out.delta_kp_num as f64) / (out.delta_kp_den as f64);
    format!(
        ",\"delta\":{{\"delta_sup\":{},\"delta_sup_m\":{},\"delta_kp\":{:.6},\"delta_kp_exact\":\"{}/{}\",\"delta_kp_m\":{},\"total_distinct_substrings\":{},\"lb_from_v\":{},\"out_delta_sup\":{},\"out_delta_sup_m\":{},\"out_delta_kp\":{:.6},\"out_delta_kp_exact\":\"{}/{}\",\"out_delta_kp_m\":{}}}",
        inp.delta_sup,
        inp.delta_sup_m,
        kp_in,
        inp.delta_kp_num,
        inp.delta_kp_den,
        inp.delta_kp_m,
        inp.total_distinct,
        inp.lb_from_v,
        out.delta_sup,
        out.delta_sup_m,
        kp_out,
        out.delta_kp_num,
        out.delta_kp_den,
        out.delta_kp_m
    )
}

fn print_delta_stderr(inp: &SubstringComplexity, out: &SubstringComplexity) {
    let kp_in = (inp.delta_kp_num as f64) / (inp.delta_kp_den as f64);
    let kp_out = (out.delta_kp_num as f64) / (out.delta_kp_den as f64);
    eprintln!(
        "delta:        input delta_sup={} (at m={}), delta_KP={}/{} ({:.4} at m={}), |V|={}, LB_V={}; output delta_sup(W)={}, delta_KP(W)={}/{} ({:.4})",
        inp.delta_sup,
        inp.delta_sup_m,
        inp.delta_kp_num,
        inp.delta_kp_den,
        kp_in,
        inp.delta_kp_m,
        inp.total_distinct,
        inp.lb_from_v,
        out.delta_sup,
        out.delta_kp_num,
        out.delta_kp_den,
        kp_out
    );
}

fn compute_delta_pair(
    reads: &[Vec<u8>],
    superstring: &[u8],
) -> (SubstringComplexity, SubstringComplexity) {
    let req_d = preprocess_linear(reads);
    let inp = build_sam_model(&req_d).substring_complexity_spectrum();
    let out = if superstring.is_empty() {
        build_sam_model(&[]).substring_complexity_spectrum()
    } else {
        build_sam_model(&[superstring.to_vec()]).substring_complexity_spectrum()
    };
    (inp, out)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut fmt_override: Option<InputFormat> = None;
    let mut is_json = false;
    let mut run_greedy = true;
    let mut run_multicut = true;
    let mut force_compact = false;
    let mut use_exact = false;
    let mut use_cyclic = false;
    let mut use_rc = false;
    let mut use_delta = false;
    let mut kmer_k: Option<usize> = None;
    let mut acgt_only = false;
    let mut input_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut out_fasta_path: Option<String> = None;
    let mut out_masked_path: Option<String> = None;
    let mut mask_mode = scs2approx::kmer_rc::MaskMode::MinOnes;
    let mut pack_fmt: Option<PackFormat> = None;
    let mut pack_prefix = String::from("PACKED");

    let mut idx = 0usize;
    while idx < args.len() {
        let a = &args[idx];
        match a.as_str() {
            "--self-test" => {
                self_test();
                return;
            }
            "--fasta" => fmt_override = Some(InputFormat::Fasta),
            "--fastq" => fmt_override = Some(InputFormat::Fastq),
            "--acgt" => acgt_only = true,
            "--kmers" => {
                idx += 1;
                if idx >= args.len() {
                    eprintln!("Missing k after --kmers");
                    process::exit(2);
                }
                let k: usize = args[idx].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid k for --kmers: {}", args[idx]);
                    process::exit(2);
                });
                if k == 0 {
                    eprintln!("--kmers k must be >= 1");
                    process::exit(2);
                }
                kmer_k = Some(k);
            }
            "--json" => is_json = true,
            "--no-greedy" => run_greedy = false,
            "--no-multicut" => run_multicut = false,
            "--compact" => force_compact = true,
            "--exact" => use_exact = true,
            "--cyclic" => use_cyclic = true,
            "--rc" => use_rc = true,
            "--delta" => use_delta = true,
            "-o" | "--out" => {
                idx += 1;
                if idx >= args.len() {
                    eprintln!("Missing path after {}", a);
                    process::exit(2);
                }
                out_path = Some(args[idx].clone());
            }
            "--out-fasta" => {
                idx += 1;
                if idx >= args.len() {
                    eprintln!("Missing path after --out-fasta");
                    process::exit(2);
                }
                out_fasta_path = Some(args[idx].clone());
            }
            "--out-masked" => {
                idx += 1;
                if idx >= args.len() {
                    eprintln!("Missing path after --out-masked");
                    process::exit(2);
                }
                out_masked_path = Some(args[idx].clone());
            }
            "--mask-mode" => {
                idx += 1;
                if idx >= args.len() {
                    eprintln!("Missing mode (min|max) after --mask-mode");
                    process::exit(2);
                }
                mask_mode = match args[idx].as_str() {
                    "min" | "min-one" | "min-ones" => scs2approx::kmer_rc::MaskMode::MinOnes,
                    "max" | "max-one" | "max-ones" => scs2approx::kmer_rc::MaskMode::MaxOnes,
                    other => {
                        eprintln!("Invalid --mask-mode '{}' (expected 'min' or 'max')", other);
                        process::exit(2);
                    }
                };
            }
            "--pack" => {
                idx += 1;
                if idx >= args.len() {
                    eprintln!("Missing format (rust|c|ts|js|json) after --pack");
                    process::exit(2);
                }
                pack_fmt = Some(PackFormat::parse(&args[idx]).unwrap_or_else(|e| {
                    eprintln!("{}", e);
                    process::exit(2);
                }));
            }
            "--prefix" => {
                idx += 1;
                if idx >= args.len() {
                    eprintln!("Missing identifier after --prefix");
                    process::exit(2);
                }
                if let Err(e) = validate_prefix(&args[idx]) {
                    eprintln!("{}", e);
                    process::exit(2);
                }
                pack_prefix = args[idx].clone();
            }
            "-h" | "--help" => {
                eprintln!("Usage: scs-certify [--cyclic] [--rc] [--exact] [--compact] [--delta] [--pack rust|c|ts|js|json] [--prefix <NAME>] [--fasta|--fastq] [--kmers <k>] [--acgt] [--json] [--out <file>] [--out-fasta <file>] [--out-masked <file>] [--mask-mode min|max] [--no-greedy] [--no-multicut] [--self-test] [file]");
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

    if pack_fmt.is_some() && (use_cyclic || use_rc) {
        eprintln!("--pack requires open unidirectional SCS (cannot combine with --cyclic or --rc)");
        process::exit(2);
    }
    if pack_fmt.is_some() && !use_exact {
        force_compact = true;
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

    let fmt = fmt_override.unwrap_or_else(|| match input_path {
        Some(ref p) => detect_format_from_path(p),
        None => InputFormat::Lines,
    });
    let parsed = parse_input(&raw, fmt, pack_fmt.is_some());

    // Direct streaming 2-bit k-mer ingestion fast path (`--kmers k`, `2 <= k <= 63`):
    // avoids allocating `Vec<Vec<u8>>` per k-mer, sorting, and Aho-Corasick preprocessing.
    // Disabled when `--pack` is requested so the packer receives the extracted k-mers.
    if let Some(k) = kmer_k {
        if (2..=63).contains(&k) && run_greedy && !use_cyclic && pack_fmt.is_none() {
            let t_stream = Instant::now();
            if use_rc {
                if let Some(mut krc) =
                    scs2approx::kmer_rc::solve_kmer_dbg_rc_from_seqs(&parsed, k, acgt_only)
                {
                    let mut kmer_winner = "kmer_dbg_rc";
                    if krc.superstring.len() > krc.w_sam_rc
                        && krc.n_fwd_unique <= 60_000
                        && krc.n_canon.saturating_mul(100) >= krc.n_fwd_unique.saturating_mul(98)
                    {
                        if let Some(udbg) = solve_kmer_dbg_from_seqs(&parsed, k, acgt_only) {
                            if udbg.superstring.len() < krc.superstring.len() {
                                krc.superstring = udbg.superstring;
                                kmer_winner = "euler_dbg_rc";
                            }
                        }
                    }
                    if krc.superstring.len() == krc.w_sam_rc || (krc.n_canon > 400 && !use_exact) {
                        assert!(krc.w_sam_rc <= krc.superstring.len());
                        let ms = t_stream.elapsed().as_secs_f64() * 1000.0;
                        let len = krc.superstring.len() as u128;
                        let lb = krc.w_sam_rc as u128;
                        let (r_num, r_den, g_num, g_den, gap_pct) = if lb == 0 {
                            (1u128, 1u128, 0u128, 1u128, 0.0)
                        } else {
                            let g1 = gcd_u128(len, lb);
                            let diff = len - lb;
                            let g2 = gcd_u128(diff, lb);
                            (len / g1, lb / g1, diff / g2, lb / g2, 100.0 * (diff as f64) / (lb as f64))
                        };
                        if let Some(ref p) = out_path {
                            fs::write(p, &krc.superstring).unwrap_or_else(|e| {
                                eprintln!("Failed to write {}: {}", p, e);
                                process::exit(1);
                            });
                        }
                        if let Some(ref p) = out_fasta_path {
                            let hdr = format!(
                                "scs-certify variant=dna_rc length={} lb={} lb_source=W_sam_RC gap={:.4}%",
                                krc.superstring.len(), krc.w_sam_rc, gap_pct
                            );
                            fs::write(p, format_fasta(&hdr, &krc.superstring)).unwrap_or_else(|e| {
                                eprintln!("Failed to write {}: {}", p, e);
                                process::exit(1);
                            });
                        }
                        if let Some(ref p) = out_masked_path {
                            let (masked, ones) =
                                scs2approx::kmer_rc::format_masked_superstring_from_seqs(
                                    &krc.superstring,
                                    &parsed,
                                    k,
                                    acgt_only,
                                    true,
                                    mask_mode,
                                )
                                .unwrap_or_else(|e| {
                                    eprintln!("Failed to format masked superstring: {}", e);
                                    process::exit(1);
                                });
                            let mtag = match mask_mode {
                                scs2approx::kmer_rc::MaskMode::MinOnes => "min-one",
                                scs2approx::kmer_rc::MaskMode::MaxOnes => "max-one",
                            };
                            let hdr = format!(
                                "scs-certify variant=dna_rc mask={} ones={} length={} lb={} lb_source=W_sam_RC gap={:.4}%",
                                mtag, ones, krc.superstring.len(), krc.w_sam_rc, gap_pct
                            );
                            let mut body = format!(">{}\n", hdr).into_bytes();
                            body.extend_from_slice(&masked);
                            body.push(b'\n');
                            fs::write(p, body).unwrap_or_else(|e| {
                                eprintln!("Failed to write {}: {}", p, e);
                                process::exit(1);
                            });
                        }
                        let delta_pair = if use_delta {
                            let km_tmp = extract_kmers(&parsed, k, acgt_only);
                            Some(compute_delta_pair(&km_tmp, &krc.superstring))
                        } else {
                            None
                        };
                        let delta_json = delta_pair
                            .as_ref()
                            .map(|(di, do_)| format_delta_json(di, do_))
                            .unwrap_or_default();
                        if is_json {
                            println!(
                                "{{\"variant\":\"dna_rc\",\"n_raw\":{},\"n_req\":{},\"w_sam_rc\":{},\"ap_rc_lb\":null,\"lb\":{},\"lb_source\":\"W_sam_RC\",\"length\":{},\"winner\":\"{}\",\"bnb_nodes\":0,\"bnb_ms\":0.000,\"certified_optimal\":{},\"exact_ratio\":\"{}/{}\",\"exact_gap\":\"{}/{}\",\"gap_pct\":{:.6},\"ms\":{:.3},\"superstring\":{}{}}}",
                                krc.n_fwd_unique, krc.n_canon, krc.w_sam_rc, krc.w_sam_rc,
                                krc.superstring.len(), kmer_winner,
                                krc.superstring.len() == krc.w_sam_rc, r_num, r_den, g_num, g_den,
                                gap_pct, ms, json_escape(&krc.superstring), delta_json
                            );
                        } else {
                            if out_path.is_none() && out_fasta_path.is_none() && out_masked_path.is_none() {
                                println!("{}", String::from_utf8_lossy(&krc.superstring));
                            }
                            let status = if krc.superstring.len() == krc.w_sam_rc {
                                "CERTIFIED OPTIMAL (0% gap)".to_string()
                            } else {
                                format!("CERTIFIED <= {:.4}% above OPT (exact gap {}/{}, ratio {}/{})", gap_pct, g_num, g_den, r_num, r_den)
                            };
                            eprintln!("status:       {} [variant=dna_rc, streaming_2bit]", status);
                            eprintln!("length:       {} (winner: {})", krc.superstring.len(), kmer_winner);
                            eprintln!("lower_bound:  {} via W_sam_RC (W_sam_RC={}, AP_RC=n/a)", krc.w_sam_rc, krc.w_sam_rc);
                            eprintln!("instance:     n_raw={}, n_req={}, time={:.2} ms", krc.n_fwd_unique, krc.n_canon, ms);
                            if let Some((ref di, ref do_)) = delta_pair {
                                print_delta_stderr(di, do_);
                            }
                            eprintln!("verified:     all {} canonical {}-mers contained on forward or RC strand (2-bit rolling check); exact integer bounds hold.", krc.n_canon, k);
                        }
                        return;
                    }
                }
            } else if let Some(dbg) = solve_kmer_dbg_from_seqs(&parsed, k, acgt_only) {
                if dbg.superstring.len() == dbg.w_sam || (dbg.n_unique > 1500 && !use_exact) {
                    assert!(dbg.w_sam_1 <= dbg.w_sam && dbg.w_sam <= dbg.superstring.len());
                    let ms = t_stream.elapsed().as_secs_f64() * 1000.0;
                    let len = dbg.superstring.len() as u128;
                    let lb = dbg.w_sam as u128;
                    let (r_num, r_den, g_num, g_den, gap_pct) = if lb == 0 {
                        (1u128, 1u128, 0u128, 1u128, 0.0)
                    } else {
                        let g1 = gcd_u128(len, lb);
                        let diff = len - lb;
                        let g2 = gcd_u128(diff, lb);
                        (len / g1, lb / g1, diff / g2, lb / g2, 100.0 * (diff as f64) / (lb as f64))
                    };
                    if let Some(ref p) = out_path {
                        fs::write(p, &dbg.superstring).unwrap_or_else(|e| {
                            eprintln!("Failed to write {}: {}", p, e);
                            process::exit(1);
                        });
                    }
                    if let Some(ref p) = out_fasta_path {
                        let hdr = format!(
                            "scs-certify length={} lb={} lb_source=W_sam gap={:.4}%",
                            dbg.superstring.len(), dbg.w_sam, gap_pct
                        );
                        fs::write(p, format_fasta(&hdr, &dbg.superstring)).unwrap_or_else(|e| {
                            eprintln!("Failed to write {}: {}", p, e);
                            process::exit(1);
                        });
                    }
                    if let Some(ref p) = out_masked_path {
                        let (masked, ones) =
                            scs2approx::kmer_rc::format_masked_superstring_from_seqs(
                                &dbg.superstring,
                                &parsed,
                                k,
                                acgt_only,
                                false,
                                mask_mode,
                            )
                            .unwrap_or_else(|e| {
                                eprintln!("Failed to format masked superstring: {}", e);
                                process::exit(1);
                            });
                        let mtag = match mask_mode {
                            scs2approx::kmer_rc::MaskMode::MinOnes => "min-one",
                            scs2approx::kmer_rc::MaskMode::MaxOnes => "max-one",
                        };
                        let hdr = format!(
                            "scs-certify variant=unidir mask={} ones={} length={} lb={} lb_source=W_sam gap={:.4}%",
                            mtag, ones, dbg.superstring.len(), dbg.w_sam, gap_pct
                        );
                        let mut body = format!(">{}\n", hdr).into_bytes();
                        body.extend_from_slice(&masked);
                        body.push(b'\n');
                        fs::write(p, body).unwrap_or_else(|e| {
                            eprintln!("Failed to write {}: {}", p, e);
                            process::exit(1);
                        });
                    }
                    let delta_pair = if use_delta {
                        let km_tmp = extract_kmers(&parsed, k, acgt_only);
                        Some(compute_delta_pair(&km_tmp, &dbg.superstring))
                    } else {
                        None
                    };
                    let delta_json = delta_pair
                        .as_ref()
                        .map(|(di, do_)| format_delta_json(di, do_))
                        .unwrap_or_default();
                    if is_json {
                        println!(
                            "{{\"mode\":\"kmer_dbg_stream\",\"n_raw\":{},\"n_req\":{},\"v_size\":{},\"w\":{},\"w_max\":null,\"w_comp\":null,\"w_sam\":{},\"lb_rauzy\":0,\"ap_open_lb\":0,\"lb\":{},\"lb_source\":\"W_sam\",\"length\":{},\"len_2a\":null,\"len_groo\":null,\"len_m0_multi\":null,\"winner\":\"euler_dbg\",\"bnb_nodes\":0,\"bnb_ms\":0.000,\"certified_optimal\":{},\"exact_ratio\":\"{}/{}\",\"exact_gap\":\"{}/{}\",\"gap_pct\":{:.6},\"ms\":{:.3},\"superstring\":{},\"req\":[]{}}}",
                            dbg.n_unique, dbg.n_unique, dbg.n_nodes, dbg.w_sam_1, dbg.w_sam,
                            dbg.w_sam, dbg.superstring.len(), dbg.superstring.len() == dbg.w_sam,
                            r_num, r_den, g_num, g_den, gap_pct, ms,
                            json_escape(&dbg.superstring), delta_json
                        );
                    } else {
                        if out_path.is_none() && out_fasta_path.is_none() && out_masked_path.is_none() {
                            println!("{}", String::from_utf8_lossy(&dbg.superstring));
                        }
                        let status = if dbg.superstring.len() == dbg.w_sam {
                            "CERTIFIED OPTIMAL (0% gap)".to_string()
                        } else {
                            format!("CERTIFIED <= {:.4}% above OPT (exact gap {}/{}, ratio {}/{})", gap_pct, g_num, g_den, r_num, r_den)
                        };
                        eprintln!("status:       {} [mode=kmer_dbg_stream]", status);
                        eprintln!("length:       {} (winner: euler_dbg, 2a=skipped, gr+oo=skipped, m0_mc=skipped)", dbg.superstring.len());
                        eprintln!("lower_bound:  {} via W_sam (W={}, W_max=n/a, W_comp=n/a, W_sam={}, LB_Rauzy=0, AP_open=0)", dbg.w_sam, dbg.w_sam_1, dbg.w_sam);
                        eprintln!("instance:     n_raw={}, n_req={}, states={}, time={:.2} ms", dbg.n_unique, dbg.n_unique, dbg.n_nodes, ms);
                        if let Some((ref di, ref do_)) = delta_pair {
                            print_delta_stderr(di, do_);
                        }
                        eprintln!("verified:     all {} unique {}-mers contained (2-bit rolling check); exact integer bounds hold.", dbg.n_unique, k);
                    }
                    return;
                }
            }
        }
    }

    let reads = match kmer_k {
        Some(k) => extract_kmers(&parsed, k, acgt_only),
        None if acgt_only => parsed
            .into_iter()
            .map(|s| s.into_iter().map(|b| b.to_ascii_uppercase()).collect::<Vec<u8>>())
            .filter(|s| !s.is_empty() && s.iter().all(|b| matches!(b, b'A' | b'C' | b'G' | b'T')))
            .collect(),
        None => parsed,
    };

    if use_cyclic && use_rc {
        let cert = certify_cyclic_rc(&reads, run_multicut, use_exact).unwrap_or_else(|e| {
            eprintln!("CIRCULAR DNA-RC CERTIFICATION FAILED: {}", e);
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
        if let Some(ref p) = out_fasta_path {
            let hdr = format!(
                "scs-certify variant=cyclic_dna_rc length={} lb={} lb_source={} gap={:.4}%",
                cert.superstring.len(), cert.lb, cert.lb_source, gap_pct
            );
            fs::write(p, format_fasta(&hdr, &cert.superstring)).unwrap_or_else(|e| {
                eprintln!("Failed to write {}: {}", p, e);
                process::exit(1);
            });
        }
        let delta_pair = if use_delta {
            Some(compute_delta_pair(&reads, &cert.superstring))
        } else {
            None
        };
        let delta_json = delta_pair
            .as_ref()
            .map(|(di, do_)| format_delta_json(di, do_))
            .unwrap_or_default();
        let opt_json = |v: Option<usize>| v.map(|x| x.to_string()).unwrap_or_else(|| "null".into());
        let opt_txt = |v: Option<usize>| v.map(|x| x.to_string()).unwrap_or_else(|| "n/a".into());
        if is_json {
            println!(
                "{{\"variant\":\"cyclic_dna_rc\",\"n_raw\":{},\"n_req\":{},\"w_sam_rc_cyc\":{},\"ap_cyc_rc_lb\":{},\"lb\":{},\"lb_source\":\"{}\",\"length\":{},\"winner\":\"{}\",\"bnb_nodes\":{},\"bnb_ms\":{:.3},\"certified_optimal\":{},\"exact_ratio\":\"{}/{}\",\"exact_gap\":\"{}/{}\",\"gap_pct\":{:.6},\"ms\":{:.3},\"superstring\":{}{}}}",
                cert.n_raw, cert.n_req, cert.w_sam_rc_cyc, opt_json(cert.ap_cyc_rc_lb), cert.lb,
                cert.lb_source, cert.superstring.len(), cert.winner, cert.bnb_nodes, cert.bnb_ms,
                cert.superstring.len() == cert.lb, r_num, r_den, g_num, g_den, gap_pct, cert.ms,
                json_escape(&cert.superstring), delta_json
            );
        } else {
            if out_path.is_none() && out_fasta_path.is_none() {
                println!("{}", String::from_utf8_lossy(&cert.superstring));
            }
            let status = if cert.superstring.len() == cert.lb {
                "CERTIFIED OPTIMAL (0% gap)".to_string()
            } else {
                format!("CERTIFIED <= {:.4}% above OPT (exact gap {}/{}, ratio {}/{})", gap_pct, g_num, g_den, r_num, r_den)
            };
            eprintln!("status:       {} [variant=cyclic_dna_rc]", status);
            eprintln!("length:       {} (winner: {})", cert.superstring.len(), cert.winner);
            let bnb_note = if cert.bnb_nodes > 0 {
                format!(", MILP={}n/{:.2}ms", cert.bnb_nodes, cert.bnb_ms)
            } else {
                String::new()
            };
            eprintln!(
                "lower_bound:  {} via {} (W_sam_RC_cyc={}, AP_cyc_RC={}{})",
                cert.lb, cert.lb_source, cert.w_sam_rc_cyc, opt_txt(cert.ap_cyc_rc_lb), bnb_note
            );
            eprintln!("instance:     n_raw={}, n_req={}, time={:.2} ms", cert.n_raw, cert.n_req, cert.ms);
            if let Some((ref di, ref do_)) = delta_pair {
                print_delta_stderr(di, do_);
            }
            eprintln!("verified:     all {} raw DNA reads contained cyclically on forward or RC strand; exact integer bounds hold.", cert.n_raw);
        }
        return;
    }

    if use_cyclic {
        let cert = certify_cyclic(&reads, run_multicut, use_exact).unwrap_or_else(|e| {
            eprintln!("CYCLIC CERTIFICATION FAILED: {}", e);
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
        if let Some(ref p) = out_fasta_path {
            let hdr = format!(
                "scs-certify variant=cyclic length={} lb={} lb_source={} gap={:.4}%",
                cert.superstring.len(), cert.lb, cert.lb_source, gap_pct
            );
            fs::write(p, format_fasta(&hdr, &cert.superstring)).unwrap_or_else(|e| {
                eprintln!("Failed to write {}: {}", p, e);
                process::exit(1);
            });
        }
        let delta_pair = if use_delta {
            Some(compute_delta_pair(&reads, &cert.superstring))
        } else {
            None
        };
        let delta_json = delta_pair
            .as_ref()
            .map(|(di, do_)| format_delta_json(di, do_))
            .unwrap_or_default();
        let opt_json = |v: Option<usize>| v.map(|x| x.to_string()).unwrap_or_else(|| "null".into());
        let opt_txt = |v: Option<usize>| v.map(|x| x.to_string()).unwrap_or_else(|| "n/a".into());
        if is_json {
            println!(
                "{{\"variant\":\"cyclic\",\"n_raw\":{},\"n_req\":{},\"w_sam_1\":{},\"cc_cyc\":{},\"lb\":{},\"lb_source\":\"{}\",\"length\":{},\"winner\":\"{}\",\"bnb_nodes\":{},\"bnb_ms\":{:.3},\"certified_optimal\":{},\"exact_ratio\":\"{}/{}\",\"exact_gap\":\"{}/{}\",\"gap_pct\":{:.6},\"ms\":{:.3},\"superstring\":{}{}}}",
                cert.n_raw, cert.n_req, cert.w_sam_1, opt_json(cert.cc_cyc), cert.lb, cert.lb_source,
                cert.superstring.len(), cert.winner, cert.bnb_nodes, cert.bnb_ms,
                cert.superstring.len() == cert.lb, r_num, r_den, g_num, g_den, gap_pct, cert.ms,
                json_escape(&cert.superstring), delta_json
            );
        } else {
            if out_path.is_none() && out_fasta_path.is_none() {
                println!("{}", String::from_utf8_lossy(&cert.superstring));
            }
            let status = if cert.superstring.len() == cert.lb {
                "CERTIFIED OPTIMAL (0% gap)".to_string()
            } else {
                format!("CERTIFIED <= {:.4}% above OPT (exact gap {}/{}, ratio {}/{})", gap_pct, g_num, g_den, r_num, r_den)
            };
            eprintln!("status:       {} [variant=cyclic]", status);
            eprintln!("length:       {} (winner: {})", cert.superstring.len(), cert.winner);
            let bnb_note = if cert.bnb_nodes > 0 {
                format!(", BnB={}n/{:.2}ms", cert.bnb_nodes, cert.bnb_ms)
            } else {
                String::new()
            };
            eprintln!(
                "lower_bound:  {} via {} (W_sam_1={}, CC_cyc={}{})",
                cert.lb, cert.lb_source, cert.w_sam_1, opt_txt(cert.cc_cyc), bnb_note
            );
            eprintln!("instance:     n_raw={}, n_req={}, time={:.2} ms", cert.n_raw, cert.n_req, cert.ms);
            if let Some((ref di, ref do_)) = delta_pair {
                print_delta_stderr(di, do_);
            }
            eprintln!("verified:     all {} raw input strings contained cyclically; exact integer bounds hold.", cert.n_raw);
        }
        return;
    }

    if use_rc {
        let cert = certify_rc(&reads, run_multicut, use_exact).unwrap_or_else(|e| {
            eprintln!("DNA-RC CERTIFICATION FAILED: {}", e);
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
        if let Some(ref p) = out_fasta_path {
            let hdr = format!(
                "scs-certify variant=dna_rc length={} lb={} lb_source={} gap={:.4}%",
                cert.superstring.len(), cert.lb, cert.lb_source, gap_pct
            );
            fs::write(p, format_fasta(&hdr, &cert.superstring)).unwrap_or_else(|e| {
                eprintln!("Failed to write {}: {}", p, e);
                process::exit(1);
            });
        }
        if let Some(ref p) = out_masked_path {
            let (masked, ones) = scs2approx::kmer_rc::format_masked_superstring(
                &cert.superstring,
                &reads,
                true,
                mask_mode,
            )
            .unwrap_or_else(|e| {
                eprintln!("Failed to format masked superstring: {}", e);
                process::exit(1);
            });
            let mtag = match mask_mode {
                scs2approx::kmer_rc::MaskMode::MinOnes => "min-one",
                scs2approx::kmer_rc::MaskMode::MaxOnes => "max-one",
            };
            let hdr = format!(
                "scs-certify variant=dna_rc mask={} ones={} length={} lb={} lb_source={} gap={:.4}%",
                mtag, ones, cert.superstring.len(), cert.lb, cert.lb_source, gap_pct
            );
            let mut body = format!(">{}\n", hdr).into_bytes();
            body.extend_from_slice(&masked);
            body.push(b'\n');
            fs::write(p, body).unwrap_or_else(|e| {
                eprintln!("Failed to write {}: {}", p, e);
                process::exit(1);
            });
        }
        let delta_pair = if use_delta {
            Some(compute_delta_pair(&reads, &cert.superstring))
        } else {
            None
        };
        let delta_json = delta_pair
            .as_ref()
            .map(|(di, do_)| format_delta_json(di, do_))
            .unwrap_or_default();
        let opt_json = |v: Option<usize>| v.map(|x| x.to_string()).unwrap_or_else(|| "null".into());
        let opt_txt = |v: Option<usize>| v.map(|x| x.to_string()).unwrap_or_else(|| "n/a".into());
        if is_json {
            println!(
                "{{\"variant\":\"dna_rc\",\"n_raw\":{},\"n_req\":{},\"w_sam_rc\":{},\"ap_rc_lb\":{},\"lb\":{},\"lb_source\":\"{}\",\"length\":{},\"winner\":\"{}\",\"bnb_nodes\":{},\"bnb_ms\":{:.3},\"certified_optimal\":{},\"exact_ratio\":\"{}/{}\",\"exact_gap\":\"{}/{}\",\"gap_pct\":{:.6},\"ms\":{:.3},\"superstring\":{}{}}}",
                cert.n_raw, cert.n_req, cert.w_sam_rc, opt_json(cert.ap_rc_lb), cert.lb, cert.lb_source,
                cert.superstring.len(), cert.winner, cert.bnb_nodes, cert.bnb_ms,
                cert.superstring.len() == cert.lb, r_num, r_den, g_num, g_den, gap_pct, cert.ms,
                json_escape(&cert.superstring), delta_json
            );
        } else {
            if out_path.is_none() && out_fasta_path.is_none() && out_masked_path.is_none() {
                println!("{}", String::from_utf8_lossy(&cert.superstring));
            }
            let status = if cert.superstring.len() == cert.lb {
                "CERTIFIED OPTIMAL (0% gap)".to_string()
            } else {
                format!("CERTIFIED <= {:.4}% above OPT (exact gap {}/{}, ratio {}/{})", gap_pct, g_num, g_den, r_num, r_den)
            };
            eprintln!("status:       {} [variant=dna_rc]", status);
            eprintln!("length:       {} (winner: {})", cert.superstring.len(), cert.winner);
            let bnb_note = if cert.bnb_nodes > 0 {
                format!(", BnB={}n/{:.2}ms", cert.bnb_nodes, cert.bnb_ms)
            } else {
                String::new()
            };
            eprintln!(
                "lower_bound:  {} via {} (W_sam_RC={}, AP_RC={}{})",
                cert.lb, cert.lb_source, cert.w_sam_rc, opt_txt(cert.ap_rc_lb), bnb_note
            );
            eprintln!("instance:     n_raw={}, n_req={}, time={:.2} ms", cert.n_raw, cert.n_req, cert.ms);
            if let Some((ref di, ref do_)) = delta_pair {
                print_delta_stderr(di, do_);
            }
            eprintln!("verified:     all {} raw DNA reads contained on forward or RC strand; exact integer bounds hold.", cert.n_raw);
        }
        return;
    }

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

    if let Some(pfmt) = pack_fmt {
        let raw_bytes: usize = reads.iter().map(|s| s.len()).sum();
        let pack_index = build_packed_index(&cert.superstring, &reads).unwrap_or_else(|e| {
            eprintln!("PACK INDEX FAILED: {}", e);
            process::exit(1);
        });
        let pmeta = PackMeta {
            raw_bytes,
            n_req: cert.n_req,
            lb: cert.lb,
            lb_source: cert.lb_source,
            gap_pct,
            winner: cert.winner,
            ms: cert.ms,
        };
        let emitted = emit_packed(pfmt, &pack_prefix, &cert.superstring, &pack_index, &pmeta)
            .unwrap_or_else(|e| {
                eprintln!("PACK EMIT FAILED: {}", e);
                process::exit(1);
            });
        if let Some(ref p) = out_path {
            fs::write(p, &emitted).unwrap_or_else(|e| {
                eprintln!("Failed to write {}: {}", p, e);
                process::exit(1);
            });
        } else {
            print!("{}", emitted);
        }
        let sav_pct = if raw_bytes == 0 {
            0.0
        } else {
            (1.0 - (cert.superstring.len() as f64) / (raw_bytes as f64)) * 100.0
        };
        eprintln!(
            "packed:       {} strings (n_req={}), {} B -> {} B (-{:.2}%), LB={} ({}, gap={:.4}%), winner={}, time={:.2} ms, round-trip 100% verified.",
            reads.len(),
            cert.n_req,
            raw_bytes,
            cert.superstring.len(),
            sav_pct,
            cert.lb,
            cert.lb_source,
            gap_pct,
            cert.winner,
            cert.ms
        );
        return;
    }

    if let Some(ref p) = out_path {
        fs::write(p, &cert.superstring).unwrap_or_else(|e| {
            eprintln!("Failed to write {}: {}", p, e);
            process::exit(1);
        });
    }
    if let Some(ref p) = out_fasta_path {
        let hdr = format!(
            "scs-certify length={} lb={} lb_source={} gap={:.4}%",
            cert.superstring.len(),
            cert.lb,
            cert.lb_source,
            gap_pct
        );
        fs::write(p, format_fasta(&hdr, &cert.superstring)).unwrap_or_else(|e| {
            eprintln!("Failed to write {}: {}", p, e);
            process::exit(1);
        });
    }
    if let Some(ref p) = out_masked_path {
        let (masked, ones) = scs2approx::kmer_rc::format_masked_superstring(
            &cert.superstring,
            &reads,
            false,
            mask_mode,
        )
        .unwrap_or_else(|e| {
            eprintln!("Failed to format masked superstring: {}", e);
            process::exit(1);
        });
        let mtag = match mask_mode {
            scs2approx::kmer_rc::MaskMode::MinOnes => "min-one",
            scs2approx::kmer_rc::MaskMode::MaxOnes => "max-one",
        };
        let hdr = format!(
            "scs-certify variant=unidir mask={} ones={} length={} lb={} lb_source={} gap={:.4}%",
            mtag, ones, cert.superstring.len(), cert.lb, cert.lb_source, gap_pct
        );
        let mut body = format!(">{}\n", hdr).into_bytes();
        body.extend_from_slice(&masked);
        body.push(b'\n');
        fs::write(p, body).unwrap_or_else(|e| {
            eprintln!("Failed to write {}: {}", p, e);
            process::exit(1);
        });
    }

    let delta_pair = if use_delta {
        Some(compute_delta_pair(&reads, &cert.superstring))
    } else {
        None
    };
    let delta_json = delta_pair
        .as_ref()
        .map(|(di, do_)| format_delta_json(di, do_))
        .unwrap_or_default();
    let opt_json = |v: Option<usize>| v.map(|x| x.to_string()).unwrap_or_else(|| "null".into());
    let opt_txt = |v: Option<usize>| v.map(|x| x.to_string()).unwrap_or_else(|| "n/a".into());
    if is_json {
        let req_json: Vec<String> = cert.req.iter().map(|s| json_escape(s)).collect();
        println!(
            "{{\"mode\":\"{}\",\"n_raw\":{},\"n_req\":{},\"v_size\":{},\"w\":{},\"w_max\":{},\"w_comp\":{},\"w_sam\":{},\"lb_rauzy\":{},\"ap_open_lb\":{},\"lb\":{},\"lb_source\":\"{}\",\"length\":{},\"len_2a\":{},\"len_groo\":{},\"len_m0_multi\":{},\"winner\":\"{}\",\"bnb_nodes\":{},\"bnb_ms\":{:.3},\"certified_optimal\":{},\"exact_ratio\":\"{}/{}\",\"exact_gap\":\"{}/{}\",\"gap_pct\":{:.6},\"ms\":{:.3},\"superstring\":{},\"req\":[{}]{}}}",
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
            delta_json,
        );
    } else {
        if out_path.is_none() && out_fasta_path.is_none() && out_masked_path.is_none() {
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
        if let Some((ref di, ref do_)) = delta_pair {
            print_delta_stderr(di, do_);
        }
        eprintln!("verified:     all {} raw input strings contained (O(L+|T|) exact check); exact integer bounds hold.", cert.n_raw);
    }
}
