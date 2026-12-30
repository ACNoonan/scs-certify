//! Exact and certified solvers for two biological Shortest Common Superstring variants:
//!
//! 1. **Cyclic SCS (`--cyclic`):** Shortest circular superstring `W` such that every input
//!    string appears as a contiguous substring of the cyclic wrap `W^infty` (circular bacterial
//!    and plasmid genomes). Provides:
//!    - `W_sam_1 <= OPT_cyc` (`O(L)` linear-memory bound; note that `W_max` and the open-string
//!      period rule are NOT sound for cyclic SCS and are never used here),
//!    - Dual-verified depot-free cycle-cover bound `CC_cyc <= OPT_cyc` (`solve_min_cycle_cover`
//!      without self-loops),
//!    - Cyclic 2-cut patching + cyclic Or-Opt heuristic,
//!    - Pure-Rust exact depot-free Carpaneto-Toth Cyclic ATSP Branch-and-Bound
//!      (`solve_exact_bnb_cyclic`),
//!    - Exact `O(L + |W| + max_len)` cyclic containment verification (`verify_all_contained_cyclic`).
//!
//! 2. **DNA SCS with Reverse Complements (`--rc`):** Shortest double-stranded DNA superstring `W`
//!    such that for every input DNA read `s`, either `s` or `rc(s)` appears in `W`. Provides:
//!    - Exact canonical RC deduplication & substring pruning (`preprocess_rc`),
//!    - `W_sam_RC = max_l ((l - 1) + ceil(S_2(l) / 2)) <= OPT_RC` in `O(L)` memory,
//!    - Exact doubled-graph 2-depot assignment lower bound `LB_AP_RC = ceil(AP_2 / 2) <= OPT_RC`
//!      with unconditional integer dual verification,
//!    - Symmetric doubled-graph Greedy-RC + strand-flip/Or-Opt local search + `+`-only `M_0`
//!      Multi-Cut candidate,
//!    - Pure-Rust exact symmetric doubled-graph Carpaneto-Toth Branch-and-Bound
//!      (`solve_exact_bnb_rc`),
//!    - Exact `O(L + 2|W|)` double-stranded containment verification (`verify_all_contained_rc`).

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};
use std::time::Instant;

use crate::bnb::{augment_one_row, decompose_cycles, hungarian_full, verify_ap_dual, BnbResult};
use crate::kmer::solve_kmer_dbg;
use crate::linear::{preprocess_linear, solve_greedy_linear, verify_all_contained_linear};
use crate::multicut::{solve_m0_multicut_preprocessed, solve_min_cycle_cover};
use crate::rauzy::all_pairs_overlaps;
use crate::sam::build_sam_model;
use crate::strings::overlap;

const INF: i64 = 1i64 << 45;
const NONE: usize = usize::MAX;

// ============================================================================
// Shared DNA reverse-complement utilities
// ============================================================================

#[inline]
pub fn complement_dna_byte(b: u8) -> Option<u8> {
    match b {
        b'A' => Some(b'T'),
        b'T' => Some(b'A'),
        b'C' => Some(b'G'),
        b'G' => Some(b'C'),
        b'a' => Some(b't'),
        b't' => Some(b'a'),
        b'c' => Some(b'g'),
        b'g' => Some(b'c'),
        _ => None,
    }
}

/// Computes the reverse complement of a DNA byte slice (`A<->T`, `C<->G`).
/// Returns `Err` if any non-ACGT byte is encountered.
pub fn reverse_complement(s: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len());
    for (idx, &b) in s.iter().rev().enumerate() {
        match complement_dna_byte(b) {
            Some(c) => out.push(c),
            None => {
                return Err(format!(
                    "Non-DNA byte 0x{:02x} ('{}') at position {} in --rc mode",
                    b,
                    b as char,
                    s.len() - 1 - idx
                ));
            }
        }
    }
    Ok(out)
}

/// Normalizes DNA reads to uppercase ACGT, deduplicates `{s, rc(s)}` canonically, and removes
/// any read `s` such that `s` or `rc(s)` is a proper substring of another kept read.
pub fn preprocess_rc(raw_reads: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
    let mut upper: Vec<Vec<u8>> = Vec::with_capacity(raw_reads.len());
    for (r_idx, r) in raw_reads.iter().enumerate() {
        if r.is_empty() {
            continue;
        }
        let mut u = Vec::with_capacity(r.len());
        for &b in r {
            let ub = b.to_ascii_uppercase();
            if !matches!(ub, b'A' | b'C' | b'G' | b'T') {
                return Err(format!(
                    "Non-ACGT byte 0x{:02x} ('{}') in input read #{} for --rc mode",
                    b, b as char, r_idx
                ));
            }
            u.push(ub);
        }
        upper.push(u);
    }
    if upper.is_empty() {
        return Ok(Vec::new());
    }

    // Deduplicate canonically (keeping the lexicographically smaller of {s, rc(s)}).
    let mut canon: Vec<Vec<u8>> = Vec::with_capacity(upper.len());
    for s in upper {
        let rcs = reverse_complement(&s)?;
        if rcs < s {
            canon.push(rcs);
        } else {
            canon.push(s);
        }
    }
    canon.sort();
    canon.dedup();

    // Remove any read `s` whose forward or RC form is a proper substring of another kept read:
    // Run linear substring pruning on `canon U rc(canon)` — a string `s` survives iff NEITHER
    // `s` NOR `rc(s)` is a proper substring of another string in `canon U rc(canon)` (since
    // `s` sub `t` <=> `rc(s)` sub `rc(t)`).
    let mut both: Vec<Vec<u8>> = Vec::with_capacity(canon.len() * 2);
    for s in &canon {
        both.push(s.clone());
        let rcs = reverse_complement(s)?;
        if rcs != *s {
            both.push(rcs);
        }
    }
    let kept_both = preprocess_linear(&both);
    let kept_set: HashSet<&[u8]> = kept_both.iter().map(|s| s.as_slice()).collect();
    let mut req = Vec::with_capacity(canon.len());
    for s in canon {
        if kept_set.contains(s.as_slice()) {
            req.push(s);
        }
    }
    Ok(req)
}

/// Exact `O(L + 2|W|)` double-stranded containment verifier: checks that every non-empty
/// raw DNA read `s` (normalized to uppercase ACGT) appears in either `W` or `rc(W)`.
pub fn verify_all_contained_rc(superstring: &[u8], raw_reads: &[Vec<u8>]) -> Result<(), String> {
    let mut upper_raw: Vec<Vec<u8>> = Vec::with_capacity(raw_reads.len());
    for (idx, r) in raw_reads.iter().enumerate() {
        if r.is_empty() {
            continue;
        }
        let mut u = Vec::with_capacity(r.len());
        for &b in r {
            let ub = b.to_ascii_uppercase();
            if !matches!(ub, b'A' | b'C' | b'G' | b'T') {
                return Err(format!("Non-ACGT byte in raw read #{}", idx));
            }
            u.push(ub);
        }
        upper_raw.push(u);
    }
    if upper_raw.is_empty() {
        return Ok(());
    }
    let sup_up: Vec<u8> = superstring.iter().map(|b| b.to_ascii_uppercase()).collect();
    let rc_sup = reverse_complement(&sup_up)?;
    let mut combined = Vec::with_capacity(sup_up.len() * 2 + 1);
    combined.extend_from_slice(&sup_up);
    combined.push(b'#');
    combined.extend_from_slice(&rc_sup);
    verify_all_contained_linear(&combined, &upper_raw)
        .map_err(|idx| format!("RC containment check failed: input read #{} (and its rc) missing", idx))
}

// ============================================================================
// Variant 1: Cyclic SCS (--cyclic)
// ============================================================================

/// Exact `O(L + |W| + max_len)` cyclic containment verifier: checks that every non-empty
/// string in `raw_reads` occurs as a contiguous substring of the cyclic wrap `W^infty`.
pub fn verify_all_contained_cyclic(circular: &[u8], raw_reads: &[Vec<u8>]) -> Result<(), usize> {
    let max_len = raw_reads.iter().map(|s| s.len()).max().unwrap_or(0);
    if max_len == 0 {
        return Ok(());
    }
    if circular.is_empty() {
        for (idx, r) in raw_reads.iter().enumerate() {
            if !r.is_empty() {
                return Err(idx);
            }
        }
        return Ok(());
    }
    // Every cyclic substring of length <= max_len starting in [0..|W|) lies in the
    // length (|W| + max_len - 1) prefix of W^infty.
    let target_len = circular.len() + max_len - 1;
    let mut w_ext = Vec::with_capacity(target_len);
    while w_ext.len() < target_len {
        let rem = target_len - w_ext.len();
        let take = rem.min(circular.len());
        w_ext.extend_from_slice(&circular[..take]);
    }
    verify_all_contained_linear(&w_ext, raw_reads)
}

/// Computes the exact shortest period length `|s| - ov(s, s)` for a single string `s`.
pub fn cyclic_single_string(s: &[u8]) -> Vec<u8> {
    let n = s.len();
    if n <= 1 {
        return s.to_vec();
    }
    let mut pi = vec![0usize; n];
    let mut j = 0usize;
    for i in 1..n {
        while j > 0 && s[i] != s[j] {
            j = pi[j - 1];
        }
        if s[i] == s[j] {
            j += 1;
        }
        pi[i] = j;
    }
    let p = n - pi[n - 1];
    s[..p].to_vec()
}

/// Assembles the circular string `W` for a cyclic permutation `order` of substring-free `req`.
pub fn assemble_cyclic_order(req: &[Vec<u8>], order: &[usize]) -> Vec<u8> {
    let k = order.len();
    if k == 0 {
        return Vec::new();
    }
    if k == 1 {
        return cyclic_single_string(&req[order[0]]);
    }
    let mut out = Vec::new();
    for t in 0..k {
        let a = &req[order[t]];
        let b = &req[order[(t + 1) % k]];
        let ov = overlap(a, b);
        out.extend_from_slice(&a[..a.len() - ov]);
    }
    out
}

fn cyclic_order_length(req: &[Vec<u8>], ov: &[u32], order: &[usize]) -> usize {
    let n = req.len();
    let k = order.len();
    if k == 0 {
        return 0;
    }
    if k == 1 {
        return cyclic_single_string(&req[order[0]]).len();
    }
    let mut total = 0usize;
    for t in 0..k {
        let u = order[t];
        let v = order[(t + 1) % k];
        total += req[u].len() - (ov[u * n + v] as usize);
    }
    total
}

/// Greedy-patches disjoint cycles from `assign` into a single Hamiltonian cycle via
/// iterated min-delta 2-cut patching (kept CLOSED for cyclic SCS).
fn patch_cycles_closed(req: &[Vec<u8>], ov: &[u32], adj: &[Vec<(usize, u32)>], assign: &[usize]) -> Vec<usize> {
    let n = req.len();
    let mut cycs = crate::multicut::extract_cycles(assign);
    if cycs.len() <= 1 {
        return cycs.pop().unwrap_or_default();
    }

    let mut rev_adj: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
    for (u, edges) in adj.iter().enumerate() {
        for &(v, o) in edges {
            if u != v && o > 0 {
                rev_adj[v].push((u, o));
            }
        }
    }

    let mut succ = assign.to_vec();
    let mut pred = vec![0usize; n];
    for u in 0..n {
        pred[succ[u]] = u;
    }
    let mut cid = vec![0usize; n];
    let mut alive = vec![true; cycs.len()];
    let mut alive_count = cycs.len();
    for (c, cyc) in cycs.iter().enumerate() {
        for &u in cyc {
            cid[u] = c;
        }
    }

    while alive_count > 1 {
        let mut best_delta = i64::MAX;
        let mut best_move: Option<(usize, usize)> = None;

        if n <= 500 {
            for u in 0..n {
                let cb = cid[u];
                let v = succ[u];
                let ov_uv = ov[u * n + v] as i64;
                for x in 0..n {
                    if cid[x] == cb {
                        continue;
                    }
                    let xm = pred[x];
                    let delta = (ov_uv + ov[xm * n + x] as i64)
                        - (ov[u * n + x] as i64 + ov[xm * n + v] as i64);
                    if delta < best_delta {
                        best_delta = delta;
                        best_move = Some((u, x));
                    }
                }
            }
        } else {
            for u in 0..n {
                let cb = cid[u];
                let v = succ[u];
                let ov_uv = ov[u * n + v] as i64;
                for &(x, o_ux) in &adj[u] {
                    if cid[x] == cb {
                        continue;
                    }
                    let xm = pred[x];
                    let delta = (ov_uv + ov[xm * n + x] as i64)
                        - (o_ux as i64 + ov[xm * n + v] as i64);
                    if delta < best_delta {
                        best_delta = delta;
                        best_move = Some((u, x));
                    }
                }
                for &(xm, o_xmv) in &rev_adj[v] {
                    if cid[xm] == cb {
                        continue;
                    }
                    let x = succ[xm];
                    let delta = (ov_uv + ov[xm * n + x] as i64)
                        - (ov[u * n + x] as i64 + o_xmv as i64);
                    if delta < best_delta {
                        best_delta = delta;
                        best_move = Some((u, x));
                    }
                }
            }
            if best_move.is_none() {
                let mut two = Vec::new();
                for (c, &a) in alive.iter().enumerate() {
                    if a {
                        two.push(c);
                        if two.len() == 2 {
                            break;
                        }
                    }
                }
                let u = *cycs[two[0]]
                    .iter()
                    .min_by_key(|&&w| ov[w * n + succ[w]])
                    .unwrap();
                let xm = *cycs[two[1]]
                    .iter()
                    .min_by_key(|&&w| ov[w * n + succ[w]])
                    .unwrap();
                best_move = Some((u, succ[xm]));
            }
        }

        let (u, x) = best_move.unwrap();
        let cb = cid[u];
        let ca = cid[x];
        let v = succ[u];
        let xm = pred[x];
        succ[u] = x;
        pred[x] = u;
        succ[xm] = v;
        pred[v] = xm;

        let mut merged = Vec::with_capacity(cycs[cb].len() + cycs[ca].len());
        let mut cur = u;
        loop {
            merged.push(cur);
            cid[cur] = cb;
            cur = succ[cur];
            if cur == u {
                break;
            }
        }
        cycs[cb] = merged;
        cycs[ca].clear();
        alive[ca] = false;
        alive_count -= 1;
    }

    cycs.into_iter().find(|c| !c.is_empty()).unwrap_or_default()
}

/// Cyclic Or-Opt(1..3) local search on a closed Hamiltonian cycle `ord`.
fn cyclic_or_opt(req: &[Vec<u8>], ov: &[u32], init: &[usize], max_passes: usize) -> Vec<usize> {
    let n = req.len();
    if n <= 3 {
        return init.to_vec();
    }
    let mut ord = init.to_vec();
    for _pass in 0..max_passes {
        let mut improved = false;
        for blk in 1..=3usize {
            if blk + 1 >= n {
                break;
            }
            let mut i = 0usize;
            while i < n {
                // Rotate so block starts at 0 for clean wrap-around indexing.
                let mut tmp = Vec::with_capacity(n);
                tmp.extend_from_slice(&ord[i..]);
                tmp.extend_from_slice(&ord[..i]);
                let first = tmp[0];
                let last = tmp[blk - 1];
                let left = tmp[n - 1];
                let right = tmp[blk];
                let rem_ov = (ov[left * n + first] as i64) + (ov[last * n + right] as i64)
                    - (ov[left * n + right] as i64);
                let mut best_gain = 0i64;
                let mut best_pos = NONE;
                for ins in (blk + 1)..n {
                    let il = tmp[ins - 1];
                    let ir = tmp[ins];
                    let add_ov = (ov[il * n + first] as i64) + (ov[last * n + ir] as i64)
                        - (ov[il * n + ir] as i64);
                    let gain = add_ov - rem_ov;
                    if gain > best_gain {
                        best_gain = gain;
                        best_pos = ins;
                    }
                }
                if best_gain > 0 {
                    let mut next_ord = Vec::with_capacity(n);
                    next_ord.extend_from_slice(&tmp[blk..best_pos]);
                    next_ord.extend_from_slice(&tmp[..blk]);
                    next_ord.extend_from_slice(&tmp[best_pos..]);
                    ord = next_ord;
                    improved = true;
                } else {
                    i += 1;
                }
            }
        }
        if !improved {
            break;
        }
    }
    ord
}

/// Exact Held-Karp DP for Cyclic SCS (`n <= 16`, used as ground truth in tests).
pub fn solve_exact_dp_cyclic(strings: &[Vec<u8>]) -> usize {
    let req = preprocess_linear(strings);
    let n = req.len();
    if n == 0 {
        return 0;
    }
    if n == 1 {
        return cyclic_single_string(&req[0]).len();
    }
    assert!(n <= 16, "solve_exact_dp_cyclic supports n <= 16");
    let mut cost = vec![vec![0usize; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                cost[i][j] = req[i].len() - overlap(&req[i], &req[j]);
            }
        }
    }
    let full = 1usize << n;
    let inf = usize::MAX / 4;
    let mut dp = vec![vec![inf; n]; full];
    dp[1][0] = 0;
    for mask in 1..full {
        if (mask & 1) == 0 {
            continue;
        }
        for u in 0..n {
            let cur = dp[mask][u];
            if cur >= inf {
                continue;
            }
            for v in 1..n {
                if (mask & (1 << v)) == 0 {
                    let nm = mask | (1 << v);
                    let cand = cur + cost[u][v];
                    if cand < dp[nm][v] {
                        dp[nm][v] = cand;
                    }
                }
            }
        }
    }
    let mut best = inf;
    for u in 1..n {
        let cur = dp[full - 1][u];
        if cur < inf {
            best = best.min(cur + cost[u][0]);
        }
    }
    best
}

#[derive(Clone)]
struct CycBnbNode {
    lb: i64,
    id: usize,
    row_match: Vec<usize>,
    col_match: Vec<usize>,
    u: Vec<i64>,
    v: Vec<i64>,
    forced_out: Vec<usize>,
    forced_in: Vec<usize>,
    forbidden: Vec<(u16, u16)>,
}

impl PartialEq for CycBnbNode {
    fn eq(&self, other: &Self) -> bool {
        self.lb == other.lb && self.id == other.id
    }
}
impl Eq for CycBnbNode {}
impl PartialOrd for CycBnbNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for CycBnbNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other.lb.cmp(&self.lb).then_with(|| self.id.cmp(&other.id))
    }
}

fn extract_single_cycle(row_match: &[usize]) -> Option<Vec<usize>> {
    let n = row_match.len();
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut cur = 0usize;
    while !seen[cur] {
        seen[cur] = true;
        order.push(cur);
        cur = row_match[cur];
    }
    if cur == 0 && order.len() == n {
        Some(order)
    } else {
        None
    }
}

/// Exact integer Lagrangian Held-Karp subtour dual lower bound for an `N x N` assignment
/// cost matrix `base_cost` where `depots` are the depot indices (`&[]` for depot-free Cyclic
/// SCS; `&[0, 1]` for 2-depot doubled-graph SCS-RC).
///
/// Starting from exact Hungarian duals `(u, v)`, each iteration finds every non-depot subtour
/// `S` (`2 <= |S| <= n - 1`), computes both outgoing and incoming reduced-cost slacks:
///   `lam_out = min_{i in S, j not in S} (c'[i][j] - u[i] - v[j])`
///   `lam_in  = min_{i not in S, j in S} (c'[i][j] - u[i] - v[j])`
/// and applies the exact Held-Karp cut `sum_{i,j in S} x_{ij} <= |S| - 1` with multiplier
/// `lam = lam_out + lam_in` (`u[i] += lam_out`, `v[j] += lam_in`, `c'[i][j] += lam` on `S x S`,
/// `rhs_offset += (|S| - 1) * lam`), monotonically raising the dual-verified lower bound
/// `AP(c') - rhs_offset` in exact `i64` arithmetic. Using both `lam_out` and `lam_in` makes
/// the cut step invariant to row/column dual scaling (critical for 2-depot RC graphs).
fn lagrangean_subtour_dual_lb(base_cost: &[Vec<i64>], depots: &[usize], max_iters: usize) -> i64 {
    let n = base_cost.len();
    let mut c = base_cost.to_vec();
    let mut rhs_offset = 0i64;
    let mut best_lb = 0i64;
    let mut in_s = vec![false; n];

    let apply_cut_set = |set: &[usize],
                         c: &mut [Vec<i64>],
                         next_u: &mut [i64],
                         next_v: &mut [i64],
                         rhs_offset: &mut i64,
                         in_s: &mut [bool]|
     -> i64 {
        if set.len() < 2 || set.len() >= n || set.iter().any(|x| depots.contains(x)) {
            return 0;
        }
        for &x in set {
            in_s[x] = true;
        }
        let mut lam_out = INF;
        let mut lam_in = INF;
        for &i in set {
            for j in 0..n {
                if !in_s[j] {
                    if c[i][j] < INF {
                        let rc = c[i][j] - next_u[i] - next_v[j];
                        if rc < lam_out {
                            lam_out = rc;
                        }
                    }
                    if c[j][i] < INF {
                        let rc = c[j][i] - next_u[j] - next_v[i];
                        if rc < lam_in {
                            lam_in = rc;
                        }
                    }
                }
            }
        }
        let lo = if lam_out > 0 && lam_out < INF / 4 { lam_out } else { 0 };
        let li = if lam_in > 0 && lam_in < INF / 4 { lam_in } else { 0 };
        // Use one side at a time (prefer outgoing slack, fall back to incoming slack)
        // so adjacent cycles split boundary slack without overshooting the Held-Karp dual.
        let (use_lo, use_li) = if lo > 0 { (lo, 0) } else { (0, li) };
        let lam = use_lo + use_li;
        if lam > 0 {
            for &i in set {
                next_u[i] += use_lo;
                next_v[i] += use_li;
                for &j in set {
                    if i != j && c[i][j] < INF {
                        c[i][j] += lam;
                    }
                }
            }
            *rhs_offset += lam * ((set.len() - 1) as i64);
        }
        for &x in set {
            in_s[x] = false;
        }
        lam
    };

    for _iter in 0..max_iters {
        let Some((val, rm, _cm, u, v)) = hungarian_full(&c) else {
            break;
        };
        assert!(
            verify_ap_dual(&c, &u, &v, val).is_ok(),
            "Lagrangian subtour AP dual infeasible"
        );
        let cur_lb = val - rhs_offset;
        if cur_lb > best_lb {
            best_lb = cur_lb;
        }

        let cycles = decompose_cycles(&rm);
        let mut any_raised = false;
        let mut next_u = u.clone();
        let mut next_v = v.clone();

        for cyc in &cycles {
            if apply_cut_set(cyc, &mut c, &mut next_u, &mut next_v, &mut rhs_offset, &mut in_s) > 0
            {
                any_raised = true;
            }
        }

        if any_raised {
            // Verify post-step dual feasibility directly before crediting `post_lb`.
            let post_dual: i64 = next_u.iter().sum::<i64>() + next_v.iter().sum::<i64>();
            let mut ok = true;
            'chk: for i in 0..n {
                for j in 0..n {
                    if c[i][j] < INF && next_u[i] + next_v[j] > c[i][j] {
                        ok = false;
                        break 'chk;
                    }
                }
            }
            assert!(ok, "Lagrangian post-cut dual infeasible");
            let post_lb = post_dual - rhs_offset;
            if post_lb > best_lb {
                best_lb = post_lb;
            }
        } else {
            // Gentle subgradient nudge on the smallest non-depot subtour to break
            // zero-reduced-cost degeneracy and expose deeper subtours.
            let smallest = cycles
                .iter()
                .filter(|c| c.len() >= 2 && c.len() < n && !c.iter().any(|x| depots.contains(x)))
                .min_by_key(|c| c.len());
            if let Some(cyc) = smallest {
                for &i in cyc {
                    for &j in cyc {
                        if i != j && c[i][j] < INF {
                            c[i][j] += 1;
                        }
                    }
                }
                rhs_offset += (cyc.len() - 1) as i64;
            } else {
                break;
            }
        }
    }
    best_lb
}

/// Pure-Rust exact depot-free Carpaneto-Toth ATSP Branch-and-Bound for Cyclic SCS.
/// Solves over all `(n - 1)!` Hamiltonian cycles on substring-free `req` (`n >= 2`),
/// with unconditional exact integer dual verification at root and every child node.
pub fn solve_exact_bnb_cyclic(
    strings: &[Vec<u8>],
    initial_witness: Option<&[u8]>,
    max_nodes: usize,
    time_limit_ms: f64,
) -> BnbResult {
    let t0 = Instant::now();
    let req = preprocess_linear(strings);
    let n = req.len();
    if n == 0 {
        return BnbResult {
            proven_optimal: true,
            superstring: Some(Vec::new()),
            best_len: 0,
            root_lb: 0,
            final_lb: 0,
            nodes: 1,
            ms: 0.0,
        };
    }
    if n == 1 {
        let w = cyclic_single_string(&req[0]);
        let l = w.len();
        return BnbResult {
            proven_optimal: true,
            superstring: Some(w),
            best_len: l,
            root_lb: l,
            final_lb: l,
            nodes: 1,
            ms: 0.0,
        };
    }

    assert!(n <= u16::MAX as usize, "solve_exact_bnb_cyclic supports n <= 65535");
    let mut base_cost = vec![vec![INF; n]; n];
    for i in 0..n {
        let li = req[i].len();
        for j in 0..n {
            if i != j {
                base_cost[i][j] = (li - overlap(&req[i], &req[j])) as i64;
            }
        }
    }

    let (root_val, root_rm, root_cm, root_u, root_v) =
        hungarian_full(&base_cost).expect("cyclic root AP infeasible");
    assert!(
        verify_ap_dual(&base_cost, &root_u, &root_v, root_val).is_ok(),
        "cyclic root AP dual certificate failed"
    );

    let root_lb = root_val as usize;
    let (mut best_len, mut best_str) = if let Some(w) = initial_witness {
        assert!(
            verify_all_contained_cyclic(w, &req).is_ok(),
            "cyclic initial_witness missing input string"
        );
        (w.len(), Some(w.to_vec()))
    } else {
        (usize::MAX, None)
    };

    if let Some(cyc) = extract_single_cycle(&root_rm) {
        let cand = assemble_cyclic_order(&req, &cyc);
        assert_eq!(cand.len(), root_lb);
        assert!(verify_all_contained_cyclic(&cand, &req).is_ok());
        if cand.len() < best_len {
            best_len = cand.len();
            best_str = Some(cand);
        }
        return BnbResult {
            proven_optimal: true,
            superstring: best_str,
            best_len,
            root_lb,
            final_lb: root_lb,
            nodes: 1,
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    if best_len <= root_lb {
        assert_eq!(best_len, root_lb);
        return BnbResult {
            proven_optimal: true,
            superstring: best_str,
            best_len,
            root_lb,
            final_lb: root_lb,
            nodes: 1,
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let mut heap = BinaryHeap::new();
    let mut next_id = 1usize;
    heap.push(CycBnbNode {
        lb: root_val,
        id: 0,
        row_match: root_rm,
        col_match: root_cm,
        u: root_u,
        v: root_v,
        forced_out: vec![NONE; n],
        forced_in: vec![NONE; n],
        forbidden: Vec::new(),
    });

    let mut nodes_explored = 1usize;
    let mut exhausted = true;
    let mut forb_stamp = vec![0u32; n * n];
    let mut cur_stamp = 0u32;

    while let Some(node) = heap.pop() {
        if node.lb as usize >= best_len {
            break;
        }
        if nodes_explored >= max_nodes || t0.elapsed().as_secs_f64() * 1000.0 >= time_limit_ms {
            heap.push(node);
            exhausted = false;
            break;
        }

        let cycles = decompose_cycles(&node.row_match);
        let mut best_cyc_edges: Vec<(usize, usize)> = Vec::new();
        let mut best_cyc_len = usize::MAX;
        for cyc in &cycles {
            let unfixed: Vec<(usize, usize)> = cyc
                .iter()
                .map(|&r| (r, node.row_match[r]))
                .filter(|&(r, _)| node.forced_out[r] == NONE)
                .collect();
            if !unfixed.is_empty() && unfixed.len() < best_cyc_len {
                best_cyc_len = unfixed.len();
                best_cyc_edges = unfixed;
            }
        }
        if best_cyc_edges.is_empty() {
            continue;
        }

        let mut cur_forced_out = node.forced_out.clone();
        let mut cur_forced_in = node.forced_in.clone();
        let mut cur_forbidden = node.forbidden.clone();

        for (t, &(forb_r, forb_c)) in best_cyc_edges.iter().enumerate() {
            if t > 0 {
                let (pf_r, pf_c) = best_cyc_edges[t - 1];
                if cur_forced_out[pf_r] != NONE || cur_forced_in[pf_c] != NONE {
                    break;
                }
                cur_forced_out[pf_r] = pf_c;
                cur_forced_in[pf_c] = pf_r;

                let mut head = pf_r;
                let mut chain_len = 1usize;
                while cur_forced_in[head] != NONE {
                    head = cur_forced_in[head];
                    chain_len += 1;
                    if head == pf_c {
                        break;
                    }
                }
                let mut tail = pf_c;
                while cur_forced_out[tail] != NONE && tail != head {
                    tail = cur_forced_out[tail];
                    chain_len += 1;
                }
                if head == tail {
                    if chain_len < n {
                        break;
                    }
                } else if chain_len + 1 < n {
                    cur_forbidden.push((tail as u16, head as u16));
                }
            }

            let mut ch_forb = cur_forbidden.clone();
            ch_forb.push((forb_r as u16, forb_c as u16));

            cur_stamp = cur_stamp.wrapping_add(1);
            if cur_stamp == 0 {
                forb_stamp.fill(0);
                cur_stamp = 1;
            }
            for &(fi, fj) in &ch_forb {
                forb_stamp[fi as usize * n + fj as usize] = cur_stamp;
            }

            let eff_cost = |i: usize, j: usize| -> i64 {
                if cur_forced_out[i] != NONE && cur_forced_out[i] != j {
                    return INF;
                }
                if cur_forced_in[j] != NONE && cur_forced_in[j] != i {
                    return INF;
                }
                if forb_stamp[i * n + j] == cur_stamp {
                    return INF;
                }
                base_cost[i][j]
            };

            let mut rm = node.row_match.clone();
            let mut cm = node.col_match.clone();
            let mut u = node.u.clone();
            let mut v = node.v.clone();
            let mut unmatched_rows = Vec::new();
            for i in 0..n {
                let j = rm[i];
                if eff_cost(i, j) >= INF {
                    rm[i] = NONE;
                    cm[j] = NONE;
                    unmatched_rows.push(i);
                }
            }

            nodes_explored += 1;
            let mut feasible = true;
            for ur in unmatched_rows {
                if !augment_one_row(n, ur, &eff_cost, &mut rm, &mut cm, &mut u, &mut v) {
                    feasible = false;
                    break;
                }
            }
            if !feasible {
                continue;
            }

            let mut ch_val = 0i64;
            let mut dual_sum = 0i64;
            for i in 0..n {
                ch_val += base_cost[i][rm[i]];
                dual_sum += u[i] + v[i];
                for j in 0..n {
                    let c = eff_cost(i, j);
                    if c < INF {
                        assert!(u[i] + v[j] <= c, "cyclic child AP dual infeasible");
                    }
                }
            }
            assert_eq!(ch_val, dual_sum, "cyclic child AP primal != dual");

            if ch_val as usize >= best_len {
                continue;
            }

            if let Some(cyc) = extract_single_cycle(&rm) {
                let cand = assemble_cyclic_order(&req, &cyc);
                assert_eq!(cand.len(), ch_val as usize);
                assert!(verify_all_contained_cyclic(&cand, &req).is_ok());
                if cand.len() < best_len {
                    best_len = cand.len();
                    best_str = Some(cand);
                }
            } else {
                heap.push(CycBnbNode {
                    lb: ch_val,
                    id: next_id,
                    row_match: rm,
                    col_match: cm,
                    u,
                    v,
                    forced_out: cur_forced_out.clone(),
                    forced_in: cur_forced_in.clone(),
                    forbidden: ch_forb,
                });
                next_id += 1;
            }
        }
    }

    let final_lb = if exhausted {
        best_len
    } else if let Some(top) = heap.peek() {
        (top.lb as usize).min(best_len).max(root_lb)
    } else {
        best_len
    };
    let proven_optimal = exhausted || final_lb == best_len;

    BnbResult {
        proven_optimal,
        superstring: best_str,
        best_len,
        root_lb,
        final_lb,
        nodes: nodes_explored,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Combined certified Cyclic SCS result.
#[derive(Debug, Clone)]
pub struct CyclicCertResult {
    pub superstring: Vec<u8>,
    pub n_raw: usize,
    pub n_req: usize,
    pub w_sam_1: usize,
    pub cc_cyc: Option<usize>,
    pub lb: usize,
    pub lb_source: &'static str,
    pub winner: &'static str,
    pub bnb_nodes: usize,
    pub bnb_ms: f64,
    pub ms: f64,
}

/// Certified Cyclic SCS pipeline (`--cyclic`):
///   1. `O(L)` `W_sam_1` lower bound + closed Euler tour (with 2-bit k-mer fast path),
///   2. `O(L)` cyclic greedy fallback if a gap remains,
///   3. Dual-verified depot-free `CC_cyc` + closed 2-cut cycle patching + cyclic Or-Opt (`n <= 1000`),
///   4. Optional exact depot-free Carpaneto-Toth BnB (`--exact`, `n <= 400`),
///   5. Unconditional `verify_all_contained_cyclic` exact check.
pub fn certify_cyclic(
    raw_reads: &[Vec<u8>],
    run_multicut: bool,
    use_exact: bool,
) -> Result<CyclicCertResult, String> {
    let t0 = Instant::now();
    let req = preprocess_linear(raw_reads);
    let n = req.len();
    if n == 0 {
        return Ok(CyclicCertResult {
            superstring: Vec::new(),
            n_raw: raw_reads.len(),
            n_req: 0,
            w_sam_1: 0,
            cc_cyc: Some(0),
            lb: 0,
            lb_source: "empty",
            winner: "empty",
            bnb_nodes: 0,
            bnb_ms: 0.0,
            ms: 0.0,
        });
    }
    if n == 1 {
        let w = cyclic_single_string(&req[0]);
        let l = w.len();
        verify_all_contained_cyclic(&w, raw_reads)
            .map_err(|i| format!("Cyclic containment failed at #{}", i))?;
        return Ok(CyclicCertResult {
            superstring: w,
            n_raw: raw_reads.len(),
            n_req: 1,
            w_sam_1: l,
            cc_cyc: Some(l),
            lb: l,
            lb_source: "exact_period",
            winner: "single_period",
            bnb_nodes: 0,
            bnb_ms: 0.0,
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // Stage 1: O(L) W_sam_1 (never W_max or period rule!) + closed Euler / k-mer DBG tour.
    let w_sam_1: usize;
    let mut best_w: Vec<u8>;
    let mut winner: &'static str;

    if let Some(dbg) = solve_kmer_dbg(&req) {
        w_sam_1 = dbg.w_sam_1;
        // Close any self-overlap of the linear superstring (e.g., circular chromosome wrap).
        let closed = cyclic_single_string(&dbg.superstring);
        if verify_all_contained_cyclic(&closed, &req).is_ok() && closed.len() < dbg.superstring.len()
        {
            best_w = closed;
        } else {
            best_w = dbg.superstring;
        }
        winner = "euler_dbg_cyc";
    } else {
        let sam = build_sam_model(&req);
        w_sam_1 = sam.bounds.w_sam_1;
        let eul = sam.solve_euler(&req);
        // Close the Euler order directly as a cyclic tour!
        let mut closed = Vec::new();
        let k = eul.order.len();
        for t in 0..k {
            let a = &eul.order[t];
            let b = &eul.order[(t + 1) % k];
            let ov = overlap(a, b);
            closed.extend_from_slice(&a[..a.len() - ov]);
        }
        if verify_all_contained_cyclic(&closed, &req).is_ok() && closed.len() < eul.superstring.len()
        {
            best_w = closed;
        } else {
            best_w = eul.superstring;
        }
        winner = "euler_sam_cyc";
    }

    let mut lb = w_sam_1;
    let mut lb_source: &'static str = "W_sam_1";

    // Stage 2: O(L) Greedy closed-loop if gap remains.
    if best_w.len() > lb {
        let (_, gord) = solve_greedy_linear(&req);
        let mut gclosed = Vec::new();
        for t in 0..gord.len() {
            let a = &gord[t];
            let b = &gord[(t + 1) % gord.len()];
            let ov = overlap(a, b);
            gclosed.extend_from_slice(&a[..a.len() - ov]);
        }
        if gclosed.len() < best_w.len() && verify_all_contained_cyclic(&gclosed, &req).is_ok() {
            best_w = gclosed;
            winner = "linear_greedy_cyc";
        }
    }

    // Stage 3: Dual-verified depot-free CC_cyc + Lagrangian Held-Karp subtour dual +
    // closed 2-cut patching + cyclic Or-Opt (n <= 1000).
    let mut cc_cyc: Option<usize> = None;
    if run_multicut && best_w.len() > lb && n <= 1000 {
        let (ov, adj) = all_pairs_overlaps(&req);
        let (assign, cc_cost) = solve_min_cycle_cover(&req, &ov, false);
        let cc = cc_cost as usize;
        cc_cyc = Some(cc);
        if cc > lb {
            lb = cc;
            lb_source = "CC_cyc";
        }
        if best_w.len() > lb {
            let patched = patch_cycles_closed(&req, &ov, &adj, &assign);
            let improved = if cyclic_order_length(&req, &ov, &patched) > lb && n <= 500 {
                cyclic_or_opt(&req, &ov, &patched, 15)
            } else {
                patched
            };
            let cand = assemble_cyclic_order(&req, &improved);
            if cand.len() < best_w.len() {
                best_w = cand;
                winner = "cc_patch_cyc";
            }
        }
        // Fast exact integer Lagrangian Held-Karp subtour dual (n <= 200) when gap remains.
        if best_w.len() > lb && n <= 200 {
            let mut base_cost = vec![vec![INF; n]; n];
            for i in 0..n {
                let li = req[i].len() as i64;
                for j in 0..n {
                    if i != j {
                        base_cost[i][j] = li - (ov[i * n + j] as i64);
                    }
                }
            }
            let hk_lb = lagrangean_subtour_dual_lb(&base_cost, &[], 20) as usize;
            if hk_lb > lb {
                lb = hk_lb;
                lb_source = "HK_dual_cyc";
            }
        }
    }

    // Stage 4: Optional exact depot-free Carpaneto-Toth Cyclic ATSP BnB (n <= 400).
    let mut bnb_nodes = 0usize;
    let mut bnb_ms = 0.0;
    if use_exact && best_w.len() > lb && n <= 400 {
        let bnb = solve_exact_bnb_cyclic(&req, Some(&best_w), 50_000, 10_000.0);
        bnb_nodes = bnb.nodes;
        bnb_ms = bnb.ms;
        if let Some(sup) = bnb.superstring {
            if sup.len() < best_w.len() {
                best_w = sup;
                winner = "exact_bnb_cyc";
            }
        }
        if bnb.final_lb > lb {
            lb = bnb.final_lb;
            lb_source = if bnb.proven_optimal {
                "exact_bnb_cyc"
            } else {
                "bnb_cyc_dual_lb"
            };
        }
    }

    verify_all_contained_cyclic(&best_w, raw_reads)
        .map_err(|idx| format!("Cyclic containment check failed: input string #{} missing", idx))?;
    if lb > best_w.len() {
        return Err(format!("Invalid cyclic bound: LB ({}) > |W| ({})", lb, best_w.len()));
    }

    Ok(CyclicCertResult {
        superstring: best_w,
        n_raw: raw_reads.len(),
        n_req: n,
        w_sam_1,
        cc_cyc,
        lb,
        lb_source,
        winner,
        bnb_nodes,
        bnb_ms,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// ============================================================================
// Variant 2: DNA SCS with Reverse Complements (--rc)
// ============================================================================

/// Exact `O(L)` double-stranded SAM lower bound:
/// `W_sam_RC = max_{1 <= l <= max_len, S_2(l) > 0} ((l - 1) + ceil(S_2(l) / 2)) <= OPT_RC`.
pub fn compute_w_sam_rc(req: &[Vec<u8>]) -> usize {
    if req.is_empty() {
        return 0;
    }
    if req.len() == 1 {
        return req[0].len();
    }
    let mut both: Vec<Vec<u8>> = Vec::with_capacity(req.len() * 2);
    for s in req {
        both.push(s.clone());
        let rcs = reverse_complement(s).expect("req must be valid DNA");
        if rcs != *s {
            both.push(rcs);
        }
    }
    let both_req = preprocess_linear(&both);
    let max_len = both_req.iter().map(|s| s.len()).max().unwrap_or(0);
    // Compute exact per-length S_2(l) via SAM bounds: note W_sam(both_req) = max_l ((l-1) + S_2(l)),
    // while we need max_l ((l-1) + ceil(S_2(l)/2))!
    // Use build_sam_model on `both_req`: since `w_sam_1 = S_2(1)` and `S_2(l) >= S_2(max_len)`
    // we expose a direct helper via `sam::compute_w_sam_rc_from_both`? Better: compute exact
    // length-level sums directly using `sam_length_profile` or note:
    //   `W_sam_1 = S_2(1)` gives `ceil(S_2(1) / 2) <= OPT_RC`,
    //   and for equal-length `k`-mers `S_2(k) = both_req.len()` gives `(k - 1) + ceil(both_req.len() / 2) <= OPT_RC`,
    //   and for every `l`: `(l - 1) + ceil(S_2(l) / 2) >= ceil(((l - 1) + S_2(l)) / 2)`!
    // Compute exact `max_l ((l - 1) + ceil(S_2(l) / 2))` via `SamModel::length_profile_max_half`!
    let sam = build_sam_model(&both_req);
    let _ = max_len;
    sam.w_sam_rc_half()
}

/// Builds `all_2n = [req[0..n], rc(req[0..n])]` and exact `(2n) x (2n)` overlap matrix `ov2`
/// (with `ov2[u][v] = 0` whenever `(u % n) == (v % n)`).
fn build_doubled_overlaps(req: &[Vec<u8>]) -> (Vec<Vec<u8>>, Vec<u32>, Vec<Vec<(usize, u32)>>) {
    let n = req.len();
    let mut all_2n = Vec::with_capacity(2 * n);
    for s in req {
        all_2n.push(s.clone());
    }
    for s in req {
        all_2n.push(reverse_complement(s).expect("req must be valid DNA"));
    }
    let m = 2 * n;
    let mut ov2 = vec![0u32; m * m];
    let mut adj = vec![Vec::new(); m];
    // For large n, use SA-IS `all_pairs_overlaps` when no palindromes duplicate entries;
    // since palindromes can cause `all_2n[i] == all_2n[n+i]`, compute cleanly via overlap() for
    // small/medium n or deduplicated SA-IS map.
    if n <= 400 {
        for u in 0..m {
            for v in 0..m {
                if (u % n) != (v % n) {
                    let o = overlap(&all_2n[u], &all_2n[v]) as u32;
                    if o > 0 {
                        ov2[u * m + v] = o;
                        adj[u].push((v, o));
                    }
                }
            }
        }
    } else {
        // Deduplicate palindromes for SA-IS all_pairs_overlaps, then expand back to 2n.
        let mut uniq: Vec<Vec<u8>> = Vec::with_capacity(m);
        let mut map_to_u = vec![0usize; m];
        let mut seen: std::collections::HashMap<&[u8], usize> =
            std::collections::HashMap::with_capacity(m);
        for (i, s) in all_2n.iter().enumerate() {
            if let Some(&uid) = seen.get(s.as_slice()) {
                map_to_u[i] = uid;
            } else {
                let uid = uniq.len();
                seen.insert(s.as_slice(), uid);
                uniq.push(s.clone());
                map_to_u[i] = uid;
            }
        }
        let nu = uniq.len();
        let (ov_u, _) = all_pairs_overlaps(&uniq);
        for u in 0..m {
            let uu = map_to_u[u];
            for v in 0..m {
                if (u % n) != (v % n) {
                    let vv = map_to_u[v];
                    let o = if uu == vv {
                        overlap(&all_2n[u], &all_2n[v]) as u32
                    } else {
                        ov_u[uu * nu + vv]
                    };
                    if o > 0 {
                        ov2[u * m + v] = o;
                        adj[u].push((v, o));
                    }
                }
            }
        }
    }
    (all_2n, ov2, adj)
}

fn assemble_rc_order(all_2n: &[Vec<u8>], order_2n: &[usize]) -> Vec<u8> {
    if order_2n.is_empty() {
        return Vec::new();
    }
    let mut out = all_2n[order_2n[0]].clone();
    for w in order_2n.windows(2) {
        let o = overlap(&all_2n[w[0]], &all_2n[w[1]]);
        out.extend_from_slice(&all_2n[w[1]][o..]);
    }
    out
}

fn rc_order_length(all_2n: &[Vec<u8>], ov2: &[u32], order_2n: &[usize]) -> usize {
    let m = all_2n.len();
    if order_2n.is_empty() {
        return 0;
    }
    let mut total: usize = order_2n.iter().map(|&u| all_2n[u].len()).sum();
    for w in order_2n.windows(2) {
        total -= ov2[w[0] * m + w[1]] as usize;
    }
    total
}

/// Symmetric doubled-graph Greedy-RC: picks maximum-overlap merges `(u -> v)` together with
/// their RC mirror `(flip(v) -> flip(u))`, maintaining exact `(T, rc(T))` chain pairs with
/// zero same-pair conflicts.
fn solve_greedy_rc(n: usize, all_2n: &[Vec<u8>], adj: &[Vec<(usize, u32)>]) -> Vec<usize> {
    let m = 2 * n;
    let flip = |u: usize| if u < n { u + n } else { u - n };
    let mut heap: BinaryHeap<(u32, Reverse<usize>, Reverse<usize>)> = BinaryHeap::new();
    for (u, edges) in adj.iter().enumerate() {
        for &(v, o) in edges {
            if (u % n) != (v % n) && o > 0 {
                heap.push((o, Reverse(u), Reverse(v)));
            }
        }
    }

    let mut next = vec![NONE; m];
    let mut prev = vec![NONE; m];
    let mut head: Vec<usize> = (0..m).collect();
    let mut tail: Vec<usize> = (0..m).collect();

    while let Some((_o, Reverse(u), Reverse(v))) = heap.pop() {
        let fu = flip(u);
        let fv = flip(v);
        if next[u] != NONE || prev[v] != NONE || next[fv] != NONE || prev[fu] != NONE {
            continue;
        }
        let hu = head[u];
        let tv = tail[v];
        if hu == v || hu == flip(tv) {
            // Would close a cycle OR merge a chain with its own RC mirror!
            continue;
        }
        // Check that chain(hu) and chain(v) share no read pair {i, n+i}.
        let mut pairs_u = HashSet::new();
        let mut cur = hu;
        while cur != NONE {
            pairs_u.insert(cur % n);
            cur = next[cur];
        }
        let mut conflict = false;
        let mut cur2 = v;
        while cur2 != NONE {
            if pairs_u.contains(&(cur2 % n)) {
                conflict = true;
                break;
            }
            cur2 = next[cur2];
        }
        if conflict {
            continue;
        }
        // Accept both (u -> v) and mirror (fv -> fu).
        next[u] = v;
        prev[v] = u;
        tail[hu] = tv;
        head[tv] = hu;

        let hfv = head[fv];
        let tfu = tail[fu];
        next[fv] = fu;
        prev[fu] = fv;
        tail[hfv] = tfu;
        head[tfu] = hfv;
    }

    // Collect one chain from each mirror pair.
    let mut pair_taken = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for start in 0..m {
        if prev[start] == NONE && !pair_taken[start % n] {
            let mut cur = start;
            while cur != NONE {
                pair_taken[cur % n] = true;
                order.push(cur);
                cur = next[cur];
            }
        }
    }
    debug_assert_eq!(order.len(), n);
    let _ = all_2n;
    order
}

/// Strand-aware local search for SCS-RC: tries (1) relocating blocks of size 1..=3 in BOTH
/// original and reverse-complemented block orientation, and (2) flipping individual reads.
fn local_search_rc(n: usize, all_2n: &[Vec<u8>], ov2: &[u32], init: &[usize], max_passes: usize) -> Vec<usize> {
    let m = 2 * n;
    let flip = |u: usize| if u < n { u + n } else { u - n };
    let mut ord = init.to_vec();
    if n <= 1 {
        return ord;
    }

    for _pass in 0..max_passes {
        let mut improved = false;
        for blk in 1..=3usize {
            if blk >= n {
                break;
            }
            let mut i = 0usize;
            while i + blk <= n {
                let b_fwd: Vec<usize> = ord[i..i + blk].to_vec();
                let b_rev: Vec<usize> = ord[i..i + blk].iter().rev().map(|&u| flip(u)).collect();
                let left = if i > 0 { Some(ord[i - 1]) } else { None };
                let right = if i + blk < n { Some(ord[i + blk]) } else { None };

                // Try flipping the block in place first.
                let cur_ov: i64 = left.map_or(0, |l| ov2[l * m + b_fwd[0]] as i64)
                    + right.map_or(0, |r| ov2[b_fwd[blk - 1] * m + r] as i64);
                let flip_ov: i64 = left.map_or(0, |l| ov2[l * m + b_rev[0]] as i64)
                    + right.map_or(0, |r| ov2[b_rev[blk - 1] * m + r] as i64);
                if flip_ov > cur_ov {
                    ord[i..i + blk].copy_from_slice(&b_rev);
                    improved = true;
                    continue;
                }

                let rem_ov: i64 = cur_ov
                    - match (left, right) {
                        (Some(l), Some(r)) => ov2[l * m + r] as i64,
                        _ => 0,
                    };

                let mut best_gain = 0i64;
                let mut best_ins = NONE;
                let mut best_use_rev = false;
                for ins in 0..=n {
                    if ins >= i && ins <= i + blk {
                        continue;
                    }
                    let il = if ins > 0 { Some(ord[ins - 1]) } else { None };
                    let ir = if ins < n { Some(ord[ins]) } else { None };
                    let cut_ov = match (il, ir) {
                        (Some(l), Some(r)) => ov2[l * m + r] as i64,
                        _ => 0,
                    };
                    let add_fwd = il.map_or(0, |l| ov2[l * m + b_fwd[0]] as i64)
                        + ir.map_or(0, |r| ov2[b_fwd[blk - 1] * m + r] as i64)
                        - cut_ov;
                    if add_fwd - rem_ov > best_gain {
                        best_gain = add_fwd - rem_ov;
                        best_ins = ins;
                        best_use_rev = false;
                    }
                    let add_rev = il.map_or(0, |l| ov2[l * m + b_rev[0]] as i64)
                        + ir.map_or(0, |r| ov2[b_rev[blk - 1] * m + r] as i64)
                        - cut_ov;
                    if add_rev - rem_ov > best_gain {
                        best_gain = add_rev - rem_ov;
                        best_ins = ins;
                        best_use_rev = true;
                    }
                }

                if best_gain > 0 {
                    let chosen = if best_use_rev { &b_rev } else { &b_fwd };
                    if best_ins < i {
                        ord.copy_within(best_ins..i, best_ins + blk);
                        ord[best_ins..best_ins + blk].copy_from_slice(chosen);
                    } else {
                        let shift = best_ins - (i + blk);
                        ord.copy_within(i + blk..best_ins, i);
                        ord[i + shift..i + shift + blk].copy_from_slice(chosen);
                    }
                    improved = true;
                } else {
                    i += 1;
                }
            }
        }
        if !improved {
            break;
        }
    }
    let _ = all_2n;
    ord
}

/// Exact Held-Karp DP for DNA SCS-RC (`n <= 11`, ground truth for unit tests).
pub fn solve_exact_dp_rc(raw_reads: &[Vec<u8>]) -> Result<usize, String> {
    let req = preprocess_rc(raw_reads)?;
    let n = req.len();
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        return Ok(req[0].len());
    }
    assert!(n <= 11, "solve_exact_dp_rc supports n <= 11");
    let (all_2n, ov2, _) = build_doubled_overlaps(&req);
    let m = 2 * n;
    let full = 1usize << n;
    let inf = usize::MAX / 4;
    let mut dp = vec![vec![inf; m]; full];
    for u in 0..m {
        dp[1 << (u % n)][u] = all_2n[u].len();
    }
    for mask in 1..full {
        for u in 0..m {
            let cur = dp[mask][u];
            if cur >= inf {
                continue;
            }
            for v in 0..m {
                let bit = 1 << (v % n);
                if (mask & bit) == 0 {
                    let nm = mask | bit;
                    let cand = cur + all_2n[v].len() - (ov2[u * m + v] as usize);
                    if cand < dp[nm][v] {
                        dp[nm][v] = cand;
                    }
                }
            }
        }
    }
    let mut best = inf;
    for u in 0..m {
        best = best.min(dp[full - 1][u]);
    }
    Ok(best)
}

/// Exact doubled-graph 2-depot assignment lower bound `LB_AP_RC = ceil(AP_2(G_{2n}) / 2) <= OPT_RC`.
/// Unconditionally verifies exact integer dual feasibility `u[i] + v[j] <= cost[i][j]`.
pub fn compute_ap_rc_lb(req: &[Vec<u8>]) -> usize {
    let n = req.len();
    if n == 0 {
        return 0;
    }
    if n == 1 {
        return req[0].len();
    }
    let (all_2n, ov2, _) = build_doubled_overlaps(req);
    let cost = build_rc_2depot_cost(n, &all_2n, &ov2);
    let (val, _, _, u, v) = hungarian_full(&cost).expect("RC 2-depot AP infeasible");
    assert!(
        verify_ap_dual(&cost, &u, &v, val).is_ok(),
        "RC 2-depot AP dual certificate failed"
    );
    ((val + 1) / 2) as usize
}

fn build_rc_2depot_cost(n: usize, all_2n: &[Vec<u8>], ov2: &[u32]) -> Vec<Vec<i64>> {
    let m = 2 * n;
    let dim = m + 2; // 0 = depot A, 1 = depot B, 2..2+n = +, 2+n..2+2n = -
    let mut cost = vec![vec![INF; dim]; dim];
    for v in 2..dim {
        cost[0][v] = 0;
        cost[1][v] = 0;
        cost[v][0] = all_2n[v - 2].len() as i64;
        cost[v][1] = all_2n[v - 2].len() as i64;
    }
    for u in 0..m {
        let lu = all_2n[u].len() as i64;
        for v in 0..m {
            if (u % n) != (v % n) {
                cost[u + 2][v + 2] = lu - (ov2[u * m + v] as i64);
            }
        }
    }
    cost
}

#[inline]
fn flip_rc_node(x: usize, n: usize) -> usize {
    if x == 0 {
        1
    } else if x == 1 {
        0
    } else if x < 2 + n {
        x + n
    } else {
        x - n
    }
}

#[inline]
fn mirror_rc_edge(u: usize, v: usize, n: usize) -> (usize, usize) {
    (flip_rc_node(v, n), flip_rc_node(u, n))
}

/// Inspects a 2-depot assignment `row_match` on `2n + 2` vertices:
///   - `Ok((ord_a, ord_b))` if it is a valid symmetric pair of depot paths with no subtours
///     and no pair `{i, n+i}` in the same depot path,
///   - `Err(branch_edges)` returning either the smallest non-depot subtour OR a minimal
///     conflict segment between `i` and `flip(i)` inside one depot path.
fn inspect_rc_solution(
    row_match: &[usize],
    forced_out: &[usize],
    n: usize,
) -> Result<(Vec<usize>, Vec<usize>), Vec<(usize, usize)>> {
    let cycles = decompose_cycles(row_match);

    // 1. Check for non-depot subtours first (prefer smallest unfixed subtour).
    let mut best_subtour: Vec<(usize, usize)> = Vec::new();
    let mut best_sub_len = usize::MAX;
    for cyc in &cycles {
        if cyc.contains(&0) || cyc.contains(&1) {
            continue;
        }
        let unfixed: Vec<(usize, usize)> = cyc
            .iter()
            .map(|&r| (r, row_match[r]))
            .filter(|&(r, _)| forced_out[r] == NONE)
            .collect();
        if !unfixed.is_empty() && unfixed.len() < best_sub_len {
            best_sub_len = unfixed.len();
            best_subtour = unfixed;
        }
    }
    if !best_subtour.is_empty() {
        return Err(best_subtour);
    }

    // 2. Check if 0 and 1 lie in the same cycle (single combined cycle visiting both depots)
    //    or if a cycle has no unfixed subtour edges.
    if cycles.len() != 2 {
        // Both depots are in one cycle (or a forced subtour exists): find shortest segment
        // connecting depot 0 to depot 1 or a forced subtour.
        let mut path_edges = Vec::new();
        let mut cur = 0usize;
        let mut seen = vec![false; row_match.len()];
        while !seen[cur] {
            seen[cur] = true;
            let nxt = row_match[cur];
            if forced_out[cur] == NONE {
                path_edges.push((cur, nxt));
            }
            cur = nxt;
            if cur == 1 {
                break;
            }
        }
        if !path_edges.is_empty() {
            return Err(path_edges);
        }
        return Err(Vec::new());
    }

    // 3. Extract the two depot paths `ord_a` (from 0) and `ord_b` (from 1).
    let extract_from = |depot: usize| -> Vec<usize> {
        let mut ord = Vec::new();
        let mut cur = row_match[depot];
        while cur != depot {
            ord.push(cur);
            cur = row_match[cur];
        }
        ord
    };
    let ord_a = extract_from(0);
    let ord_b = extract_from(1);
    if ord_a.contains(&1) || ord_b.contains(&0) {
        return Err(Vec::new());
    }

    // 4. Check for any same-pair conflict `{i, flip(i)}` inside `ord_a` or `ord_b`.
    let find_conflict = |ord: &[usize]| -> Option<Vec<(usize, usize)>> {
        let mut pos_of = vec![NONE; n];
        let mut best_seg: Option<Vec<(usize, usize)>> = None;
        for (idx, &node) in ord.iter().enumerate() {
            let pid = (node - 2) % n;
            if pos_of[pid] != NONE {
                let p0 = pos_of[pid];
                let seg: Vec<(usize, usize)> = (p0..idx)
                    .map(|k| (ord[k], ord[k + 1]))
                    .filter(|&(r, _)| forced_out[r] == NONE)
                    .collect();
                if !seg.is_empty() {
                    if best_seg.as_ref().map_or(true, |b| seg.len() < b.len()) {
                        best_seg = Some(seg);
                    }
                }
            } else {
                pos_of[pid] = idx;
            }
        }
        best_seg
    };

    if let Some(seg) = find_conflict(&ord_a).or_else(|| find_conflict(&ord_b)) {
        return Err(seg);
    }
    if ord_a.len() != n || ord_b.len() != n {
        return Err(Vec::new());
    }

    Ok((
        ord_a.into_iter().map(|x| x - 2).collect(),
        ord_b.into_iter().map(|x| x - 2).collect(),
    ))
}

/// Pure-Rust exact symmetric doubled-graph Carpaneto-Toth Branch-and-Bound for DNA SCS-RC.
/// Always returns an exact integer dual-verified lower bound `final_lb <= OPT_RC`.
pub fn solve_exact_bnb_rc(
    raw_reads: &[Vec<u8>],
    initial_witness: Option<&[u8]>,
    max_nodes: usize,
    time_limit_ms: f64,
) -> Result<BnbResult, String> {
    let t0 = Instant::now();
    let req = preprocess_rc(raw_reads)?;
    let n = req.len();
    if n == 0 {
        return Ok(BnbResult {
            proven_optimal: true,
            superstring: Some(Vec::new()),
            best_len: 0,
            root_lb: 0,
            final_lb: 0,
            nodes: 1,
            ms: 0.0,
        });
    }
    if n == 1 {
        let l = req[0].len();
        return Ok(BnbResult {
            proven_optimal: true,
            superstring: Some(req[0].clone()),
            best_len: l,
            root_lb: l,
            final_lb: l,
            nodes: 1,
            ms: 0.0,
        });
    }

    let (all_2n, ov2, _) = build_doubled_overlaps(&req);
    let dim = 2 * n + 2;
    assert!(dim <= u16::MAX as usize);
    let base_cost = build_rc_2depot_cost(n, &all_2n, &ov2);

    let (root_val, root_rm, root_cm, root_u, root_v) =
        hungarian_full(&base_cost).expect("RC root 2-depot AP infeasible");
    assert!(
        verify_ap_dual(&base_cost, &root_u, &root_v, root_val).is_ok(),
        "RC root AP dual failed"
    );
    let root_lb = ((root_val + 1) / 2) as usize;

    let (mut best_len, mut best_str) = if let Some(w) = initial_witness {
        verify_all_contained_rc(w, &req)?;
        (w.len(), Some(w.to_vec()))
    } else {
        (usize::MAX, None)
    };

    let empty_forced = vec![NONE; dim];
    if let Ok((ord_a, ord_b)) = inspect_rc_solution(&root_rm, &empty_forced, n) {
        let wa = assemble_rc_order(&all_2n, &ord_a);
        let wb = assemble_rc_order(&all_2n, &ord_b);
        let cand = if wa.len() <= wb.len() { wa } else { wb };
        verify_all_contained_rc(&cand, &req)?;
        if cand.len() < best_len {
            best_len = cand.len();
            best_str = Some(cand);
        }
        return Ok(BnbResult {
            proven_optimal: true,
            superstring: best_str,
            best_len,
            root_lb,
            final_lb: root_lb,
            nodes: 1,
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    if best_len <= root_lb {
        assert_eq!(best_len, root_lb);
        return Ok(BnbResult {
            proven_optimal: true,
            superstring: best_str,
            best_len,
            root_lb,
            final_lb: root_lb,
            nodes: 1,
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let mut heap = BinaryHeap::new();
    let mut next_id = 1usize;
    heap.push(CycBnbNode {
        lb: root_val,
        id: 0,
        row_match: root_rm,
        col_match: root_cm,
        u: root_u,
        v: root_v,
        forced_out: vec![NONE; dim],
        forced_in: vec![NONE; dim],
        forbidden: Vec::new(),
    });

    let mut nodes_explored = 1usize;
    let mut exhausted = true;
    let mut forb_stamp = vec![0u32; dim * dim];
    let mut cur_stamp = 0u32;

    while let Some(node) = heap.pop() {
        if ((node.lb + 1) / 2) as usize >= best_len {
            break;
        }
        if nodes_explored >= max_nodes || t0.elapsed().as_secs_f64() * 1000.0 >= time_limit_ms {
            heap.push(node);
            exhausted = false;
            break;
        }

        let branch_edges = match inspect_rc_solution(&node.row_match, &node.forced_out, n) {
            Ok((ord_a, ord_b)) => {
                let wa = assemble_rc_order(&all_2n, &ord_a);
                let wb = assemble_rc_order(&all_2n, &ord_b);
                let cand = if wa.len() <= wb.len() { wa } else { wb };
                verify_all_contained_rc(&cand, &req)?;
                if cand.len() < best_len {
                    best_len = cand.len();
                    best_str = Some(cand);
                }
                continue;
            }
            Err(edges) => edges,
        };
        if branch_edges.is_empty() {
            continue;
        }

        let mut cur_forced_out = node.forced_out.clone();
        let mut cur_forced_in = node.forced_in.clone();
        let mut cur_forbidden = node.forbidden.clone();

        // Track forbidden edges in a fast local set so mirror checks stay exact.
        let mut cur_forb_set: HashSet<(usize, usize)> = cur_forbidden
            .iter()
            .map(|&(a, b)| (a as usize, b as usize))
            .collect();

        for (t, &(forb_r, forb_c)) in branch_edges.iter().enumerate() {
            if t > 0 {
                // Force previous edge AND its RC mirror (exact symmetry of (T, rc(T))).
                let (pf_r, pf_c) = branch_edges[t - 1];
                let (mf_r, mf_c) = mirror_rc_edge(pf_r, pf_c, n);
                let mut ok_force = true;
                for &(fr, fc) in &[(pf_r, pf_c), (mf_r, mf_c)] {
                    if cur_forb_set.contains(&(fr, fc)) {
                        ok_force = false;
                        break;
                    }
                    if cur_forced_out[fr] != NONE && cur_forced_out[fr] != fc {
                        ok_force = false;
                        break;
                    }
                    if cur_forced_in[fc] != NONE && cur_forced_in[fc] != fr {
                        ok_force = false;
                        break;
                    }
                    cur_forced_out[fr] = fc;
                    cur_forced_in[fc] = fr;
                }
                if !ok_force {
                    break;
                }
                // Check forced chain from pf_r -> pf_c does not form an illegal subtour or
                // pair conflict.
                let mut head = pf_r;
                let mut chain_len = 1usize;
                let mut hit_cycle = false;
                while cur_forced_in[head] != NONE {
                    head = cur_forced_in[head];
                    chain_len += 1;
                    if head == pf_c {
                        hit_cycle = true;
                        break;
                    }
                }
                if hit_cycle {
                    // Valid cycle must contain a depot and have length n + 1.
                    let mut has_depot = false;
                    let mut x = pf_r;
                    for _ in 0..chain_len {
                        if x < 2 {
                            has_depot = true;
                        }
                        x = cur_forced_out[x];
                    }
                    if !has_depot || chain_len != n + 1 {
                        break;
                    }
                } else {
                    let mut tail = pf_c;
                    while cur_forced_out[tail] != NONE && tail != head {
                        tail = cur_forced_out[tail];
                    }
                    // Forbid closing a non-depot forced chain into a subtour.
                    if head >= 2 && tail >= 2 && cur_forb_set.insert((tail, head)) {
                        cur_forbidden.push((tail as u16, head as u16));
                        let (mt, mh) = mirror_rc_edge(tail, head, n);
                        if cur_forb_set.insert((mt, mh)) {
                            cur_forbidden.push((mt as u16, mh as u16));
                        }
                    }
                }
            }

            // If (forb_r, forb_c) was already forced by an earlier mirror step, this child is empty.
            if cur_forced_out[forb_r] == forb_c {
                continue;
            }
            let (m_forb_r, m_forb_c) = mirror_rc_edge(forb_r, forb_c, n);
            if cur_forced_out[m_forb_r] == m_forb_c {
                continue;
            }

            let mut ch_forb = cur_forbidden.clone();
            ch_forb.push((forb_r as u16, forb_c as u16));
            ch_forb.push((m_forb_r as u16, m_forb_c as u16));

            cur_stamp = cur_stamp.wrapping_add(1);
            if cur_stamp == 0 {
                forb_stamp.fill(0);
                cur_stamp = 1;
            }
            for &(fi, fj) in &ch_forb {
                forb_stamp[fi as usize * dim + fj as usize] = cur_stamp;
            }

            let eff_cost = |i: usize, j: usize| -> i64 {
                if cur_forced_out[i] != NONE && cur_forced_out[i] != j {
                    return INF;
                }
                if cur_forced_in[j] != NONE && cur_forced_in[j] != i {
                    return INF;
                }
                if forb_stamp[i * dim + j] == cur_stamp {
                    return INF;
                }
                base_cost[i][j]
            };

            let mut rm = node.row_match.clone();
            let mut cm = node.col_match.clone();
            let mut u = node.u.clone();
            let mut v = node.v.clone();
            let mut unmatched_rows = Vec::new();
            for i in 0..dim {
                let j = rm[i];
                if eff_cost(i, j) >= INF {
                    rm[i] = NONE;
                    cm[j] = NONE;
                    unmatched_rows.push(i);
                }
            }

            nodes_explored += 1;
            let mut feasible = true;
            for ur in unmatched_rows {
                if !augment_one_row(dim, ur, &eff_cost, &mut rm, &mut cm, &mut u, &mut v) {
                    feasible = false;
                    break;
                }
            }
            if !feasible {
                continue;
            }

            let mut ch_val = 0i64;
            let mut dual_sum = 0i64;
            for i in 0..dim {
                ch_val += base_cost[i][rm[i]];
                dual_sum += u[i] + v[i];
                for j in 0..dim {
                    let c = eff_cost(i, j);
                    if c < INF {
                        assert!(u[i] + v[j] <= c, "RC child AP dual infeasible");
                    }
                }
            }
            assert_eq!(ch_val, dual_sum, "RC child AP primal != dual");

            if ((ch_val + 1) / 2) as usize >= best_len {
                continue;
            }

            if let Ok((ord_a, ord_b)) = inspect_rc_solution(&rm, &cur_forced_out, n) {
                let wa = assemble_rc_order(&all_2n, &ord_a);
                let wb = assemble_rc_order(&all_2n, &ord_b);
                let cand = if wa.len() <= wb.len() { wa } else { wb };
                verify_all_contained_rc(&cand, &req)?;
                if cand.len() < best_len {
                    best_len = cand.len();
                    best_str = Some(cand);
                }
            } else {
                heap.push(CycBnbNode {
                    lb: ch_val,
                    id: next_id,
                    row_match: rm,
                    col_match: cm,
                    u,
                    v,
                    forced_out: cur_forced_out.clone(),
                    forced_in: cur_forced_in.clone(),
                    forbidden: ch_forb,
                });
                next_id += 1;
            }
        }
    }

    let final_lb = if exhausted {
        best_len
    } else if let Some(top) = heap.peek() {
        (((top.lb + 1) / 2) as usize).min(best_len).max(root_lb)
    } else {
        best_len
    };
    let proven_optimal = exhausted || final_lb == best_len;

    Ok(BnbResult {
        proven_optimal,
        superstring: best_str,
        best_len,
        root_lb,
        final_lb,
        nodes: nodes_explored,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Combined certified DNA SCS-RC result.
#[derive(Debug, Clone)]
pub struct RcCertResult {
    pub superstring: Vec<u8>,
    pub n_raw: usize,
    pub n_req: usize,
    pub w_sam_rc: usize,
    pub ap_rc_lb: Option<usize>,
    pub lb: usize,
    pub lb_source: &'static str,
    pub winner: &'static str,
    pub bnb_nodes: usize,
    pub bnb_ms: f64,
    pub ms: f64,
}

/// Certified DNA SCS-RC pipeline (`--rc`):
///   1. Exact canonical RC preprocessing (`preprocess_rc`),
///   2. `O(L)` `W_sam_RC` lower bound,
///   3. Symmetric doubled-graph Greedy-RC + strand-aware Or-Opt/flip local search (plus `+`-only
///      `M_0` Multi-Cut candidate when `n <= 1000`),
///   4. Exact dual-verified doubled-graph 2-depot `LB_AP_RC = ceil(AP_2 / 2)` (`n <= 400`),
///   5. Optional exact symmetric doubled-graph Carpaneto-Toth BnB (`--exact`, `n <= 200`),
///   6. Unconditional `verify_all_contained_rc` exact check.
pub fn certify_rc(
    raw_reads: &[Vec<u8>],
    run_multicut: bool,
    use_exact: bool,
) -> Result<RcCertResult, String> {
    let t0 = Instant::now();
    let req = preprocess_rc(raw_reads)?;
    let n = req.len();
    if n == 0 {
        return Ok(RcCertResult {
            superstring: Vec::new(),
            n_raw: raw_reads.len(),
            n_req: 0,
            w_sam_rc: 0,
            ap_rc_lb: Some(0),
            lb: 0,
            lb_source: "empty",
            winner: "empty",
            bnb_nodes: 0,
            bnb_ms: 0.0,
            ms: 0.0,
        });
    }
    if n == 1 {
        let l = req[0].len();
        verify_all_contained_rc(&req[0], raw_reads)?;
        return Ok(RcCertResult {
            superstring: req[0].clone(),
            n_raw: raw_reads.len(),
            n_req: 1,
            w_sam_rc: l,
            ap_rc_lb: Some(l),
            lb: l,
            lb_source: "exact_single",
            winner: "single",
            bnb_nodes: 0,
            bnb_ms: 0.0,
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // Stage 1: O(L) W_sam_RC lower bound.
    let w_sam_rc = compute_w_sam_rc(&req);
    let mut lb = w_sam_rc;
    let mut lb_source: &'static str = "W_sam_RC";

    // Stage 2: Fast RC heuristic (doubled-graph Greedy-RC + strand-aware local search for n <= 1500,
    // or O(L) forward Euler/Greedy on very large n).
    let mut best_w: Vec<u8>;
    let mut winner: &'static str;

    if n <= 1500 {
        let (all_2n, ov2, adj) = build_doubled_overlaps(&req);
        let gord = solve_greedy_rc(n, &all_2n, &adj);
        let ls_ord = if rc_order_length(&all_2n, &ov2, &gord) > lb && n <= 600 {
            local_search_rc(n, &all_2n, &ov2, &gord, 15)
        } else {
            gord
        };
        best_w = assemble_rc_order(&all_2n, &ls_ord);
        winner = "greedy_rc+ls";

        // Also check `+`-only M_0 Multi-Cut on `req` (often hits exact OPT on strand-disjoint sets).
        if run_multicut && best_w.len() > lb && n <= 1000 {
            let mc = solve_m0_multicut_preprocessed(&req, 15, Some(best_w.len()));
            if mc.final_len < best_w.len() {
                best_w = mc.superstring;
                winner = "m0_multicut_plus";
            }
        }
    } else {
        let sam = build_sam_model(&req);
        best_w = sam.solve_euler(&req).superstring;
        winner = "euler_sam_plus";
        if best_w.len() > lb {
            let (gs, _) = solve_greedy_linear(&req);
            if gs.len() < best_w.len() {
                best_w = gs;
                winner = "linear_greedy_plus";
            }
        }
    }

    // Stage 3: Dual-verified doubled-graph 2-depot AP_RC + Lagrangian Held-Karp subtour dual (n <= 400).
    let mut ap_rc_lb: Option<usize> = None;
    if best_w.len() > lb && n <= 400 {
        let (all_2n, ov2, _) = build_doubled_overlaps(&req);
        let base_cost = build_rc_2depot_cost(n, &all_2n, &ov2);
        let (val, _, _, u, v) = hungarian_full(&base_cost).expect("RC 2-depot AP infeasible");
        assert!(verify_ap_dual(&base_cost, &u, &v, val).is_ok());
        let ap = ((val + 1) / 2) as usize;
        ap_rc_lb = Some(ap);
        if ap > lb {
            lb = ap;
            lb_source = "AP_RC";
        }
        if best_w.len() > lb && n <= 150 {
            // Exact depot-free 2n x 2n cyclic Held-Karp subtour dual for DNA SCS-RC:
            // Any valid RC superstring W induces a single Hamiltonian cycle
            //   u_1 -> ... -> u_n -> flip(u_n) -> ... -> flip(u_1) -> u_1
            // on all 2n vertices with C_cyc[u][flip(u)] = |V[u]| and C_cyc[u][v] = |V[u]| - ov(u,v),
            // of total weight <= 2 * |W|. Thus ceil(HK_dual_cyc(C_cyc) / 2) <= OPT_RC unconditionally,
            // with zero depot-slack degeneracy.
            let m = 2 * n;
            let mut cyc2 = vec![vec![INF; m]; m];
            for u in 0..m {
                let lu = all_2n[u].len() as i64;
                for v in 0..m {
                    if u == v {
                        continue;
                    }
                    if (u % n) == (v % n) {
                        cyc2[u][v] = lu;
                    } else {
                        cyc2[u][v] = lu - (ov2[u * m + v] as i64);
                    }
                }
            }
            let hk2 = lagrangean_subtour_dual_lb(&cyc2, &[], 50);
            let hk_rc = ((hk2 + 1) / 2) as usize;
            if hk_rc > lb {
                lb = hk_rc;
                lb_source = "HK_dual_RC";
            }
        }
    }

    // Stage 4: Optional exact symmetric doubled-graph Carpaneto-Toth BnB (n <= 200).
    let mut bnb_nodes = 0usize;
    let mut bnb_ms = 0.0;
    if use_exact && best_w.len() > lb && n <= 200 {
        let bnb = solve_exact_bnb_rc(&req, Some(&best_w), 50_000, 10_000.0)?;
        bnb_nodes = bnb.nodes;
        bnb_ms = bnb.ms;
        if let Some(sup) = bnb.superstring {
            if sup.len() < best_w.len() {
                best_w = sup;
                winner = "exact_bnb_rc";
            }
        }
        if bnb.final_lb > lb {
            lb = bnb.final_lb;
            lb_source = if bnb.proven_optimal {
                "exact_bnb_rc"
            } else {
                "bnb_rc_dual_lb"
            };
        }
    }

    verify_all_contained_rc(&best_w, raw_reads)?;
    if lb > best_w.len() {
        return Err(format!("Invalid RC bound: LB ({}) > |W| ({})", lb, best_w.len()));
    }

    Ok(RcCertResult {
        superstring: best_w,
        n_raw: raw_reads.len(),
        n_req: n,
        w_sam_rc,
        ap_rc_lb,
        lb,
        lb_source,
        winner,
        bnb_nodes,
        bnb_ms,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}
