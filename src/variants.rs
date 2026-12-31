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

use crate::bnb::{
    apply_rc_fixing, augment_one_row, build_cut_matrix, decompose_cycles, drop_slack_cuts,
    hungarian_full, lagrangean_subtour_dual, one_step_subtour_lift, pick_branch_subtour,
    propagate_constraints, verify_ap_dual, BnbResult, ForbBitset,
};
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
    cycles_cnt: usize,
    depth: u16,
    id: usize,
    row_match: Vec<usize>,
    col_match: Vec<usize>,
    u: Vec<i64>,
    v: Vec<i64>,
    forced_out: Vec<usize>,
    forced_in: Vec<usize>,
    forb: ForbBitset,
}

impl PartialEq for CycBnbNode {
    fn eq(&self, other: &Self) -> bool {
        self.lb == other.lb && self.cycles_cnt == other.cycles_cnt && self.id == other.id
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
        other
            .lb
            .cmp(&self.lb)
            .then_with(|| other.cycles_cnt.cmp(&self.cycles_cnt))
            .then_with(|| self.id.cmp(&other.id))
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

/// Reduced-cost-guided cyclic greedy tour builder: starts from each zero-rc candidate edge
/// (preferring low Held-Karp reduced cost `c'[i][j] - u[i] - v[j]`, tie-breaking by small base cost)
/// to build a full Hamiltonian cycle for primal warm-starting.
fn hk_guided_cyclic_tour(
    n: usize,
    base_cost: &[Vec<i64>],
    hk_cost: &[Vec<i64>],
    u: &[i64],
    v: &[i64],
) -> Vec<usize> {
    let mut edges: Vec<(i64, i64, usize, usize)> = Vec::with_capacity(n * (n - 1));
    for i in 0..n {
        for j in 0..n {
            if i != j && hk_cost[i][j] < INF {
                let rc = hk_cost[i][j] - u[i] - v[j];
                edges.push((rc, base_cost[i][j], i, j));
            }
        }
    }
    edges.sort_unstable();

    let mut next_of = vec![NONE; n];
    let mut prev_of = vec![NONE; n];
    let mut head_of: Vec<usize> = (0..n).collect();
    let mut tail_of: Vec<usize> = (0..n).collect();
    let mut merges = 0usize;

    for &(_, _, i, j) in &edges {
        if merges + 1 >= n {
            break;
        }
        if next_of[i] != NONE || prev_of[j] != NONE || head_of[i] == j {
            continue;
        }
        let h = head_of[i];
        let t = tail_of[j];
        next_of[i] = j;
        prev_of[j] = i;
        let mut cur = h;
        while cur != NONE {
            head_of[cur] = h;
            tail_of[cur] = t;
            cur = next_of[cur];
        }
        merges += 1;
    }

    let mut ord = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    for start in 0..n {
        if prev_of[start] == NONE && !seen[start] {
            let mut cur = start;
            while cur != NONE && !seen[cur] {
                seen[cur] = true;
                ord.push(cur);
                cur = next_of[cur];
            }
        }
    }
    for i in 0..n {
        if !seen[i] {
            ord.push(i);
        }
    }
    ord
}

/// Pure-Rust exact depot-free Held-Karp Lagrangian Branch-and-Bound (`HK-BnB`) for Cyclic SCS.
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

    let (mut best_len, mut best_str) = if let Some(w) = initial_witness {
        assert!(
            verify_all_contained_cyclic(w, &req).is_ok(),
            "cyclic initial_witness missing input string"
        );
        (w.len(), Some(w.to_vec()))
    } else {
        (usize::MAX, None)
    };

    // Root exact integer Held-Karp subtour dual.
    let hk_iters = if n <= 150 { 50 } else { 15 };
    let hk = lagrangean_subtour_dual(
        &base_cost,
        &[],
        &[],
        hk_iters,
        if best_len < usize::MAX { Some(best_len as i64) } else { None },
    )
    .expect("cyclic root HK infeasible");

    let root_cuts = hk.best_cuts;
    let root_cost = hk.best_cost;
    let root_rhs = hk.best_rhs;
    let mut root_lb_i64 = hk.best_lb;
    let root_lb = root_lb_i64.max(0) as usize;
    let mut root_rm = hk.best_rm;
    let mut root_cm = hk.best_cm;
    let mut root_u = hk.best_u;
    let mut root_v = hk.best_v;

    if let Some(cyc) = extract_single_cycle(&root_rm) {
        let cand = assemble_cyclic_order(&req, &cyc);
        assert!(verify_all_contained_cyclic(&cand, &req).is_ok());
        if cand.len() < best_len {
            best_len = cand.len();
            best_str = Some(cand);
        }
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

    let mut root_fo = vec![NONE; n];
    let mut root_fi = vec![NONE; n];
    let mut root_forb = ForbBitset::new(n);
    if best_len < usize::MAX {
        if !apply_rc_fixing(
            n,
            &root_cost,
            &root_u,
            &root_v,
            root_lb_i64,
            best_len as i64,
            &root_fo,
            &root_fi,
            &mut root_forb,
            None,
        ) || !propagate_constraints(n, &base_cost, &mut root_fo, &mut root_fi, &mut root_forb, None)
        {
            return BnbResult {
                proven_optimal: true,
                superstring: best_str,
                best_len,
                root_lb,
                final_lb: best_len,
                nodes: 1,
                ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }
        let eff_root = |i: usize, j: usize| -> i64 {
            if (root_fo[i] != NONE && root_fo[i] != j)
                || (root_fi[j] != NONE && root_fi[j] != i)
                || root_forb.get(i, j)
            {
                INF
            } else {
                root_cost[i][j]
            }
        };
        let mut unm = Vec::new();
        for i in 0..n {
            let j = root_rm[i];
            if eff_root(i, j) >= INF {
                root_rm[i] = NONE;
                root_cm[j] = NONE;
                unm.push(i);
            }
        }
        for ur in unm {
            if !augment_one_row(n, ur, &eff_root, &mut root_rm, &mut root_cm, &mut root_u, &mut root_v) {
                return BnbResult {
                    proven_optimal: true,
                    superstring: best_str,
                    best_len,
                    root_lb,
                    final_lb: best_len,
                    nodes: 1,
                    ms: t0.elapsed().as_secs_f64() * 1000.0,
                };
            }
        }
        let rv: i64 = (0..n).map(|i| root_cost[i][root_rm[i]]).sum();
        let dv: i64 = root_u.iter().sum::<i64>() + root_v.iter().sum::<i64>();
        assert_eq!(rv, dv, "cyclic root resync dual mismatch");
        root_lb_i64 = root_lb_i64.max(rv - root_rhs);
        if root_lb_i64 as usize >= best_len {
            return BnbResult {
                proven_optimal: true,
                superstring: best_str,
                best_len,
                root_lb,
                final_lb: best_len,
                nodes: 1,
                ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }
    }

    let mut heap = BinaryHeap::new();
    let mut next_id = 1usize;
    let init_cycles = decompose_cycles(&root_rm).len();
    heap.push(CycBnbNode {
        lb: root_lb_i64,
        cycles_cnt: init_cycles,
        depth: 0,
        id: 0,
        row_match: root_rm,
        col_match: root_cm,
        u: root_u,
        v: root_v,
        forced_out: root_fo,
        forced_in: root_fi,
        forb: root_forb,
    });

    let mut nodes_explored = 1usize;
    let mut exhausted = true;

    while let Some(mut node) = heap.pop() {
        if node.lb as usize >= best_len {
            break;
        }
        if nodes_explored >= max_nodes || t0.elapsed().as_secs_f64() * 1000.0 >= time_limit_ms {
            heap.push(node);
            exhausted = false;
            break;
        }

        // Shallow-depth local Held-Karp tightening + reduced-cost fixing on popped node.
        let mut branch_rm = node.row_match.clone();
        let mut branch_u = node.u.clone();
        let mut branch_v = node.v.clone();
        let mut local_cost_owned: Option<Vec<Vec<i64>>> = None;

        if node.depth >= 1 && n <= 120 && (nodes_explored <= 400 || node.depth <= 8) {
            let (masked_base, _) = build_cut_matrix(
                &base_cost,
                &[],
                Some(&node.forced_out),
                Some(&node.forced_in),
                Some(&node.forb),
            );
            let ub_opt = if best_len < usize::MAX { Some(best_len as i64) } else { None };
            match lagrangean_subtour_dual(&masked_base, &[], &root_cuts, 8, ub_opt) {
                None => continue,
                Some(loc) => {
                    if loc.best_lb > node.lb {
                        node.lb = loc.best_lb;
                    }
                    if node.lb as usize >= best_len {
                        continue;
                    }
                    if let Some(cyc) = extract_single_cycle(&loc.best_rm) {
                        let cand = assemble_cyclic_order(&req, &cyc);
                        assert!(verify_all_contained_cyclic(&cand, &req).is_ok());
                        if cand.len() < best_len {
                            best_len = cand.len();
                            best_str = Some(cand);
                        }
                        if node.lb as usize >= best_len {
                            continue;
                        }
                    }
                    if best_len < usize::MAX {
                        if !apply_rc_fixing(
                            n,
                            &loc.best_cost,
                            &loc.best_u,
                            &loc.best_v,
                            loc.best_lb,
                            best_len as i64,
                            &node.forced_out,
                            &node.forced_in,
                            &mut node.forb,
                            None,
                        ) || !propagate_constraints(
                            n,
                            &base_cost,
                            &mut node.forced_out,
                            &mut node.forced_in,
                            &mut node.forb,
                            None,
                        ) {
                            continue;
                        }
                    }
                    branch_rm = loc.best_rm;
                    branch_u = loc.best_u;
                    branch_v = loc.best_v;
                    local_cost_owned = Some(loc.best_cost);
                }
            }
        }

        // Exact cut-slack resolution whenever `branch_rm` is already a valid tour with `node.lb < best_len`.
        if let Some(cyc) = extract_single_cycle(&branch_rm) {
            let cand = assemble_cyclic_order(&req, &cyc);
            assert!(verify_all_contained_cyclic(&cand, &req).is_ok());
            if cand.len() < best_len {
                best_len = cand.len();
                best_str = Some(cand);
            }
            if node.lb as usize >= best_len {
                continue;
            }
            let mut loc_cuts = root_cuts.clone();
            let mut fathomed = false;
            loop {
                if !drop_slack_cuts(&branch_rm, &mut loc_cuts, n) {
                    fathomed = true;
                    break;
                }
                let (c_loc, rhs_loc) = build_cut_matrix(
                    &base_cost,
                    &loc_cuts,
                    Some(&node.forced_out),
                    Some(&node.forced_in),
                    Some(&node.forb),
                );
                let Some((v_loc, rm_loc, _, u_loc, vv_loc)) = hungarian_full(&c_loc) else {
                    fathomed = true;
                    break;
                };
                assert!(verify_ap_dual(&c_loc, &u_loc, &vv_loc, v_loc).is_ok());
                node.lb = node.lb.max(v_loc - rhs_loc);
                branch_rm = rm_loc;
                branch_u = u_loc;
                branch_v = vv_loc;
                local_cost_owned = Some(c_loc);
                if node.lb as usize >= best_len {
                    fathomed = true;
                    break;
                }
                if let Some(cyc2) = extract_single_cycle(&branch_rm) {
                    let cand2 = assemble_cyclic_order(&req, &cyc2);
                    assert!(verify_all_contained_cyclic(&cand2, &req).is_ok());
                    if cand2.len() < best_len {
                        best_len = cand2.len();
                        best_str = Some(cand2);
                    }
                    if node.lb as usize >= best_len {
                        fathomed = true;
                        break;
                    }
                } else {
                    break;
                }
            }
            if fathomed {
                continue;
            }
        }

        let pick_mat = local_cost_owned.as_deref().unwrap_or(&root_cost);
        let eff_pick = |i: usize, j: usize| -> i64 {
            if (node.forced_out[i] != NONE && node.forced_out[i] != j)
                || (node.forced_in[j] != NONE && node.forced_in[j] != i)
                || node.forb.get(i, j)
            {
                INF
            } else {
                pick_mat[i][j]
            }
        };
        let best_cyc_edges =
            pick_branch_subtour(n, eff_pick, &branch_rm, &branch_u, &branch_v, &node.forced_out);
        if best_cyc_edges.is_empty() {
            continue;
        }

        let mut cur_forced_out = node.forced_out.clone();
        let mut cur_forced_in = node.forced_in.clone();
        let mut cur_forb = node.forb.clone();

        for (t, &(forb_r, forb_c)) in best_cyc_edges.iter().enumerate() {
            if t > 0 {
                let (pf_r, pf_c) = best_cyc_edges[t - 1];
                if cur_forced_out[pf_r] != NONE
                    || cur_forced_in[pf_c] != NONE
                    || cur_forb.get(pf_r, pf_c)
                {
                    break;
                }
                cur_forced_out[pf_r] = pf_c;
                cur_forced_in[pf_c] = pf_r;
                if !propagate_constraints(
                    n,
                    &base_cost,
                    &mut cur_forced_out,
                    &mut cur_forced_in,
                    &mut cur_forb,
                    None,
                ) {
                    break;
                }
            }

            let mut ch_fo = cur_forced_out.clone();
            let mut ch_fi = cur_forced_in.clone();
            let mut ch_forb = cur_forb.clone();
            if ch_fo[forb_r] == forb_c || ch_fi[forb_c] == forb_r {
                continue;
            }
            ch_forb.set(forb_r, forb_c);
            if !propagate_constraints(n, &base_cost, &mut ch_fo, &mut ch_fi, &mut ch_forb, None) {
                continue;
            }

            let eff_cost = |i: usize, j: usize| -> i64 {
                if (ch_fo[i] != NONE && ch_fo[i] != j)
                    || (ch_fi[j] != NONE && ch_fi[j] != i)
                    || ch_forb.get(i, j)
                {
                    INF
                } else {
                    root_cost[i][j]
                }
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
                ch_val += root_cost[i][rm[i]];
                dual_sum += u[i] + v[i];
                for j in 0..n {
                    let c = eff_cost(i, j);
                    if c < INF {
                        assert!(u[i] + v[j] <= c, "cyclic child AP dual infeasible");
                    }
                }
            }
            assert_eq!(ch_val, dual_sum, "cyclic child AP primal != dual");

            let extra = one_step_subtour_lift(n, &[], &eff_cost, &rm, &u, &v);
            let ch_lb = (ch_val - root_rhs + extra).max(node.lb);
            if ch_lb as usize >= best_len {
                continue;
            }

            if let Some(cyc) = extract_single_cycle(&rm) {
                let cand = assemble_cyclic_order(&req, &cyc);
                assert!(verify_all_contained_cyclic(&cand, &req).is_ok());
                if cand.len() < best_len {
                    best_len = cand.len();
                    best_str = Some(cand);
                }
                if ch_lb as usize >= best_len {
                    continue;
                }
            }

            if best_len < usize::MAX {
                if !apply_rc_fixing(
                    n,
                    &root_cost,
                    &u,
                    &v,
                    ch_val - root_rhs,
                    best_len as i64,
                    &ch_fo,
                    &ch_fi,
                    &mut ch_forb,
                    None,
                ) {
                    continue;
                }
            }

            let cyc_cnt = decompose_cycles(&rm).len();
            heap.push(CycBnbNode {
                lb: ch_lb,
                cycles_cnt: cyc_cnt,
                depth: node.depth.saturating_add(1),
                id: next_id,
                row_match: rm,
                col_match: cm,
                u,
                v,
                forced_out: ch_fo,
                forced_in: ch_fi,
                forb: ch_forb,
            });
            next_id += 1;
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
        // Fast exact integer Lagrangian Held-Karp subtour dual + HK-guided primal patching (n <= 200).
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
            if let Some(hk) = lagrangean_subtour_dual(&base_cost, &[], &[], 40, Some(best_w.len() as i64)) {
                let hk_lb = hk.best_lb.max(0) as usize;
                if hk_lb > lb {
                    lb = hk_lb;
                    lb_source = "HK_dual_cyc";
                }
                if best_w.len() > lb {
                    // Try patching the Held-Karp cycle cover + reduced-cost greedy tour + cyclic Or-Opt.
                    let patched_hk = patch_cycles_closed(&req, &ov, &adj, &hk.best_rm);
                    let imp1 = cyclic_or_opt(&req, &ov, &patched_hk, 15);
                    let cand1 = assemble_cyclic_order(&req, &imp1);
                    if cand1.len() < best_w.len() {
                        best_w = cand1;
                        winner = "hk_patch_cyc";
                    }
                    if best_w.len() > lb {
                        let g_hk = hk_guided_cyclic_tour(n, &base_cost, &hk.best_cost, &hk.best_u, &hk.best_v);
                        let imp2 = cyclic_or_opt(&req, &ov, &g_hk, 15);
                        let cand2 = assemble_cyclic_order(&req, &imp2);
                        if cand2.len() < best_w.len() {
                            best_w = cand2;
                            winner = "hk_greedy_cyc";
                        }
                    }
                }
            }
        }
    }

    // Stage 4: Optional exact pure-Rust Sparse Branch-and-Cut MILP (|E_+| <= 600) with
    // exact i128 dual certification, falling back to depot-free HK-BnB (n <= 400).
    let mut bnb_nodes = 0usize;
    let mut bnb_ms = 0.0;
    if use_exact && best_w.len() > lb && n <= 400 {
        let mut solved_opt = false;
        if let Some(milp) =
            crate::milp::solve_exact_milp_cyclic(&req, Some(&best_w), 600, 10_000, 10_000.0)
        {
            bnb_nodes += milp.nodes;
            bnb_ms += milp.ms;
            if let Some(sup) = milp.superstring {
                if sup.len() < best_w.len() {
                    best_w = sup;
                    winner = "exact_milp_cyc";
                }
            }
            if milp.final_lb > lb {
                lb = milp.final_lb;
                lb_source = if milp.proven_optimal {
                    "exact_milp_cyc"
                } else {
                    "milp_cyc_dual_lb"
                };
            }
            solved_opt = milp.proven_optimal || best_w.len() == lb;
        }
        if !solved_opt && best_w.len() > lb {
            let bnb = solve_exact_bnb_cyclic(&req, Some(&best_w), 50_000, 5_000.0);
            bnb_nodes += bnb.nodes;
            bnb_ms += bnb.ms;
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

pub(crate) fn assemble_rc_order(all_2n: &[Vec<u8>], order_2n: &[usize]) -> Vec<u8> {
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

/// Build the depot-free `2n x 2n` cyclic cost matrix `cyc2` for DNA SCS-RC:
/// `cyc2[u][flip(u)] = |V[u]|`, `cyc2[u][v] = |V[u]| - ov(V[u], V[v])` (`u != v`).
/// Every valid DNA-RC superstring `W` induces a canonical mirror-symmetric single Hamiltonian
/// cycle `u_1 -> ... -> u_n -> flip(u_n) -> ... -> flip(u_1) -> u_1` of exact cost `2 * |W|`
/// using exactly 2 flip-edges `(u_n, flip(u_n))` and `(flip(u_1), u_1)`.
fn build_rc_cyc2_cost(n: usize, all_2n: &[Vec<u8>], ov2: &[u32]) -> Vec<Vec<i64>> {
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
    cyc2
}

/// Inspect a `2n x 2n` assignment `row_match` on `cyc2` for DNA SCS-RC:
///   - `Ok((ord_a, ord_b))` if `row_match` is a single Hamiltonian cycle with exactly 2 flip-edges
///     splitting it into two pair-disjoint DNA-RC read orders `ord_a` and `ord_b` (with
///     `|assemble(ord_a)| + |assemble(ord_b)| == base_cost(row_match)`),
///   - `Err(branch_edges)` returning either:
///     1. the best unfixed subtour (`cycles.len() > 1`),
///     2. `3 - forced_flips` unfixed flip-edges when `>= 3` flip-edges appear, or
///     3. the shortest unfixed non-flip conflict path `x -> ... -> flip(x)` (`r >= 2`) when
///        `<= 1` flip-edges appear or a half-path contains both `x` and `flip(x)`.
fn inspect_cyc2_rc_solution<F>(
    row_match: &[usize],
    forced_out: &[usize],
    u: &[i64],
    v: &[i64],
    eff_cost: F,
    n: usize,
) -> Result<(Vec<usize>, Vec<usize>), Vec<(usize, usize)>>
where
    F: Fn(usize, usize) -> i64,
{
    let m = 2 * n;
    let cycles = decompose_cycles(row_match);
    if cycles.len() > 1 {
        let sub = pick_branch_subtour(m, eff_cost, row_match, u, v, forced_out);
        return Err(sub);
    }

    // Extract single cycle `ord` of length `m`.
    let ord = extract_single_cycle(row_match).ok_or_else(Vec::new)?;
    let mut flip_pos = Vec::new();
    for k in 0..m {
        let a = ord[k];
        let b = ord[(k + 1) % m];
        if b == (a + n) % m {
            flip_pos.push(k);
        }
    }

    let find_shortest_conflict_in_path = |path: &[usize]| -> Option<Vec<(usize, usize)>> {
        let mut pos_of = vec![NONE; n];
        let mut best_seg: Option<Vec<(usize, usize)>> = None;
        for (idx, &node) in path.iter().enumerate() {
            let pid = node % n;
            if pos_of[pid] != NONE {
                let p0 = pos_of[pid];
                let seg: Vec<(usize, usize)> = (p0..idx)
                    .map(|k| (path[k], path[k + 1]))
                    .filter(|&(r, _)| forced_out[r] == NONE)
                    .collect();
                if !seg.is_empty() && best_seg.as_ref().map_or(true, |b| seg.len() < b.len()) {
                    best_seg = Some(seg);
                }
            } else {
                pos_of[pid] = idx;
            }
        }
        best_seg
    };

    if flip_pos.len() >= 3 {
        let mut forced_flips = 0usize;
        for x in 0..m {
            if forced_out[x] == (x + n) % m {
                forced_flips += 1;
            }
        }
        let need = 3usize.saturating_sub(forced_flips);
        let mut edges = Vec::new();
        for &k in &flip_pos {
            let a = ord[k];
            let b = ord[(k + 1) % m];
            if forced_out[a] == NONE {
                edges.push((a, b));
                if edges.len() == need {
                    break;
                }
            }
        }
        return Err(edges);
    }

    if flip_pos.len() == 2 {
        let p0 = flip_pos[0];
        let p1 = flip_pos[1];
        let mut path1 = Vec::new();
        let mut idx = (p0 + 1) % m;
        loop {
            path1.push(ord[idx]);
            if idx == p1 {
                break;
            }
            idx = (idx + 1) % m;
        }
        let mut path2 = Vec::new();
        let mut idx2 = (p1 + 1) % m;
        loop {
            path2.push(ord[idx2]);
            if idx2 == p0 {
                break;
            }
            idx2 = (idx2 + 1) % m;
        }

        if let Some(seg) =
            find_shortest_conflict_in_path(&path1).or_else(|| find_shortest_conflict_in_path(&path2))
        {
            return Err(seg);
        }
        if path1.len() == n && path2.len() == n {
            return Ok((path1, path2));
        }
        return Err(Vec::new());
    }

    if flip_pos.len() == 1 {
        let start = (flip_pos[0] + 1) % m;
        let path: Vec<usize> = (0..m).map(|t| ord[(start + t) % m]).collect();
        return Err(find_shortest_conflict_in_path(&path).unwrap_or_default());
    }

    // 0 flip-edges: find shortest forward non-flip arc ord[a] -> ... -> ord[b] with ord[b] == flip(ord[a]).
    let mut pos_in_ord = vec![0usize; m];
    for (idx, &node) in ord.iter().enumerate() {
        pos_in_ord[node] = idx;
    }
    let mut best_seg: Option<Vec<(usize, usize)>> = None;
    for a in 0..m {
        let node_a = ord[a];
        let b = pos_in_ord[(node_a + n) % m];
        let dist = (b + m - a) % m;
        if dist >= 2 && best_seg.as_ref().map_or(true, |s| dist <= s.len() + 2) {
            let mut seg = Vec::new();
            for t in 0..dist {
                let r = ord[(a + t) % m];
                let c = ord[(a + t + 1) % m];
                if forced_out[r] == NONE {
                    seg.push((r, c));
                }
            }
            if !seg.is_empty() && best_seg.as_ref().map_or(true, |s| seg.len() < s.len()) {
                best_seg = Some(seg);
            }
        }
    }
    Err(best_seg.unwrap_or_default())
}

/// Reduced-cost-guided doubled-graph greedy for DNA SCS-RC: prefers low Held-Karp reduced cost
/// `hk_cost[u][v] - u[u] - v[v]` (tie-breaking by max overlap), producing a valid `n`-read RC order.
fn hk_guided_rc_order(
    n: usize,
    ov2: &[u32],
    hk_cost: &[Vec<i64>],
    u: &[i64],
    v: &[i64],
) -> Vec<usize> {
    let m = 2 * n;
    let mut edges: Vec<(i64, Reverse<u32>, usize, usize)> = Vec::with_capacity(m * (m - 2));
    for a in 0..m {
        for b in 0..m {
            if (a % n) != (b % n) && hk_cost[a][b] < INF {
                let rc = hk_cost[a][b] - u[a] - v[b];
                edges.push((rc, Reverse(ov2[a * m + b]), a, b));
            }
        }
    }
    edges.sort_unstable();

    let mut next_of = vec![NONE; m];
    let mut prev_of = vec![NONE; m];
    let mut head_of: Vec<usize> = (0..m).collect();
    let mut tail_of: Vec<usize> = (0..m).collect();
    let mut used_pair = vec![false; n];
    let mut chain_pairs: Vec<Vec<usize>> = (0..m).map(|x| vec![x % n]).collect();

    let merge_pair = |a: usize,
                      b: usize,
                      next_of: &mut [usize],
                      prev_of: &mut [usize],
                      head_of: &mut [usize],
                      tail_of: &mut [usize],
                      chain_pairs: &mut [Vec<usize>]| {
        let ha = head_of[a];
        let tb = tail_of[b];
        let hb = head_of[b];
        next_of[a] = b;
        prev_of[b] = a;
        let mut moved = std::mem::take(&mut chain_pairs[hb]);
        chain_pairs[ha].append(&mut moved);
        let mut cur = ha;
        while cur != NONE {
            head_of[cur] = ha;
            tail_of[cur] = tb;
            cur = next_of[cur];
        }
    };

    for &(_, _, a, b) in &edges {
        if next_of[a] != NONE || prev_of[b] != NONE {
            continue;
        }
        let ha = head_of[a];
        let hb = head_of[b];
        if ha == hb {
            continue;
        }
        // Check that merging chain(a) and chain(b) does not include both i and n+i in one chain.
        let mut conflict = false;
        for &p in &chain_pairs[ha] {
            used_pair[p] = true;
        }
        for &p in &chain_pairs[hb] {
            if used_pair[p] {
                conflict = true;
                break;
            }
        }
        for &p in &chain_pairs[ha] {
            used_pair[p] = false;
        }
        if conflict {
            continue;
        }
        // Merge (a -> b) AND its symmetric mirror (flip(b) -> flip(a)).
        let ma = (b + n) % m;
        let mb = (a + n) % m;
        if next_of[ma] != NONE || prev_of[mb] != NONE || head_of[ma] == head_of[mb] {
            continue;
        }
        merge_pair(a, b, &mut next_of, &mut prev_of, &mut head_of, &mut tail_of, &mut chain_pairs);
        if (ma, mb) != (a, b) {
            merge_pair(
                ma,
                mb,
                &mut next_of,
                &mut prev_of,
                &mut head_of,
                &mut tail_of,
                &mut chain_pairs,
            );
        }
    }

    // Collect one representative chain per pair (preferring longer chains first).
    let mut heads: Vec<(Reverse<usize>, usize)> = (0..m)
        .filter(|&x| prev_of[x] == NONE)
        .map(|x| (Reverse(chain_pairs[x].len()), x))
        .collect();
    heads.sort_unstable();

    let mut chosen = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for &(_, h) in &heads {
        if chain_pairs[h].iter().any(|&p| chosen[p]) {
            continue;
        }
        let mut cur = h;
        while cur != NONE {
            chosen[cur % n] = true;
            order.push(cur);
            cur = next_of[cur];
        }
    }
    for i in 0..n {
        if !chosen[i] {
            order.push(i);
        }
    }
    order
}

/// Pure-Rust exact symmetric depot-free Held-Karp Lagrangian Branch-and-Bound (`HK-BnB`)
/// for DNA SCS-RC on `cyc2` (`2n x 2n`, zero depot-slack degeneracy).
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
    let m = 2 * n;
    assert!(m <= u16::MAX as usize);
    let base_cost = build_rc_cyc2_cost(n, &all_2n, &ov2);

    let (mut best_len, mut best_str) = if let Some(w) = initial_witness {
        verify_all_contained_rc(w, &req)?;
        (w.len(), Some(w.to_vec()))
    } else {
        (usize::MAX, None)
    };

    let hk_iters = if n <= 150 { 50 } else { 15 };
    let ub_opt = if best_len < usize::MAX {
        Some((2 * best_len - 1) as i64)
    } else {
        None
    };
    let hk = lagrangean_subtour_dual(&base_cost, &[], &[], hk_iters, ub_opt)
        .expect("RC root HK infeasible");

    let root_cuts = hk.best_cuts;
    let root_cost = hk.best_cost;
    let root_rhs = hk.best_rhs;
    let mut root_lb_i64 = hk.best_lb;
    let root_lb = ((root_lb_i64.max(0) + 1) / 2) as usize;
    let mut root_rm = hk.best_rm;
    let mut root_cm = hk.best_cm;
    let mut root_u = hk.best_u;
    let mut root_v = hk.best_v;

    let empty_forced = vec![NONE; m];
    if let Ok((ord_a, ord_b)) = inspect_cyc2_rc_solution(
        &root_rm,
        &empty_forced,
        &root_u,
        &root_v,
        |i, j| root_cost[i][j],
        n,
    ) {
        let wa = assemble_rc_order(&all_2n, &ord_a);
        let wb = assemble_rc_order(&all_2n, &ord_b);
        let cand = if wa.len() <= wb.len() { wa } else { wb };
        verify_all_contained_rc(&cand, &req)?;
        if cand.len() < best_len {
            best_len = cand.len();
            best_str = Some(cand);
        }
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

    let mut root_fo = vec![NONE; m];
    let mut root_fi = vec![NONE; m];
    let mut root_forb = ForbBitset::new(m);
    if best_len < usize::MAX {
        if !apply_rc_fixing(
            m,
            &root_cost,
            &root_u,
            &root_v,
            root_lb_i64,
            (2 * best_len - 1) as i64,
            &root_fo,
            &root_fi,
            &mut root_forb,
            Some(n),
        ) || !propagate_constraints(m, &base_cost, &mut root_fo, &mut root_fi, &mut root_forb, Some(n))
        {
            return Ok(BnbResult {
                proven_optimal: true,
                superstring: best_str,
                best_len,
                root_lb,
                final_lb: best_len,
                nodes: 1,
                ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }
        let eff_root = |i: usize, j: usize| -> i64 {
            if (root_fo[i] != NONE && root_fo[i] != j)
                || (root_fi[j] != NONE && root_fi[j] != i)
                || root_forb.get(i, j)
            {
                INF
            } else {
                root_cost[i][j]
            }
        };
        let mut unm = Vec::new();
        for i in 0..m {
            let j = root_rm[i];
            if eff_root(i, j) >= INF {
                root_rm[i] = NONE;
                root_cm[j] = NONE;
                unm.push(i);
            }
        }
        for ur in unm {
            if !augment_one_row(m, ur, &eff_root, &mut root_rm, &mut root_cm, &mut root_u, &mut root_v) {
                return Ok(BnbResult {
                    proven_optimal: true,
                    superstring: best_str,
                    best_len,
                    root_lb,
                    final_lb: best_len,
                    nodes: 1,
                    ms: t0.elapsed().as_secs_f64() * 1000.0,
                });
            }
        }
        let rv: i64 = (0..m).map(|i| root_cost[i][root_rm[i]]).sum();
        let dv: i64 = root_u.iter().sum::<i64>() + root_v.iter().sum::<i64>();
        assert_eq!(rv, dv, "RC root resync dual mismatch");
        root_lb_i64 = root_lb_i64.max(rv - root_rhs);
        if ((root_lb_i64.max(0) + 1) / 2) as usize >= best_len {
            return Ok(BnbResult {
                proven_optimal: true,
                superstring: best_str,
                best_len,
                root_lb,
                final_lb: best_len,
                nodes: 1,
                ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }
    }

    let mut heap = BinaryHeap::new();
    let mut next_id = 1usize;
    let init_cycles = decompose_cycles(&root_rm).len();
    heap.push(CycBnbNode {
        lb: root_lb_i64,
        cycles_cnt: init_cycles,
        depth: 0,
        id: 0,
        row_match: root_rm,
        col_match: root_cm,
        u: root_u,
        v: root_v,
        forced_out: root_fo,
        forced_in: root_fi,
        forb: root_forb,
    });

    let mut nodes_explored = 1usize;
    let mut exhausted = true;

    while let Some(mut node) = heap.pop() {
        if ((node.lb.max(0) + 1) / 2) as usize >= best_len {
            break;
        }
        if nodes_explored >= max_nodes || t0.elapsed().as_secs_f64() * 1000.0 >= time_limit_ms {
            heap.push(node);
            exhausted = false;
            break;
        }

        let mut branch_rm = node.row_match.clone();
        let mut branch_u = node.u.clone();
        let mut branch_v = node.v.clone();
        let mut local_cost_owned: Option<Vec<Vec<i64>>> = None;

        // Shallow-depth local Held-Karp tightening + RC fixing + constraint propagation.
        if node.depth >= 1 && m <= 140 && (nodes_explored <= 300 || node.depth <= 6) {
            let (masked_base, _) = build_cut_matrix(
                &base_cost,
                &[],
                Some(&node.forced_out),
                Some(&node.forced_in),
                Some(&node.forb),
            );
            let ub_loc = if best_len < usize::MAX {
                Some((2 * best_len - 1) as i64)
            } else {
                None
            };
            match lagrangean_subtour_dual(&masked_base, &[], &root_cuts, 8, ub_loc) {
                None => continue,
                Some(loc) => {
                    if loc.best_lb > node.lb {
                        node.lb = loc.best_lb;
                    }
                    if ((node.lb.max(0) + 1) / 2) as usize >= best_len {
                        continue;
                    }
                    if best_len < usize::MAX {
                        if !apply_rc_fixing(
                            m,
                            &loc.best_cost,
                            &loc.best_u,
                            &loc.best_v,
                            loc.best_lb,
                            (2 * best_len - 1) as i64,
                            &node.forced_out,
                            &node.forced_in,
                            &mut node.forb,
                            Some(n),
                        ) || !propagate_constraints(
                            m,
                            &base_cost,
                            &mut node.forced_out,
                            &mut node.forced_in,
                            &mut node.forb,
                            Some(n),
                        ) {
                            continue;
                        }
                    }
                    branch_rm = loc.best_rm;
                    branch_u = loc.best_u;
                    branch_v = loc.best_v;
                    local_cost_owned = Some(loc.best_cost);
                }
            }
        }

        // Inspect solution and resolve cut-slack if `branch_rm` is already a valid RC tour.
        let branch_edges: Vec<(usize, usize)>;
        let mut fathomed = false;
        let mut loc_cuts_opt: Option<Vec<(Vec<u16>, i64)>> = None;
        loop {
            let pick_mat = local_cost_owned.as_deref().unwrap_or(&root_cost);
            let eff_pick = |i: usize, j: usize| -> i64 {
                if (node.forced_out[i] != NONE && node.forced_out[i] != j)
                    || (node.forced_in[j] != NONE && node.forced_in[j] != i)
                    || node.forb.get(i, j)
                {
                    INF
                } else {
                    pick_mat[i][j]
                }
            };
            match inspect_cyc2_rc_solution(
                &branch_rm,
                &node.forced_out,
                &branch_u,
                &branch_v,
                eff_pick,
                n,
            ) {
                Ok((ord_a, ord_b)) => {
                    let wa = assemble_rc_order(&all_2n, &ord_a);
                    let wb = assemble_rc_order(&all_2n, &ord_b);
                    let cand = if wa.len() <= wb.len() { wa } else { wb };
                    verify_all_contained_rc(&cand, &req)?;
                    if cand.len() < best_len {
                        best_len = cand.len();
                        best_str = Some(cand);
                    }
                    if ((node.lb.max(0) + 1) / 2) as usize >= best_len {
                        fathomed = true;
                        branch_edges = Vec::new();
                        break;
                    }
                    let loc_cuts = loc_cuts_opt.get_or_insert_with(|| root_cuts.clone());
                    if !drop_slack_cuts(&branch_rm, loc_cuts, m) {
                        fathomed = true;
                        branch_edges = Vec::new();
                        break;
                    }
                    let (c_loc, rhs_loc) = build_cut_matrix(
                        &base_cost,
                        loc_cuts,
                        Some(&node.forced_out),
                        Some(&node.forced_in),
                        Some(&node.forb),
                    );
                    let Some((v_loc, rm_loc, _, u_loc, vv_loc)) = hungarian_full(&c_loc) else {
                        fathomed = true;
                        branch_edges = Vec::new();
                        break;
                    };
                    assert!(verify_ap_dual(&c_loc, &u_loc, &vv_loc, v_loc).is_ok());
                    node.lb = node.lb.max(v_loc - rhs_loc);
                    branch_rm = rm_loc;
                    branch_u = u_loc;
                    branch_v = vv_loc;
                    local_cost_owned = Some(c_loc);
                    if ((node.lb.max(0) + 1) / 2) as usize >= best_len {
                        fathomed = true;
                        branch_edges = Vec::new();
                        break;
                    }
                }
                Err(edges) => {
                    branch_edges = edges;
                    break;
                }
            }
        }
        if fathomed || branch_edges.is_empty() {
            continue;
        }

        let mut cur_forced_out = node.forced_out.clone();
        let mut cur_forced_in = node.forced_in.clone();
        let mut cur_forb = node.forb.clone();

        for (t, &(forb_r, forb_c)) in branch_edges.iter().enumerate() {
            if t > 0 {
                let (pf_r, pf_c) = branch_edges[t - 1];
                let (mf_r, mf_c) = ((pf_c + n) % m, (pf_r + n) % m);
                let mut ok_force = true;
                for &(fr, fc) in &[(pf_r, pf_c), (mf_r, mf_c)] {
                    if cur_forb.get(fr, fc) {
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
                if !ok_force
                    || !propagate_constraints(
                        m,
                        &base_cost,
                        &mut cur_forced_out,
                        &mut cur_forced_in,
                        &mut cur_forb,
                        Some(n),
                    )
                {
                    break;
                }
            }

            let (m_forb_r, m_forb_c) = ((forb_c + n) % m, (forb_r + n) % m);
            if cur_forced_out[forb_r] == forb_c || cur_forced_out[m_forb_r] == m_forb_c {
                continue;
            }
            let mut ch_fo = cur_forced_out.clone();
            let mut ch_fi = cur_forced_in.clone();
            let mut ch_forb = cur_forb.clone();
            ch_forb.set(forb_r, forb_c);
            ch_forb.set(m_forb_r, m_forb_c);
            if !propagate_constraints(m, &base_cost, &mut ch_fo, &mut ch_fi, &mut ch_forb, Some(n))
            {
                continue;
            }

            let eff_cost = |i: usize, j: usize| -> i64 {
                if (ch_fo[i] != NONE && ch_fo[i] != j)
                    || (ch_fi[j] != NONE && ch_fi[j] != i)
                    || ch_forb.get(i, j)
                {
                    INF
                } else {
                    root_cost[i][j]
                }
            };

            let mut rm = node.row_match.clone();
            let mut cm = node.col_match.clone();
            let mut u = node.u.clone();
            let mut v = node.v.clone();
            let mut unmatched_rows = Vec::new();
            for i in 0..m {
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
                if !augment_one_row(m, ur, &eff_cost, &mut rm, &mut cm, &mut u, &mut v) {
                    feasible = false;
                    break;
                }
            }
            if !feasible {
                continue;
            }

            let mut ch_val = 0i64;
            let mut dual_sum = 0i64;
            for i in 0..m {
                ch_val += root_cost[i][rm[i]];
                dual_sum += u[i] + v[i];
                for j in 0..m {
                    let c = eff_cost(i, j);
                    if c < INF {
                        assert!(u[i] + v[j] <= c, "RC child AP dual infeasible");
                    }
                }
            }
            assert_eq!(ch_val, dual_sum, "RC child AP primal != dual");

            let extra = one_step_subtour_lift(m, &[], &eff_cost, &rm, &u, &v);
            let ch_lb = (ch_val - root_rhs + extra).max(node.lb);
            if ((ch_lb.max(0) + 1) / 2) as usize >= best_len {
                continue;
            }

            if let Ok((ord_a, ord_b)) =
                inspect_cyc2_rc_solution(&rm, &ch_fo, &u, &v, &eff_cost, n)
            {
                let wa = assemble_rc_order(&all_2n, &ord_a);
                let wb = assemble_rc_order(&all_2n, &ord_b);
                let cand = if wa.len() <= wb.len() { wa } else { wb };
                verify_all_contained_rc(&cand, &req)?;
                if cand.len() < best_len {
                    best_len = cand.len();
                    best_str = Some(cand);
                }
                if ((ch_lb.max(0) + 1) / 2) as usize >= best_len {
                    continue;
                }
            }

            if best_len < usize::MAX {
                if !apply_rc_fixing(
                    m,
                    &root_cost,
                    &u,
                    &v,
                    ch_val - root_rhs,
                    (2 * best_len - 1) as i64,
                    &ch_fo,
                    &ch_fi,
                    &mut ch_forb,
                    Some(n),
                ) {
                    continue;
                }
            }

            let cyc_cnt = decompose_cycles(&rm).len();
            heap.push(CycBnbNode {
                lb: ch_lb,
                cycles_cnt: cyc_cnt,
                depth: node.depth.saturating_add(1),
                id: next_id,
                row_match: rm,
                col_match: cm,
                u,
                v,
                forced_out: ch_fo,
                forced_in: ch_fi,
                forb: ch_forb,
            });
            next_id += 1;
        }
    }

    let final_lb = if exhausted {
        best_len
    } else if let Some(top) = heap.peek() {
        (((top.lb.max(0) + 1) / 2) as usize).min(best_len).max(root_lb)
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

    // Stage 0: Fast O(n * k) 2-bit Bidirected De Bruijn + Bidirectional BiGreedy + exact 2-bit
    // W_sam_RC fast path for equal-length ACGT k-mer sets (2 <= k <= 63).
    // Returns immediately when 0.000% OPT or when n_canon > 400 (without --exact), avoiding
    // O(L) Aho-Corasick & O(n^2) overlap overhead on large k-mer sets.
    let mut kmer_seed: Option<(Vec<u8>, usize)> = None;
    if let Some(mut krc) = crate::kmer_rc::solve_kmer_dbg_rc(raw_reads) {
        let mut kmer_winner = "kmer_dbg_rc";
        // If a gap remains and almost all input k-mers are canonically distinct (strand-consistent
        // genome/gene sets like HTT with tandem repeats), check the exact O(n + B*k) unidirectional
        // Euler tour `solve_kmer_dbg`: any unidirectional superstring is automatically a valid
        // DNA-RC superstring and resolves tandem repeat loops optimally where greedy simplitigs lose.
        if krc.superstring.len() > krc.w_sam_rc
            && raw_reads.len() <= 60_000
            && krc.n_canon.saturating_mul(100) >= krc.n_fwd_unique.saturating_mul(98)
        {
            if let Some(udbg) = solve_kmer_dbg(raw_reads) {
                if udbg.superstring.len() < krc.superstring.len() {
                    krc.superstring = udbg.superstring;
                    kmer_winner = "euler_dbg_rc";
                }
            }
        }
        if krc.superstring.len() == krc.w_sam_rc || (krc.n_canon > 400 && !use_exact) {
            if krc.w_sam_rc > krc.superstring.len() {
                return Err(format!(
                    "Invalid 2-bit RC bound: W_sam_RC ({}) > |W| ({})",
                    krc.w_sam_rc,
                    krc.superstring.len()
                ));
            }
            return Ok(RcCertResult {
                superstring: krc.superstring,
                n_raw: raw_reads.len(),
                n_req: krc.n_canon,
                w_sam_rc: krc.w_sam_rc,
                ap_rc_lb: None,
                lb: krc.w_sam_rc,
                lb_source: "W_sam_RC",
                winner: kmer_winner,
                bnb_nodes: 0,
                bnb_ms: 0.0,
                ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }
        kmer_seed = Some((krc.superstring, krc.w_sam_rc));
    }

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

    // Stage 1: O(L) W_sam_RC lower bound (reuse 2-bit W_sam_RC when available).
    let w_sam_rc = if let Some((_, w2)) = &kmer_seed {
        *w2
    } else {
        compute_w_sam_rc(&req)
    };
    let mut lb = w_sam_rc;
    let mut lb_source: &'static str = "W_sam_RC";

    // Stage 2: Fast RC heuristic (start from 2-bit BiGreedy when available, polish with
    // doubled-graph Greedy-RC + strand-aware local search for n <= 600).
    let mut best_w: Vec<u8>;
    let mut winner: &'static str;

    if let Some((w_init, _)) = kmer_seed {
        best_w = w_init;
        winner = "kmer_dbg_rc";
        if n <= 600 && best_w.len() > lb {
            let (all_2n, ov2, adj) = build_doubled_overlaps(&req);
            let gord = solve_greedy_rc(n, &all_2n, &adj);
            let ls_ord = if rc_order_length(&all_2n, &ov2, &gord) > lb {
                local_search_rc(n, &all_2n, &ov2, &gord, 15)
            } else {
                gord
            };
            let cand = assemble_rc_order(&all_2n, &ls_ord);
            if cand.len() < best_w.len() {
                best_w = cand;
                winner = "greedy_rc+ls";
            }
        }
    } else if n <= 1500 {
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
            let cyc2 = build_rc_cyc2_cost(n, &all_2n, &ov2);
            if let Some(hk) =
                lagrangean_subtour_dual(&cyc2, &[], &[], 50, Some((2 * best_w.len() - 1) as i64))
            {
                let hk_rc = ((hk.best_lb.max(0) + 1) / 2) as usize;
                if hk_rc > lb {
                    lb = hk_rc;
                    lb_source = "HK_dual_RC";
                }
                if best_w.len() > lb {
                    // Check if HK matching already forms a valid 2-flip-edge RC tour.
                    let empty_fo = vec![NONE; 2 * n];
                    if let Ok((ord_a, ord_b)) = inspect_cyc2_rc_solution(
                        &hk.best_rm,
                        &empty_fo,
                        &hk.best_u,
                        &hk.best_v,
                        |i, j| hk.best_cost[i][j],
                        n,
                    ) {
                        let wa = assemble_rc_order(&all_2n, &ord_a);
                        let wb = assemble_rc_order(&all_2n, &ord_b);
                        let cand = if wa.len() <= wb.len() { wa } else { wb };
                        if cand.len() < best_w.len() {
                            best_w = cand;
                            winner = "hk_exact_rc";
                        }
                    }
                    // Also try reduced-cost-guided RC greedy + strand-aware local search.
                    if best_w.len() > lb {
                        let g_hk = hk_guided_rc_order(n, &ov2, &hk.best_cost, &hk.best_u, &hk.best_v);
                        let imp = local_search_rc(n, &all_2n, &ov2, &g_hk, 15);
                        let cand = assemble_rc_order(&all_2n, &imp);
                        if cand.len() < best_w.len() {
                            best_w = cand;
                            winner = "hk_greedy_rc+ls";
                        }
                    }
                }
            }
        }
    }

    // Stage 4: Optional exact pure-Rust Sparse Branch-and-Cut MILP (|E_+| <= 600) with
    // exact i128 dual certification, falling back to symmetric depot-free HK-BnB (n <= 200).
    let mut bnb_nodes = 0usize;
    let mut bnb_ms = 0.0;
    if use_exact && best_w.len() > lb && n <= 200 {
        let mut solved_opt = false;
        if let Some(milp) =
            crate::milp::solve_exact_milp_rc(&req, Some(&best_w), 600, 10_000, 10_000.0)?
        {
            bnb_nodes += milp.nodes;
            bnb_ms += milp.ms;
            if let Some(sup) = milp.superstring {
                if sup.len() < best_w.len() {
                    best_w = sup;
                    winner = "exact_milp_rc";
                }
            }
            if milp.final_lb > lb {
                lb = milp.final_lb;
                lb_source = if milp.proven_optimal {
                    "exact_milp_rc"
                } else {
                    "milp_rc_dual_lb"
                };
            }
            solved_opt = milp.proven_optimal || best_w.len() == lb;
        }
        if !solved_opt && best_w.len() > lb {
            let bnb = solve_exact_bnb_rc(&req, Some(&best_w), 50_000, 5_000.0)?;
            bnb_nodes += bnb.nodes;
            bnb_ms += bnb.ms;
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

// ============================================================================
// Variant 3: Circular Double-Stranded DNA SCS (--cyclic --rc)
// ============================================================================

/// Exact `O(L + 2(|W| + max_len))` circular double-stranded containment verifier: checks that
/// every non-empty raw DNA read `s` (normalized to uppercase ACGT) appears as a contiguous
/// substring of either the cyclic wrap `W^infty` or `(rc(W))^infty`.
pub fn verify_all_contained_cyclic_rc(
    circular: &[u8],
    raw_reads: &[Vec<u8>],
) -> Result<(), String> {
    let mut upper_raw: Vec<Vec<u8>> = Vec::with_capacity(raw_reads.len());
    let mut max_len = 0usize;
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
        max_len = max_len.max(u.len());
        upper_raw.push(u);
    }
    if upper_raw.is_empty() {
        return Ok(());
    }
    if circular.is_empty() {
        return Err("Empty circular superstring cannot contain non-empty reads".to_string());
    }
    let sup_up: Vec<u8> = circular.iter().map(|b| b.to_ascii_uppercase()).collect();
    let rc_sup = reverse_complement(&sup_up)?;
    let target_len = sup_up.len() + max_len - 1;
    let mut combined = Vec::with_capacity(target_len * 2 + 1);
    let mut pushed = 0usize;
    while pushed < target_len {
        let take = (target_len - pushed).min(sup_up.len());
        combined.extend_from_slice(&sup_up[..take]);
        pushed += take;
    }
    combined.push(b'#');
    pushed = 0;
    while pushed < target_len {
        let take = (target_len - pushed).min(rc_sup.len());
        combined.extend_from_slice(&rc_sup[..take]);
        pushed += take;
    }
    verify_all_contained_linear(&combined, &upper_raw).map_err(|idx| {
        format!(
            "Circular RC containment check failed: input read #{} (and its rc) missing",
            idx
        )
    })
}

/// Assembles the circular DNA superstring for a closed oriented cycle `order_2n` on `all_2n`.
pub(crate) fn assemble_cyclic_rc_order(all_2n: &[Vec<u8>], order_2n: &[usize]) -> Vec<u8> {
    let k = order_2n.len();
    if k == 0 {
        return Vec::new();
    }
    if k == 1 {
        return cyclic_single_string(&all_2n[order_2n[0]]);
    }
    let mut out = Vec::new();
    for t in 0..k {
        let a = &all_2n[order_2n[t]];
        let b = &all_2n[order_2n[(t + 1) % k]];
        let ov = overlap(a, b);
        out.extend_from_slice(&a[..a.len() - ov]);
    }
    out
}

fn cyclic_rc_order_length(all_2n: &[Vec<u8>], ov2: &[u32], order_2n: &[usize]) -> usize {
    let m = all_2n.len();
    let k = order_2n.len();
    if k == 0 {
        return 0;
    }
    if k == 1 {
        return cyclic_single_string(&all_2n[order_2n[0]]).len();
    }
    let mut total = 0usize;
    for t in 0..k {
        let u = order_2n[t];
        let v = order_2n[(t + 1) % k];
        total += all_2n[u].len() - (ov2[u * m + v] as usize);
    }
    total
}

/// Exact `O(L)` circular double-stranded SAM lower bound:
/// `W_sam_RC_cyc = max(n_eq_canon, max_{1 <= l <= max_len, S_2(l) > 0} ceil(S_2(l) / 2)) <= OPT_cyc_RC`.
pub fn compute_w_sam_rc_cyc(req: &[Vec<u8>]) -> usize {
    if req.is_empty() {
        return 0;
    }
    if req.len() == 1 {
        return cyclic_single_string(&req[0]).len();
    }
    let mut both: Vec<Vec<u8>> = Vec::with_capacity(req.len() * 2);
    let eq_len = req[0].len();
    let mut all_eq = true;
    for s in req {
        if s.len() != eq_len {
            all_eq = false;
        }
        both.push(s.clone());
        let rcs = reverse_complement(s).expect("req must be valid DNA");
        if rcs != *s {
            both.push(rcs);
        }
    }
    let both_req = preprocess_linear(&both);
    let sam = build_sam_model(&both_req);
    let mut lb = sam.w_sam_rc_cyc_half();
    if all_eq && req.len() > lb {
        lb = req.len();
    }
    lb
}

/// Exact Held-Karp DP for Circular Double-Stranded DNA SCS (`n <= 10`, used as ground truth in tests).
pub fn solve_exact_dp_cyclic_rc(raw_reads: &[Vec<u8>]) -> Result<usize, String> {
    let req = preprocess_rc(raw_reads)?;
    let n = req.len();
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        return Ok(cyclic_single_string(&req[0]).len());
    }
    assert!(n <= 10, "solve_exact_dp_cyclic_rc supports n <= 10");
    let m = 2 * n;
    let (all_2n, ov2, _) = build_doubled_overlaps(&req);
    let mut cost = vec![vec![0usize; m]; m];
    for u in 0..m {
        for v in 0..m {
            if (u % n) != (v % n) {
                cost[u][v] = all_2n[u].len() - (ov2[u * m + v] as usize);
            }
        }
    }
    let full = 1usize << n;
    let inf = usize::MAX / 4;
    let mut dp = vec![vec![inf; m]; full];
    // By cyclic rotation and W <-> rc(W) symmetry, fix pair 0 in forward orientation `0` as anchor.
    dp[1][0] = 0;
    for mask in 1..full {
        if (mask & 1) == 0 {
            continue;
        }
        for u in 0..m {
            let cur = dp[mask][u];
            if cur >= inf {
                continue;
            }
            for p in 1..n {
                if (mask & (1 << p)) == 0 {
                    let nm = mask | (1 << p);
                    for &v in &[p, n + p] {
                        let cand = cur + cost[u][v];
                        if cand < dp[nm][v] {
                            dp[nm][v] = cand;
                        }
                    }
                }
            }
        }
    }
    let mut best = inf;
    for u in 0..m {
        let cur = dp[full - 1][u];
        if cur < inf && (u % n) != 0 {
            best = best.min(cur + cost[u][0]);
        }
    }
    Ok(best)
}

/// Cyclic strand-aware local search for Circular DNA-RC:
/// single-read strand flips + bidirected block reversals (2-opt with strand flip, which preserves
/// all internal overlaps) + cyclic Or-Opt(1..3) with both forward and flipped-reversed insertion.
fn local_search_cyclic_rc(
    n: usize,
    _all_2n: &[Vec<u8>],
    ov2: &[u32],
    init: &[usize],
    max_passes: usize,
) -> Vec<usize> {
    if n <= 1 {
        return init.to_vec();
    }
    let m = 2 * n;
    let flip = |u: usize| if u < n { u + n } else { u - n };
    let mut ord = init.to_vec();
    for _pass in 0..max_passes {
        let mut improved = false;
        // 1. Single-read strand flips (cyclic neighbors).
        for i in 0..n {
            let u = ord[i];
            let fu = flip(u);
            let prev = ord[(i + n - 1) % n];
            let next = ord[(i + 1) % n];
            let cur_ov = (ov2[prev * m + u] as i64) + (ov2[u * m + next] as i64);
            let new_ov = (ov2[prev * m + fu] as i64) + (ov2[fu * m + next] as i64);
            if new_ov > cur_ov {
                ord[i] = fu;
                improved = true;
            }
        }

        // 2. Bidirected cyclic 2-opt: reverse segment ord[i..=j] AND flip every read in it!
        //    Internal overlaps are invariant since ov(flip(b), flip(a)) == ov(a, b).
        if n >= 3 && n <= 300 {
            'outer2: for i in 0..n {
                for len in 2..n {
                    let j = (i + len - 1) % n;
                    let a = ord[(i + n - 1) % n];
                    let b = ord[i];
                    let c = ord[j];
                    let d = ord[(j + 1) % n];
                    if a == c || d == b {
                        continue;
                    }
                    let cur_ov = (ov2[a * m + b] as i64) + (ov2[c * m + d] as i64);
                    let new_ov = (ov2[a * m + flip(c)] as i64) + (ov2[flip(b) * m + d] as i64);
                    if new_ov > cur_ov {
                        let mut seg = Vec::with_capacity(len);
                        for k in 0..len {
                            seg.push(flip(ord[(i + k) % n]));
                        }
                        seg.reverse();
                        for k in 0..len {
                            ord[(i + k) % n] = seg[k];
                        }
                        improved = true;
                        break 'outer2;
                    }
                }
            }
        }

        // 3. Cyclic Or-Opt(1..3) with both forward and flipped-reversed block orientations.
        if n >= 4 && n <= 400 {
            for blk in 1..=3usize {
                if blk + 1 >= n {
                    break;
                }
                let mut i = 0usize;
                while i < n {
                    let mut tmp = Vec::with_capacity(n);
                    tmp.extend_from_slice(&ord[i..]);
                    tmp.extend_from_slice(&ord[..i]);
                    let first = tmp[0];
                    let last = tmp[blk - 1];
                    let left = tmp[n - 1];
                    let right = tmp[blk];
                    let rem_ov = (ov2[left * m + first] as i64) + (ov2[last * m + right] as i64)
                        - (ov2[left * m + right] as i64);
                    let mut best_gain = 0i64;
                    let mut best_pos = NONE;
                    let mut best_rev = false;
                    let f_rev_first = flip(last);
                    let f_rev_last = flip(first);
                    for ins in (blk + 1)..n {
                        let il = tmp[ins - 1];
                        let ir = tmp[ins];
                        let cut_ov = ov2[il * m + ir] as i64;
                        let g_fwd = (ov2[il * m + first] as i64) + (ov2[last * m + ir] as i64)
                            - cut_ov
                            - rem_ov;
                        if g_fwd > best_gain {
                            best_gain = g_fwd;
                            best_pos = ins;
                            best_rev = false;
                        }
                        let g_rev = (ov2[il * m + f_rev_first] as i64)
                            + (ov2[f_rev_last * m + ir] as i64)
                            - cut_ov
                            - rem_ov;
                        if g_rev > best_gain {
                            best_gain = g_rev;
                            best_pos = ins;
                            best_rev = true;
                        }
                    }
                    if best_gain > 0 {
                        let mut next_ord = Vec::with_capacity(n);
                        next_ord.extend_from_slice(&tmp[blk..best_pos]);
                        if best_rev {
                            for &u in tmp[..blk].iter().rev() {
                                next_ord.push(flip(u));
                            }
                        } else {
                            next_ord.extend_from_slice(&tmp[..blk]);
                        }
                        next_ord.extend_from_slice(&tmp[best_pos..]);
                        ord = next_ord;
                        improved = true;
                    } else {
                        i += 1;
                    }
                }
            }
        }

        if !improved {
            break;
        }
    }
    ord
}

/// Closes a linear superstring `w` by trimming its longest proper KMP border `pi[|w| - 1]`
/// (`cyclic_single_string(w)`), returning the shorter circular string if it still covers all reads.
fn close_linear_for_cyclic_rc(w: &[u8], raw_reads: &[Vec<u8>]) -> Vec<u8> {
    if w.len() <= 1 {
        return w.to_vec();
    }
    let trimmed = cyclic_single_string(w);
    if trimmed.len() < w.len() && verify_all_contained_cyclic_rc(&trimmed, raw_reads).is_ok() {
        return trimmed;
    }
    w.to_vec()
}

/// Combined certified Circular Double-Stranded DNA SCS result (`--cyclic --rc`).
#[derive(Debug, Clone)]
pub struct CyclicRcCertResult {
    pub superstring: Vec<u8>,
    pub n_raw: usize,
    pub n_req: usize,
    pub w_sam_rc_cyc: usize,
    pub ap_cyc_rc_lb: Option<usize>,
    pub lb: usize,
    pub lb_source: &'static str,
    pub winner: &'static str,
    pub bnb_nodes: usize,
    pub bnb_ms: f64,
    pub ms: f64,
}

/// Certified Circular Double-Stranded DNA SCS pipeline (`--cyclic --rc`):
///   1. Fast 2-bit Bidirected `k`-mer path with circular wrap closure + exact `W_sam_RC_cyc`,
///   2. Exact canonical RC preprocessing (`preprocess_rc`) and `O(L)` `W_sam_RC_cyc`,
///   3. Doubled-graph `Greedy-RC` + bidirected cyclic 2-opt/Or-Opt local search + `+`-only
///      `certify_cyclic` candidate,
///   4. Dual-verified depot-free `2n x 2n` Assignment Problem bound `AP_cyc_RC = ceil(AP / 2)`
///      (`n <= 400`), extracting exact mirror `n`-cycle solutions directly when integral,
///   5. Optional exact `i128`-dual-certified Sparse Branch-and-Cut MILP
///      (`solve_exact_milp_cyclic_rc`, `--exact`, `|E_+| <= 600`, `n <= 200`),
///   6. Unconditional `verify_all_contained_cyclic_rc` exact wrap-around RC check.
pub fn certify_cyclic_rc(
    raw_reads: &[Vec<u8>],
    run_multicut: bool,
    use_exact: bool,
) -> Result<CyclicRcCertResult, String> {
    let t0 = Instant::now();

    // Stage 0: Fast 2-bit Bidirected k-mer path with cyclic wrap closure.
    let mut kmer_seed: Option<(Vec<u8>, usize)> = None;
    if let Some(krc) = crate::kmer_rc::solve_kmer_dbg_rc(raw_reads) {
        let mut best_k = close_linear_for_cyclic_rc(&krc.superstring, raw_reads);
        let mut kmer_winner = "kmer_dbg_rc_cyc";
        if best_k.len() > krc.w_sam_rc_cyc
            && raw_reads.len() <= 60_000
            && krc.n_canon.saturating_mul(100) >= krc.n_fwd_unique.saturating_mul(98)
        {
            if let Some(udbg) = solve_kmer_dbg(raw_reads) {
                let ucyc = close_linear_for_cyclic_rc(&udbg.superstring, raw_reads);
                if ucyc.len() < best_k.len() {
                    best_k = ucyc;
                    kmer_winner = "euler_dbg_rc_cyc";
                }
            }
        }
        if best_k.len() == krc.w_sam_rc_cyc || (krc.n_canon > 400 && !use_exact) {
            verify_all_contained_cyclic_rc(&best_k, raw_reads)?;
            if krc.w_sam_rc_cyc > best_k.len() {
                return Err(format!(
                    "Invalid circular RC bound: W_sam_RC_cyc ({}) > |W| ({})",
                    krc.w_sam_rc_cyc,
                    best_k.len()
                ));
            }
            return Ok(CyclicRcCertResult {
                superstring: best_k,
                n_raw: raw_reads.len(),
                n_req: krc.n_canon,
                w_sam_rc_cyc: krc.w_sam_rc_cyc,
                ap_cyc_rc_lb: None,
                lb: krc.w_sam_rc_cyc,
                lb_source: "W_sam_RC_cyc",
                winner: kmer_winner,
                bnb_nodes: 0,
                bnb_ms: 0.0,
                ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }
        kmer_seed = Some((best_k, krc.w_sam_rc_cyc));
    }

    let req = preprocess_rc(raw_reads)?;
    let n = req.len();
    if n == 0 {
        return Ok(CyclicRcCertResult {
            superstring: Vec::new(),
            n_raw: raw_reads.len(),
            n_req: 0,
            w_sam_rc_cyc: 0,
            ap_cyc_rc_lb: Some(0),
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
        verify_all_contained_cyclic_rc(&w, raw_reads)?;
        return Ok(CyclicRcCertResult {
            superstring: w,
            n_raw: raw_reads.len(),
            n_req: 1,
            w_sam_rc_cyc: l,
            ap_cyc_rc_lb: Some(l),
            lb: l,
            lb_source: "exact_single",
            winner: "single",
            bnb_nodes: 0,
            bnb_ms: 0.0,
            ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // Stage 1: O(L) W_sam_RC_cyc lower bound.
    let w_sam_rc_cyc = if let Some((_, w2)) = &kmer_seed {
        *w2
    } else {
        compute_w_sam_rc_cyc(&req)
    };
    let mut lb = w_sam_rc_cyc;
    let mut lb_source: &'static str = "W_sam_RC_cyc";

    // Stage 2: Fast circular RC heuristics.
    let mut best_w: Vec<u8>;
    let mut winner: &'static str;

    if let Some((w_init, _)) = kmer_seed {
        best_w = w_init;
        winner = "kmer_dbg_rc_cyc";
        if n <= 600 && best_w.len() > lb {
            let (all_2n, ov2, adj) = build_doubled_overlaps(&req);
            let gord = solve_greedy_rc(n, &all_2n, &adj);
            let ls_ord = if cyclic_rc_order_length(&all_2n, &ov2, &gord) > lb {
                local_search_cyclic_rc(n, &all_2n, &ov2, &gord, 15)
            } else {
                gord
            };
            let cand = assemble_cyclic_rc_order(&all_2n, &ls_ord);
            if cand.len() < best_w.len() {
                best_w = cand;
                winner = "greedy_cyc_rc+ls";
            }
        }
    } else if n <= 1500 {
        let (all_2n, ov2, adj) = build_doubled_overlaps(&req);
        let gord = solve_greedy_rc(n, &all_2n, &adj);
        let ls_ord = if cyclic_rc_order_length(&all_2n, &ov2, &gord) > lb && n <= 600 {
            local_search_cyclic_rc(n, &all_2n, &ov2, &gord, 15)
        } else {
            gord
        };
        best_w = assemble_cyclic_rc_order(&all_2n, &ls_ord);
        winner = "greedy_cyc_rc+ls";
    } else {
        let sam = build_sam_model(&req);
        best_w = close_linear_for_cyclic_rc(&sam.solve_euler(&req).superstring, raw_reads);
        winner = "euler_sam_cyc_plus";
    }

    // Also try `+`-only cyclic SCS on `req` (often hits exact OPT on strand-disjoint circular genomes).
    if run_multicut && best_w.len() > lb && n <= 1000 {
        if let Ok(cc) = certify_cyclic(&req, true, false) {
            if cc.superstring.len() < best_w.len() {
                best_w = cc.superstring;
                winner = "cyclic_plus";
            }
        }
    }

    // Stage 3: Dual-verified depot-free 2n x 2n Assignment Problem bound `AP_cyc_RC = ceil(AP / 2)` (n <= 400).
    let mut ap_cyc_rc_lb: Option<usize> = None;
    if best_w.len() > lb && n <= 400 {
        let m = 2 * n;
        let (all_2n, ov2, _) = build_doubled_overlaps(&req);
        let mut cost = vec![vec![INF; m]; m];
        for u in 0..m {
            let lu = all_2n[u].len() as i64;
            for v in 0..m {
                if (u % n) != (v % n) {
                    cost[u][v] = lu - (ov2[u * m + v] as i64);
                }
            }
        }
        let (val, rm, _, u, v) = hungarian_full(&cost).expect("Circular RC AP infeasible");
        assert!(verify_ap_dual(&cost, &u, &v, val).is_ok());
        let ap = ((val + 1) / 2) as usize;
        ap_cyc_rc_lb = Some(ap);
        if ap > lb {
            lb = ap;
            lb_source = "AP_cyc_RC";
        }
        // Check if any cycle of `rm` is already a valid n-cycle covering all n canonical pairs!
        if best_w.len() > lb {
            for cyc in decompose_cycles(&rm) {
                if cyc.len() == n {
                    let mut seen_p = vec![false; n];
                    let mut ok = true;
                    for &node in &cyc {
                        let p = node % n;
                        if seen_p[p] {
                            ok = false;
                            break;
                        }
                        seen_p[p] = true;
                    }
                    if ok {
                        let cand = assemble_cyclic_rc_order(&all_2n, &cyc);
                        if cand.len() < best_w.len() {
                            best_w = cand;
                            winner = "ap_exact_cyc_rc";
                        }
                    }
                }
            }
        }
    }

    // Stage 4: Optional exact pure-Rust Sparse Branch-and-Cut MILP (`|E_+| <= 600`, exact i128 dual).
    let mut bnb_nodes = 0usize;
    let mut bnb_ms = 0.0;
    if use_exact && best_w.len() > lb && n <= 200 {
        if let Some(milp) =
            crate::milp::solve_exact_milp_cyclic_rc(&req, Some(&best_w), 600, 10_000, 10_000.0)?
        {
            bnb_nodes += milp.nodes;
            bnb_ms += milp.ms;
            if let Some(sup) = milp.superstring {
                if sup.len() < best_w.len() {
                    best_w = sup;
                    winner = "exact_milp_cyc_rc";
                }
            }
            if milp.final_lb > lb {
                lb = milp.final_lb;
                lb_source = if milp.proven_optimal {
                    "exact_milp_cyc_rc"
                } else {
                    "milp_cyc_rc_dual_lb"
                };
            }
        }
    }

    verify_all_contained_cyclic_rc(&best_w, raw_reads)?;
    if lb > best_w.len() {
        return Err(format!(
            "Invalid circular RC bound: LB ({}) > |W| ({})",
            lb,
            best_w.len()
        ));
    }

    Ok(CyclicRcCertResult {
        superstring: best_w,
        n_raw: raw_reads.len(),
        n_req: n,
        w_sam_rc_cyc,
        ap_cyc_rc_lb,
        lb,
        lb_source,
        winner,
        bnb_nodes,
        bnb_ms,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}
