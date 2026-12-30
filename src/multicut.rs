//! `M_0` Multi-Cut cycle-opening solver (exact dual-verified Hungarian `M_0` + iterated
//! 2-cut cycle patching + `T_pair`/`T_3chain` cycle-chain opening + sparse `Or-Opt(1..4)`
//! and orientation-preserving 3-opt) plus exact dual-verified `AP_open` lower bound.

#![allow(dead_code)]

// Superstring packers & baselines:
//   - SHF_MERGE (exact suffix-only tail-merging baseline: raw + ELF NUL-terminated)
//   - Greedy SCS (exact O(nnz log n) priority-queue greedy)
//   - Local search (cyclic rotation + sparse Or-Opt(1..4) + orientation-preserving 3-opt)
//   - Exact M_0 min-cost cycle cover (O(n^3) Jonker-Volgenant / Hungarian with dual optimality check)
//   - M_0 Single-Cut cycle opening (1 cut per cycle + intact greedy stitch)
//   - M_0 Multi-Cut cycle opening (iterated 2-cut patching + thresholded patching + T_pair / T_3chain)

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

#[derive(Debug, Clone)]
pub struct ShfMergeStats {
    pub n_raw: usize,
    pub n_unique: usize,
    pub n_suffix_kept: usize,
    pub raw_total_bytes: usize,
    pub unique_bytes: usize,
    pub shf_raw_bytes: usize,
    pub shf_elf_nul_bytes: usize,
}

/// Exact LLVM/ELF SHF_MERGE suffix-only tail-merging baseline.
/// Inserts strings in descending length order into a reversed byte trie;
/// a string merges for free iff it is a suffix of an already-kept string.
pub fn shf_merge_baseline(raw_strings: &[Vec<u8>]) -> ShfMergeStats {
    let raw_total_bytes: usize = raw_strings.iter().map(|s| s.len()).sum();
    let mut seen: HashSet<&[u8]> = HashSet::with_capacity(raw_strings.len());
    let mut uniq: Vec<&[u8]> = Vec::with_capacity(raw_strings.len());
    for s in raw_strings {
        if !s.is_empty() && seen.insert(s.as_slice()) {
            uniq.push(s.as_slice());
        }
    }
    let unique_bytes: usize = uniq.iter().map(|s| s.len()).sum();
    // Sort by length descending, then lexicographically for determinism
    uniq.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

    // Compact reversed trie
    let mut children: Vec<Vec<(u8, usize)>> = vec![Vec::new()];
    let mut kept_count = 0usize;
    let mut shf_raw_bytes = 0usize;

    for s in &uniq {
        let mut cur = 0usize;
        let mut is_suffix = true;
        for &b in s.iter().rev() {
            if let Some(&(_, nxt)) = children[cur].iter().find(|&&(ch, _)| ch == b) {
                cur = nxt;
            } else {
                is_suffix = false;
                let nxt = children.len();
                children.push(Vec::new());
                children[cur].push((b, nxt));
                cur = nxt;
            }
        }
        if !is_suffix {
            kept_count += 1;
            shf_raw_bytes += s.len();
        }
    }

    ShfMergeStats {
        n_raw: raw_strings.len(),
        n_unique: uniq.len(),
        n_suffix_kept: kept_count,
        raw_total_bytes,
        unique_bytes,
        shf_raw_bytes,
        shf_elf_nul_bytes: shf_raw_bytes + kept_count,
    }
}

/// Computes exact merged length of a permutation `order` over substring-free `req`.
pub fn order_length(req: &[Vec<u8>], ov: &[u32], order: &[usize]) -> usize {
    let n = req.len();
    if order.is_empty() {
        return 0;
    }
    let mut total: usize = order.iter().map(|&i| req[i].len()).sum();
    for w in order.windows(2) {
        total -= ov[w[0] * n + w[1]] as usize;
    }
    total
}

/// Materializes the merged superstring bytes for `order`.
pub fn assemble_order(req: &[Vec<u8>], ov: &[u32], order: &[usize]) -> Vec<u8> {
    let n = req.len();
    if order.is_empty() {
        return Vec::new();
    }
    let cap = order_length(req, ov, order);
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&req[order[0]]);
    for w in order.windows(2) {
        let o = ov[w[0] * n + w[1]] as usize;
        out.extend_from_slice(&req[w[1]][o..]);
    }
    debug_assert_eq!(out.len(), cap);
    out
}

/// Exact Greedy SCS using sparse max-heap over all nonzero overlap edges.
/// Tie-breaks deterministically by `(ov desc, i asc, j asc)`.
pub fn greedy_scs(req: &[Vec<u8>], adj: &[Vec<(usize, u32)>]) -> Vec<usize> {
    let n = req.len();
    if n <= 1 {
        return (0..n).collect();
    }
    // Heap key: (ov, Reverse(i), Reverse(j))
    let mut heap: BinaryHeap<(u32, Reverse<usize>, Reverse<usize>)> = BinaryHeap::new();
    for (i, edges) in adj.iter().enumerate() {
        for &(j, o) in edges {
            if i != j && o > 0 {
                heap.push((o, Reverse(i), Reverse(j)));
            }
        }
    }

    let mut next = vec![usize::MAX; n];
    let mut prev = vec![usize::MAX; n];
    let mut head: Vec<usize> = (0..n).collect();
    let mut tail: Vec<usize> = (0..n).collect();
    let mut merges = 0usize;

    while let Some((_o, Reverse(u), Reverse(v))) = heap.pop() {
        if next[u] != usize::MAX || prev[v] != usize::MAX {
            continue;
        }
        // Check that u and v are not already in the same chain (would form a cycle)
        let hu = head[u];
        if hu == v {
            continue;
        }
        let tv = tail[v];
        next[u] = v;
        prev[v] = u;
        tail[hu] = tv;
        head[tv] = hu;
        merges += 1;
        if merges == n - 1 {
            break;
        }
    }

    let mut order = Vec::with_capacity(n);
    for i in 0..n {
        if prev[i] == usize::MAX {
            let mut cur = i;
            while cur != usize::MAX {
                order.push(cur);
                cur = next[cur];
            }
        }
    }
    debug_assert_eq!(order.len(), n);
    order
}

/// Sparse local search:
///   1) O(n) optimal cyclic rotation (tries cutting the circular tour at every seam)
///   2) Sparse Or-Opt(b = 1, 2, 3, 4) relocating blocks to nonzero-overlap neighbors or ends
///   3) Orientation-preserving 3-opt block swap (A | B | C | D -> A | C | B | D) using sparse candidates
pub fn local_search_order(
    req: &[Vec<u8>],
    ov: &[u32],
    adj: &[Vec<(usize, u32)>],
    init_order: &[usize],
    max_passes: usize,
) -> Vec<usize> {
    let n = req.len();
    if n <= 2 {
        return init_order.to_vec();
    }
    let mut ord = init_order.to_vec();

    // Build reverse adjacency list (incoming nonzero overlaps)
    let mut rev_adj: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
    for (u, edges) in adj.iter().enumerate() {
        for &(v, o) in edges {
            if u != v && o > 0 {
                rev_adj[v].push((u, o));
            }
        }
    }

    // 1. Optimal cyclic rotation in O(n)
    let mut best_rot_cut = n - 1;
    let mut best_rot_gain: i64 = 0; // gain over current cut (n-1 -> 0)
    let wrap_ov = ov[ord[n - 1] * n + ord[0]] as i64;
    if wrap_ov > 0 {
        for k in 0..n - 1 {
            let cut_ov = ov[ord[k] * n + ord[k + 1]] as i64;
            let gain = wrap_ov - cut_ov;
            if gain > best_rot_gain {
                best_rot_gain = gain;
                best_rot_cut = k;
            }
        }
        if best_rot_gain > 0 {
            ord.rotate_left(best_rot_cut + 1);
        }
    }

    let mut pos_of = vec![0usize; n];
    let mut cands = Vec::with_capacity(128);
    let mut cand_mark = vec![0u32; n + 1];
    let mut mark_gen: u32 = 1;

    for _pass in 0..max_passes {
        let mut improved = false;

        // Try cyclic rotation at start of each pass too
        let wov = ov[ord[n - 1] * n + ord[0]] as i64;
        if wov > 0 {
            let mut bg = 0i64;
            let mut bc = n - 1;
            for k in 0..n - 1 {
                let g = wov - ov[ord[k] * n + ord[k + 1]] as i64;
                if g > bg {
                    bg = g;
                    bc = k;
                }
            }
            if bg > 0 {
                ord.rotate_left(bc + 1);
                improved = true;
            }
        }

        for (idx, &v) in ord.iter().enumerate() {
            pos_of[v] = idx;
        }

        // 2. Sparse Or-Opt for block sizes 1, 2, 3, 4
        for blk in 1..=4usize {
            if blk >= n {
                break;
            }
            let mut i = 0usize;
            while i + blk <= n {
                let u_first = ord[i];
                let u_last = ord[i + blk - 1];
                let left_v = if i > 0 { Some(ord[i - 1]) } else { None };
                let right_v = if i + blk < n { Some(ord[i + blk]) } else { None };

                // Overlap lost by removing [i..i+blk]
                let rem_ov: i64 =
                    left_v.map_or(0, |l| ov[l * n + u_first] as i64)
                    + right_v.map_or(0, |r| ov[u_last * n + r] as i64)
                    - match (left_v, right_v) {
                        (Some(l), Some(r)) => ov[l * n + r] as i64,
                        _ => 0,
                    };

                // Candidate insertion positions `ins` in the ORIGINAL indexing (inserting BEFORE `ins`,
                // with `ins` outside `[i..=i+blk]`)
                mark_gen = mark_gen.wrapping_add(1);
                if mark_gen == 0 {
                    cand_mark.fill(0);
                    mark_gen = 1;
                }
                cands.clear();
                let mut push_cand = |p: usize| {
                    if p <= n && (p < i || p > i + blk) && cand_mark[p] != mark_gen {
                        cand_mark[p] = mark_gen;
                        cands.push(p);
                    }
                };
                push_cand(0);
                push_cand(n);
                for &(pred, _o) in &rev_adj[u_first] {
                    push_cand(pos_of[pred] + 1);
                }
                for &(succ, _o) in &adj[u_last] {
                    push_cand(pos_of[succ]);
                }

                let mut best_gain: i64 = 0;
                let mut best_ins = usize::MAX;
                for &ins in &cands {
                    let ins_l = if ins > 0 { Some(ord[ins - 1]) } else { None };
                    let ins_r = if ins < n { Some(ord[ins]) } else { None };
                    let add_ov: i64 =
                        ins_l.map_or(0, |l| ov[l * n + u_first] as i64)
                        + ins_r.map_or(0, |r| ov[u_last * n + r] as i64)
                        - match (ins_l, ins_r) {
                            (Some(l), Some(r)) => ov[l * n + r] as i64,
                            _ => 0,
                        };
                    let gain = add_ov - rem_ov;
                    if gain > best_gain {
                        best_gain = gain;
                        best_ins = ins;
                    }
                }

                if best_gain > 0 {
                    let block: Vec<usize> = ord[i..i + blk].to_vec();
                    if best_ins < i {
                        ord.copy_within(best_ins..i, best_ins + blk);
                        ord[best_ins..best_ins + blk].copy_from_slice(&block);
                    } else {
                        let shift_len = best_ins - (i + blk);
                        ord.copy_within(i + blk..best_ins, i);
                        ord[i + shift_len..i + shift_len + blk].copy_from_slice(&block);
                    }
                    for (idx, &v) in ord.iter().enumerate() {
                        pos_of[v] = idx;
                    }
                    improved = true;
                } else {
                    i += 1;
                }
            }
        }

        // 3. Orientation-preserving 3-opt block swap:
        //    [0..a] | [a..b] | [b..c] | [c..n]  ->  [0..a] | [b..c] | [a..b] | [c..n]
        //    Run for n <= 1500, guided by nonzero overlap edges ord[a-1] -> ord[b] or ord[c-1] -> ord[a].
        if n >= 4 && n <= 1500 {
            let mut did_3opt = false;
            'outer3: for b in 1..n - 1 {
                // Candidate `a` (< b): look for `ord[a-1]` in `rev_adj[ord[b]]`, plus `a = 0`
                let mut a_cands = Vec::new();
                a_cands.push(0usize);
                for &(pred, _o) in &rev_adj[ord[b]] {
                    let p = pos_of[pred];
                    if p + 1 < b {
                        a_cands.push(p + 1);
                    }
                }
                for a in a_cands {
                    // Candidate `c` (> b): look for `ord[c-1]` in `rev_adj[ord[a]]`, plus `ord[c]` in `adj[ord[b-1]]`, plus `c = n`
                    let mut c_cands = Vec::new();
                    c_cands.push(n);
                    for &(pred, _o) in &rev_adj[ord[a]] {
                        let p = pos_of[pred];
                        if p >= b && p + 1 <= n {
                            c_cands.push(p + 1);
                        }
                    }
                    for &(succ, _o) in &adj[ord[b - 1]] {
                        let p = pos_of[succ];
                        if p > b {
                            c_cands.push(p);
                        }
                    }
                    for c in c_cands {
                        if c <= b {
                            continue;
                        }
                        let old_ov: i64 =
                            (if a > 0 { ov[ord[a - 1] * n + ord[a]] as i64 } else { 0 })
                            + (ov[ord[b - 1] * n + ord[b]] as i64)
                            + (if c < n { ov[ord[c - 1] * n + ord[c]] as i64 } else { 0 });
                        let new_ov: i64 =
                            (if a > 0 { ov[ord[a - 1] * n + ord[b]] as i64 } else { 0 })
                            + (ov[ord[c - 1] * n + ord[a]] as i64)
                            + (if c < n { ov[ord[b - 1] * n + ord[c]] as i64 } else { 0 });
                        if new_ov > old_ov {
                            ord[a..c].rotate_left(b - a);
                            for (idx, &v) in ord.iter().enumerate() {
                                pos_of[v] = idx;
                            }
                            improved = true;
                            did_3opt = true;
                            break 'outer3;
                        }
                    }
                }
            }
            let _ = did_3opt;
        }

        if !improved {
            break;
        }
    }

    ord
}

/// Exact O(n^3) Hungarian / Jonker-Volgenant minimum-cost assignment for `M_0`.
/// Cost `c[i][j] = |req[i]| - ov[i][j]` (self-loops allowed when `allow_self_loops == true`,
/// else diagonal penalized to INF). Requires `req` to be substring-free and `ov.len() == n * n`.
/// Returns `(vec![], i64::MAX)` when `n == 1 && !allow_self_loops` (infeasible).
/// Unconditionally verifies exact integer dual feasibility and complementary slackness.
pub fn solve_min_cycle_cover(req: &[Vec<u8>], ov: &[u32], allow_self_loops: bool) -> (Vec<usize>, i64) {
    let n = req.len();
    assert_eq!(ov.len(), n * n, "ov matrix size mismatch");
    if n == 0 {
        return (vec![], 0);
    }
    if n == 1 && !allow_self_loops {
        return (vec![], i64::MAX);
    }
    const BIG: i64 = 1_000_000_000_000;
    let cost = |i: usize, j: usize| -> i64 {
        if !allow_self_loops && i == j {
            BIG
        } else {
            (req[i].len() as i64) - (ov[i * n + j] as i64)
        }
    };

    // Classic 1-indexed Hungarian algorithm (Jonker-Volgenant shortest augmenting path)
    let mut u = vec![0i64; n + 1];
    let mut v = vec![0i64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![i64::MAX / 4; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = i64::MAX / 4;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost(i0 - 1, j - 1) - u[i0] - v[j];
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

    let mut assign = vec![0usize; n];
    for j in 1..=n {
        assign[p[j] - 1] = j - 1;
    }

    // Unconditional exact integer dual optimality check:
    // u[i+1] + v[j+1] <= cost(i, j) on all allowed edges, equality on assignment.
    let mut total_cost = 0i64;
    let mut dual_sum = 0i64;
    for i in 0..n {
        total_cost += cost(i, assign[i]);
        dual_sum += u[i + 1] + v[i + 1];
        assert_eq!(
            u[i + 1] + v[assign[i] + 1],
            cost(i, assign[i]),
            "Hungarian complementary slackness failed at row {}",
            i
        );
        for j in 0..n {
            if allow_self_loops || i != j {
                assert!(
                    u[i + 1] + v[j + 1] <= cost(i, j),
                    "Hungarian dual infeasible at ({}, {})",
                    i,
                    j
                );
            }
        }
    }
    assert_eq!(total_cost, dual_sum, "Hungarian primal != dual optimality check failed!");
    (assign, total_cost)
}

/// Exact O(n^3) open-path assignment lower bound `AP_open(S) <= LP_HK(S) <= OPT(S)`
/// on a SUBSTRING-FREE set `req` with precomputed overlap matrix `ov` (`ov.len() == n * n`).
/// For raw (possibly non-substring-free) input, call [`compute_ap_open`] instead.
/// Unconditionally verifies exact integer dual feasibility `u[i] + v[j] <= cost(i, j)`.
pub fn solve_ap_open(req: &[Vec<u8>], ov: &[u32]) -> usize {
    let n = req.len();
    assert_eq!(ov.len(), n * n, "ov matrix size mismatch");
    if n == 0 {
        return 0;
    }
    if n == 1 {
        return req[0].len();
    }
    let m = n + 1;
    const BIG: i64 = 1_000_000_000_000;
    let cost = |i: usize, j: usize| -> i64 {
        if i == j {
            BIG
        } else if i == 0 {
            0
        } else if j == 0 {
            req[i - 1].len() as i64
        } else {
            (req[i - 1].len() as i64) - (ov[(i - 1) * n + (j - 1)] as i64)
        }
    };

    let mut u = vec![0i64; m + 1];
    let mut v = vec![0i64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];
    let mut minv = vec![0i64; m + 1];
    let mut used = vec![false; m + 1];

    // Row-reduction dual warm-start: u[i] = min_{j != i} cost(i-1, j-1), preserving u[i] + v[j] <= cost.
    // Cuts Hungarian augmenting steps sharply on sparse overlap matrices while remaining exact.
    for i in 2..=m {
        let row = &ov[(i - 2) * n..(i - 1) * n];
        let mut max_o = 0u32;
        for (c, &o) in row.iter().enumerate() {
            if c != i - 2 && o > max_o {
                max_o = o;
            }
        }
        u[i] = (req[i - 2].len() as i64) - (max_o as i64);
    }

    for i in 1..=m {
        p[0] = i;
        let mut j0 = 0usize;
        minv.fill(i64::MAX / 4);
        used.fill(false);
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let ui0 = u[i0];
            let mut delta = i64::MAX / 4;
            let mut j1 = 0usize;
            if i0 == 1 {
                // Depot row: cost(0, j-1) = 0 for all j >= 2, BIG for j == 1.
                for j in 2..=m {
                    if !used[j] {
                        let cur = -ui0 - v[j];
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
            } else {
                let r_idx = i0 - 2;
                let base_i = (req[r_idx].len() as i64) - ui0;
                // Column j == 1 (to depot): cost = len[r_idx]
                if !used[1] {
                    let cur = base_i - v[1];
                    if cur < minv[1] {
                        minv[1] = cur;
                        way[1] = j0;
                    }
                    if minv[1] < delta {
                        delta = minv[1];
                        j1 = 1;
                    }
                }
                let row = &ov[r_idx * n..(r_idx + 1) * n];
                for j in 2..=m {
                    if !used[j] {
                        let cur = if j == i0 {
                            BIG - ui0 - v[j]
                        } else {
                            base_i - (row[j - 2] as i64) - v[j]
                        };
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
            }
            for j in 0..=m {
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

    let mut assign = vec![0usize; m];
    for j in 1..=m {
        assign[p[j] - 1] = j - 1;
    }
    let mut total_cost = 0i64;
    let mut dual_sum = 0i64;
    for i in 0..m {
        total_cost += cost(i, assign[i]);
        dual_sum += u[i + 1] + v[i + 1];
    }
    assert_eq!(total_cost, dual_sum, "AP_open primal != dual optimality check failed!");
    // Unconditionally verify every dual constraint u[i+1] + v[j+1] <= cost(i, j).
    for i in 0..m {
        for j in 0..m {
            if i != j {
                assert!(
                    u[i + 1] + v[j + 1] <= cost(i, j),
                    "AP_open dual infeasible at ({}, {})",
                    i,
                    j
                );
            }
        }
    }
    assert!(total_cost >= 0);
    total_cost as usize
}

/// Convenience wrapper for `AP_open(S)` on arbitrary raw input (preprocesses to substring-free first).
pub fn compute_ap_open(strings: &[Vec<u8>]) -> usize {
    let req = crate::linear::preprocess_linear(strings);
    if req.len() <= 1 {
        return req.first().map(|s| s.len()).unwrap_or(0);
    }
    let (ov, _) = crate::rauzy::all_pairs_overlaps(&req);
    solve_ap_open(&req, &ov)
}

/// Extracts cycles from permutation `assign`.
pub fn extract_cycles(assign: &[usize]) -> Vec<Vec<usize>> {
    let n = assign.len();
    let mut vis = vec![false; n];
    let mut cycs = Vec::new();
    for i in 0..n {
        if !vis[i] {
            let mut cyc = Vec::new();
            let mut cur = i;
            while !vis[cur] {
                vis[cur] = true;
                cyc.push(cur);
                cur = assign[cur];
            }
            cycs.push(cyc);
        }
    }
    cycs
}

/// Opens a cycle at its minimum-overlap edge (equivalently maximum prefix-cost edge).
fn open_cycle_min_ov(cyc: &[usize], ov: &[u32], n: usize) -> Vec<usize> {
    let k = cyc.len();
    if k <= 1 {
        return cyc.to_vec();
    }
    let mut best_cut = 0usize;
    let mut best_ov = u32::MAX;
    for i in 0..k {
        let u = cyc[i];
        let v = cyc[(i + 1) % k];
        let o = ov[u * n + v];
        if o < best_ov {
            best_ov = o;
            best_cut = i;
        }
    }
    let mut out = Vec::with_capacity(k);
    for t in 0..k {
        out.push(cyc[(best_cut + 1 + t) % k]);
    }
    out
}

/// Greedy-stitches a list of intact chains by maximum endpoint overlap `ov(tail(a), head(b))`.
fn stitch_chains_greedy(chains: Vec<Vec<usize>>, ov: &[u32], n: usize) -> Vec<usize> {
    let m = chains.len();
    if m == 0 {
        return vec![];
    }
    if m == 1 {
        return chains.into_iter().next().unwrap();
    }
    let mut heap: BinaryHeap<(u32, Reverse<usize>, Reverse<usize>)> = BinaryHeap::new();
    for a in 0..m {
        let ta = *chains[a].last().unwrap();
        for b in 0..m {
            if a != b {
                let hb = chains[b][0];
                let o = ov[ta * n + hb];
                if o > 0 {
                    heap.push((o, Reverse(a), Reverse(b)));
                }
            }
        }
    }
    let mut next = vec![usize::MAX; m];
    let mut prev = vec![usize::MAX; m];
    let mut head: Vec<usize> = (0..m).collect();
    let mut tail: Vec<usize> = (0..m).collect();
    let mut merges = 0usize;

    while let Some((_o, Reverse(a), Reverse(b))) = heap.pop() {
        if next[a] != usize::MAX || prev[b] != usize::MAX {
            continue;
        }
        let ha = head[a];
        if ha == b {
            continue;
        }
        let tb = tail[b];
        next[a] = b;
        prev[b] = a;
        tail[ha] = tb;
        head[tb] = ha;
        merges += 1;
        if merges == m - 1 {
            break;
        }
    }

    let mut order = Vec::with_capacity(n);
    for a in 0..m {
        if prev[a] == usize::MAX {
            let mut cur = a;
            while cur != usize::MAX {
                order.extend_from_slice(&chains[cur]);
                cur = next[cur];
            }
        }
    }
    order
}

/// M_0 Single-Cut Cycle Opening: strictly 1 cut (min-overlap edge) per cycle, then intact Greedy stitch.
pub fn m0_single_cut(req: &[Vec<u8>], ov: &[u32], assign: &[usize]) -> Vec<usize> {
    let n = req.len();
    let cycs = extract_cycles(assign);
    let chains: Vec<Vec<usize>> = cycs.iter().map(|c| open_cycle_min_ov(c, ov, n)).collect();
    stitch_chains_greedy(chains, ov, n)
}

/// Helper: computes cycle prefix weight and min-overlap (standalone open length = weight + min_ov).
fn cycle_open_stats(cyc: &[usize], req: &[Vec<u8>], ov: &[u32], n: usize) -> (i64, i64) {
    let k = cyc.len();
    let mut w = 0i64;
    let mut min_o = i64::MAX;
    for i in 0..k {
        let u = cyc[i];
        let v = cyc[(i + 1) % k];
        let o = ov[u * n + v] as i64;
        w += (req[u].len() as i64) - o;
        if o < min_o {
            min_o = o;
        }
    }
    (w, min_o)
}

/// Strategy A: Iterated Min-Cost 2-Cut Cycle Patching (splices cycles into edges of other cycles
/// until 1 Hamiltonian cycle remains, then cuts its globally best edge).
/// On U5(r) & U5_eq(r), this cuts the wrapper cycle twice (once to splice C_1, once to open)
/// and recovers exact 1.0000x OPT!
fn m0_iterated_patching(
    req: &[Vec<u8>],
    ov: &[u32],
    adj: &[Vec<(usize, u32)>],
    assign: &[usize],
    threshold_saving_only: bool,
) -> Vec<Vec<usize>> {
    let n = req.len();
    let mut cycs = extract_cycles(assign);
    if cycs.len() <= 1 {
        return cycs;
    }

    // Build reverse adjacency for fast sparse patching on large n
    let mut rev_adj: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
    for (u, edges) in adj.iter().enumerate() {
        for &(v, o) in edges {
            if u != v && o > 0 {
                rev_adj[v].push((u, o));
            }
        }
    }

    // Current cycle membership and next/prev pointers inside active cycles
    let mut succ = assign.to_vec();
    let mut pred = vec![0usize; n];
    for u in 0..n {
        pred[succ[u]] = u;
    }
    let mut cid = vec![0usize; n];
    let mut alive = vec![true; cycs.len()];
    let mut cyc_weight = vec![0i64; cycs.len()];
    let mut cyc_mino = vec![0i64; cycs.len()];
    let mut alive_count = cycs.len();

    for (c, cyc) in cycs.iter().enumerate() {
        for &u in cyc {
            cid[u] = c;
        }
        let (w, mo) = cycle_open_stats(cyc, req, ov, n);
        cyc_weight[c] = w;
        cyc_mino[c] = mo;
    }

    let exact_merged_min_o = |ca: usize,
                              cb: usize,
                              u: usize,
                              xm: usize,
                              ov_uv: i64,
                              ov_xmx: i64,
                              o_ux: i64,
                              o_xmv: i64,
                              cycs: &[Vec<usize>],
                              succ: &[usize],
                              cyc_mino: &[i64]|
     -> i64 {
        // Fast O(1) path when neither cut edge attained its cycle's minimum overlap.
        let mut m = o_ux.min(o_xmv);
        if ov_xmx != cyc_mino[ca] {
            m = m.min(cyc_mino[ca]);
        } else {
            for &w in &cycs[ca] {
                if w != xm {
                    m = m.min(ov[w * n + succ[w]] as i64);
                }
            }
        }
        if ov_uv != cyc_mino[cb] {
            m = m.min(cyc_mino[cb]);
        } else {
            for &w in &cycs[cb] {
                if w != u {
                    m = m.min(ov[w * n + succ[w]] as i64);
                }
            }
        }
        m
    };

    while alive_count > 1 {
        let mut best_score = i64::MAX; // minimize delta_patch (or exact net open delta if thresholded)
        let mut best_move: Option<(usize, usize)> = None; // (u in C_b, x in C_a) -> cut (u->v) and (x^- -> x), link u->x and x^- -> v

        if n <= 500 {
            // Exact all-pairs scan across distinct cycles
            for u in 0..n {
                let cb = cid[u];
                let v = succ[u];
                let ov_uv = ov[u * n + v] as i64;
                for x in 0..n {
                    let ca = cid[x];
                    if ca == cb {
                        continue;
                    }
                    let xm = pred[x];
                    let ov_xmx = ov[xm * n + x] as i64;
                    let o_ux = ov[u * n + x] as i64;
                    let o_xmv = ov[xm * n + v] as i64;
                    let delta_patch = (ov_uv + ov_xmx) - (o_ux + o_xmv);
                    let score = if threshold_saving_only {
                        // Exact net change in standalone open length:
                        // new_open = (w_a + w_b + delta_patch) + exact_new_min_o
                        // vs old_open = (w_a + min_o_a) + (w_b + min_o_b)
                        let lb_min_o = cyc_mino[ca].min(cyc_mino[cb]).min(o_ux).min(o_xmv);
                        if delta_patch + lb_min_o - cyc_mino[ca] - cyc_mino[cb] >= 0 {
                            continue;
                        }
                        let new_min_o = exact_merged_min_o(
                            ca, cb, u, xm, ov_uv, ov_xmx, o_ux, o_xmv, &cycs, &succ, &cyc_mino,
                        );
                        let net = delta_patch + new_min_o - cyc_mino[ca] - cyc_mino[cb];
                        if net >= 0 {
                            continue;
                        }
                        net
                    } else {
                        delta_patch
                    };
                    if score < best_score {
                        best_score = score;
                        best_move = Some((u, x));
                    }
                }
            }
        } else {
            // Sparse scan: check every nonzero crossing edge (u -> x) OR (xm -> v)
            for u in 0..n {
                let cb = cid[u];
                let v = succ[u];
                let ov_uv = ov[u * n + v] as i64;
                for &(x, o_ux_u32) in &adj[u] {
                    let ca = cid[x];
                    if ca == cb {
                        continue;
                    }
                    let xm = pred[x];
                    let ov_xmx = ov[xm * n + x] as i64;
                    let o_ux = o_ux_u32 as i64;
                    let o_xmv = ov[xm * n + v] as i64;
                    let delta_patch = (ov_uv + ov_xmx) - (o_ux + o_xmv);
                    let score = if threshold_saving_only {
                        let lb_min_o = cyc_mino[ca].min(cyc_mino[cb]).min(o_ux).min(o_xmv);
                        if delta_patch + lb_min_o - cyc_mino[ca] - cyc_mino[cb] >= 0 {
                            continue;
                        }
                        let new_min_o = exact_merged_min_o(
                            ca, cb, u, xm, ov_uv, ov_xmx, o_ux, o_xmv, &cycs, &succ, &cyc_mino,
                        );
                        let net = delta_patch + new_min_o - cyc_mino[ca] - cyc_mino[cb];
                        if net >= 0 {
                            continue;
                        }
                        net
                    } else {
                        delta_patch
                    };
                    if score < best_score {
                        best_score = score;
                        best_move = Some((u, x));
                    }
                }
                for &(xm, o_xmv_u32) in &rev_adj[v] {
                    let ca = cid[xm];
                    if ca == cb {
                        continue;
                    }
                    let x = succ[xm];
                    let ov_xmx = ov[xm * n + x] as i64;
                    let o_ux = ov[u * n + x] as i64;
                    let o_xmv = o_xmv_u32 as i64;
                    let delta_patch = (ov_uv + ov_xmx) - (o_ux + o_xmv);
                    let score = if threshold_saving_only {
                        let lb_min_o = cyc_mino[ca].min(cyc_mino[cb]).min(o_ux).min(o_xmv);
                        if delta_patch + lb_min_o - cyc_mino[ca] - cyc_mino[cb] >= 0 {
                            continue;
                        }
                        let new_min_o = exact_merged_min_o(
                            ca, cb, u, xm, ov_uv, ov_xmx, o_ux, o_xmv, &cycs, &succ, &cyc_mino,
                        );
                        let net = delta_patch + new_min_o - cyc_mino[ca] - cyc_mino[cb];
                        if net >= 0 {
                            continue;
                        }
                        net
                    } else {
                        delta_patch
                    };
                    if score < best_score {
                        best_score = score;
                        best_move = Some((u, x));
                    }
                }
            }
            // Fallback when not thresholded and no nonzero crossing edges exist: merge two cycles at min-ov edges
            if !threshold_saving_only && best_move.is_none() {
                let mut alive_ids = Vec::new();
                for (c, &is_a) in alive.iter().enumerate() {
                    if is_a {
                        alive_ids.push(c);
                        if alive_ids.len() == 2 {
                            break;
                        }
                    }
                }
                let cb = alive_ids[0];
                let ca = alive_ids[1];
                let pick_min_u = |cyc: &[usize]| -> usize {
                    *cyc.iter().min_by_key(|&&w| ov[w * n + succ[w]]).unwrap()
                };
                let u = pick_min_u(&cycs[cb]);
                let xm = pick_min_u(&cycs[ca]);
                best_move = Some((u, succ[xm]));
            }
        }

        let Some((u, x)) = best_move else {
            break;
        };
        let cb = cid[u];
        let ca = cid[x];
        let v = succ[u];
        let xm = pred[x];

        // Splice: u -> x and xm -> v
        succ[u] = x;
        pred[x] = u;
        succ[xm] = v;
        pred[v] = xm;

        // Rebuild merged cycle in slot `cb`, retire `ca`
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
        let (nw, nmo) = cycle_open_stats(&merged, req, ov, n);
        cycs[cb] = merged;
        cyc_weight[cb] = nw;
        cyc_mino[cb] = nmo;
        cycs[ca].clear();
        alive[ca] = false;
        alive_count -= 1;
    }

    cycs.into_iter().filter(|c| !c.is_empty()).collect()
}

/// Strategy B: T_pair / T_3chain / k-chain cycle-opening merger over a collection of cycles.
/// Links cycles C_a -> C_b across crossing edge (u in C_a, v in C_b) by cutting C_a after u
/// and C_b before v whenever net saving > 0, then Greedy-stitches any remaining chains.
fn t_chain_open_cycles(
    cycs: &[Vec<usize>],
    ov: &[u32],
    adj: &[Vec<(usize, u32)>],
    n: usize,
) -> Vec<usize> {
    let q = cycs.len();
    if q == 0 {
        return vec![];
    }
    if q == 1 {
        return open_cycle_min_ov(&cycs[0], ov, n);
    }

    let mut cid = vec![0usize; n];
    let mut succ = vec![0usize; n];
    let mut pred = vec![0usize; n];
    let mut min_o = vec![u32::MAX; q];

    for (c, cyc) in cycs.iter().enumerate() {
        let k = cyc.len();
        for i in 0..k {
            let u = cyc[i];
            let v = cyc[(i + 1) % k];
            cid[u] = c;
            succ[u] = v;
            pred[v] = u;
            let o = ov[u * n + v];
            if o < min_o[c] {
                min_o[c] = o;
            }
        }
    }

    // Score every crossing edge (u -> v) between distinct cycles (ca -> cb):
    // Opening ca after u incurs penalty (ov(u, succ[u]) - min_o[ca]).
    // Opening cb before v incurs penalty (ov(pred[v], v) - min_o[cb]).
    // Merging u -> v gains ov(u, v).
    // Net saving over standalone min-ov opening = ov(u, v) - pen_a - pen_b.
    // Note: once a cycle is cut at its exit u, its entry is fixed at succ[u]!
    // For a 2-chain (T_pair: ca -> cb), ca exits at u (entry succ[u]), cb enters at v (exit pred[v]).
    // For a 3-chain (T_3chain: ca -> cb -> cc), cb must enter at v and exit at pred[v] (no second cut of cb).
    // In greedy k-chain merging, once cycle c is linked, its open chain has a fixed head and tail.
    // Even better: maintain a heap of best (saving, ca, cb, u, v) for fresh cycles,
    // and dynamically chain endpoints!
    let mut heap: BinaryHeap<(i64, Reverse<usize>, Reverse<usize>, usize, usize)> = BinaryHeap::new();
    for u in 0..n {
        let ca = cid[u];
        let pen_a = (ov[u * n + succ[u]] - min_o[ca]) as i64;
        for &(v, o_uv) in &adj[u] {
            let cb = cid[v];
            if ca == cb {
                continue;
            }
            let pen_b = (ov[pred[v] * n + v] - min_o[cb]) as i64;
            let sav = (o_uv as i64) - pen_a - pen_b;
            if sav > 0 {
                heap.push((sav, Reverse(ca), Reverse(cb), u, v));
            }
        }
    }

    // Track for each cycle whether its cut has already been fixed (entry_vertex, exit_vertex)
    let mut fixed_cut: Vec<Option<(usize, usize)>> = vec![None; q];
    let mut c_next = vec![usize::MAX; q];
    let mut c_prev = vec![usize::MAX; q];
    let mut c_head: Vec<usize> = (0..q).collect();
    let mut c_tail: Vec<usize> = (0..q).collect();

    while let Some((_sav, Reverse(ca), Reverse(cb), u, v)) = heap.pop() {
        if c_next[ca] != usize::MAX || c_prev[cb] != usize::MAX {
            continue;
        }
        if c_head[ca] == cb {
            continue; // would close a cycle of cycles
        }
        // Compatibility check: if ca already has a fixed cut, its exit MUST be u!
        if let Some((_ent, ext)) = fixed_cut[ca] {
            if ext != u {
                continue;
            }
        }
        // If cb already has a fixed cut, its entry MUST be v!
        if let Some((ent, _ext)) = fixed_cut[cb] {
            if ent != v {
                continue;
            }
        }
        fixed_cut[ca] = Some((succ[u], u));
        fixed_cut[cb] = Some((v, pred[v]));
        let ha = c_head[ca];
        let tb = c_tail[cb];
        c_next[ca] = cb;
        c_prev[cb] = ca;
        c_tail[ha] = tb;
        c_head[tb] = ha;
    }

    // Materialize opened chains and stitch any remaining chains greedily
    let mut chains: Vec<Vec<usize>> = Vec::new();
    for c in 0..q {
        if c_prev[c] == usize::MAX {
            let mut chain = Vec::new();
            let mut cur = c;
            while cur != usize::MAX {
                if let Some((ent, _ext)) = fixed_cut[cur] {
                    let mut x = ent;
                    for _ in 0..cycs[cur].len() {
                        chain.push(x);
                        x = succ[x];
                    }
                } else {
                    chain.extend_from_slice(&open_cycle_min_ov(&cycs[cur], ov, n));
                }
                cur = c_next[cur];
            }
            chains.push(chain);
        }
    }
    stitch_chains_greedy(chains, ov, n)
}

/// M_0 Multi-Cut + T_pair / T_3chain Packer (NO local search).
/// Evaluates:
///   1. Full iterated 2-cut cycle patching -> optimal single-edge opening
///   2. Thresholded saving-only 2-cut patching -> T_pair / T_3chain opening + Greedy stitch
///   3. Direct T_pair / T_3chain opening on raw M_0 cycles + Greedy stitch
/// Returns the shortest superstring order among the three.
pub fn m0_multicut_pack(
    req: &[Vec<u8>],
    ov: &[u32],
    adj: &[Vec<(usize, u32)>],
    assign: &[usize],
) -> Vec<usize> {
    let n = req.len();
    if n <= 1 {
        return (0..n).collect();
    }

    // Candidate 1: Full iterated 2-cut cycle patching -> 1 Hamiltonian cycle -> optimal cut
    let patched_full = m0_iterated_patching(req, ov, adj, assign, false);
    let cand1 = open_cycle_min_ov(&patched_full[0], ov, n);
    let len1 = order_length(req, ov, &cand1);

    // Candidate 2: Thresholded saving-only 2-cut patching -> T_pair/T_3chain opening
    let patched_thr = m0_iterated_patching(req, ov, adj, assign, true);
    let cand2 = t_chain_open_cycles(&patched_thr, ov, adj, n);
    let len2 = order_length(req, ov, &cand2);

    // Candidate 3: Direct T_pair / T_3chain opening on raw M_0 cycles
    let raw_cycs = extract_cycles(assign);
    let cand3 = t_chain_open_cycles(&raw_cycs, ov, adj, n);
    let len3 = order_length(req, ov, &cand3);

    if len1 <= len2 && len1 <= len3 {
        cand1
    } else if len2 <= len3 {
        cand2
    } else {
        cand3
    }
}


/// Combined result of running `solve_m0_multicut` on a substring-free set `req`.
#[derive(Debug, Clone)]
pub struct MultiCutResult {
    pub superstring: Vec<u8>,
    pub m0_cost: i64,
    pub ap_open_lb: usize,
    pub raw_multicut_len: usize,
    pub final_len: usize,
}

/// Preprocesses `strings` to a substring-free set (`preprocess_linear`), then runs exact
/// all-pairs overlaps, dual-verified `AP_open` lower bound, exact Hungarian `M_0`,
/// `M_0` Multi-Cut (iterated 2-cut cycle patching + `T_pair`/`T_3chain`), and sparse
/// `Or-Opt(1..4) + orientation-preserving 3-opt` local search.
pub fn solve_m0_multicut(strings: &[Vec<u8>], max_ls_passes: usize) -> MultiCutResult {
    let req = crate::linear::preprocess_linear(strings);
    solve_m0_multicut_preprocessed(&req, max_ls_passes, None)
}

/// Same as `solve_m0_multicut`, but accepts an already substring-free slice `req` and an
/// optional upper bound `best_ub`. When `best_ub == Some(ub)` and `ap_open_lb >= ub`,
/// `ub` is already certified 0% optimal, so the second Hungarian `M_0` solve, multi-cut
/// patching, and local search are skipped (returning `final_len == usize::MAX` to indicate
/// the caller should keep its existing superstring).
pub fn solve_m0_multicut_preprocessed(
    req: &[Vec<u8>],
    max_ls_passes: usize,
    best_ub: Option<usize>,
) -> MultiCutResult {
    if req.is_empty() {
        return MultiCutResult {
            superstring: Vec::new(),
            m0_cost: 0,
            ap_open_lb: 0,
            raw_multicut_len: 0,
            final_len: 0,
        };
    }
    let (ov, adj) = crate::rauzy::all_pairs_overlaps(req);
    let ap_open_lb = solve_ap_open(req, &ov);
    if let Some(ub) = best_ub {
        if ap_open_lb >= ub {
            return MultiCutResult {
                superstring: Vec::new(),
                m0_cost: 0,
                ap_open_lb,
                raw_multicut_len: usize::MAX,
                final_len: usize::MAX,
            };
        }
    }
    let (assign, m0_cost) = solve_min_cycle_cover(req, &ov, true);
    let mc_ord = m0_multicut_pack(req, &ov, &adj, &assign);
    let raw_multicut_len = order_length(req, &ov, &mc_ord);
    let final_ord = if max_ls_passes > 0 && raw_multicut_len > ap_open_lb {
        local_search_order(req, &ov, &adj, &mc_ord, max_ls_passes)
    } else {
        mc_ord
    };
    let superstring = assemble_order(req, &ov, &final_ord);
    let final_len = superstring.len();
    MultiCutResult {
        superstring,
        m0_cost,
        ap_open_lb,
        raw_multicut_len,
        final_len,
    }
}
