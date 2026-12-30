//! Pure-Rust, zero-dependency exact integer ATSP Branch-and-Bound solver (Carpaneto-Toth 1980)
//! for Shortest Common Superstring.
//!
//! Uses exact `i64` Hungarian assignment (`O(n^3)` at root, `O(n^2)` incremental single-row
//! shortest augmenting path at each child node) and disjoint subtour branching. Every node's
//! lower bound is certified by exact integer dual potentials `u[i] + v[j] <= cost[i][j]`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

use crate::improve::merge_order;
use crate::linear::{preprocess_linear, verify_all_contained_linear};
use crate::strings::overlap;

const INF: i64 = 1i64 << 45;
const NONE: usize = usize::MAX;

#[derive(Debug, Clone)]
pub struct BnbResult {
    pub proven_optimal: bool,
    pub superstring: Option<Vec<u8>>,
    pub best_len: usize,
    pub root_lb: usize,
    pub final_lb: usize,
    pub nodes: usize,
    pub ms: f64,
}

/// Exact integer Hungarian algorithm on an N x N cost matrix (`INF` = forbidden).
/// Returns `Some((val, row_match, col_match, u, v))` or `None` if infeasible.
pub fn hungarian_full(cost: &[Vec<i64>]) -> Option<(i64, Vec<usize>, Vec<usize>, Vec<i64>, Vec<i64>)> {
    let n = cost.len();
    let mut u = vec![0i64; n + 1];
    let mut v = vec![0i64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![INF; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = INF;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let c = cost[i0 - 1][j - 1];
                    let cur = if c >= INF { INF } else { c - u[i0] - v[j] };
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
            if delta >= INF / 2 {
                return None;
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

    let mut row_match = vec![NONE; n];
    let mut col_match = vec![NONE; n];
    let mut total = 0i64;
    for j in 1..=n {
        let i = p[j] - 1;
        let c = cost[i][j - 1];
        if c >= INF {
            return None;
        }
        row_match[i] = j - 1;
        col_match[j - 1] = i;
        total += c;
    }
    let u0: Vec<i64> = u[1..=n].to_vec();
    let v0: Vec<i64> = v[1..=n].to_vec();
    Some((total, row_match, col_match, u0, v0))
}

/// Independent exact integer dual verifier: checks `u[i] + v[j] <= cost[i][j]` for all allowed
/// edges and `sum u + sum v == val`.
pub fn verify_ap_dual(cost: &[Vec<i64>], u: &[i64], v: &[i64], val: i64) -> Result<(), String> {
    let n = cost.len();
    for i in 0..n {
        for j in 0..n {
            if cost[i][j] < INF && u[i] + v[j] > cost[i][j] {
                return Err(format!(
                    "dual violated at ({},{}): {} + {} > {}",
                    i, j, u[i], v[j], cost[i][j]
                ));
            }
        }
    }
    let dobj: i64 = u.iter().sum::<i64>() + v.iter().sum::<i64>();
    if dobj != val {
        return Err(format!("dual objective {} != primal {}", dobj, val));
    }
    Ok(())
}

/// Exact O(n^2) incremental Hungarian augmentation for one unmatched row `start_row`,
/// preserving dual feasibility `u[i] + v[j] <= eff_cost(i, j)` for all allowed edges.
pub(crate) fn augment_one_row<F>(
    n: usize,
    start_row: usize,
    eff_cost: F,
    row_match: &mut [usize],
    col_match: &mut [usize],
    u: &mut [i64],
    v: &mut [i64],
) -> bool
where
    F: Fn(usize, usize) -> i64,
{
    let mut dist = vec![INF; n];
    let mut prev_col = vec![NONE; n];
    let mut prev_row = vec![NONE; n];
    let mut visited_col = vec![false; n];
    let mut visited_row = vec![false; n];

    visited_row[start_row] = true;
    for j in 0..n {
        let c = eff_cost(start_row, j);
        if c < INF {
            let rc = c - u[start_row] - v[j];
            dist[j] = rc;
            prev_row[j] = start_row;
        }
    }

    let sink_col;
    let sink_dist;

    loop {
        let mut best_j = NONE;
        let mut best_d = INF;
        for j in 0..n {
            if !visited_col[j] && dist[j] < best_d {
                best_d = dist[j];
                best_j = j;
            }
        }
        if best_j == NONE || best_d >= INF / 2 {
            return false;
        }
        visited_col[best_j] = true;
        if col_match[best_j] == NONE {
            sink_col = best_j;
            sink_dist = best_d;
            break;
        }
        let next_row = col_match[best_j];
        visited_row[next_row] = true;
        for j in 0..n {
            if !visited_col[j] {
                let c = eff_cost(next_row, j);
                if c < INF {
                    let nd = best_d + (c - u[next_row] - v[j]);
                    if nd < dist[j] {
                        dist[j] = nd;
                        prev_col[j] = best_j;
                        prev_row[j] = next_row;
                    }
                }
            }
        }
    }

    // Update exact integer dual potentials to keep reduced costs >= 0.
    for i in 0..n {
        if visited_row[i] {
            if i == start_row {
                u[i] += sink_dist;
            } else {
                let c = row_match[i];
                u[i] += sink_dist - dist[c];
            }
        }
    }
    for j in 0..n {
        if visited_col[j] && dist[j] < sink_dist {
            v[j] -= sink_dist - dist[j];
        }
    }

    // Augment matching along shortest path back to start_row.
    let mut cur_col = sink_col;
    loop {
        let r = prev_row[cur_col];
        let pc = prev_col[cur_col];
        row_match[r] = cur_col;
        col_match[cur_col] = r;
        if r == start_row {
            break;
        }
        cur_col = pc;
    }
    true
}

pub(crate) fn decompose_cycles(row_match: &[usize]) -> Vec<Vec<usize>> {
    let n = row_match.len();
    let mut vis = vec![false; n];
    let mut cycles = Vec::new();
    for start in 0..n {
        if !vis[start] {
            let mut cyc = Vec::new();
            let mut cur = start;
            while !vis[cur] {
                vis[cur] = true;
                cyc.push(cur);
                cur = row_match[cur];
            }
            cycles.push(cyc);
        }
    }
    cycles
}

#[derive(Clone)]
struct BnbNode {
    lb: i64,
    id: usize,
    row_match: Vec<usize>,
    col_match: Vec<usize>,
    u: Vec<i64>,
    v: Vec<i64>,
    /// forced_out[i] = j if edge (i, j) is fixed to 1, else NONE.
    forced_out: Vec<usize>,
    /// forced_in[j] = i if edge (i, j) is fixed to 1, else NONE.
    forced_in: Vec<usize>,
    /// Compact bitset / list of explicitly forbidden edges `(i, j)`.
    forbidden: Vec<(u16, u16)>,
}

impl PartialEq for BnbNode {
    fn eq(&self, other: &Self) -> bool {
        self.lb == other.lb && self.id == other.id
    }
}
impl Eq for BnbNode {}
impl PartialOrd for BnbNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for BnbNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by `lb`, tie-break deeper/newer id first (LIFO on ties helps find tours fast).
        other.lb.cmp(&self.lb).then_with(|| self.id.cmp(&other.id))
    }
}

/// Extract Hamiltonian tour order `[v_1, ..., v_n]` (1-indexed into `0..N`, skipping depot 0)
/// when `row_match` has exactly 1 cycle.
fn extract_tour_order(row_match: &[usize]) -> Option<Vec<usize>> {
    let n_all = row_match.len();
    let mut order = Vec::with_capacity(n_all - 1);
    let mut cur = row_match[0];
    let mut seen = vec![false; n_all];
    seen[0] = true;
    while cur != 0 {
        if seen[cur] {
            return None;
        }
        seen[cur] = true;
        order.push(cur);
        cur = row_match[cur];
    }
    if order.len() == n_all - 1 {
        Some(order)
    } else {
        None
    }
}

/// Exact integer Carpaneto-Toth ATSP Branch-and-Bound for SCS.
///
/// Preprocesses `strings` to a substring-free set internally (`preprocess_linear`), so duplicates,
/// empty strings, and contained substrings are handled soundly.
///
/// `initial_witness`, if provided, must be a valid common superstring of `strings` (verified in
/// `O(L + |T|)` time before its length is accepted as an upper bound).
///
/// Always returns a dual-verified lower bound `final_lb <= OPT` (exact integer dual feasibility
/// is checked unconditionally at the root and at every child node). When `proven_optimal` is true,
/// `best_len == final_lb == OPT` and `superstring` is verified to contain all input strings.
pub fn solve_exact_bnb(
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
        return BnbResult {
            proven_optimal: true,
            superstring: Some(req[0].clone()),
            best_len: req[0].len(),
            root_lb: req[0].len(),
            final_lb: req[0].len(),
            nodes: 1,
            ms: 0.0,
        };
    }

    let n_all = n + 1;
    assert!(n_all <= u16::MAX as usize, "solve_exact_bnb supports at most 65534 strings");
    let mut base_cost = vec![vec![INF; n_all]; n_all];
    for j in 1..n_all {
        base_cost[0][j] = 0;
    }
    for i in 1..n_all {
        base_cost[i][0] = req[i - 1].len() as i64;
    }
    for i in 1..n_all {
        let li = req[i - 1].len();
        for j in 1..n_all {
            if i != j {
                base_cost[i][j] = (li - overlap(&req[i - 1], &req[j - 1])) as i64;
            }
        }
    }

    let (root_val, root_rm, root_cm, root_u, root_v) =
        hungarian_full(&base_cost).expect("root assignment infeasible");
    assert!(
        verify_ap_dual(&base_cost, &root_u, &root_v, root_val).is_ok(),
        "root AP dual certificate failed"
    );

    let root_lb = root_val as usize;
    let (mut best_len, mut best_str) = if let Some(w) = initial_witness {
        assert!(
            verify_all_contained_linear(w, &req).is_ok(),
            "initial_witness does not contain all input strings"
        );
        (w.len(), Some(w.to_vec()))
    } else {
        (usize::MAX, None)
    };

    // Check if root AP is already a single Hamiltonian tour.
    if let Some(ord) = extract_tour_order(&root_rm) {
        let ordered: Vec<Vec<u8>> = ord.into_iter().map(|idx| req[idx - 1].clone()).collect();
        let cand = merge_order(&ordered);
        assert!(
            verify_all_contained_linear(&cand, &req).is_ok(),
            "root BnB tour missing input string"
        );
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
        assert_eq!(best_len, root_lb, "verified superstring shorter than root AP bound");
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
    heap.push(BnbNode {
        lb: root_val,
        id: 0,
        row_match: root_rm,
        col_match: root_cm,
        u: root_u,
        v: root_v,
        forced_out: vec![NONE; n_all],
        forced_in: vec![NONE; n_all],
        forbidden: Vec::new(),
    });

    let mut nodes_explored = 1usize;
    let mut exhausted = true;
    // Reusable dense forbidden lookup matrix per child (filled & cleared on demand).
    let mut forb_stamp = vec![0u32; n_all * n_all];
    let mut cur_stamp = 0u32;

    while let Some(node) = heap.pop() {
        if node.lb as usize >= best_len {
            // Since heap is ordered by smallest `lb`, all remaining nodes are also >= best_len!
            break;
        }
        if nodes_explored >= max_nodes || t0.elapsed().as_secs_f64() * 1000.0 >= time_limit_ms {
            heap.push(node);
            exhausted = false;
            break;
        }

        // Pick smallest subtour that has at least one unfixed edge.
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
            // Forced edges already closed a subtour -> infeasible.
            continue;
        }

        // Carpaneto-Toth disjoint branching: child t forces edges 0..t and forbids edge t.
        let mut cur_forced_out = node.forced_out.clone();
        let mut cur_forced_in = node.forced_in.clone();
        let mut cur_forbidden = node.forbidden.clone();

        for (t, &(forb_r, forb_c)) in best_cyc_edges.iter().enumerate() {
            if t > 0 {
                // Force previous edge (pf_r, pf_c).
                let (pf_r, pf_c) = best_cyc_edges[t - 1];
                if cur_forced_out[pf_r] != NONE || cur_forced_in[pf_c] != NONE {
                    break;
                }
                cur_forced_out[pf_r] = pf_c;
                cur_forced_in[pf_c] = pf_r;

                // Trace forced chain containing pf_r -> pf_c and forbid closing a proper subtour.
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
                    // Forced edges formed a cycle! Only feasible if it covers all N vertices.
                    if chain_len < n_all {
                        break;
                    }
                } else if chain_len + 1 < n_all {
                    // Forbid closing this proper chain into a subtour: (tail, head).
                    cur_forbidden.push((tail as u16, head as u16));
                }
            }

            // Child t forbids (forb_r, forb_c) plus all `cur_forbidden`, and enforces `cur_forced_*`.
            let mut ch_forb = cur_forbidden.clone();
            ch_forb.push((forb_r as u16, forb_c as u16));

            // Stamp forbidden matrix for O(1) lookup.
            cur_stamp = cur_stamp.wrapping_add(1);
            if cur_stamp == 0 {
                forb_stamp.fill(0);
                cur_stamp = 1;
            }
            for &(fi, fj) in &ch_forb {
                forb_stamp[fi as usize * n_all + fj as usize] = cur_stamp;
            }

            let eff_cost = |i: usize, j: usize| -> i64 {
                if cur_forced_out[i] != NONE && cur_forced_out[i] != j {
                    return INF;
                }
                if cur_forced_in[j] != NONE && cur_forced_in[j] != i {
                    return INF;
                }
                if forb_stamp[i * n_all + j] == cur_stamp {
                    return INF;
                }
                base_cost[i][j]
            };

            // Start from parent's exact matching & exact duals; unmatch any rows whose matched edge
            // is now forbidden (at least `forb_r`, plus any newly added chain-closing forbidden edge).
            let mut rm = node.row_match.clone();
            let mut cm = node.col_match.clone();
            let mut u = node.u.clone();
            let mut v = node.v.clone();
            let mut unmatched_rows = Vec::new();
            for i in 0..n_all {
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
                if !augment_one_row(n_all, ur, &eff_cost, &mut rm, &mut cm, &mut u, &mut v) {
                    feasible = false;
                    break;
                }
            }
            if !feasible {
                continue;
            }

            let mut ch_val = 0i64;
            let mut dual_sum = 0i64;
            for i in 0..n_all {
                ch_val += base_cost[i][rm[i]];
                dual_sum += u[i] + v[i];
                for j in 0..n_all {
                    let c = eff_cost(i, j);
                    if c < INF {
                        assert!(u[i] + v[j] <= c, "child AP dual infeasible at ({}, {})", i, j);
                    }
                }
            }
            assert_eq!(ch_val, dual_sum, "child AP primal != dual");

            if ch_val as usize >= best_len {
                continue;
            }

            if let Some(ord) = extract_tour_order(&rm) {
                let ordered: Vec<Vec<u8>> = ord.into_iter().map(|idx| req[idx - 1].clone()).collect();
                let cand = merge_order(&ordered);
                assert_eq!(cand.len(), ch_val as usize, "BnB tour length mismatch");
                assert!(
                    verify_all_contained_linear(&cand, &req).is_ok(),
                    "BnB tour missing input string"
                );
                if cand.len() < best_len {
                    best_len = cand.len();
                    best_str = Some(cand);
                }
            } else {
                heap.push(BnbNode {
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
