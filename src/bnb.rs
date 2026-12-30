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

/// Compact `N x N` bitset of forbidden directed edges `(i, j)`.
#[derive(Clone)]
pub(crate) struct ForbBitset {
    n: usize,
    words: Vec<u64>,
}

impl ForbBitset {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            n,
            words: vec![0u64; (n * n + 63) / 64],
        }
    }

    #[inline]
    pub(crate) fn get(&self, i: usize, j: usize) -> bool {
        let idx = i * self.n + j;
        (self.words[idx >> 6] >> (idx & 63)) & 1 != 0
    }

    #[inline]
    pub(crate) fn set(&mut self, i: usize, j: usize) -> bool {
        let idx = i * self.n + j;
        let mask = 1u64 << (idx & 63);
        let w = &mut self.words[idx >> 6];
        if (*w & mask) != 0 {
            false
        } else {
            *w |= mask;
            true
        }
    }
}

/// Snapshot of an exact integer Lagrangian Held-Karp subtour dual relaxation.
/// Every cut `(S, lam)` (`lam > 0`, `2 <= |S| <= n - 1`, `S` disjoint from `depots`)
/// adds `lam` to `cost[i][j]` for `i, j in S (i != j)` and `lam * (|S| - 1)` to `rhs_offset`.
/// `best_lb = val - best_rhs` is unconditionally verified via `verify_ap_dual`.
#[derive(Clone)]
pub(crate) struct HeldKarpDual {
    pub(crate) best_lb: i64,
    pub(crate) best_cost: Vec<Vec<i64>>,
    pub(crate) best_cuts: Vec<(Vec<u16>, i64)>,
    pub(crate) best_rhs: i64,
    pub(crate) best_rm: Vec<usize>,
    pub(crate) best_cm: Vec<usize>,
    pub(crate) best_u: Vec<i64>,
    pub(crate) best_v: Vec<i64>,
}

/// Rebuild `c'[i][j] = base[i][j] + sum_{k: i,j in S_k} lam_k` and `rhs_offset` from `cuts`,
/// masking out any arcs forbidden by `(forced_out, forced_in, forb)`.
pub(crate) fn build_cut_matrix(
    base_cost: &[Vec<i64>],
    cuts: &[(Vec<u16>, i64)],
    forced_out: Option<&[usize]>,
    forced_in: Option<&[usize]>,
    forb: Option<&ForbBitset>,
) -> (Vec<Vec<i64>>, i64) {
    let n = base_cost.len();
    let mut c = base_cost.to_vec();
    if let (Some(fo), Some(fi), Some(fb)) = (forced_out, forced_in, forb) {
        for i in 0..n {
            for j in 0..n {
                if (fo[i] != NONE && fo[i] != j)
                    || (fi[j] != NONE && fi[j] != i)
                    || fb.get(i, j)
                {
                    c[i][j] = INF;
                }
            }
        }
    }
    let mut rhs = 0i64;
    for (set, lam) in cuts {
        if *lam <= 0 || set.len() < 2 {
            continue;
        }
        for &ia in set {
            let i = ia as usize;
            for &jb in set {
                let j = jb as usize;
                if i != j && c[i][j] < INF {
                    c[i][j] += *lam;
                }
            }
        }
        rhs += *lam * ((set.len() - 1) as i64);
    }
    (c, rhs)
}

/// Exact integer Lagrangian Held-Karp subtour dual solver on an `n x n` cost matrix
/// (with optional `init_cuts`, `depots`, and early-stop `target_ub`).
/// Returns `None` only if the initial matrix is infeasible.
pub(crate) fn lagrangean_subtour_dual(
    base_cost: &[Vec<i64>],
    depots: &[usize],
    init_cuts: &[(Vec<u16>, i64)],
    max_iters: usize,
    target_ub: Option<i64>,
) -> Option<HeldKarpDual> {
    let n = base_cost.len();
    let (mut c, mut rhs_offset) = build_cut_matrix(base_cost, init_cuts, None, None, None);
    let mut cuts: Vec<(Vec<u16>, i64)> = init_cuts.to_vec();
    let mut in_s = vec![false; n];

    let mut best: Option<HeldKarpDual> = None;

    for iter in 0..=max_iters {
        let (val, rm, cm, u, v) = hungarian_full(&c)?;
        assert!(
            verify_ap_dual(&c, &u, &v, val).is_ok(),
            "Lagrangian subtour AP dual infeasible"
        );
        let cur_lb = val - rhs_offset;
        if best.as_ref().map_or(true, |b| cur_lb > b.best_lb) {
            best = Some(HeldKarpDual {
                best_lb: cur_lb,
                best_cost: c.clone(),
                best_cuts: cuts.clone(),
                best_rhs: rhs_offset,
                best_rm: rm.clone(),
                best_cm: cm.clone(),
                best_u: u.clone(),
                best_v: v.clone(),
            });
        }
        if let Some(ub) = target_ub {
            if cur_lb >= ub {
                break;
            }
        }
        if iter == max_iters {
            break;
        }

        let cycles = decompose_cycles(&rm);
        let mut any_raised = false;
        let mut next_u = u;
        let mut next_v = v;

        for cyc in &cycles {
            if cyc.len() < 2 || cyc.len() >= n || cyc.iter().any(|x| depots.contains(x)) {
                continue;
            }
            for &x in cyc {
                in_s[x] = true;
            }
            let mut lam_out = INF;
            let mut lam_in = INF;
            for &i in cyc {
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
            let (use_lo, use_li) = if lo > 0 { (lo, 0) } else { (0, li) };
            let lam = use_lo + use_li;
            if lam > 0 {
                for &i in cyc {
                    next_u[i] += use_lo;
                    next_v[i] += use_li;
                    for &j in cyc {
                        if i != j && c[i][j] < INF {
                            c[i][j] += lam;
                        }
                    }
                }
                rhs_offset += lam * ((cyc.len() - 1) as i64);
                let mut set_u16: Vec<u16> = cyc.iter().map(|&x| x as u16).collect();
                set_u16.sort_unstable();
                if let Some(pos) = cuts.iter().position(|(s, _)| *s == set_u16) {
                    cuts[pos].1 += lam;
                } else {
                    cuts.push((set_u16, lam));
                }
                any_raised = true;
            }
            for &x in cyc {
                in_s[x] = false;
            }
        }

        if !any_raised {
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
                let mut set_u16: Vec<u16> = cyc.iter().map(|&x| x as u16).collect();
                set_u16.sort_unstable();
                if let Some(pos) = cuts.iter().position(|(s, _)| *s == set_u16) {
                    cuts[pos].1 += 1;
                } else {
                    cuts.push((set_u16, 1));
                }
            } else {
                break;
            }
        }
    }

    best
}

/// Fast `O(n^2)` single-step exact dual lifting over vertex-disjoint non-depot subtours of `rm`
/// without re-solving Hungarian. Guaranteed sound (`val - rhs_offset + extra_lb <= OPT_subtree`).
pub(crate) fn one_step_subtour_lift<F>(
    n: usize,
    depots: &[usize],
    eff_cost: F,
    rm: &[usize],
    u: &[i64],
    v: &[i64],
) -> i64
where
    F: Fn(usize, usize) -> i64,
{
    let cycles = decompose_cycles(rm);
    if cycles.len() <= 1 {
        return 0;
    }
    let mut u_tmp = u.to_vec();
    let mut v_tmp = v.to_vec();
    let mut in_s = vec![false; n];
    let mut extra = 0i64;
    for cyc in &cycles {
        if cyc.len() < 2 || cyc.len() >= n || cyc.iter().any(|x| depots.contains(x)) {
            continue;
        }
        for &x in cyc {
            in_s[x] = true;
        }
        let mut lam_out = INF;
        let mut lam_in = INF;
        for &i in cyc {
            for j in 0..n {
                if !in_s[j] {
                    let cij = eff_cost(i, j);
                    if cij < INF {
                        let rc = cij - u_tmp[i] - v_tmp[j];
                        if rc < lam_out {
                            lam_out = rc;
                        }
                    }
                    let cji = eff_cost(j, i);
                    if cji < INF {
                        let rc = cji - u_tmp[j] - v_tmp[i];
                        if rc < lam_in {
                            lam_in = rc;
                        }
                    }
                }
            }
        }
        let lo = if lam_out > 0 && lam_out < INF / 4 { lam_out } else { 0 };
        let li = if lam_in > 0 && lam_in < INF / 4 { lam_in } else { 0 };
        if lo > 0 {
            for &i in cyc {
                u_tmp[i] += lo;
            }
            extra += lo;
        } else if li > 0 {
            for &j in cyc {
                v_tmp[j] += li;
            }
            extra += li;
        }
        for &x in cyc {
            in_s[x] = false;
        }
    }
    extra
}

/// Select the best unfixed subtour to branch on: prefers subtours with the fewest
/// zero-reduced-cost escape arcs, breaking ties by smallest unfixed edge count.
pub(crate) fn pick_branch_subtour<F>(
    n: usize,
    eff_cost: F,
    rm: &[usize],
    u: &[i64],
    v: &[i64],
    forced_out: &[usize],
) -> Vec<(usize, usize)>
where
    F: Fn(usize, usize) -> i64,
{
    let cycles = decompose_cycles(rm);
    let mut in_s = vec![false; n];
    let mut best_edges: Vec<(usize, usize)> = Vec::new();
    let mut best_key = (usize::MAX, usize::MAX);

    for cyc in &cycles {
        let unfixed: Vec<(usize, usize)> = cyc
            .iter()
            .map(|&r| (r, rm[r]))
            .filter(|&(r, _)| forced_out[r] == NONE)
            .collect();
        if unfixed.is_empty() {
            continue;
        }
        for &x in cyc {
            in_s[x] = true;
        }
        let mut zero_esc = 0usize;
        for &i in cyc {
            for j in 0..n {
                if !in_s[j] {
                    let c = eff_cost(i, j);
                    if c < INF && c == u[i] + v[j] {
                        zero_esc += 1;
                    }
                }
            }
        }
        for &x in cyc {
            in_s[x] = false;
        }
        // Prefer small unfixed subtours (<= 4) with very few zero-rc escapes, then smallest unfixed.
        let key = (unfixed.len().min(5), zero_esc, unfixed.len());
        let best_k3 = (best_key.0.min(5), best_key.1, best_key.0);
        if best_edges.is_empty() || key < best_k3 {
            best_key = (unfixed.len(), zero_esc);
            best_edges = unfixed;
        }
    }
    best_edges
}

/// Apply exact reduced-cost arc fixing: any arc `(i, j)` with
/// `(eff_cost(i, j) - u[i] - v[j]) + node_lb >= target_ub` cannot appear in any tour
/// of base cost `< target_ub`, so it is permanently forbidden in this subtree.
/// If `mirror_half` is `Some(half_n)`, also forbids the RC mirror `(flip(j), flip(i))`.
pub(crate) fn apply_rc_fixing(
    n: usize,
    c_mat: &[Vec<i64>],
    u: &[i64],
    v: &[i64],
    node_lb: i64,
    target_ub: i64,
    forced_out: &[usize],
    forced_in: &[usize],
    forb: &mut ForbBitset,
    mirror_half: Option<usize>,
) -> bool {
    if node_lb >= target_ub {
        return false;
    }
    let gap = target_ub - 1 - node_lb;
    for i in 0..n {
        for j in 0..n {
            if c_mat[i][j] >= INF || forb.get(i, j) {
                continue;
            }
            if forced_out[i] != NONE && forced_out[i] != j {
                continue;
            }
            if forced_in[j] != NONE && forced_in[j] != i {
                continue;
            }
            let rc = c_mat[i][j] - u[i] - v[j];
            if rc > gap {
                if forced_out[i] == j || forced_in[j] == i {
                    return false;
                }
                forb.set(i, j);
                if let Some(hn) = mirror_half {
                    let mi = (j + hn) % n;
                    let mj = (i + hn) % n;
                    if forced_out[mi] == mj || forced_in[mj] == mi {
                        return false;
                    }
                    forb.set(mi, mj);
                }
            }
        }
    }
    true
}

/// Exact fixed-point constraint propagation for Hamiltonian-cycle BnB:
/// - Forces any row/col with only 1 allowed edge (returns `false` if 0 allowed).
/// - Enforces mirror symmetry `(u,v) <-> (flip(v), flip(u))` when `mirror_half = Some(half_n)`.
/// - Eliminates premature subtours (`chain_len < n`) by forbidding `(tail, head)`.
/// - For DNA-RC (`mirror_half = Some(half_n)`): enforces `<= 2` flip-edges `(x, flip(x))`,
///   forbids all remaining flip-edges once 2 are forced, and rejects/prevents forced non-flip
///   chains containing both `x` and `flip(x)`.
pub(crate) fn propagate_constraints(
    n: usize,
    base_cost: &[Vec<i64>],
    forced_out: &mut [usize],
    forced_in: &mut [usize],
    forb: &mut ForbBitset,
    mirror_half: Option<usize>,
) -> bool {
    let force_edge = |a: usize,
                      b: usize,
                      fo: &mut [usize],
                      fi: &mut [usize],
                      fb: &mut ForbBitset|
     -> Option<bool> {
        if base_cost[a][b] >= INF || fb.get(a, b) {
            return None;
        }
        if fo[a] != NONE {
            return if fo[a] == b { Some(false) } else { None };
        }
        if fi[b] != NONE {
            return if fi[b] == a { Some(false) } else { None };
        }
        fo[a] = b;
        fi[b] = a;
        Some(true)
    };

    let mut changed = true;
    while changed {
        changed = false;

        // 1. Check forced chains for premature subtours and forbid closing edges (tail, head).
        let mut vis_chain = vec![false; n];
        for start in 0..n {
            if forced_out[start] == NONE || vis_chain[start] {
                continue;
            }
            let mut head = start;
            let mut steps = 0usize;
            while forced_in[head] != NONE && steps <= n {
                head = forced_in[head];
                steps += 1;
                if head == start {
                    break;
                }
            }
            let mut cur = head;
            let mut len = 1usize;
            vis_chain[cur] = true;
            while forced_out[cur] != NONE {
                let nxt = forced_out[cur];
                if nxt == head {
                    // Closed cycle of `len` vertices.
                    if len < n {
                        return false;
                    }
                    break;
                }
                if vis_chain[nxt] {
                    return false;
                }
                vis_chain[nxt] = true;
                cur = nxt;
                len += 1;
            }
            if forced_out[cur] == NONE && len + 1 < n {
                if forb.set(cur, head) {
                    changed = true;
                }
                if let Some(hn) = mirror_half {
                    let mi = (head + hn) % n;
                    let mj = (cur + hn) % n;
                    if forb.set(mi, mj) {
                        changed = true;
                    }
                }
            }
        }

        // 2. DNA-RC specific exact invariants: mirror sync, <= 2 flip-edges, no non-flip pair conflict.
        if let Some(hn) = mirror_half {
            let mut flip_count = 0usize;
            for i in 0..n {
                let j = forced_out[i];
                if j != NONE {
                    let mi = (j + hn) % n;
                    let mj = (i + hn) % n;
                    match force_edge(mi, mj, forced_out, forced_in, forb) {
                        None => return false,
                        Some(true) => changed = true,
                        Some(false) => {}
                    }
                    if j == (i + hn) % n {
                        flip_count += 1;
                    }
                }
            }
            if flip_count > 2 {
                return false;
            }
            if flip_count == 2 {
                for i in 0..n {
                    let fi = (i + hn) % n;
                    if forced_out[i] != fi && forb.set(i, fi) {
                        changed = true;
                    }
                }
            }
            // Check maximal forced non-flip chains for {x, flip(x)} conflict and forbid direct extension.
            let mut in_pair = vec![false; hn];
            let mut chain_nodes = Vec::new();
            for start in 0..n {
                // Chain head: no forced non-flip incoming edge.
                let has_nonflip_in =
                    forced_in[start] != NONE && forced_in[start] != (start + hn) % n;
                if has_nonflip_in {
                    continue;
                }
                let has_nonflip_out =
                    forced_out[start] != NONE && forced_out[start] != (start + hn) % n;
                if !has_nonflip_out {
                    continue;
                }
                chain_nodes.clear();
                let mut cur = start;
                loop {
                    let p = cur % hn;
                    if in_pair[p] {
                        for &x in &chain_nodes {
                            in_pair[x % hn] = false;
                        }
                        return false;
                    }
                    in_pair[p] = true;
                    chain_nodes.push(cur);
                    let nxt = forced_out[cur];
                    if nxt == NONE || nxt == (cur + hn) % n {
                        break;
                    }
                    cur = nxt;
                }
                let tail = cur;
                for &x in &chain_nodes {
                    if x != tail {
                        let fx = (x + hn) % n;
                        if forb.set(tail, fx) {
                            changed = true;
                        }
                        let mi = (fx + hn) % n;
                        let mj = (tail + hn) % n;
                        if forb.set(mi, mj) {
                            changed = true;
                        }
                    }
                    in_pair[x % hn] = false;
                }
            }
        }

        // 3. Degree-1 row propagation.
        for i in 0..n {
            if forced_out[i] != NONE {
                let j = forced_out[i];
                if base_cost[i][j] >= INF || forb.get(i, j) {
                    return false;
                }
                continue;
            }
            let mut only_j = NONE;
            let mut cnt = 0usize;
            for j in 0..n {
                if base_cost[i][j] < INF
                    && !forb.get(i, j)
                    && (forced_in[j] == NONE || forced_in[j] == i)
                {
                    only_j = j;
                    cnt += 1;
                    if cnt >= 2 {
                        break;
                    }
                }
            }
            if cnt == 0 {
                return false;
            }
            if cnt == 1 {
                match force_edge(i, only_j, forced_out, forced_in, forb) {
                    None => return false,
                    Some(true) => changed = true,
                    Some(false) => {}
                }
                if let Some(hn) = mirror_half {
                    let mi = (only_j + hn) % n;
                    let mj = (i + hn) % n;
                    match force_edge(mi, mj, forced_out, forced_in, forb) {
                        None => return false,
                        Some(true) => changed = true,
                        Some(false) => {}
                    }
                }
            }
        }

        // 4. Degree-1 column propagation.
        for j in 0..n {
            if forced_in[j] != NONE {
                let i = forced_in[j];
                if base_cost[i][j] >= INF || forb.get(i, j) {
                    return false;
                }
                continue;
            }
            let mut only_i = NONE;
            let mut cnt = 0usize;
            for i in 0..n {
                if base_cost[i][j] < INF
                    && !forb.get(i, j)
                    && (forced_out[i] == NONE || forced_out[i] == j)
                {
                    only_i = i;
                    cnt += 1;
                    if cnt >= 2 {
                        break;
                    }
                }
            }
            if cnt == 0 {
                return false;
            }
            if cnt == 1 {
                match force_edge(only_i, j, forced_out, forced_in, forb) {
                    None => return false,
                    Some(true) => changed = true,
                    Some(false) => {}
                }
                if let Some(hn) = mirror_half {
                    let mi = (j + hn) % n;
                    let mj = (only_i + hn) % n;
                    match force_edge(mi, mj, forced_out, forced_in, forb) {
                        None => return false,
                        Some(true) => changed = true,
                        Some(false) => {}
                    }
                }
            }
        }
    }

    true
}

/// Drop Held-Karp cuts that have positive slack on the valid tour `rm` (`hits < |S| - 1`).
/// Returns `true` if at least one cut was dropped.
pub(crate) fn drop_slack_cuts(rm: &[usize], cuts: &mut Vec<(Vec<u16>, i64)>, n: usize) -> bool {
    let mut in_s = vec![false; n];
    let orig_len = cuts.len();
    cuts.retain(|(set, lam)| {
        if *lam <= 0 || set.len() < 2 {
            return false;
        }
        for &x in set {
            in_s[x as usize] = true;
        }
        let mut hits = 0usize;
        for &x in set {
            let nxt = rm[x as usize];
            if in_s[nxt] {
                hits += 1;
            }
        }
        for &x in set {
            in_s[x as usize] = false;
        }
        hits >= set.len() - 1
    });
    cuts.len() < orig_len
}

#[derive(Clone)]
struct BnbNode {
    lb: i64,
    cycles_cnt: usize,
    id: usize,
    row_match: Vec<usize>,
    col_match: Vec<usize>,
    u: Vec<i64>,
    v: Vec<i64>,
    forced_out: Vec<usize>,
    forced_in: Vec<usize>,
    forb: ForbBitset,
}

impl PartialEq for BnbNode {
    fn eq(&self, other: &Self) -> bool {
        self.lb == other.lb && self.cycles_cnt == other.cycles_cnt && self.id == other.id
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
        // Min-heap by `lb`, then fewest cycles, then deepest/newest id (finds OPT fast).
        other
            .lb
            .cmp(&self.lb)
            .then_with(|| other.cycles_cnt.cmp(&self.cycles_cnt))
            .then_with(|| self.id.cmp(&other.id))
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

/// Exact integer Held-Karp Lagrangian Branch-and-Bound (`HK-BnB`) for Open SCS.
///
/// Preprocesses `strings` to a substring-free set internally (`preprocess_linear`), derives
/// exact Held-Karp subtour cuts on the depot-free overlap matrix (transferred cleanly to the
/// 1-depot Open SCS matrix so `0` is never in any cut), applies exact reduced-cost arc fixing,
/// degree-1 constraint propagation, and exact cut-slack resolution.
///
/// Always returns a dual-verified lower bound `final_lb <= OPT` in exact `i64` arithmetic.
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

    let (mut best_len, mut best_str) = if let Some(w) = initial_witness {
        assert!(
            verify_all_contained_linear(w, &req).is_ok(),
            "initial_witness does not contain all input strings"
        );
        (w.len(), Some(w.to_vec()))
    } else {
        (usize::MAX, None)
    };

    // Derive exact Held-Karp subtour cuts on the depot-free n x n matrix (eliminating depot-slack
    // degeneracy), then lift those cuts (+1 index shift, so depot 0 is never in any cut) onto
    // the 1-depot Open SCS matrix.
    let mut root_cuts: Vec<(Vec<u16>, i64)> = Vec::new();
    let (plain_val, _, _, plain_u, plain_v) =
        hungarian_full(&base_cost).expect("root assignment infeasible");
    assert!(verify_ap_dual(&base_cost, &plain_u, &plain_v, plain_val).is_ok());

    if n >= 3 && n <= 150 && (best_len == usize::MAX || (plain_val as usize) < best_len) {
        let mut cyc_sub = vec![vec![INF; n]; n];
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    cyc_sub[i][j] = base_cost[i + 1][j + 1];
                }
            }
        }
        if let Some(hk_sub) = lagrangean_subtour_dual(&cyc_sub, &[], &[], 40, None) {
            let shifted_cuts: Vec<(Vec<u16>, i64)> = hk_sub
                .best_cuts
                .into_iter()
                .map(|(s, lam)| (s.into_iter().map(|x| x + 1).collect(), lam))
                .collect();
            let (c_try, rhs_try) = build_cut_matrix(&base_cost, &shifted_cuts, None, None, None);
            if let Some((v_try, _, _, u_try, vv_try)) = hungarian_full(&c_try) {
                assert!(verify_ap_dual(&c_try, &u_try, &vv_try, v_try).is_ok());
                if v_try - rhs_try > plain_val {
                    root_cuts = shifted_cuts;
                }
            }
        }
    }

    let (root_cost, root_rhs) = build_cut_matrix(&base_cost, &root_cuts, None, None, None);
    let (root_val, mut root_rm, mut root_cm, mut root_u, mut root_v) =
        hungarian_full(&root_cost).expect("root HK assignment infeasible");
    assert!(
        verify_ap_dual(&root_cost, &root_u, &root_v, root_val).is_ok(),
        "root HK AP dual certificate failed"
    );
    let mut root_lb_i64 = root_val - root_rhs;
    let root_lb = root_lb_i64.max(0) as usize;

    // Check if root AP is already a valid tour.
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
        if best_len <= root_lb {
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
    }

    if best_len <= root_lb {
        assert_eq!(best_len, root_lb, "verified superstring shorter than root HK bound");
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

    let mut root_fo = vec![NONE; n_all];
    let mut root_fi = vec![NONE; n_all];
    let mut root_forb = ForbBitset::new(n_all);
    if best_len < usize::MAX {
        if !apply_rc_fixing(
            n_all,
            &root_cost,
            &root_u,
            &root_v,
            root_lb_i64,
            best_len as i64,
            &root_fo,
            &root_fi,
            &mut root_forb,
            None,
        ) || !propagate_constraints(
            n_all,
            &base_cost,
            &mut root_fo,
            &mut root_fi,
            &mut root_forb,
            None,
        ) {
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
        // Resync root matching if propagation forced/forbade any matched edge.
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
        for i in 0..n_all {
            let j = root_rm[i];
            if eff_root(i, j) >= INF {
                root_rm[i] = NONE;
                root_cm[j] = NONE;
                unm.push(i);
            }
        }
        for ur in unm {
            if !augment_one_row(n_all, ur, &eff_root, &mut root_rm, &mut root_cm, &mut root_u, &mut root_v) {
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
        let rv: i64 = (0..n_all).map(|i| root_cost[i][root_rm[i]]).sum();
        let dv: i64 = root_u.iter().sum::<i64>() + root_v.iter().sum::<i64>();
        assert_eq!(rv, dv, "root resync dual mismatch");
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
    heap.push(BnbNode {
        lb: root_lb_i64,
        cycles_cnt: init_cycles,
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

        // Handle cut-slack if `node.row_match` is a valid tour with `node.lb < best_len`.
        let mut branch_rm = node.row_match.clone();
        let mut branch_u = node.u.clone();
        let mut branch_v = node.v.clone();
        let mut branch_cost_ref = &root_cost;
        let mut local_cost_owned: Option<Vec<Vec<i64>>> = None;

        if let Some(ord) = extract_tour_order(&branch_rm) {
            let ordered: Vec<Vec<u8>> = ord.into_iter().map(|idx| req[idx - 1].clone()).collect();
            let cand = merge_order(&ordered);
            assert!(verify_all_contained_linear(&cand, &req).is_ok());
            if cand.len() < best_len {
                best_len = cand.len();
                best_str = Some(cand);
            }
            if node.lb as usize >= best_len {
                continue;
            }
            // Drop cuts with slack on this tour until fathomed or a subtour appears.
            let mut loc_cuts = root_cuts.clone();
            let mut fathomed = false;
            loop {
                if !drop_slack_cuts(&branch_rm, &mut loc_cuts, n_all) {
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
                if let Some(ord2) = extract_tour_order(&branch_rm) {
                    let ordered2: Vec<Vec<u8>> =
                        ord2.into_iter().map(|idx| req[idx - 1].clone()).collect();
                    let cand2 = merge_order(&ordered2);
                    assert!(verify_all_contained_linear(&cand2, &req).is_ok());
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
            if let Some(ref c_loc) = local_cost_owned {
                branch_cost_ref = c_loc;
            }
        }

        let eff_for_pick = |i: usize, j: usize| -> i64 {
            if (node.forced_out[i] != NONE && node.forced_out[i] != j)
                || (node.forced_in[j] != NONE && node.forced_in[j] != i)
                || node.forb.get(i, j)
            {
                INF
            } else {
                branch_cost_ref[i][j]
            }
        };
        let best_cyc_edges = pick_branch_subtour(
            n_all,
            eff_for_pick,
            &branch_rm,
            &branch_u,
            &branch_v,
            &node.forced_out,
        );
        if best_cyc_edges.is_empty() {
            continue;
        }

        let mut cur_forced_out = node.forced_out.clone();
        let mut cur_forced_in = node.forced_in.clone();
        let mut cur_forb = node.forb.clone();

        for (t, &(forb_r, forb_c)) in best_cyc_edges.iter().enumerate() {
            if t > 0 {
                let (pf_r, pf_c) = best_cyc_edges[t - 1];
                if cur_forced_out[pf_r] != NONE || cur_forced_in[pf_c] != NONE || cur_forb.get(pf_r, pf_c) {
                    break;
                }
                cur_forced_out[pf_r] = pf_c;
                cur_forced_in[pf_c] = pf_r;
                if !propagate_constraints(
                    n_all,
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
            if !propagate_constraints(n_all, &base_cost, &mut ch_fo, &mut ch_fi, &mut ch_forb, None) {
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
                ch_val += root_cost[i][rm[i]];
                dual_sum += u[i] + v[i];
                for j in 0..n_all {
                    let c = eff_cost(i, j);
                    if c < INF {
                        assert!(u[i] + v[j] <= c, "child AP dual infeasible at ({}, {})", i, j);
                    }
                }
            }
            assert_eq!(ch_val, dual_sum, "child AP primal != dual");

            let extra = one_step_subtour_lift(n_all, &[0], &eff_cost, &rm, &u, &v);
            let ch_lb = (ch_val - root_rhs + extra).max(node.lb);
            if ch_lb as usize >= best_len {
                continue;
            }

            if let Some(ord) = extract_tour_order(&rm) {
                let ordered: Vec<Vec<u8>> = ord.into_iter().map(|idx| req[idx - 1].clone()).collect();
                let cand = merge_order(&ordered);
                assert!(
                    verify_all_contained_linear(&cand, &req).is_ok(),
                    "BnB tour missing input string"
                );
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
                    n_all,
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
            heap.push(BnbNode {
                lb: ch_lb,
                cycles_cnt: cyc_cnt,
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
