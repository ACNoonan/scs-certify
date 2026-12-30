//! The classical maximum-overlap Greedy algorithm, and a tie-breaking rule that
//! follows the adversarial execution of Chukhin et al. (arXiv:2609.01365), Theorem 4.1.

use std::collections::HashMap;

use crate::instances::counterexample_instance;
use crate::strings::{contains_subslice, overlap, preprocess};

pub fn solve_greedy(strings: &[Vec<u8>], mode: u8) -> Vec<u8> {
    // mode 0 = lex tie-break; mode 1 = adversarial max-merged-len tie-break
    let mut cur = preprocess(strings);
    if cur.is_empty() {
        return Vec::new();
    }
    while cur.len() > 1 {
        let n = cur.len();
        let mut best_ov = 0usize;
        let mut has_any = false;
        let mut best_i = 0;
        let mut best_j = 1;
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let ov = overlap(&cur[i], &cur[j]);
                if !has_any || ov > best_ov {
                    has_any = true;
                    best_ov = ov;
                    best_i = i;
                    best_j = j;
                } else if ov == best_ov && mode == 1 {
                    let s_new = (cur[i].len() + cur[j].len(), &cur[i], &cur[j]);
                    let s_old = (cur[best_i].len() + cur[best_j].len(), &cur[best_i], &cur[best_j]);
                    if s_new > s_old {
                        best_i = i;
                        best_j = j;
                    }
                }
            }
        }
        let mut merged = cur[best_i].clone();
        merged.extend_from_slice(&cur[best_j][best_ov..]);
        let mut nxt: Vec<Vec<u8>> = cur
            .into_iter()
            .enumerate()
            .filter(|&(k, _)| k != best_i && k != best_j)
            .map(|(_, s)| s)
            .collect();
        if !nxt.iter().any(|s| contains_subslice(s, &merged)) {
            nxt.retain(|s| !contains_subslice(&merged, s));
            nxt.push(merged);
        }
        if mode == 0 {
            nxt.sort();
        }
        cur = nxt;
    }
    cur.pop().unwrap()
}

/// Fast O(n^2)-selection Greedy with cached overlaps and per-row argmax.
/// Matches `solve_greedy(strings, 0)` (lex tie-breaking) byte-for-byte.
pub fn solve_greedy_fast(strings: &[Vec<u8>]) -> Vec<u8> {
    let mut cur = preprocess(strings);
    if cur.is_empty() {
        return Vec::new();
    }
    if cur.len() == 1 {
        return cur.pop().unwrap();
    }
    cur.sort();
    let n0 = cur.len();
    let mut active = vec![true; n0];
    let mut alive = n0;
    let mut ov: Vec<Vec<usize>> = vec![vec![0; n0]; n0];
    let mut row_best_ov = vec![0usize; n0];
    let mut row_best_j = vec![0usize; n0];

    let recompute_row_best = |i: usize,
                              cur: &[Vec<u8>],
                              active: &[bool],
                              ov: &[Vec<usize>]|
     -> (usize, usize) {
        let mut bo = 0usize;
        let mut bj = usize::MAX;
        for j in 0..cur.len() {
            if !active[j] || i == j {
                continue;
            }
            let o = ov[i][j];
            if bj == usize::MAX || o > bo || (o == bo && cur[j] < cur[bj]) {
                bo = o;
                bj = j;
            }
        }
        (bo, bj)
    };

    for i in 0..n0 {
        for j in 0..n0 {
            if i != j {
                ov[i][j] = overlap(&cur[i], &cur[j]);
            }
        }
        let (bo, bj) = recompute_row_best(i, &cur, &active, &ov);
        row_best_ov[i] = bo;
        row_best_j[i] = bj;
    }

    while alive > 1 {
        let mut best_ov = 0usize;
        let mut best_i = usize::MAX;
        let mut best_j = usize::MAX;
        for i in 0..cur.len() {
            if !active[i] {
                continue;
            }
            let o = row_best_ov[i];
            let j = row_best_j[i];
            if best_i == usize::MAX
                || o > best_ov
                || (o == best_ov
                    && (cur[i] < cur[best_i] || (cur[i] == cur[best_i] && cur[j] < cur[best_j])))
            {
                best_ov = o;
                best_i = i;
                best_j = j;
            }
        }
        // When best_ov == 0, no active pair has any overlap, so no remaining string can span a
        // merge seam or gain new overlaps; concatenating remaining strings in lex order is exact.
        if best_ov == 0 {
            let mut rem: Vec<usize> = (0..cur.len()).filter(|&k| active[k]).collect();
            rem.sort_by(|&a, &b| cur[a].cmp(&cur[b]));
            let total: usize = rem.iter().map(|&k| cur[k].len()).sum();
            let mut out = Vec::with_capacity(total);
            for k in rem {
                out.extend_from_slice(&cur[k]);
            }
            return out;
        }
        let split_pos = cur[best_i].len();
        let mut merged = cur[best_i].clone();
        merged.extend_from_slice(&cur[best_j][best_ov..]);
        active[best_i] = false;
        active[best_j] = false;
        alive -= 2;

        let mut absorbed = false;
        let mut removed = vec![best_i, best_j];
        for k in 0..cur.len() {
            if !active[k] {
                continue;
            }
            if cur[k].len() >= merged.len() && contains_subslice(&cur[k], &merged) {
                absorbed = true;
                break;
            }
        }
        if !absorbed {
            // Any newly absorbed cur[k] must cross the join seam [split_pos - best_ov .. split_pos].
            for k in 0..cur.len() {
                if !active[k] || cur[k].len() > merged.len() {
                    continue;
                }
                let lk = cur[k].len();
                let lo = split_pos.saturating_sub(lk);
                let hi = (split_pos + lk).min(merged.len());
                if contains_subslice(&merged[lo..hi], &cur[k]) {
                    active[k] = false;
                    alive -= 1;
                    removed.push(k);
                }
            }
            cur[best_i] = merged;
            active[best_i] = true;
            alive += 1;
            for k in 0..cur.len() {
                if !active[k] || k == best_i {
                    continue;
                }
                ov[best_i][k] = overlap(&cur[best_i], &cur[k]);
                ov[k][best_i] = overlap(&cur[k], &cur[best_i]);
            }
            let (bo, bj) = recompute_row_best(best_i, &cur, &active, &ov);
            row_best_ov[best_i] = bo;
            row_best_j[best_i] = bj;
        }

        for k in 0..cur.len() {
            if !active[k] || (!absorbed && k == best_i) {
                continue;
            }
            let old_j = row_best_j[k];
            if !active[old_j] || removed.contains(&old_j) {
                let (bo, bj) = recompute_row_best(k, &cur, &active, &ov);
                row_best_ov[k] = bo;
                row_best_j[k] = bj;
            } else if !absorbed {
                let o = ov[k][best_i];
                if o > row_best_ov[k]
                    || (o == row_best_ov[k] && cur[best_i] < cur[row_best_j[k]])
                {
                    row_best_ov[k] = o;
                    row_best_j[k] = best_i;
                }
            }
        }
    }

    let last = active.iter().position(|&a| a).unwrap();
    cur[last].clone()
}

/// A valid Greedy execution on `counterexample_instance(r, p_param)`: every step merges a
/// pair of true maximum overlap among all pairs, and ties are broken toward the chain
/// `T_i = <X_i, Y_i, U_i, V_i, Z_i>` used in the proof of Theorem 4.1.
pub fn greedy_adversarial_ties(strings: &[Vec<u8>], r: usize, p_param: usize) -> Vec<u8> {
    let mut cur = preprocess(strings);
    // Tag each string with its initial block (0..r) and role (0=X,1=Y,2=U,3=V,4=Z)
    let (raw_s, _, _) = counterexample_instance(r, p_param);
    let mut role_map: HashMap<Vec<u8>, (usize, usize)> = HashMap::new();
    for (idx, s) in raw_s.into_iter().enumerate() {
        role_map.insert(s, (idx / 5, idx % 5));
    }
    // Track (first_block, first_role, last_block, last_role) for each active string
    let mut meta: Vec<(usize, usize, usize, usize)> = cur
        .iter()
        .map(|s| {
            let &(b, r_id) = &role_map[s];
            (b, r_id, b, r_id)
        })
        .collect();

    while cur.len() > 1 {
        let n = cur.len();
        let mut max_ov = 0usize;
        let mut cands: Vec<(usize, usize)> = Vec::new();
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let ov = overlap(&cur[i], &cur[j]);
                if cands.is_empty() || ov > max_ov {
                    max_ov = ov;
                    cands.clear();
                    cands.push((i, j));
                } else if ov == max_ov {
                    cands.push((i, j));
                }
            }
        }
        // Among ONLY true max-overlap pairs, prefer same-block consecutive role (r -> r+1)!
        let &(bi, bj) = cands
            .iter()
            .max_by_key(|&&(i, j)| {
                let (_, _, lb_i, lr_i) = meta[i];
                let (fb_j, fr_j, _, _) = meta[j];
                let exact_chain = if lb_i == fb_j && lr_i + 1 == fr_j { 2 } else if lb_i == fb_j { 1 } else { 0 };
                (exact_chain, cur[i].len() + cur[j].len())
            })
            .unwrap();
        // Assert true max overlap
        assert_eq!(overlap(&cur[bi], &cur[bj]), max_ov);
        let mut merged = cur[bi].clone();
        merged.extend_from_slice(&cur[bj][max_ov..]);
        let new_m = (meta[bi].0, meta[bi].1, meta[bj].2, meta[bj].3);
        let mut nxt = Vec::with_capacity(n - 1);
        let mut nxt_m = Vec::with_capacity(n - 1);
        for k in 0..n {
            if k != bi && k != bj {
                nxt.push(cur[k].clone());
                nxt_m.push(meta[k]);
            }
        }
        nxt.push(merged);
        nxt_m.push(new_m);
        cur = nxt;
        meta = nxt_m;
    }
    cur.pop().unwrap()
}
