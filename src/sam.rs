//! Linear-memory O(L) Generalized Suffix Automaton lower bound `W_sam <= W_max <= OPT`.
//!
//! Where `Vocab` stores every distinct substring (O(sum |s_i|^2) memory), a trie-BFS
//! Generalized Suffix Automaton has at most 2*L states (L = sum |s_i|). Each state `v`
//! represents an equivalence class of substrings of lengths in `[len[link[v]] + 1, len[v]]`.
//!
//! Defining `m_sam(v) = max(is_req(v), sum_{link(p)=v} m_sam(p), sum_a m_sam(next(v,a)))`
//! in decreasing order of `len[v]`, induction gives `m_sam(v) <= N_T(w)` for every string `w`
//! in state `v` and every common superstring `T`. Summing `m_sam(v)` over all lengths
//! `[min_len(v), max_len(v)]` via a difference array gives `W_sam = max_l ((l - 1) + S(l)) <= OPT`
//! in O(L) time and O(L) memory.

use std::collections::VecDeque;

use crate::improve::{best_cyclic_rotation, merge_order};
use crate::linear::{preprocess_linear, solve_greedy_linear};

const NONE_U32: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
pub struct SamBounds {
    pub n_states: usize,
    pub n_substrings: usize,
    pub w_sam_1: usize,
    pub w_sam: usize,
}

/// Prepared Generalized Suffix Automaton with exact `m_sam` counts and prefix-parent pointers,
/// enabling both `O(L)` `W_sam` lower-bound certification and on-demand `O(L)` balanced-graph
/// Eulerian superstring extraction without rebuilding the automaton.
pub struct SamModel {
    pub bounds: SamBounds,
    states: Vec<SamState>,
    m_sam: Vec<u64>,
    left_sum: Vec<u64>,
    right_sum: Vec<u64>,
    pref_parent: Vec<u32>,
    req_id: Vec<u32>,
}

/// Result of extracting the balanced-SAM Eulerian superstring (`solve_euler_sam`).
pub struct SamEulerResult {
    pub superstring: Vec<u8>,
    pub order: Vec<Vec<u8>>,
    pub num_components: usize,
    pub total_up_edges: usize,
}

#[derive(Clone)]
struct SamState {
    len: u32,
    link: i32,
    is_req: bool,
    // Small sorted/linear Vec of (byte, target_state). Average out-degree < 1.5.
    next: Vec<(u8, u32)>,
}

impl SamState {
    #[inline]
    fn get(&self, ch: u8) -> Option<u32> {
        for &(c, dst) in &self.next {
            if c == ch {
                return Some(dst);
            }
        }
        None
    }

    #[inline]
    fn set(&mut self, ch: u8, dst: u32) {
        for entry in &mut self.next {
            if entry.0 == ch {
                entry.1 = dst;
                return;
            }
        }
        self.next.push((ch, dst));
    }
}

fn sam_extend(states: &mut Vec<SamState>, p_in: u32, ch: u8) -> u32 {
    if let Some(q) = states[p_in as usize].get(ch) {
        if states[q as usize].len == states[p_in as usize].len + 1 {
            return q;
        }
        let clone_id = states.len() as u32;
        let mut cloned = states[q as usize].clone();
        cloned.len = states[p_in as usize].len + 1;
        cloned.is_req = false;
        states.push(cloned);
        let mut p = p_in as i32;
        while p != -1 && states[p as usize].get(ch) == Some(q) {
            states[p as usize].set(ch, clone_id);
            p = states[p as usize].link;
        }
        states[q as usize].link = clone_id as i32;
        return clone_id;
    }

    let cur = states.len() as u32;
    let cur_len = states[p_in as usize].len + 1;
    states.push(SamState {
        len: cur_len,
        link: 0,
        is_req: false,
        next: Vec::new(),
    });
    let mut p = p_in as i32;
    while p != -1 && states[p as usize].get(ch).is_none() {
        states[p as usize].set(ch, cur);
        p = states[p as usize].link;
    }
    if p == -1 {
        states[cur as usize].link = 0;
    } else {
        let q = states[p as usize].get(ch).unwrap();
        if states[p as usize].len + 1 == states[q as usize].len {
            states[cur as usize].link = q as i32;
        } else {
            let clone_id = states.len() as u32;
            let mut cloned = states[q as usize].clone();
            cloned.len = states[p as usize].len + 1;
            cloned.is_req = false;
            states.push(cloned);
            while p != -1 && states[p as usize].get(ch) == Some(q) {
                states[p as usize].set(ch, clone_id);
                p = states[p as usize].link;
            }
            states[q as usize].link = clone_id as i32;
            states[cur as usize].link = clone_id as i32;
        }
    }
    cur
}

/// Computes `W_sam` in O(L) memory and O(L) time (where L = total length of preprocessed strings).
/// Always satisfies `w_sam <= W_max <= OPT`.
pub fn compute_w_sam(strings: &[Vec<u8>]) -> SamBounds {
    let req = preprocess_linear(strings);
    compute_w_sam_preprocessed(&req)
}

/// Computes `W_sam` on an already substring-free slice `req` in O(L) memory and O(L) time.
pub fn compute_w_sam_preprocessed(req: &[Vec<u8>]) -> SamBounds {
    build_sam_model(req).bounds
}

/// Builds the Generalized Suffix Automaton with exact `m_sam` counts and prefix-parent links
/// on an already substring-free slice `req` in O(L) time and O(L) memory.
pub fn build_sam_model(req: &[Vec<u8>]) -> SamModel {
    if req.is_empty() {
        return SamModel {
            bounds: SamBounds {
                n_states: 1,
                n_substrings: 0,
                w_sam_1: 0,
                w_sam: 0,
            },
            states: vec![SamState {
                len: 0,
                link: -1,
                is_req: false,
                next: Vec::new(),
            }],
            m_sam: vec![0],
            left_sum: vec![0],
            right_sum: vec![0],
            pref_parent: vec![NONE_U32],
            req_id: vec![NONE_U32],
        };
    }

    // 1. Build prefix trie of `req` (at most L + 1 nodes).
    let total_len: usize = req.iter().map(|s| s.len()).sum();
    let max_len = req.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut trie_next: Vec<Vec<(u8, u32)>> = Vec::with_capacity(total_len + 1);
    let mut trie_req_id: Vec<u32> = Vec::with_capacity(total_len + 1);
    trie_next.push(Vec::new());
    trie_req_id.push(NONE_U32);

    for (sid, s) in req.iter().enumerate() {
        let mut u = 0usize;
        for &b in s {
            let found = trie_next[u].iter().find(|&&(c, _)| c == b).map(|&(_, v)| v);
            u = match found {
                Some(v) => v as usize,
                None => {
                    let nid = trie_next.len() as u32;
                    trie_next[u].push((b, nid));
                    trie_next.push(Vec::new());
                    trie_req_id.push(NONE_U32);
                    nid as usize
                }
            };
        }
        trie_req_id[u] = sid as u32;
    }

    // 2. Trie-BFS construction of exact Generalized Suffix Automaton (at most 2*L states).
    let mut states: Vec<SamState> = Vec::with_capacity(trie_next.len() * 2);
    states.push(SamState {
        len: 0,
        link: -1,
        is_req: false,
        next: Vec::new(),
    });
    let mut pref_parent: Vec<u32> = Vec::with_capacity(trie_next.len() * 2);
    let mut req_id: Vec<u32> = Vec::with_capacity(trie_next.len() * 2);
    pref_parent.push(NONE_U32);
    req_id.push(NONE_U32);

    let mut sam_of_trie = vec![0u32; trie_next.len()];
    let mut q = VecDeque::with_capacity(trie_next.len());
    q.push_back(0u32);
    while let Some(u) = q.pop_front() {
        let su = sam_of_trie[u as usize];
        for &(ch, v) in &trie_next[u as usize] {
            let sv = sam_extend(&mut states, su, ch);
            while pref_parent.len() < states.len() {
                pref_parent.push(NONE_U32);
                req_id.push(NONE_U32);
            }
            sam_of_trie[v as usize] = sv;
            debug_assert_eq!(pref_parent[sv as usize], NONE_U32);
            pref_parent[sv as usize] = su;
            let rid = trie_req_id[v as usize];
            if rid != NONE_U32 {
                states[sv as usize].is_req = true;
                req_id[sv as usize] = rid;
            }
            q.push_back(v);
        }
    }
    drop(trie_next);
    drop(trie_req_id);
    drop(sam_of_trie);

    // 3. Bucket-sort states by `len` ascending in O(|states| + max_len).
    let n_st = states.len();
    let mut cnt = vec![0usize; max_len + 1];
    for st in &states {
        cnt[st.len as usize] += 1;
    }
    for l in 1..=max_len {
        cnt[l] += cnt[l - 1];
    }
    let mut order = vec![0u32; n_st];
    for (v, st) in states.iter().enumerate() {
        let l = st.len as usize;
        cnt[l] -= 1;
        order[cnt[l]] = v as u32;
    }

    // 4. Bottom-up forced counts m_sam(v) in decreasing len order.
    let mut m_sam = vec![0u64; n_st];
    let mut left_sum = vec![0u64; n_st];
    let mut right_sum = vec![0u64; n_st];
    for &v_u32 in order.iter().rev() {
        let v = v_u32 as usize;
        if v == 0 {
            continue;
        }
        let mut r_sum = 0u64;
        for &(_, dst) in &states[v].next {
            r_sum += m_sam[dst as usize];
        }
        right_sum[v] = r_sum;
        let mut val = left_sum[v].max(r_sum);
        if states[v].is_req && val < 1 {
            val = 1;
        }
        m_sam[v] = val;
        let lk = states[v].link;
        if lk > 0 {
            left_sum[lk as usize] += val;
        }
    }

    // 5. Prefix-sum difference array over lengths [min_len(v), max_len(v)] -> exact W_sam!
    let mut diff = vec![0i128; max_len + 2];
    let mut n_substrings = 0usize;
    for v in 1..n_st {
        let lo = (states[states[v].link as usize].len + 1) as usize;
        let hi = states[v].len as usize;
        n_substrings += hi - lo + 1;
        let mv = m_sam[v] as i128;
        if mv > 0 {
            diff[lo] += mv;
            diff[hi + 1] -= mv;
        }
    }

    let mut cur = 0i128;
    let mut w_sam_1 = 0usize;
    let mut w_sam = 0usize;
    for l in 1..=max_len {
        cur += diff[l];
        if cur > 0 {
            let s_l = cur as usize;
            if l == 1 {
                w_sam_1 = s_l;
            }
            let cand = (l - 1) + s_l;
            if cand > w_sam {
                w_sam = cand;
            }
        }
    }

    SamModel {
        bounds: SamBounds {
            n_states: n_st,
            n_substrings,
            w_sam_1,
            w_sam,
        },
        states,
        m_sam,
        left_sum,
        right_sum,
        pref_parent,
        req_id,
    }
}

impl SamModel {
    /// Extracts a superstring in O(L) time and O(L) memory from the exact balanced base
    /// multigraph `G(m_0)` compressed onto the Generalized Suffix Automaton states:
    ///   - up-edges `pref_parent[v] -> v` with multiplicity `u_0(v) = m_sam[v] - left_sum[v]`,
    ///   - down-edges `v -> link[v]` with multiplicity `d_0(v) = m_sam[v] - right_sum[v]`.
    ///
    /// `G(m_0)` is provably degree-balanced (`indeg == outdeg` at every SAM state) with total
    /// up-edges equal to `W_sam_1 <= OPT`. Hierholzer's algorithm decomposes `G(m_0)` into
    /// Eulerian components, extracts the exact required-string order from each component,
    /// rotates each cycle at its minimum overlap, and stitches multiple components via
    /// `solve_greedy_linear`.
    pub fn solve_euler(&self, req: &[Vec<u8>]) -> SamEulerResult {
        let n = req.len();
        if n == 0 {
            return SamEulerResult {
                superstring: Vec::new(),
                order: Vec::new(),
                num_components: 0,
                total_up_edges: 0,
            };
        }
        if n == 1 {
            return SamEulerResult {
                superstring: req[0].clone(),
                order: req.to_vec(),
                num_components: 1,
                total_up_edges: req[0].len(),
            };
        }

        let n_st = self.states.len();
        let mut adj: Vec<Vec<(u32, u64)>> = vec![Vec::new(); n_st];
        let mut indeg = vec![0u64; n_st];
        let mut outdeg = vec![0u64; n_st];
        let mut total_up: u64 = 0;

        for v in 1..n_st {
            let mv = self.m_sam[v];
            if mv == 0 {
                continue;
            }
            let u = mv - self.left_sum[v];
            if u > 0 {
                let p = self.pref_parent[v] as usize;
                assert!(p != NONE_U32 as usize, "u_0(v) > 0 on non-prefix SAM state {}", v);
                adj[p].push((v as u32, u));
                outdeg[p] += u;
                indeg[v] += u;
                total_up += u;
            }
            let d = mv - self.right_sum[v];
            if d > 0 {
                let lk = self.states[v].link as usize;
                adj[v].push((lk as u32, d));
                outdeg[v] += d;
                indeg[lk] += d;
            }
        }

        debug_assert_eq!(indeg, outdeg, "G_sam is not degree-balanced!");
        debug_assert_eq!(total_up as usize, self.bounds.w_sam_1);

        // Sort vertices by `len` ascending so each disconnected component starts at its shortest vertex.
        let max_len = self.states.iter().map(|s| s.len as usize).max().unwrap_or(0);
        let mut cnt = vec![0usize; max_len + 1];
        for st in &self.states {
            cnt[st.len as usize] += 1;
        }
        for l in 1..=max_len {
            cnt[l] += cnt[l - 1];
        }
        let mut by_len_asc = vec![0u32; n_st];
        for (v, st) in self.states.iter().enumerate() {
            let l = st.len as usize;
            cnt[l] -= 1;
            by_len_asc[cnt[l]] = v as u32;
        }

        // Hierholzer Eulerian decomposition per component.
        let mut ptr = vec![0usize; n_st];
        let mut seen_req = vec![false; n];
        let mut comp_orders: Vec<Vec<Vec<u8>>> = Vec::new();
        let mut stack_v: Vec<usize> = Vec::new();
        let mut circuit_v: Vec<usize> = Vec::new();

        for &start_u32 in &by_len_asc {
            let start = start_u32 as usize;
            while ptr[start] < adj[start].len() && adj[start][ptr[start]].1 == 0 {
                ptr[start] += 1;
            }
            if ptr[start] >= adj[start].len() {
                continue;
            }
            stack_v.clear();
            circuit_v.clear();
            stack_v.push(start);
            while let Some(&u) = stack_v.last() {
                while ptr[u] < adj[u].len() && adj[u][ptr[u]].1 == 0 {
                    ptr[u] += 1;
                }
                if ptr[u] < adj[u].len() {
                    let ei = ptr[u];
                    adj[u][ei].1 -= 1;
                    let nxt = adj[u][ei].0 as usize;
                    stack_v.push(nxt);
                } else {
                    circuit_v.push(stack_v.pop().unwrap());
                }
            }
            circuit_v.reverse();

            let mut ord: Vec<Vec<u8>> = Vec::new();
            for &v in &circuit_v {
                let rid = self.req_id[v];
                if rid != NONE_U32 {
                    let ri = rid as usize;
                    if !seen_req[ri] {
                        seen_req[ri] = true;
                        ord.push(req[ri].clone());
                    }
                }
            }
            if !ord.is_empty() {
                let rot = best_cyclic_rotation(&ord);
                comp_orders.push(rot);
            }
        }

        // Safety fallback if any req wasn't seen (should never happen since u_0(s)=d_0(s)=1).
        for (i, &seen) in seen_req.iter().enumerate() {
            debug_assert!(seen, "Required string {} missed in G_sam Euler tour", i);
            if !seen {
                comp_orders.push(vec![req[i].clone()]);
            }
        }

        let num_components = comp_orders.len();
        if num_components == 1 {
            let ord = comp_orders.pop().unwrap();
            let sup = merge_order(&ord);
            return SamEulerResult {
                superstring: sup,
                order: ord,
                num_components,
                total_up_edges: total_up as usize,
            };
        }

        // Multiple components: build trimmed contigs, deduplicate/prune any accidental
        // substring containment before calling solve_greedy_linear, and compare merged
        // contig string vs flattened rotated req order.
        let contigs: Vec<Vec<u8>> = comp_orders.iter().map(|ord| merge_order(ord)).collect();
        let contigs_req = preprocess_linear(&contigs);
        let (_, ordered_contigs) = solve_greedy_linear(&contigs_req);
        let rot_contigs = best_cyclic_rotation(&ordered_contigs);
        let sup_contigs = merge_order(&rot_contigs);

        // Map each kept rotated contig back to its component order, then append any
        // component whose contig was already contained inside another contig so `full_order`
        // is always a valid permutation of all `n` strings in `req`.
        let mut contig_map: std::collections::HashMap<&[u8], Vec<usize>> =
            std::collections::HashMap::with_capacity(contigs.len());
        for (ci, c) in contigs.iter().enumerate() {
            contig_map.entry(c.as_slice()).or_default().push(ci);
        }
        let mut used_comp = vec![false; comp_orders.len()];
        let mut full_order = Vec::with_capacity(n);
        for c in &rot_contigs {
            if let Some(list) = contig_map.get_mut(c.as_slice()) {
                if let Some(ci) = list.pop() {
                    used_comp[ci] = true;
                    full_order.extend(comp_orders[ci].iter().cloned());
                }
            }
        }
        for (ci, ord) in comp_orders.iter().enumerate() {
            if !used_comp[ci] {
                full_order.extend(ord.iter().cloned());
            }
        }
        let full_rot = best_cyclic_rotation(&full_order);
        let sup_full = merge_order(&full_rot);

        let superstring = if sup_contigs.len() < sup_full.len() {
            sup_contigs
        } else {
            sup_full
        };

        SamEulerResult {
            superstring,
            order: full_rot,
            num_components,
            total_up_edges: total_up as usize,
        }
    }
}
