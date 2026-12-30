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
use crate::strings::overlap;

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

        // Hierholzer Eulerian decomposition:
        // - The component containing root `0` is split at every visit to `0` into separate
        //   zero-overlap linear excursions (`trails`).
        // - Every component not containing `0` is a closed periodic cycle (`cycs`).
        let mut ptr = vec![0usize; n_st];
        let mut seen_req = vec![false; n];
        let mut trails: Vec<Vec<usize>> = Vec::new();
        let mut cycs: Vec<Vec<usize>> = Vec::new();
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

            if start == 0 {
                let mut cur_exc: Vec<usize> = Vec::new();
                for &v in &circuit_v {
                    if v == 0 {
                        if !cur_exc.is_empty() {
                            trails.push(std::mem::take(&mut cur_exc));
                        }
                        continue;
                    }
                    let rid = self.req_id[v];
                    if rid != NONE_U32 {
                        let ri = rid as usize;
                        if !seen_req[ri] {
                            seen_req[ri] = true;
                            cur_exc.push(ri);
                        }
                    }
                }
                if !cur_exc.is_empty() {
                    trails.push(cur_exc);
                }
            } else {
                let mut ord: Vec<usize> = Vec::new();
                for &v in &circuit_v {
                    let rid = self.req_id[v];
                    if rid != NONE_U32 {
                        let ri = rid as usize;
                        if !seen_req[ri] {
                            seen_req[ri] = true;
                            ord.push(ri);
                        }
                    }
                }
                if !ord.is_empty() {
                    cycs.push(ord);
                }
            }
        }

        // Safety fallback if any req wasn't seen (should never happen since u_0(s)=d_0(s)=1).
        for (i, &seen) in seen_req.iter().enumerate() {
            debug_assert!(seen, "Required string {} missed in G_sam Euler tour", i);
            if !seen {
                trails.push(vec![i]);
            }
        }

        // O(L) 2-cut splicing of disconnected periodic cycles into internal edges of `trails`
        // (resolves tandem-repeat cycles that G(m_0) leaves detached from their flanking trail).
        // If G(m_0) has no 0-trails and >= 2 closed cycles (e.g. U5), open the longest cycle
        // at its minimum overlap to seed `trails` so cycle-into-cycle 2-cut splicing runs too.
        let num_components = trails.len() + cycs.len();
        if trails.is_empty() && cycs.len() >= 2 {
            let best_idx = (0..cycs.len())
                .max_by_key(|&ci| {
                    let tot: usize = cycs[ci].iter().map(|&ri| req[ri].len()).sum();
                    (tot, cycs[ci].len())
                })
                .unwrap();
            let seed = cycs.swap_remove(best_idx);
            let k = seed.len();
            let cut = if k <= 1 {
                0
            } else {
                (0..k)
                    .min_by_key(|&i| overlap(&req[seed[i]], &req[seed[(i + 1) % k]]))
                    .unwrap_or(0)
            };
            let mut opened = Vec::with_capacity(k);
            let start = (cut + 1) % k;
            opened.extend_from_slice(&seed[start..]);
            opened.extend_from_slice(&seed[..start]);
            trails.push(opened);
        }
        if !cycs.is_empty() && !trails.is_empty() {
            splice_cycles_into_trails(req, &mut trails, &mut cycs);
        }

        let mut comp_orders: Vec<Vec<Vec<u8>>> = Vec::with_capacity(trails.len() + cycs.len());
        for t in trails {
            let v: Vec<Vec<u8>> = t.into_iter().map(|i| req[i].clone()).collect();
            comp_orders.push(best_cyclic_rotation(&v));
        }
        for c in cycs {
            let v: Vec<Vec<u8>> = c.into_iter().map(|i| req[i].clone()).collect();
            comp_orders.push(best_cyclic_rotation(&v));
        }

        if comp_orders.len() == 1 {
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

/// Splices disconnected periodic cycles `cycs` into internal edges `(a, b)` of `trails`
/// whenever 2-cut splicing strictly saves characters over opening the cycle standalone.
/// Runs in O(L) time by building an Aho-Corasick prefix trie ONLY over the cyclic strings.
fn splice_cycles_into_trails(
    req: &[Vec<u8>],
    trails: &mut Vec<Vec<usize>>,
    cycs: &mut Vec<Vec<usize>>,
) {
    for _pass in 0..2 {
        if cycs.is_empty() {
            break;
        }
        // Build compact AC prefix trie over all strings in `cycs`.
        let mut cyc_items: Vec<(usize, usize, usize)> = Vec::new(); // (req_idx, cyc_id, pos_in_cyc)
        for (cid, cyc) in cycs.iter().enumerate() {
            for (pos, &ri) in cyc.iter().enumerate() {
                cyc_items.push((ri, cid, pos));
            }
        }
        let total_cyc_len: usize = cyc_items.iter().map(|&(ri, _, _)| req[ri].len()).sum();
        let mut next: Vec<Vec<(u8, u32)>> = Vec::with_capacity(total_cyc_len + 1);
        let mut term: Vec<u32> = Vec::with_capacity(total_cyc_len + 1);
        next.push(Vec::new());
        term.push(NONE_U32);
        for (item_id, &(ri, _, _)) in cyc_items.iter().enumerate() {
            let mut u = 0usize;
            for &b in &req[ri] {
                let found = next[u].iter().find(|&&(c, _)| c == b).map(|&(_, v)| v);
                u = match found {
                    Some(v) => v as usize,
                    None => {
                        let nid = next.len() as u32;
                        next[u].push((b, nid));
                        next.push(Vec::new());
                        term.push(NONE_U32);
                        nid as usize
                    }
                };
            }
            term[u] = item_id as u32;
        }
        for adj in &mut next {
            adj.sort_unstable_by_key(|&(c, _)| c);
        }
        let n_nodes = next.len();
        let mut fail = vec![0u32; n_nodes];
        let mut q = VecDeque::with_capacity(n_nodes);
        let step = |next: &[Vec<(u8, u32)>], u: usize, ch: u8| -> Option<u32> {
            next[u]
                .binary_search_by_key(&ch, |&(c, _)| c)
                .ok()
                .map(|idx| next[u][idx].1)
        };
        for &(_, v) in &next[0] {
            fail[v as usize] = 0;
            q.push_back(v);
        }
        while let Some(u) = q.pop_front() {
            let fu = fail[u as usize];
            for idx in 0..next[u as usize].len() {
                let (ch, v) = next[u as usize][idx];
                let mut f = fu;
                while f != 0 && step(&next, f as usize, ch).is_none() {
                    f = fail[f as usize];
                }
                fail[v as usize] = step(&next, f as usize, ch).unwrap_or(0);
                q.push_back(v);
            }
        }

        // DFS subtree intervals [tin[w], tout[w]) over cyc_items.
        let mut tin = vec![0usize; n_nodes];
        let mut tout = vec![0usize; n_nodes];
        let mut dfs_items: Vec<usize> = Vec::with_capacity(cyc_items.len());
        let mut stack: Vec<(usize, usize)> = Vec::with_capacity(n_nodes);
        stack.push((0, 0));
        while let Some((u, ci)) = stack.pop() {
            if ci == 0 {
                tin[u] = dfs_items.len();
                if term[u] != NONE_U32 {
                    dfs_items.push(term[u] as usize);
                }
            }
            if ci < next[u].len() {
                let v = next[u][ci].1 as usize;
                stack.push((u, ci + 1));
                stack.push((v, 0));
            } else {
                tout[u] = dfs_items.len();
            }
        }

        // Minimum adjacent overlap inside each cycle (standalone open drops this edge).
        let min_ov: Vec<usize> = cycs
            .iter()
            .map(|cyc| {
                let k = cyc.len();
                if k <= 1 {
                    0
                } else {
                    (0..k)
                        .map(|i| overlap(&req[cyc[i]], &req[cyc[(i + 1) % k]]))
                        .min()
                        .unwrap_or(0)
                }
            })
            .collect();

        // For each cycle cid, find the best positive-saving splice into any internal edge (a, b) of trails.
        // Entry: (saving, trail_id, edge_pos_in_trail, x_pos_in_cyc)
        let mut best_for_cyc: Vec<Option<(isize, usize, usize, usize)>> = vec![None; cycs.len()];

        for (ti, trail) in trails.iter().enumerate() {
            if trail.len() < 2 {
                continue;
            }
            for pi in 0..(trail.len() - 1) {
                let a = trail[pi];
                let b = trail[pi + 1];
                let mut u = 0usize;
                for &ch in &req[a] {
                    while u != 0 && step(&next, u, ch).is_none() {
                        u = fail[u] as usize;
                    }
                    u = step(&next, u, ch).unwrap_or(0) as usize;
                }
                if u == 0 {
                    continue;
                }
                let ov_ab = overlap(&req[a], &req[b]) as isize;
                let mut w = u;
                let mut depths_checked = 0usize;
                while w != 0 && depths_checked < 8 {
                    let lo = tin[w];
                    let hi = tout[w];
                    if lo < hi {
                        depths_checked += 1;
                        let lim = hi.min(lo + 6);
                        for &item_id in &dfs_items[lo..lim] {
                            let (x, cid, x_pos) = cyc_items[item_id];
                            let cyc = &cycs[cid];
                            let k = cyc.len();
                            let pred_x = cyc[(x_pos + k - 1) % k];
                            let ov_ax = overlap(&req[a], &req[x]) as isize;
                            let ov_pb = overlap(&req[pred_x], &req[b]) as isize;
                            let ov_px = if k <= 1 {
                                0
                            } else {
                                overlap(&req[pred_x], &req[x]) as isize
                            };
                            let saving = (min_ov[cid] as isize) - ov_ab - ov_px + ov_ax + ov_pb;
                            if saving > 0 {
                                let better = match best_for_cyc[cid] {
                                    None => true,
                                    Some((bs, _, _, _)) => saving > bs,
                                };
                                if better {
                                    best_for_cyc[cid] = Some((saving, ti, pi, x_pos));
                                }
                            }
                        }
                    }
                    w = fail[w] as usize;
                }
            }
        }

        // Collect positive-saving splices, sort by saving descending, and apply non-conflicting ones.
        let mut chosen: Vec<(isize, usize, usize, usize, usize)> = Vec::new(); // (saving, ti, pi, cid, x_pos)
        for (cid, opt) in best_for_cyc.into_iter().enumerate() {
            if let Some((sav, ti, pi, x_pos)) = opt {
                chosen.push((sav, ti, pi, cid, x_pos));
            }
        }
        if chosen.is_empty() {
            break;
        }
        chosen.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.3.cmp(&b.3)));

        let mut used_edge: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
        let mut by_trail: std::collections::HashMap<usize, Vec<(usize, usize, usize)>> =
            std::collections::HashMap::new();
        let mut spliced_cyc = vec![false; cycs.len()];
        for (_sav, ti, pi, cid, x_pos) in chosen {
            if used_edge.insert((ti, pi)) {
                spliced_cyc[cid] = true;
                by_trail.entry(ti).or_default().push((pi, cid, x_pos));
            }
        }

        for (ti, mut ops) in by_trail {
            // Sort by edge index descending so insertions don't shift earlier indices.
            ops.sort_by(|a, b| b.0.cmp(&a.0));
            for (pi, cid, x_pos) in ops {
                let cyc = &cycs[cid];
                let mut rotated = Vec::with_capacity(cyc.len());
                rotated.extend_from_slice(&cyc[x_pos..]);
                rotated.extend_from_slice(&cyc[..x_pos]);
                trails[ti].splice((pi + 1)..(pi + 1), rotated);
            }
        }

        let mut rem_cycs = Vec::new();
        for (cid, cyc) in cycs.drain(..).enumerate() {
            if !spliced_cyc[cid] {
                rem_cycs.push(cyc);
            }
        }
        *cycs = rem_cycs;
    }
}
