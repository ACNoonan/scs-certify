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

use crate::linear::preprocess_linear;

#[derive(Debug, Clone, Copy)]
pub struct SamBounds {
    pub n_states: usize,
    pub n_substrings: usize,
    pub w_sam_1: usize,
    pub w_sam: usize,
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
    if req.is_empty() {
        return SamBounds {
            n_states: 1,
            n_substrings: 0,
            w_sam_1: 0,
            w_sam: 0,
        };
    }

    // 1. Build prefix trie of `req` (at most L + 1 nodes).
    let total_len: usize = req.iter().map(|s| s.len()).sum();
    let max_len = req.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut trie_next: Vec<Vec<(u8, u32)>> = Vec::with_capacity(total_len + 1);
    let mut trie_req: Vec<bool> = Vec::with_capacity(total_len + 1);
    trie_next.push(Vec::new());
    trie_req.push(false);

    for s in req {
        let mut u = 0usize;
        for &b in s {
            let found = trie_next[u].iter().find(|&&(c, _)| c == b).map(|&(_, v)| v);
            u = match found {
                Some(v) => v as usize,
                None => {
                    let nid = trie_next.len() as u32;
                    trie_next[u].push((b, nid));
                    trie_next.push(Vec::new());
                    trie_req.push(false);
                    nid as usize
                }
            };
        }
        trie_req[u] = true;
    }

    // 2. Trie-BFS construction of exact Generalized Suffix Automaton (at most 2*L states).
    let mut states: Vec<SamState> = Vec::with_capacity(trie_next.len() * 2);
    states.push(SamState {
        len: 0,
        link: -1,
        is_req: false,
        next: Vec::new(),
    });
    let mut sam_of_trie = vec![0u32; trie_next.len()];
    let mut q = VecDeque::with_capacity(trie_next.len());
    q.push_back(0u32);
    while let Some(u) = q.pop_front() {
        let su = sam_of_trie[u as usize];
        for &(ch, v) in &trie_next[u as usize] {
            let sv = sam_extend(&mut states, su, ch);
            sam_of_trie[v as usize] = sv;
            if trie_req[v as usize] {
                states[sv as usize].is_req = true;
            }
            q.push_back(v);
        }
    }
    drop(trie_next);
    drop(trie_req);
    drop(sam_of_trie);

    // 3. Bucket-sort states by `len` descending in O(|states| + max_len).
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
    for &v_u32 in order.iter().rev() {
        let v = v_u32 as usize;
        if v == 0 {
            continue;
        }
        let mut r_sum = 0u64;
        for &(_, dst) in &states[v].next {
            r_sum += m_sam[dst as usize];
        }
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

    SamBounds {
        n_states: n_st,
        n_substrings,
        w_sam_1,
        w_sam,
    }
}
