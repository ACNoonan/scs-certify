//! Linear-memory O(L) Generalized Suffix Automaton lower bounds (`W_sam`, exact full-period
//! `W_max`) and balanced-graph Eulerian superstring solver (`solve_euler`).
//!
//! Where `Vocab` stores every distinct substring (`O(sum |s_i|^2)` memory), a trie-BFS
//! Generalized Suffix Automaton has at most `2*L` states (`L = sum |s_i|`). Each state `v`
//! represents an equivalence class of substrings of lengths in `[len[link[v]] + 1, len[v]]`.
//!
//! For alphabets of size `<= 4` (DNA, binary, ternary), transitions are stored in a flat
//! zero-allocation `Vec<[u32; 4]>` table (`O(1)` lookup and clone, eliminating millions of
//! per-state heap allocations). `apply_period_rule` computes exact full-vocabulary OpenAI
//! Section 2 forced counts (`W` and `W_max`) in `O(L)` memory directly on the SAM, using
//! Shift-Lemma source filtering and zero-dependency `std::thread::scope` parallelism.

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

/// Exact `O(L)` substring-complexity spectrum computed directly from a Generalized Suffix Automaton.
/// Matches `scs_delta.py` (`delta_sup = max_m |V_m|`, `lb_from_v = max_m (|V_m| + m - 1)`) and also
/// provides the exact Kempa–Prezza repetitiveness measure `delta_kp = max_m (|V_m| / m)` as a
/// reduced rational `delta_kp_num / delta_kp_den`.
#[derive(Debug, Clone)]
pub struct SubstringComplexity {
    pub max_len: usize,
    pub total_distinct: usize,
    pub delta_sup: usize,
    pub delta_sup_m: usize,
    pub delta_kp_num: u128,
    pub delta_kp_den: u128,
    pub delta_kp_m: usize,
    pub lb_from_v: usize,
    /// `v_counts[m] = |V_m|` for `1 <= m <= max_len` (`v_counts[0] = 0`).
    pub v_counts: Vec<usize>,
}

fn gcd_u128_sam(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[derive(Clone, Copy)]
struct SamMeta {
    len: u32,
    link: i32,
    is_req: bool,
}

enum SamEdges {
    /// Zero-allocation inline transition table for alphabets of size <= 4 (DNA, binary, ternary).
    Small4 {
        next: Vec<[u32; 4]>,
        c2i: [u8; 256],
    },
    /// General byte-alphabet transition lists.
    General(Vec<Vec<(u8, u32)>>),
}

impl SamEdges {
    #[inline]
    fn get(&self, v: usize, ch: u8) -> Option<u32> {
        match self {
            SamEdges::Small4 { next, c2i } => {
                let ci = c2i[ch as usize];
                if ci < 4 {
                    let dst = next[v][ci as usize];
                    if dst != NONE_U32 {
                        return Some(dst);
                    }
                }
                None
            }
            SamEdges::General(adj) => {
                for &(c, dst) in &adj[v] {
                    if c == ch {
                        return Some(dst);
                    }
                }
                None
            }
        }
    }

    #[inline]
    fn sum_children(&self, v: usize, m_sam: &[u64]) -> u64 {
        match self {
            SamEdges::Small4 { next, .. } => {
                let row = next[v];
                let mut s = 0u64;
                if row[0] != NONE_U32 {
                    s += m_sam[row[0] as usize];
                }
                if row[1] != NONE_U32 {
                    s += m_sam[row[1] as usize];
                }
                if row[2] != NONE_U32 {
                    s += m_sam[row[2] as usize];
                }
                if row[3] != NONE_U32 {
                    s += m_sam[row[3] as usize];
                }
                s
            }
            SamEdges::General(adj) => {
                let mut s = 0u64;
                for &(_, dst) in &adj[v] {
                    s += m_sam[dst as usize];
                }
                s
            }
        }
    }
}

/// Prepared Generalized Suffix Automaton with exact `m_sam` counts and prefix-parent pointers,
/// enabling `O(L)` `W_sam` certification, in-place exact `O(L)` period-rule `W_max`
/// strengthening, and `O(L)` balanced-graph Eulerian superstring extraction.
pub struct SamModel {
    pub bounds: SamBounds,
    meta: Vec<SamMeta>,
    edges: SamEdges,
    m_sam: Vec<u64>,
    left_sum: Vec<u64>,
    right_sum: Vec<u64>,
    pref_parent: Vec<u32>,
    req_id: Vec<u32>,
}

/// Result of extracting the balanced-SAM Eulerian superstring (`solve_euler`).
pub struct SamEulerResult {
    pub superstring: Vec<u8>,
    pub order: Vec<Vec<u8>>,
    pub num_components: usize,
    pub total_up_edges: usize,
}

#[inline]
fn sam_extend_small4(
    meta: &mut Vec<SamMeta>,
    next: &mut Vec<[u32; 4]>,
    p_in: u32,
    ci: usize,
) -> u32 {
    let q = next[p_in as usize][ci];
    if q != NONE_U32 {
        if meta[q as usize].len == meta[p_in as usize].len + 1 {
            return q;
        }
        let clone_id = meta.len() as u32;
        meta.push(SamMeta {
            len: meta[p_in as usize].len + 1,
            link: meta[q as usize].link,
            is_req: false,
        });
        next.push(next[q as usize]);
        let mut p = p_in as i32;
        while p != -1 && next[p as usize][ci] == q {
            next[p as usize][ci] = clone_id;
            p = meta[p as usize].link;
        }
        meta[q as usize].link = clone_id as i32;
        return clone_id;
    }

    let cur = meta.len() as u32;
    let cur_len = meta[p_in as usize].len + 1;
    meta.push(SamMeta {
        len: cur_len,
        link: 0,
        is_req: false,
    });
    next.push([NONE_U32; 4]);
    let mut p = p_in as i32;
    while p != -1 && next[p as usize][ci] == NONE_U32 {
        next[p as usize][ci] = cur;
        p = meta[p as usize].link;
    }
    if p == -1 {
        meta[cur as usize].link = 0;
    } else {
        let q = next[p as usize][ci];
        if meta[p as usize].len + 1 == meta[q as usize].len {
            meta[cur as usize].link = q as i32;
        } else {
            let clone_id = meta.len() as u32;
            meta.push(SamMeta {
                len: meta[p as usize].len + 1,
                link: meta[q as usize].link,
                is_req: false,
            });
            next.push(next[q as usize]);
            while p != -1 && next[p as usize][ci] == q {
                next[p as usize][ci] = clone_id;
                p = meta[p as usize].link;
            }
            meta[q as usize].link = clone_id as i32;
            meta[cur as usize].link = clone_id as i32;
        }
    }
    cur
}

#[inline]
fn gen_get(adj: &[Vec<(u8, u32)>], v: usize, ch: u8) -> Option<u32> {
    for &(c, dst) in &adj[v] {
        if c == ch {
            return Some(dst);
        }
    }
    None
}

#[inline]
fn gen_set(adj: &mut [Vec<(u8, u32)>], v: usize, ch: u8, dst: u32) {
    for entry in &mut adj[v] {
        if entry.0 == ch {
            entry.1 = dst;
            return;
        }
    }
    adj[v].push((ch, dst));
}

fn sam_extend_general(
    meta: &mut Vec<SamMeta>,
    next: &mut Vec<Vec<(u8, u32)>>,
    p_in: u32,
    ch: u8,
) -> u32 {
    if let Some(q) = gen_get(next, p_in as usize, ch) {
        if meta[q as usize].len == meta[p_in as usize].len + 1 {
            return q;
        }
        let clone_id = meta.len() as u32;
        meta.push(SamMeta {
            len: meta[p_in as usize].len + 1,
            link: meta[q as usize].link,
            is_req: false,
        });
        let cloned_edges = next[q as usize].clone();
        next.push(cloned_edges);
        let mut p = p_in as i32;
        while p != -1 && gen_get(next, p as usize, ch) == Some(q) {
            gen_set(next, p as usize, ch, clone_id);
            p = meta[p as usize].link;
        }
        meta[q as usize].link = clone_id as i32;
        return clone_id;
    }

    let cur = meta.len() as u32;
    let cur_len = meta[p_in as usize].len + 1;
    meta.push(SamMeta {
        len: cur_len,
        link: 0,
        is_req: false,
    });
    next.push(Vec::new());
    let mut p = p_in as i32;
    while p != -1 && gen_get(next, p as usize, ch).is_none() {
        gen_set(next, p as usize, ch, cur);
        p = meta[p as usize].link;
    }
    if p == -1 {
        meta[cur as usize].link = 0;
    } else {
        let q = gen_get(next, p as usize, ch).unwrap();
        if meta[p as usize].len + 1 == meta[q as usize].len {
            meta[cur as usize].link = q as i32;
        } else {
            let clone_id = meta.len() as u32;
            meta.push(SamMeta {
                len: meta[p as usize].len + 1,
                link: meta[q as usize].link,
                is_req: false,
            });
            let cloned_edges = next[q as usize].clone();
            next.push(cloned_edges);
            while p != -1 && gen_get(next, p as usize, ch) == Some(q) {
                gen_set(next, p as usize, ch, clone_id);
                p = meta[p as usize].link;
            }
            meta[q as usize].link = clone_id as i32;
            meta[cur as usize].link = clone_id as i32;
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
            meta: vec![SamMeta {
                len: 0,
                link: -1,
                is_req: false,
            }],
            edges: SamEdges::General(vec![Vec::new()]),
            m_sam: vec![0],
            left_sum: vec![0],
            right_sum: vec![0],
            pref_parent: vec![NONE_U32],
            req_id: vec![NONE_U32],
        };
    }

    let total_len: usize = req.iter().map(|s| s.len()).sum();
    let max_len = req.iter().map(|s| s.len()).max().unwrap_or(0);

    // Detect alphabet size to choose zero-allocation inline Small4 vs General transitions.
    let mut c2i = [255u8; 256];
    let mut sigma = 0usize;
    'alpha: for s in req {
        for &b in s {
            if c2i[b as usize] == 255 {
                if sigma == 4 {
                    sigma = 5;
                    break 'alpha;
                }
                c2i[b as usize] = sigma as u8;
                sigma += 1;
            }
        }
    }

    let (meta, edges, pref_parent, req_id) = if sigma <= 4 {
        // 1a. Zero-allocation prefix trie in Vec<[u32; 4]>.
        let mut trie_next: Vec<[u32; 4]> = Vec::with_capacity(total_len + 1);
        let mut trie_req_id: Vec<u32> = Vec::with_capacity(total_len + 1);
        trie_next.push([NONE_U32; 4]);
        trie_req_id.push(NONE_U32);

        for (sid, s) in req.iter().enumerate() {
            let mut u = 0usize;
            for &b in s {
                let ci = c2i[b as usize] as usize;
                let v = trie_next[u][ci];
                u = if v != NONE_U32 {
                    v as usize
                } else {
                    let nid = trie_next.len() as u32;
                    trie_next[u][ci] = nid;
                    trie_next.push([NONE_U32; 4]);
                    trie_req_id.push(NONE_U32);
                    nid as usize
                };
            }
            trie_req_id[u] = sid as u32;
        }

        // 2a. Trie-BFS Generalized Suffix Automaton in flat Vec<[u32; 4]>.
        let cap = (trie_next.len() * 2).min(total_len * 2 + 4);
        let mut meta: Vec<SamMeta> = Vec::with_capacity(cap);
        let mut next: Vec<[u32; 4]> = Vec::with_capacity(cap);
        let mut pref_parent: Vec<u32> = Vec::with_capacity(cap);
        let mut req_id: Vec<u32> = Vec::with_capacity(cap);
        meta.push(SamMeta {
            len: 0,
            link: -1,
            is_req: false,
        });
        next.push([NONE_U32; 4]);
        pref_parent.push(NONE_U32);
        req_id.push(NONE_U32);

        let mut sam_of_trie = vec![0u32; trie_next.len()];
        let mut q = VecDeque::with_capacity(trie_next.len());
        q.push_back(0u32);
        while let Some(u) = q.pop_front() {
            let su = sam_of_trie[u as usize];
            let row = trie_next[u as usize];
            for ci in 0..4 {
                let v = row[ci];
                if v == NONE_U32 {
                    continue;
                }
                let sv = sam_extend_small4(&mut meta, &mut next, su, ci);
                while pref_parent.len() < meta.len() {
                    pref_parent.push(NONE_U32);
                    req_id.push(NONE_U32);
                }
                sam_of_trie[v as usize] = sv;
                debug_assert_eq!(pref_parent[sv as usize], NONE_U32);
                pref_parent[sv as usize] = su;
                let rid = trie_req_id[v as usize];
                if rid != NONE_U32 {
                    meta[sv as usize].is_req = true;
                    req_id[sv as usize] = rid;
                }
                q.push_back(v);
            }
        }
        (meta, SamEdges::Small4 { next, c2i }, pref_parent, req_id)
    } else {
        // 1b. General byte-alphabet prefix trie.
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

        // 2b. Trie-BFS Generalized Suffix Automaton for general byte alphabets.
        let mut meta: Vec<SamMeta> = Vec::with_capacity(trie_next.len() * 2);
        let mut next: Vec<Vec<(u8, u32)>> = Vec::with_capacity(trie_next.len() * 2);
        let mut pref_parent: Vec<u32> = Vec::with_capacity(trie_next.len() * 2);
        let mut req_id: Vec<u32> = Vec::with_capacity(trie_next.len() * 2);
        meta.push(SamMeta {
            len: 0,
            link: -1,
            is_req: false,
        });
        next.push(Vec::new());
        pref_parent.push(NONE_U32);
        req_id.push(NONE_U32);

        let mut sam_of_trie = vec![0u32; trie_next.len()];
        let mut q = VecDeque::with_capacity(trie_next.len());
        q.push_back(0u32);
        while let Some(u) = q.pop_front() {
            let su = sam_of_trie[u as usize];
            for &(ch, v) in &trie_next[u as usize] {
                let sv = sam_extend_general(&mut meta, &mut next, su, ch);
                while pref_parent.len() < meta.len() {
                    pref_parent.push(NONE_U32);
                    req_id.push(NONE_U32);
                }
                sam_of_trie[v as usize] = sv;
                debug_assert_eq!(pref_parent[sv as usize], NONE_U32);
                pref_parent[sv as usize] = su;
                let rid = trie_req_id[v as usize];
                if rid != NONE_U32 {
                    meta[sv as usize].is_req = true;
                    req_id[sv as usize] = rid;
                }
                q.push_back(v);
            }
        }
        (meta, SamEdges::General(next), pref_parent, req_id)
    };

    // 3. Bucket-sort states by `len` ascending in O(|states| + max_len).
    let n_st = meta.len();
    let mut cnt = vec![0usize; max_len + 1];
    for st in &meta {
        cnt[st.len as usize] += 1;
    }
    for l in 1..=max_len {
        cnt[l] += cnt[l - 1];
    }
    let mut order = vec![0u32; n_st];
    for (v, st) in meta.iter().enumerate() {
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
        let r_sum = edges.sum_children(v, &m_sam);
        right_sum[v] = r_sum;
        let mut val = left_sum[v].max(r_sum);
        if meta[v].is_req && val < 1 {
            val = 1;
        }
        m_sam[v] = val;
        let lk = meta[v].link;
        if lk > 0 {
            left_sum[lk as usize] += val;
        }
    }

    // 5. Prefix-sum difference array over lengths [min_len(v), max_len(v)] -> exact W_sam!
    let mut diff = vec![0i128; max_len + 2];
    let mut n_substrings = 0usize;
    for v in 1..n_st {
        let lo = (meta[meta[v].link as usize].len + 1) as usize;
        let hi = meta[v].len as usize;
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
        meta,
        edges,
        m_sam,
        left_sum,
        right_sum,
        pref_parent,
        req_id,
    }
}

/// Fused exact `(D_A(x) - d(x)) + T_A(x)`, aborting as soon as the running sum reaches `>= limit`.
#[inline]
fn eval_da_tail_plus_ta(
    meta: &[SamMeta],
    edges: &SamEdges,
    u_sam: &[u64],
    d_sam: &[u64],
    v_x: usize,
    x_len: usize,
    pat: &[u8],
    max_len: usize,
    limit: u64,
) -> Option<u64> {
    let p = pat.len();
    let mut sum = 0u64;

    match edges {
        SamEdges::Small4 { next, c2i } => {
            // Fused mu0 == 0 pass directly on inline [u32; 4] table.
            {
                let mut cur = v_x;
                let mut lpref = x_len;
                let mut rpos = x_len % p;
                while lpref < max_len {
                    let exp_ci = c2i[pat[rpos] as usize] as usize;
                    let mult = 1u64 + ((lpref - x_len) / p) as u64;
                    let target_len = (lpref + 1) as u32;
                    let row = next[cur];
                    for ci in 0..4 {
                        if ci != exp_ci {
                            let nxt = row[ci];
                            if nxt != NONE_U32 {
                                let nu = u_sam[nxt as usize];
                                if nu > 0 && meta[nxt as usize].len == target_len {
                                    sum = sum.saturating_add(mult.saturating_mul(nu));
                                    if sum >= limit {
                                        return None;
                                    }
                                }
                            }
                        }
                    }
                    let next_on_path = row[exp_ci];
                    if next_on_path == NONE_U32 {
                        break;
                    }
                    cur = next_on_path as usize;
                    let dv = d_sam[cur];
                    if dv > 0 {
                        sum = sum.saturating_add(dv);
                        if sum >= limit {
                            return None;
                        }
                    }
                    lpref += 1;
                    rpos += 1;
                    if rpos == p {
                        rpos = 0;
                    }
                }
            }

            if x_len >= max_len || p <= 1 {
                return Some(sum);
            }
            let max_mu = (max_len - 1 - x_len).min(p - 1);
            for mu0 in 1..=max_mu {
                let min_lpref = x_len + mu0;
                let mut cur = 0usize;
                let mut lpref = 0usize;
                let mut rpos = p - mu0;
                while lpref < max_len {
                    let exp_ci = c2i[pat[rpos] as usize] as usize;
                    let row = next[cur];
                    if lpref >= min_lpref {
                        let mult = 1u64 + ((lpref - min_lpref) / p) as u64;
                        let target_len = (lpref + 1) as u32;
                        for ci in 0..4 {
                            if ci != exp_ci {
                                let nxt = row[ci];
                                if nxt != NONE_U32 {
                                    let nu = u_sam[nxt as usize];
                                    if nu > 0 && meta[nxt as usize].len == target_len {
                                        sum = sum.saturating_add(mult.saturating_mul(nu));
                                        if sum >= limit {
                                            return None;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let next_on_path = row[exp_ci];
                    if next_on_path == NONE_U32 {
                        break;
                    }
                    cur = next_on_path as usize;
                    lpref += 1;
                    rpos += 1;
                    if rpos == p {
                        rpos = 0;
                    }
                }
                if lpref < min_lpref {
                    break;
                }
            }
            Some(sum)
        }
        SamEdges::General(adj) => {
            {
                let mut cur = v_x;
                let mut lpref = x_len;
                let mut rpos = x_len % p;
                while lpref < max_len {
                    let expected = pat[rpos];
                    let mult = 1u64 + ((lpref - x_len) / p) as u64;
                    let target_len = (lpref + 1) as u32;
                    let mut next_on_path = NONE_U32;
                    for &(ch, nxt) in &adj[cur] {
                        if ch == expected {
                            next_on_path = nxt;
                        } else {
                            let nu = u_sam[nxt as usize];
                            if nu > 0 && meta[nxt as usize].len == target_len {
                                sum = sum.saturating_add(mult.saturating_mul(nu));
                                if sum >= limit {
                                    return None;
                                }
                            }
                        }
                    }
                    if next_on_path == NONE_U32 {
                        break;
                    }
                    cur = next_on_path as usize;
                    let dv = d_sam[cur];
                    if dv > 0 {
                        sum = sum.saturating_add(dv);
                        if sum >= limit {
                            return None;
                        }
                    }
                    lpref += 1;
                    rpos += 1;
                    if rpos == p {
                        rpos = 0;
                    }
                }
            }

            if x_len >= max_len || p <= 1 {
                return Some(sum);
            }
            let max_mu = (max_len - 1 - x_len).min(p - 1);
            for mu0 in 1..=max_mu {
                let min_lpref = x_len + mu0;
                let mut cur = 0usize;
                let mut lpref = 0usize;
                let mut rpos = p - mu0;
                while lpref < max_len {
                    let expected = pat[rpos];
                    let mut next_on_path = NONE_U32;
                    if lpref >= min_lpref {
                        let mult = 1u64 + ((lpref - min_lpref) / p) as u64;
                        let target_len = (lpref + 1) as u32;
                        for &(ch, nxt) in &adj[cur] {
                            if ch == expected {
                                next_on_path = nxt;
                            } else {
                                let nu = u_sam[nxt as usize];
                                if nu > 0 && meta[nxt as usize].len == target_len {
                                    sum = sum.saturating_add(mult.saturating_mul(nu));
                                    if sum >= limit {
                                        return None;
                                    }
                                }
                            }
                        }
                    } else if let Some(nxt) = gen_get(adj, cur, expected) {
                        next_on_path = nxt;
                    }
                    if next_on_path == NONE_U32 {
                        break;
                    }
                    cur = next_on_path as usize;
                    lpref += 1;
                    rpos += 1;
                    if rpos == p {
                        rpos = 0;
                    }
                }
                if lpref < min_lpref {
                    break;
                }
            }
            Some(sum)
        }
    }
}

impl SamModel {
    /// Computes the exact double-stranded lower bound
    /// `W_sam_RC = max_{1 <= l <= max_len, S_2(l) > 0} ((l - 1) + ceil(S_2(l) / 2))`
    /// when `self` was built on `preprocess_linear(S U rc(S))`.
    pub fn w_sam_rc_half(&self) -> usize {
        let n_st = self.meta.len();
        if n_st <= 1 {
            return 0;
        }
        let max_len = self.meta.iter().map(|s| s.len as usize).max().unwrap_or(0);
        if max_len == 0 {
            return 0;
        }
        let mut diff = vec![0i128; max_len + 2];
        for v in 1..n_st {
            let lo = (self.meta[self.meta[v].link as usize].len + 1) as usize;
            let hi = self.meta[v].len as usize;
            let mv = self.m_sam[v] as i128;
            if mv > 0 {
                diff[lo] += mv;
                diff[hi + 1] -= mv;
            }
        }
        let mut cur = 0i128;
        let mut best = 0usize;
        for l in 1..=max_len {
            cur += diff[l];
            if cur > 0 {
                let half_ceil = ((cur as usize) + 1) / 2;
                let cand = (l - 1) + half_ceil;
                if cand > best {
                    best = cand;
                }
            }
        }
        best
    }

    /// Computes the exact circular double-stranded lower bound
    /// `W_sam_RC_cyc = max_{1 <= l <= max_len, S_2(l) > 0} ceil(S_2(l) / 2)`
    /// when `self` was built on `preprocess_linear(S U rc(S))`.
    /// Sound for Circular DNA-RC because every circular string `W` of length `L` has exactly `2*L`
    /// starting positions across `(W^infty, rc(W)^infty)` at every substring length `l >= 1`,
    /// with zero open-end boundary loss.
    pub fn w_sam_rc_cyc_half(&self) -> usize {
        let n_st = self.meta.len();
        if n_st <= 1 {
            return 0;
        }
        let max_len = self.meta.iter().map(|s| s.len as usize).max().unwrap_or(0);
        if max_len == 0 {
            return 0;
        }
        let mut diff = vec![0i128; max_len + 2];
        for v in 1..n_st {
            let lo = (self.meta[self.meta[v].link as usize].len + 1) as usize;
            let hi = self.meta[v].len as usize;
            let mv = self.m_sam[v] as i128;
            if mv > 0 {
                diff[lo] += mv;
                diff[hi + 1] -= mv;
            }
        }
        let mut cur = 0i128;
        let mut best = 0usize;
        for l in 1..=max_len {
            cur += diff[l];
            if cur > 0 {
                let half_ceil = ((cur as usize) + 1) / 2;
                if half_ceil > best {
                    best = half_ceil;
                }
            }
        }
        best
    }

    /// Computes the exact substring-complexity spectrum `|V_m|` (`1 <= m <= max_len`),
    /// `delta_sup = max_m |V_m|`, exact reduced rational Kempa–Prezza `delta_kp = max_m (|V_m| / m)`,
    /// and `lb_from_v = max_m (|V_m| + m - 1)` in `O(n_states + max_len)` time.
    pub fn substring_complexity_spectrum(&self) -> SubstringComplexity {
        let n_st = self.meta.len();
        if n_st <= 1 {
            return SubstringComplexity {
                max_len: 0,
                total_distinct: 0,
                delta_sup: 0,
                delta_sup_m: 0,
                delta_kp_num: 0,
                delta_kp_den: 1,
                delta_kp_m: 0,
                lb_from_v: 0,
                v_counts: vec![0],
            };
        }
        let max_len = self.meta.iter().map(|s| s.len as usize).max().unwrap_or(0);
        let mut diff = vec![0i64; max_len + 2];
        for v in 1..n_st {
            let lo = (self.meta[self.meta[v].link as usize].len + 1) as usize;
            let hi = self.meta[v].len as usize;
            if lo <= hi && lo <= max_len {
                diff[lo] += 1;
                diff[hi.min(max_len) + 1] -= 1;
            }
        }
        let mut v_counts = vec![0usize; max_len + 1];
        let mut cur = 0i64;
        let mut total_distinct = 0usize;
        let mut delta_sup = 0usize;
        let mut delta_sup_m = 0usize;
        let mut kp_num = 0u128;
        let mut kp_den = 1u128;
        let mut kp_m = 0usize;
        let mut lb_from_v = 0usize;

        for m in 1..=max_len {
            cur += diff[m];
            let vm = cur.max(0) as usize;
            v_counts[m] = vm;
            total_distinct += vm;
            if vm > delta_sup {
                delta_sup = vm;
                delta_sup_m = m;
            }
            if (vm as u128) * kp_den > kp_num * (m as u128) {
                kp_num = vm as u128;
                kp_den = m as u128;
                kp_m = m;
            }
            let cand_lb = vm + m - 1;
            if cand_lb > lb_from_v {
                lb_from_v = cand_lb;
            }
        }
        if kp_num > 0 {
            let g = gcd_u128_sam(kp_num, kp_den);
            kp_num /= g;
            kp_den /= g;
        }
        SubstringComplexity {
            max_len,
            total_distinct,
            delta_sup,
            delta_sup_m,
            delta_kp_num: kp_num,
            delta_kp_den: kp_den,
            delta_kp_m: kp_m,
            lb_from_v,
            v_counts,
        }
    }

    /// Applies the exact OpenAI Section 2 period rule in place on the already-built
    /// Generalized Suffix Automaton using the prefix/suffix overlap-support restriction
    /// (`O(L)` memory, zero `O(L^2)` substring enumeration) with zero-dependency
    /// `std::thread::scope` parallelism across independent length-level states and triggers.
    ///
    /// After this call, `self.bounds.w_sam_1 == W` and `self.bounds.w_sam == W_max` match
    /// the exact full-vocabulary OpenAI forced counts bit-for-bit, and `self.solve_euler`
    /// extracts the Euler tour of the strengthened degree-balanced multigraph `G(m)`.
    /// Returns `true` if `w_sam` or `w_sam_1` strictly increased.
    pub fn apply_period_rule(&mut self, req: &[Vec<u8>]) -> bool {
        let n_st = self.meta.len();
        if req.is_empty() || n_st <= 1 {
            return false;
        }
        let old_w1 = self.bounds.w_sam_1;
        let old_wmax = self.bounds.w_sam;
        let max_len = req.iter().map(|s| s.len()).max().unwrap_or(0);
        if max_len < 2 {
            return false;
        }

        // 1. Mark suffix states `in_q` by walking `link` from every required-string state.
        let mut in_q = vec![false; n_st];
        for v in 1..n_st {
            if self.meta[v].is_req {
                let mut cur = v as i32;
                while cur > 0 && !in_q[cur as usize] {
                    in_q[cur as usize] = true;
                    cur = self.meta[cur as usize].link;
                }
            }
        }

        // 2. Map every prefix state `v` to a representative required string `src_req[v]`
        //    so `w_1(v) == &req[src_req[v]][..meta[v].len]` in O(1) without allocating strings.
        let mut src_req = vec![NONE_U32; n_st];
        for (sid, s) in req.iter().enumerate() {
            let mut cur = 0usize;
            for (step_idx, &b) in s.iter().enumerate() {
                cur = self.edges.get(cur, b).expect("SAM missing prefix byte") as usize;
                debug_assert_eq!(self.meta[cur].len as usize, step_idx + 1);
                if src_req[cur] == NONE_U32 {
                    src_req[cur] = sid as u32;
                }
            }
        }

        let mut is_overlap = vec![false; n_st];
        let mut n_overlaps = 0usize;
        for v in 1..n_st {
            if in_q[v] && src_req[v] != NONE_U32 {
                is_overlap[v] = true;
                n_overlaps += 1;
            }
        }
        if n_overlaps == 0 {
            return false;
        }

        // 3. Bucket-sort SAM states into contiguous length ranges `level_off[l]..level_off[l+1]`.
        let mut level_cnt = vec![0usize; max_len + 1];
        for st in &self.meta {
            level_cnt[st.len as usize] += 1;
        }
        let mut level_off = vec![0usize; max_len + 2];
        for l in 0..=max_len {
            level_off[l + 1] = level_off[l] + level_cnt[l];
        }
        let mut order = vec![0u32; n_st];
        let mut pos = level_off[..=max_len].to_vec();
        for (v, st) in self.meta.iter().enumerate() {
            let l = st.len as usize;
            order[pos[l]] = v as u32;
            pos[l] += 1;
        }

        // 4. Bottom-up forced counts by strictly decreasing length with exact period rule.
        let mut m_sam = vec![0u64; n_st];
        let mut left_sum = vec![0u64; n_st];
        let mut right_sum = vec![0u64; n_st];
        let mut u_sam = vec![0u64; n_st];
        let mut d_sam = vec![0u64; n_st];
        let mut trig_head = vec![NONE_U32; n_st];
        let mut trig_pool: Vec<(u32, u32, u32)> = Vec::new(); // (p_state, k, next_idx)

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8);
        let allow_par = n_threads > 1 && n_st >= 32_768;

        let mut pi = vec![0usize; max_len + 1];
        let mut prefix_states = vec![0u32; max_len + 1];
        let mut trigs_buf: Vec<(u32, u32)> = Vec::new();
        let mut best_k_buf: Vec<(u32, u32)> = Vec::new();

        for length in (1..=max_len).rev() {
            let level = &order[level_off[length]..level_off[length + 1]];
            if level.is_empty() {
                continue;
            }

            // Decide whether this level has enough independent work to parallelize across states.
            let mut active_in_level = 0usize;
            if allow_par && level.len() >= 128 {
                for &v_u32 in level {
                    let v = v_u32 as usize;
                    if is_overlap[v] && (trig_head[v] != NONE_U32 || self.meta[v].is_req) {
                        active_in_level += 1;
                        if active_in_level >= 64 {
                            break;
                        }
                    }
                }
            }

            if allow_par && active_in_level >= 64 {
                let meta_ref = &self.meta;
                let edges_ref = &self.edges;
                let m_ref = &m_sam;
                let ls_ref = &left_sum;
                let u_ref = &u_sam;
                let d_ref = &d_sam;
                let ov_ref = &is_overlap;
                let sr_ref = &src_req;
                let th_ref = &trig_head;
                let tp_ref = &trig_pool;

                let chunk_size = (level.len() + n_threads - 1) / n_threads;
                let chunk_outs: Vec<(Vec<(usize, u64, u64)>, Vec<(usize, u32, u32)>)> =
                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(n_threads);
                        for chunk in level.chunks(chunk_size) {
                            handles.push(s.spawn(move || {
                                let mut pi_l = vec![0usize; length + 1];
                                let mut ps_l = vec![0u32; length + 1];
                                let mut tb_l: Vec<(u32, u32)> = Vec::new();
                                let mut bk_l: Vec<(u32, u32)> = Vec::new();
                                let mut vals = Vec::with_capacity(chunk.len());
                                let mut emits: Vec<(usize, u32, u32)> = Vec::new();

                                for &v_u32 in chunk {
                                    let v = v_u32 as usize;
                                    let r_sum = edges_ref.sum_children(v, m_ref);
                                    let mut val = ls_ref[v].max(r_sum);
                                    if meta_ref[v].is_req && val < 1 {
                                        val = 1;
                                    }

                                    if ov_ref[v] && th_ref[v] != NONE_U32 {
                                        tb_l.clear();
                                        let mut cur_t = th_ref[v];
                                        while cur_t != NONE_U32 {
                                            let (ps, k, nxt) = tp_ref[cur_t as usize];
                                            tb_l.push((ps, k));
                                            cur_t = nxt;
                                        }
                                        tb_l.sort_unstable();
                                        bk_l.clear();
                                        for &(p_state, k) in &tb_l {
                                            if let Some(last) = bk_l.last_mut() {
                                                if last.0 == p_state {
                                                    if k > last.1 {
                                                        last.1 = k;
                                                    }
                                                    continue;
                                                }
                                            }
                                            bk_l.push((p_state, k));
                                        }
                                        for &(p_state, k) in &bk_l {
                                            if r_sum + (k as u64) <= val {
                                                continue;
                                            }
                                            let max_possible = r_sum + (k as u64) + 1;
                                            let limit = max_possible - val;
                                            let p_len = meta_ref[p_state as usize].len as usize;
                                            let pat =
                                                &req[sr_ref[p_state as usize] as usize][..p_len];
                                            if let Some(bs) = eval_da_tail_plus_ta(
                                                meta_ref, edges_ref, u_ref, d_ref, v, length, pat,
                                                max_len, limit,
                                            ) {
                                                let cand = max_possible - bs;
                                                if cand > val {
                                                    val = cand;
                                                }
                                            }
                                        }
                                    }

                                    let uv = val - ls_ref[v];
                                    let dv = val - r_sum;
                                    vals.push((v, val, r_sum));

                                    if ov_ref[v] && length >= 2 && uv > 0 && dv > 0 {
                                        let wb = &req[sr_ref[v] as usize][..length];
                                        pi_l[0] = 0;
                                        let mut j = 0usize;
                                        for i in 1..length {
                                            while j > 0 && wb[i] != wb[j] {
                                                j = pi_l[j - 1];
                                            }
                                            if wb[i] == wb[j] {
                                                j += 1;
                                            }
                                            pi_l[i] = j;
                                        }
                                        if pi_l[length - 1] > 0 {
                                            let mut cur = 0u32;
                                            ps_l[0] = 0;
                                            for i in 0..length {
                                                cur = edges_ref.get(cur as usize, wb[i]).unwrap();
                                                ps_l[i + 1] = cur;
                                            }
                                            let mut b = pi_l[length - 1];
                                            while b > 0 {
                                                let p = length - b;
                                                let q = p - pi_l[p - 1];
                                                if p % q == 0 && q < p {
                                                    b = pi_l[b - 1];
                                                    continue;
                                                }
                                                let p_state = ps_l[p];
                                                let mut k = 1usize;
                                                while k * p < length {
                                                    let tw = ps_l[length - k * p] as usize;
                                                    emits.push((tw, p_state, k as u32));
                                                    k += 1;
                                                }
                                                b = pi_l[b - 1];
                                            }
                                        }
                                    }
                                }
                                (vals, emits)
                            }));
                        }
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });

                for (vals, emits) in chunk_outs {
                    for (v, val, r_sum) in vals {
                        right_sum[v] = r_sum;
                        m_sam[v] = val;
                        u_sam[v] = val - left_sum[v];
                        d_sam[v] = val - r_sum;
                        let lk = self.meta[v].link;
                        if lk > 0 {
                            left_sum[lk as usize] += val;
                        }
                    }
                    for (tw, p_state, k) in emits {
                        debug_assert!(is_overlap[tw]);
                        let idx = trig_pool.len() as u32;
                        trig_pool.push((p_state, k, trig_head[tw]));
                        trig_head[tw] = idx;
                    }
                }
                continue;
            }

            // Sequential level (with parallel fan-out across pending triggers on hot short states).
            for &v_u32 in level {
                let v = v_u32 as usize;
                let r_sum = self.edges.sum_children(v, &m_sam);
                right_sum[v] = r_sum;

                let mut val = left_sum[v].max(r_sum);
                if self.meta[v].is_req && val < 1 {
                    val = 1;
                }

                if is_overlap[v] && trig_head[v] != NONE_U32 {
                    trigs_buf.clear();
                    let mut cur_t = trig_head[v];
                    while cur_t != NONE_U32 {
                        let (ps, k, nxt) = trig_pool[cur_t as usize];
                        trigs_buf.push((ps, k));
                        cur_t = nxt;
                    }
                    trigs_buf.sort_unstable();
                    best_k_buf.clear();
                    for &(p_state, k) in &trigs_buf {
                        if let Some(last) = best_k_buf.last_mut() {
                            if last.0 == p_state {
                                if k > last.1 {
                                    last.1 = k;
                                }
                                continue;
                            }
                        }
                        best_k_buf.push((p_state, k));
                    }

                    if allow_par && best_k_buf.len() >= 64 {
                        let meta_ref = &self.meta;
                        let edges_ref = &self.edges;
                        let u_ref = &u_sam;
                        let d_ref = &d_sam;
                        let sr_ref = &src_req;
                        let init_val = val;
                        let chunk_size = (best_k_buf.len() + n_threads - 1) / n_threads;
                        let best_par = std::thread::scope(|s| {
                            let mut handles = Vec::with_capacity(n_threads);
                            for chunk in best_k_buf.chunks(chunk_size) {
                                handles.push(s.spawn(move || {
                                    let mut local_val = init_val;
                                    for &(p_state, k) in chunk {
                                        if r_sum + (k as u64) <= local_val {
                                            continue;
                                        }
                                        let max_possible = r_sum + (k as u64) + 1;
                                        let limit = max_possible - local_val;
                                        let p_len = meta_ref[p_state as usize].len as usize;
                                        let pat = &req[sr_ref[p_state as usize] as usize][..p_len];
                                        if let Some(bs) = eval_da_tail_plus_ta(
                                            meta_ref, edges_ref, u_ref, d_ref, v, length, pat,
                                            max_len, limit,
                                        ) {
                                            let cand = max_possible - bs;
                                            if cand > local_val {
                                                local_val = cand;
                                            }
                                        }
                                    }
                                    local_val
                                }));
                            }
                            handles
                                .into_iter()
                                .map(|h| h.join().unwrap())
                                .max()
                                .unwrap_or(init_val)
                        });
                        if best_par > val {
                            val = best_par;
                        }
                    } else {
                        for &(p_state, k) in &best_k_buf {
                            if r_sum + (k as u64) <= val {
                                continue;
                            }
                            let max_possible = r_sum + (k as u64) + 1;
                            let limit = max_possible - val;
                            let p_len = self.meta[p_state as usize].len as usize;
                            let pat = &req[src_req[p_state as usize] as usize][..p_len];
                            if let Some(blocked_surplus) = eval_da_tail_plus_ta(
                                &self.meta,
                                &self.edges,
                                &u_sam,
                                &d_sam,
                                v,
                                length,
                                pat,
                                max_len,
                                limit,
                            ) {
                                let cand = max_possible - blocked_surplus;
                                if cand > val {
                                    val = cand;
                                }
                            }
                        }
                    }
                }

                m_sam[v] = val;
                u_sam[v] = val - left_sum[v];
                d_sam[v] = val - r_sum;
                let lk = self.meta[v].link;
                if lk > 0 {
                    left_sum[lk as usize] += val;
                }

                // Shift-Lemma filter (Lemma 3.1): only overlap states with u(v) > 0 && d(v) > 0.
                if is_overlap[v] && length >= 2 && u_sam[v] > 0 && d_sam[v] > 0 {
                    let wb = &req[src_req[v] as usize][..length];
                    pi[0] = 0;
                    let mut j = 0usize;
                    for i in 1..length {
                        while j > 0 && wb[i] != wb[j] {
                            j = pi[j - 1];
                        }
                        if wb[i] == wb[j] {
                            j += 1;
                        }
                        pi[i] = j;
                    }
                    if pi[length - 1] > 0 {
                        let mut cur = 0u32;
                        prefix_states[0] = 0;
                        for i in 0..length {
                            cur = self.edges.get(cur as usize, wb[i]).unwrap();
                            prefix_states[i + 1] = cur;
                        }
                        let mut b = pi[length - 1];
                        while b > 0 {
                            let p = length - b;
                            let q = p - pi[p - 1];
                            if p % q == 0 && q < p {
                                b = pi[b - 1];
                                continue;
                            }
                            let p_state = prefix_states[p];
                            let mut k = 1usize;
                            while k * p < length {
                                let tw = prefix_states[length - k * p] as usize;
                                debug_assert!(is_overlap[tw]);
                                let idx = trig_pool.len() as u32;
                                trig_pool.push((p_state, k as u32, trig_head[tw]));
                                trig_head[tw] = idx;
                                k += 1;
                            }
                            b = pi[b - 1];
                        }
                    }
                }
            }
        }

        // 5. Recompute exact W and W_max via the length difference array.
        let mut diff = vec![0i128; max_len + 2];
        for v in 1..n_st {
            let lo = (self.meta[self.meta[v].link as usize].len + 1) as usize;
            let hi = self.meta[v].len as usize;
            let mv = m_sam[v] as i128;
            if mv > 0 {
                diff[lo] += mv;
                diff[hi + 1] -= mv;
            }
        }
        let mut cur = 0i128;
        let mut w_1 = 0usize;
        let mut w_max = 0usize;
        for l in 1..=max_len {
            cur += diff[l];
            if cur > 0 {
                let s_l = cur as usize;
                if l == 1 {
                    w_1 = s_l;
                }
                let cand = (l - 1) + s_l;
                if cand > w_max {
                    w_max = cand;
                }
            }
        }

        self.m_sam = m_sam;
        self.left_sum = left_sum;
        self.right_sum = right_sum;
        self.bounds.w_sam_1 = w_1;
        self.bounds.w_sam = w_max;
        w_max > old_wmax || w_1 > old_w1
    }

    /// Extracts a superstring in O(L) time and O(L) memory from the exact balanced base
    /// multigraph `G(m)` compressed onto the Generalized Suffix Automaton states, using a
    /// zero-allocation CSR adjacency table for Hierholzer decomposition plus `O(L)` 2-cut
    /// cycle splicing into internal trail edges.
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

        let n_st = self.meta.len();
        let mut slot_deg = vec![0u32; n_st];
        let mut total_up: u64 = 0;

        #[cfg(debug_assertions)]
        let mut indeg = vec![0u64; n_st];
        #[cfg(debug_assertions)]
        let mut outdeg = vec![0u64; n_st];

        for v in 1..n_st {
            let mv = self.m_sam[v];
            if mv == 0 {
                continue;
            }
            let u = mv - self.left_sum[v];
            if u > 0 {
                let p = self.pref_parent[v] as usize;
                assert!(p != NONE_U32 as usize, "u_0(v) > 0 on non-prefix SAM state {}", v);
                slot_deg[p] += 1;
                total_up += u;
                #[cfg(debug_assertions)]
                {
                    outdeg[p] += u;
                    indeg[v] += u;
                }
            }
            let d = mv - self.right_sum[v];
            if d > 0 {
                slot_deg[v] += 1;
                #[cfg(debug_assertions)]
                {
                    let lk = self.meta[v].link as usize;
                    outdeg[v] += d;
                    indeg[lk] += d;
                }
            }
        }

        #[cfg(debug_assertions)]
        {
            assert_eq!(indeg, outdeg, "G_sam is not degree-balanced!");
            assert_eq!(total_up as usize, self.bounds.w_sam_1);
        }

        // Build flat CSR adjacency (zero per-state Vec allocations).
        let mut off = vec![0u32; n_st + 1];
        for i in 0..n_st {
            off[i + 1] = off[i] + slot_deg[i];
        }
        let total_slots = off[n_st] as usize;
        let mut adj_dst = vec![0u32; total_slots];
        let mut adj_cnt = vec![0u64; total_slots];
        let mut fill_pos = off[..n_st].to_vec();

        for v in 1..n_st {
            let mv = self.m_sam[v];
            if mv == 0 {
                continue;
            }
            let u = mv - self.left_sum[v];
            if u > 0 {
                let p = self.pref_parent[v] as usize;
                let idx = fill_pos[p] as usize;
                adj_dst[idx] = v as u32;
                adj_cnt[idx] = u;
                fill_pos[p] += 1;
            }
            let d = mv - self.right_sum[v];
            if d > 0 {
                let lk = self.meta[v].link as u32;
                let idx = fill_pos[v] as usize;
                adj_dst[idx] = lk;
                adj_cnt[idx] = d;
                fill_pos[v] += 1;
            }
        }
        drop(slot_deg);
        drop(fill_pos);

        // Sort vertices by `len` ascending so each disconnected component starts at its shortest vertex.
        let max_len = self.meta.iter().map(|s| s.len as usize).max().unwrap_or(0);
        let mut cnt = vec![0usize; max_len + 1];
        for st in &self.meta {
            cnt[st.len as usize] += 1;
        }
        for l in 1..=max_len {
            cnt[l] += cnt[l - 1];
        }
        let mut by_len_asc = vec![0u32; n_st];
        for (v, st) in self.meta.iter().enumerate() {
            let l = st.len as usize;
            cnt[l] -= 1;
            by_len_asc[cnt[l]] = v as u32;
        }

        // Hierholzer Eulerian decomposition on CSR.
        let mut ptr = off[..n_st].to_vec();
        let mut seen_req = vec![false; n];
        let mut trails: Vec<Vec<usize>> = Vec::new();
        let mut cycs: Vec<Vec<usize>> = Vec::new();
        let mut stack_v: Vec<usize> = Vec::new();
        let mut circuit_v: Vec<usize> = Vec::new();

        for &start_u32 in &by_len_asc {
            let start = start_u32 as usize;
            let start_end = off[start + 1];
            while ptr[start] < start_end && adj_cnt[ptr[start] as usize] == 0 {
                ptr[start] += 1;
            }
            if ptr[start] >= start_end {
                continue;
            }
            stack_v.clear();
            circuit_v.clear();
            stack_v.push(start);
            while let Some(&u) = stack_v.last() {
                let u_end = off[u + 1];
                while ptr[u] < u_end && adj_cnt[ptr[u] as usize] == 0 {
                    ptr[u] += 1;
                }
                if ptr[u] < u_end {
                    let ei = ptr[u] as usize;
                    adj_cnt[ei] -= 1;
                    let nxt = adj_dst[ei] as usize;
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

        // O(L) 2-cut splicing of disconnected periodic cycles into internal edges of `trails`.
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

        let contigs: Vec<Vec<u8>> = comp_orders.iter().map(|ord| merge_order(ord)).collect();
        let contigs_req = preprocess_linear(&contigs);
        let (_, ordered_contigs) = solve_greedy_linear(&contigs_req);
        let rot_contigs = best_cyclic_rotation(&ordered_contigs);
        let sup_contigs = merge_order(&rot_contigs);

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
        let mut cyc_items: Vec<(usize, usize, usize)> = Vec::new();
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

        let mut chosen: Vec<(isize, usize, usize, usize, usize)> = Vec::new();
        for (cid, opt) in best_for_cyc.into_iter().enumerate() {
            if let Some((sav, ti, pi, x_pos)) = opt {
                chosen.push((sav, ti, pi, cid, x_pos));
            }
        }
        if chosen.is_empty() {
            break;
        }
        chosen.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.3.cmp(&b.3)));

        let mut used_edge: std::collections::HashSet<(usize, usize)> =
            std::collections::HashSet::new();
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
