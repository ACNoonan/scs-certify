//! Linear-time, linear-memory O(L) preprocessing (`preprocess_linear`) and
//! Ukkonen/Aho-Corasick Greedy (`solve_greedy_linear`), with zero O(n^2) matrices.
//!
//! Together with `sam::compute_w_sam`, this gives a strictly O(L) memory pipeline
//! capable of certifying 50,000+ reads or multi-megabyte string sets.

use std::collections::{HashSet, VecDeque};

use crate::improve::merge_order;
use crate::sparse3opt::Candidates;

const NONE: u32 = u32::MAX;

/// Compact prefix trie + Aho-Corasick failure automaton for arbitrary byte alphabets.
struct AcTrie {
    /// Transitions per node (sorted small Vec; avg out-degree < 1.5).
    next: Vec<Vec<(u8, u32)>>,
    fail: Vec<u32>,
    /// Depth (prefix length) of each node.
    depth: Vec<u32>,
    /// Terminal string id at this node (NONE if not a string end).
    term: Vec<u32>,
    /// Nearest proper suffix node that has `term != NONE` (dictionary suffix link).
    dict: Vec<u32>,
    /// Terminal node for each string `i`.
    end_node: Vec<u32>,
}

impl AcTrie {
    fn build(strings: &[Vec<u8>]) -> Self {
        let total_len: usize = strings.iter().map(|s| s.len()).sum();
        let mut next: Vec<Vec<(u8, u32)>> = Vec::with_capacity(total_len + 1);
        let mut depth: Vec<u32> = Vec::with_capacity(total_len + 1);
        let mut term: Vec<u32> = Vec::with_capacity(total_len + 1);
        next.push(Vec::new());
        depth.push(0);
        term.push(NONE);

        let mut end_node = vec![0u32; strings.len()];
        for (sid, s) in strings.iter().enumerate() {
            let mut u = 0usize;
            for &b in s {
                let found = next[u].iter().find(|&&(c, _)| c == b).map(|&(_, v)| v);
                u = match found {
                    Some(v) => v as usize,
                    None => {
                        let nid = next.len() as u32;
                        next[u].push((b, nid));
                        next.push(Vec::new());
                        depth.push(depth[u] + 1);
                        term.push(NONE);
                        nid as usize
                    }
                };
            }
            term[u] = sid as u32;
            end_node[sid] = u as u32;
        }

        // Sort children by byte for deterministic DFS order and fast lookup.
        for adj in &mut next {
            adj.sort_unstable_by_key(|&(c, _)| c);
        }

        let n_nodes = next.len();
        let mut fail = vec![0u32; n_nodes];
        let mut dict = vec![0u32; n_nodes];
        let mut q = VecDeque::with_capacity(n_nodes);

        // Helper: binary search transition on sorted `next[u]`.
        let step = |next: &[Vec<(u8, u32)>], u: usize, ch: u8| -> Option<u32> {
            next[u]
                .binary_search_by_key(&ch, |&(c, _)| c)
                .ok()
                .map(|idx| next[u][idx].1)
        };

        for &(_, v) in &next[0] {
            fail[v as usize] = 0;
            dict[v as usize] = 0;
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
                let fv = step(&next, f as usize, ch).unwrap_or(0);
                fail[v as usize] = fv;
                dict[v as usize] = if term[fv as usize] != NONE {
                    fv
                } else {
                    dict[fv as usize]
                };
                q.push_back(v);
            }
        }

        AcTrie {
            next,
            fail,
            depth,
            term,
            dict,
            end_node,
        }
    }

    #[inline]
    fn goto(&self, u: usize, ch: u8) -> Option<u32> {
        self.next[u]
            .binary_search_by_key(&ch, |&(c, _)| c)
            .ok()
            .map(|idx| self.next[u][idx].1)
    }
}

/// Linear-time O(L log n) substring-free preprocessing, returning the exact same sorted
/// vector of required strings as `strings::preprocess`, without an O(n^2) containment loop.
pub fn preprocess_linear(strings: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut unique: Vec<Vec<u8>> = strings.iter().filter(|s| !s.is_empty()).cloned().collect();
    unique.sort();
    unique.dedup();
    if unique.len() <= 1 {
        return unique;
    }
    // Equal-length unique strings are automatically substring-free (no AC trie needed).
    let first_len = unique[0].len();
    if unique.iter().all(|s| s.len() == first_len) {
        return unique;
    }

    let ac = AcTrie::build(&unique);
    let m = unique.len();
    let mut contained = vec![false; m];
    // Track nodes whose `dict` chain has already been fully marked so total dict walks are O(|nodes|).
    let mut dict_visited = vec![false; ac.next.len()];

    for (sid, s) in unique.iter().enumerate() {
        let mut u = 0usize;
        let slen = s.len();
        for (pos, &b) in s.iter().enumerate() {
            // Since `s` is in the trie, following its own prefix transitions always succeeds.
            u = ac.goto(u, b).unwrap() as usize;
            // Proper prefix match: if we're not at the end of `s`, a terminal here is a proper substring.
            if pos + 1 < slen && ac.term[u] != NONE {
                contained[ac.term[u] as usize] = true;
            }
            // Proper suffix matches via dictionary suffix links.
            let mut d = ac.dict[u] as usize;
            while d != 0 && !dict_visited[d] {
                dict_visited[d] = true;
                let tid = ac.term[d] as usize;
                if tid != sid {
                    contained[tid] = true;
                }
                d = ac.dict[d] as usize;
            }
        }
    }

    unique
        .into_iter()
        .enumerate()
        .filter(|&(i, _)| !contained[i])
        .map(|(_, s)| s)
        .collect()
}

fn find_next_free(parent: &mut [usize], mut x: usize) -> usize {
    let mut root = x;
    while parent[root] != root {
        root = parent[root];
    }
    while parent[x] != root {
        let nxt = parent[x];
        parent[x] = root;
        x = nxt;
    }
    root
}

/// Linear-time O(L * alpha(n)) path-Greedy superstring solver (Ukkonen 1990 / Aho-Corasick).
///
/// Expects a substring-free slice `req` (call `preprocess_linear` first).
/// Returns `(superstring, order)` where `order` is the merged permutation of `req`.
/// Zero O(n^2) memory: uses only the Aho-Corasick prefix trie and a DSU skip array.
pub fn solve_greedy_linear(req: &[Vec<u8>]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let (order, _) = solve_greedy_candidates(req, 0);
    let order: Vec<Vec<u8>> = order.into_iter().map(|i| req[i].clone()).collect();
    (merge_order(&order), order)
}

/// `solve_greedy_linear` as indices into `req`, plus each string's `per_string` largest-overlap
/// successors, read off the same automaton.
pub fn solve_greedy_candidates(req: &[Vec<u8>], per_string: usize) -> (Vec<usize>, Candidates) {
    let n = req.len();
    if n <= 1 {
        return ((0..n).collect(), vec![Vec::new(); n]);
    }

    let ac = AcTrie::build(req);
    let n_nodes = ac.next.len();
    let max_len = req.iter().map(|s| s.len()).max().unwrap_or(0);

    // 1. Iterative DFS on prefix trie to assign each terminal string a contiguous subtree range
    //    [tin[w], tout[w]) over DFS-ordered string positions 0..n.
    let mut tin = vec![0usize; n_nodes];
    let mut tout = vec![0usize; n_nodes];
    let mut pos_to_str = vec![0usize; n];
    let mut timer = 0usize;
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(n_nodes);
    stack.push((0, 0));
    while let Some((u, child_idx)) = stack.pop() {
        if child_idx == 0 {
            tin[u] = timer;
            if ac.term[u] != NONE {
                pos_to_str[timer] = ac.term[u] as usize;
                timer += 1;
            }
        }
        if child_idx < ac.next[u].len() {
            let v = ac.next[u][child_idx].1 as usize;
            stack.push((u, child_idx + 1));
            stack.push((v, 0));
        } else {
            tout[u] = timer;
        }
    }
    debug_assert_eq!(timer, n);

    let mut succ: Candidates = vec![Vec::new(); n];
    if per_string > 0 {
        for (u, list) in succ.iter_mut().enumerate() {
            let mut w = ac.fail[ac.end_node[u] as usize] as usize;
            'chain: while w != 0 {
                for &v in &pos_to_str[tin[w]..tout[w]] {
                    // A periodic string can meet the same successor again at a smaller overlap.
                    if v != u && list.iter().all(|&(s, _)| s as usize != v) {
                        list.push((v as u32, ac.depth[w]));
                        if list.len() == per_string {
                            break 'chain;
                        }
                    }
                }
                w = ac.fail[w] as usize;
            }
        }
    }

    // 2. Bucket all (suffix_node w, string u) pairs by overlap length depth[w] in [1..max_len).
    //    Total pairs <= sum |req[u]| = L.
    let mut buckets: Vec<Vec<(u32, u32)>> = vec![Vec::new(); max_len];
    for u in 0..n {
        let mut w = ac.fail[ac.end_node[u] as usize];
        while w != 0 {
            let d = ac.depth[w as usize] as usize;
            if d > 0 && d < max_len && tin[w as usize] < tout[w as usize] {
                buckets[d].push((w, u as u32));
            }
            w = ac.fail[w as usize];
        }
    }

    // 3. Process overlaps from largest to smallest using O(alpha(n)) next-free DSU over DFS positions.
    let mut next_free: Vec<usize> = (0..=n).collect();
    let mut out_next = vec![NONE; n];
    let mut in_used = vec![false; n];
    let mut head: Vec<usize> = (0..n).collect();
    let mut tail: Vec<usize> = (0..n).collect();

    for l in (1..max_len).rev() {
        for &(w, u_u32) in &buckets[l] {
            let u = u_u32 as usize;
            if out_next[u] != NONE {
                continue;
            }
            let lo = tin[w as usize];
            let hi = tout[w as usize];
            let mut pos = find_next_free(&mut next_free, lo);
            if pos >= hi {
                continue;
            }
            let mut v = pos_to_str[pos];
            // Avoid closing a cycle (merging chain tail u with its own chain head head[u]).
            if v == head[u] {
                pos = find_next_free(&mut next_free, pos + 1);
                if pos >= hi {
                    continue;
                }
                v = pos_to_str[pos];
            }
            debug_assert!(!in_used[v] && v != head[u]);
            // Accept edge u -> v!
            out_next[u] = v as u32;
            in_used[v] = true;
            // Remove `pos` from free set.
            let nxt_p = find_next_free(&mut next_free, pos + 1);
            next_free[pos] = nxt_p;
            // Merge chains: head[u] .. u -> v .. tail[v].
            let hu = head[u];
            let tv = tail[v];
            tail[hu] = tv;
            head[tv] = hu;
        }
    }

    // 4. Collect chains in deterministic order and merge.
    let mut order = Vec::with_capacity(n);
    for i in 0..n {
        if !in_used[i] {
            let mut cur = i;
            loop {
                order.push(cur);
                let nxt = out_next[cur];
                if nxt == NONE {
                    break;
                }
                cur = nxt as usize;
            }
        }
    }
    debug_assert_eq!(order.len(), n);
    (order, succ)
}

/// Linear-time O(L + |superstring|) exact containment verification for all raw input strings.
/// Returns `Ok(())` iff every non-empty string in `raw_reads` occurs in `superstring`, else
/// `Err(first_missing_index)`.
pub fn verify_all_contained_linear(superstring: &[u8], raw_reads: &[Vec<u8>]) -> Result<(), usize> {
    if raw_reads.is_empty() {
        return Ok(());
    }
    // Zero-allocation rolling 2-bit fast path for equal-length ACGT k-mers (1 <= k <= 64).
    if let Some(res) = crate::kmer::verify_kmer_contained_2bit(superstring, raw_reads) {
        return res;
    }
    // Zero-clone equal-length fast path for general alphabets (e.g. equal-length reads/k-mers).
    let mut first_len = 0usize;
    let mut all_equal = true;
    for r in raw_reads {
        if r.is_empty() {
            continue;
        }
        if first_len == 0 {
            first_len = r.len();
        } else if r.len() != first_len {
            all_equal = false;
            break;
        }
    }
    if first_len == 0 {
        return Ok(());
    }
    if all_equal {
        let k = first_len;
        if superstring.len() < k {
            for (idx, r) in raw_reads.iter().enumerate() {
                if !r.is_empty() {
                    return Err(idx);
                }
            }
            return Ok(());
        }
        let n_win = superstring.len() - k + 1;
        let mut windows: HashSet<&[u8]> = HashSet::with_capacity(n_win);
        for i in 0..n_win {
            windows.insert(&superstring[i..i + k]);
        }
        for (idx, r) in raw_reads.iter().enumerate() {
            if !r.is_empty() && !windows.contains(r.as_slice()) {
                return Err(idx);
            }
        }
        return Ok(());
    }
    let mut unique: Vec<Vec<u8>> = raw_reads.iter().filter(|s| !s.is_empty()).cloned().collect();
    unique.sort();
    unique.dedup();
    let ac = AcTrie::build(&unique);
    let mut found = vec![false; unique.len()];
    let mut dict_visited = vec![false; ac.next.len()];

    let mut u = 0usize;
    for &b in superstring {
        while u != 0 && ac.goto(u, b).is_none() {
            u = ac.fail[u] as usize;
        }
        u = ac.goto(u, b).unwrap_or(0) as usize;
        if ac.term[u] != NONE {
            found[ac.term[u] as usize] = true;
        }
        let mut d = ac.dict[u] as usize;
        while d != 0 && !dict_visited[d] {
            dict_visited[d] = true;
            found[ac.term[d] as usize] = true;
            d = ac.dict[d] as usize;
        }
    }

    if found.iter().all(|&f| f) {
        return Ok(());
    }
    for (idx, r) in raw_reads.iter().enumerate() {
        if r.is_empty() {
            continue;
        }
        if let Ok(uid) = unique.binary_search(r) {
            if !found[uid] {
                return Err(idx);
            }
        }
    }
    unreachable!("unfound unique string not in raw_reads")
}
