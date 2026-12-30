//! Exact O(N alpha(n)) computation of the Component-Rauzy lower bound `LB_Rauzy(S)`
//! (Theorems F1 & F6 + String-Connectivity Equivalence) and O(N + nnz) exact all-pairs
//! suffix-prefix overlaps via SA-IS, Kasai LCP, and a downward DSU sweep.
//!
//! Zero external dependencies; O(N) memory (never enumerates the substring set V).

// Linear-time SA-IS (Suffix Array Induced Sorting) over arbitrary integer alphabet
// plus Kasai's O(N) LCP array construction.

const EMPTY: usize = usize::MAX;

/// Computes the suffix array of `s`, where `s` has values in `0..alphabet_size`
/// and ends with a unique smallest sentinel `0` (`s[s.len() - 1] == 0`,
/// and `s[i] > 0` for all `i < s.len() - 1`).
pub fn sais(s: &[usize], alphabet_size: usize) -> Vec<usize> {
    let n = s.len();
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![0];
    }
    if n == 2 {
        return if s[0] < s[1] { vec![0, 1] } else { vec![1, 0] };
    }

    // 1. Classify S-type (true) vs L-type (false)
    let mut is_s = vec![false; n];
    is_s[n - 1] = true;
    for i in (0..n - 1).rev() {
        is_s[i] = if s[i] < s[i + 1] {
            true
        } else if s[i] > s[i + 1] {
            false
        } else {
            is_s[i + 1]
        };
    }

    // 2. Compute bucket counts and boundaries
    let mut bkt_counts = vec![0usize; alphabet_size];
    for &c in s {
        bkt_counts[c] += 1;
    }
    let mut bkt_head = vec![0usize; alphabet_size];
    let mut bkt_tail = vec![0usize; alphabet_size];
    let mut sum = 0usize;
    for c in 0..alphabet_size {
        bkt_head[c] = sum;
        sum += bkt_counts[c];
        bkt_tail[c] = sum;
    }

    // Helper: induced sorting
    let induce = |sa: &mut [usize],
                  bkt_head: &[usize],
                  bkt_tail: &[usize],
                  is_s: &[bool]| {
        // Forward scan: place L-type suffixes at bucket heads
        let mut heads = bkt_head.to_vec();
        for i in 0..n {
            let v = sa[i];
            if v != EMPTY && v > 0 {
                let j = v - 1;
                if !is_s[j] {
                    let c = s[j];
                    sa[heads[c]] = j;
                    heads[c] += 1;
                }
            }
        }
        // Backward scan: place S-type suffixes at bucket tails
        let mut tails = bkt_tail.to_vec();
        for i in (0..n).rev() {
            let v = sa[i];
            if v != EMPTY && v > 0 {
                let j = v - 1;
                if is_s[j] {
                    let c = s[j];
                    tails[c] -= 1;
                    sa[tails[c]] = j;
                }
            }
        }
    };

    // 3. Collect LMS positions and place them at bucket tails
    let mut lms_pos = Vec::new();
    let mut lms_map = vec![EMPTY; n];
    for i in 1..n {
        if is_s[i] && !is_s[i - 1] {
            lms_map[i] = lms_pos.len();
            lms_pos.push(i);
        }
    }
    let num_lms = lms_pos.len();

    let mut sa = vec![EMPTY; n];
    {
        let mut tails = bkt_tail.clone();
        for &pos in &lms_pos {
            let c = s[pos];
            tails[c] -= 1;
            sa[tails[c]] = pos;
        }
    }
    induce(&mut sa, &bkt_head, &bkt_tail, &is_s);

    // 4. Name sorted LMS substrings
    let mut sorted_lms = Vec::with_capacity(num_lms);
    for &v in &sa {
        if v != EMPTY && lms_map[v] != EMPTY {
            sorted_lms.push(v);
        }
    }
    debug_assert_eq!(sorted_lms.len(), num_lms);

    let mut lms_names = vec![EMPTY; num_lms];
    let mut cur_name = 0usize;
    lms_names[lms_map[sorted_lms[0]]] = 0;
    for w in 1..num_lms {
        let prev = sorted_lms[w - 1];
        let curr = sorted_lms[w];
        let mut same = true;
        let mut d = 0usize;
        loop {
            if s[prev + d] != s[curr + d] || is_s[prev + d] != is_s[curr + d] {
                same = false;
                break;
            }
            if d > 0 && (lms_map[prev + d] != EMPTY || lms_map[curr + d] != EMPTY) {
                if lms_map[prev + d] == EMPTY || lms_map[curr + d] == EMPTY {
                    same = false;
                }
                break;
            }
            if prev + d == n - 1 || curr + d == n - 1 {
                if prev + d != curr + d {
                    same = false;
                }
                break;
            }
            d += 1;
        }
        if !same {
            cur_name += 1;
        }
        lms_names[lms_map[curr]] = cur_name;
    }
    let name_alpha = cur_name + 1;

    // 5. Recursively sort reduced string if names are not all distinct
    let ordered_lms: Vec<usize> = if name_alpha < num_lms {
        let sub_sa = sais(&lms_names, name_alpha);
        sub_sa.into_iter().map(|idx| lms_pos[idx]).collect()
    } else {
        // Unique names directly give sorted order
        let mut ord = vec![0usize; num_lms];
        for (idx, &name) in lms_names.iter().enumerate() {
            ord[name] = lms_pos[idx];
        }
        ord
    };

    // 6. Final induced sort placing sorted LMS suffixes in exact order
    sa.fill(EMPTY);
    {
        let mut tails = bkt_tail.clone();
        for &pos in ordered_lms.iter().rev() {
            let c = s[pos];
            tails[c] -= 1;
            sa[tails[c]] = pos;
        }
    }
    induce(&mut sa, &bkt_head, &bkt_tail, &is_s);
    sa
}

/// Kasai's O(N) LCP algorithm.
/// Returns `lcp` of length `sa.len()` where `lcp[0] = 0` and
/// `lcp[r] = lcp(s[sa[r-1]..], s[sa[r]..])` for `r >= 1`.
pub fn kasai_lcp(s: &[usize], sa: &[usize]) -> Vec<usize> {
    let n = s.len();
    if n == 0 {
        return vec![];
    }
    let mut rank = vec![0usize; n];
    for (r, &pos) in sa.iter().enumerate() {
        rank[pos] = r;
    }
    let mut lcp = vec![0usize; n];
    let mut h = 0usize;
    for i in 0..n {
        let r = rank[i];
        if r > 0 {
            let j = sa[r - 1];
            while i + h < n && j + h < n && s[i + h] == s[j + h] {
                h += 1;
            }
            lcp[r] = h;
            if h > 0 {
                h -= 1;
            }
        }
    }
    lcp
}

/// Builds the concatenated integer string with unique small sentinels:
/// `s_0 sep_0 s_1 sep_1 ... s_{k-1} sep_{k-1} 0`
/// where `sep_i = i + 1` (unique, strictly smaller than all byte values `k + 1 + byte`).
/// Returns `(concat, owner, rem, alphabet_size)`.
/// For sentinel positions, `owner[p] = usize::MAX`, `rem[p] = 0`.
pub fn build_generalized_input(strings: &[Vec<u8>]) -> (Vec<usize>, Vec<usize>, Vec<usize>, usize) {
    let k = strings.len();
    let total_len: usize = strings.iter().map(|s| s.len() + 1).sum::<usize>() + 1;
    let base = k + 1;
    let mut concat = Vec::with_capacity(total_len);
    let mut owner = Vec::with_capacity(total_len);
    let mut rem = Vec::with_capacity(total_len);
    for (i, s) in strings.iter().enumerate() {
        let slen = s.len();
        for (off, &b) in s.iter().enumerate() {
            concat.push(base + b as usize);
            owner.push(i);
            rem.push(slen - off);
        }
        concat.push(i + 1); // unique sentinel for string i
        owner.push(usize::MAX);
        rem.push(0);
    }
    concat.push(0); // unique global smallest sentinel
    owner.push(usize::MAX);
    rem.push(0);
    (concat, owner, rem, base + 256)
}

// Exact O(N) / O(N alpha(n)) computation of Component-Rauzy lower bound LB_Rauzy(S),
// full multi-k Rauzy component spectrum (|V_m|, cc_m, jumps), and O(N) substring-free
// preprocessing + O(N + nnz) all-pairs suffix-prefix overlaps.

use std::collections::HashSet;


struct Dsu {
    par: Vec<usize>,
    rank: Vec<u8>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            par: (0..n).collect(),
            rank: vec![0; n],
        }
    }
    #[inline]
    fn find(&mut self, mut x: usize) -> usize {
        while self.par[x] != x {
            let p = self.par[x];
            self.par[x] = self.par[p];
            x = p;
        }
        x
    }
    #[inline]
    fn union(&mut self, a: usize, b: usize) -> bool {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return false;
        }
        if self.rank[ra] < self.rank[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.par[rb] = ra;
        if self.rank[ra] == self.rank[rb] {
            self.rank[ra] += 1;
        }
        true
    }
}

#[derive(Debug, Clone)]
pub struct CcJump {
    pub j: usize,
    pub cc_prev: usize,
    pub cc_curr: usize,
    pub delta: usize,
}

#[derive(Debug, Clone)]
pub struct RauzyResult {
    pub lb_rauzy: usize,
    pub best_m: usize,
    pub v_only_lb: usize,
    pub v_only_m: usize,
    pub comp_bonus_at_best_m: usize,
    pub total_substrings: u64,
    pub l_min: usize,
    pub l_max: usize,
    /// Number of non-empty input strings.
    pub n_input: usize,
    pub total_input_bytes: usize,
    pub v_counts: Vec<usize>, // indexed 1..=l_max (0 unused)
    pub cc: Vec<usize>,       // indexed 1..=l_max (0 unused)
    #[allow(dead_code)]
    pub lb_at_m: Vec<usize>,  // indexed 1..=l_max (0 unused)
    pub cc_jumps: Vec<CcJump>,
}

/// Exact O(N alpha(n)) computation of LB_Rauzy(S) and its full multi-scale spectrum.
///
/// By Theorem F6(1): cc(G_j^0(S) \ B_j(S)) == cc(G_j^0(S)) for all 1 <= j <= L_max.
/// By String-Connectivity Equivalence: for all j >= 2, cc(G_j^0(S)) equals the number of
/// connected components of the graph on {i : |s_i| >= j - 1} connecting strings that share
/// a substring of length >= j - 1.
///
/// This computes BOTH |V_m| and cc_m for every m = 1..=L_max directly from the generalized
/// suffix array and Kasai LCP array in O(N alpha(n)) time and O(N) memory, without ever
/// enumerating V(S).
pub fn compute_lb_rauzy(raw_strings: &[Vec<u8>]) -> RauzyResult {
    // Filter empty strings (empty string contributes nothing to V_m for m >= 1 or cc_j)
    let strings: Vec<Vec<u8>> = raw_strings
        .iter()
        .filter(|s| !s.is_empty())
        .cloned()
        .collect();
    let n = strings.len();
    if n == 0 {
        return RauzyResult {
            lb_rauzy: 0,
            best_m: 0,
            v_only_lb: 0,
            v_only_m: 0,
            comp_bonus_at_best_m: 0,
            total_substrings: 0,
            l_min: 0,
            l_max: 0,
            n_input: 0,
            total_input_bytes: 0,
            v_counts: vec![0],
            cc: vec![0],
            lb_at_m: vec![0],
            cc_jumps: vec![],
        };
    }

    let l_min = strings.iter().map(|s| s.len()).min().unwrap();
    let l_max = strings.iter().map(|s| s.len()).max().unwrap();
    let total_input_bytes: usize = strings.iter().map(|s| s.len()).sum();

    let (concat, owner, rem, alpha) = build_generalized_input(&strings);
    let sa = sais(&concat, alpha);
    let lcp = kasai_lcp(&concat, &sa);

    // Non-sentinel suffixes start at rank n + 1 (ranks 0..=n are sentinels 0..=n)
    let start_rank = n + 1;
    let total_len = sa.len();

    // 1. Exact |V_m| for all m = 1..=l_max via difference array
    let mut diff = vec![0isize; l_max + 2];
    let mut total_substrings: u64 = 0;

    // Also bucket adjacent SA pairs (with distinct owners and lcp >= 1) by LCP value
    let mut lcp_bucket_counts = vec![0usize; l_max + 1];
    let mut prev_owner = usize::MAX;
    for r in start_rank..total_len {
        let p = sa[r];
        let own = owner[p];
        debug_assert_ne!(own, usize::MAX);
        let rem_len = rem[p];
        let cur_lcp = if r == start_rank { 0 } else { lcp[r] };
        let lo = cur_lcp + 1;
        if lo <= rem_len {
            diff[lo] += 1;
            diff[rem_len + 1] -= 1;
            total_substrings += (rem_len - cur_lcp) as u64;
        }
        if prev_owner != usize::MAX && prev_owner != own && cur_lcp >= 1 {
            lcp_bucket_counts[cur_lcp] += 1;
        }
        prev_owner = own;
    }

    let mut v_counts = vec![0usize; l_max + 1];
    let mut running: isize = 0;
    for m in 1..=l_max {
        running += diff[m];
        debug_assert!(running >= 0);
        v_counts[m] = running as usize;
    }

    // Build CSR buckets for LCP edges
    let mut lcp_offsets = vec![0usize; l_max + 2];
    for l in 1..=l_max {
        lcp_offsets[l + 1] = lcp_offsets[l] + lcp_bucket_counts[l];
    }
    let total_edges = lcp_offsets[l_max + 1];
    let mut edge_u = vec![0u32; total_edges];
    let mut edge_v = vec![0u32; total_edges];
    let mut lcp_cursor = lcp_offsets.clone();
    prev_owner = usize::MAX;
    for r in start_rank..total_len {
        let p = sa[r];
        let own = owner[p];
        let cur_lcp = if r == start_rank { 0 } else { lcp[r] };
        if prev_owner != usize::MAX && prev_owner != own && cur_lcp >= 1 {
            let idx = lcp_cursor[cur_lcp];
            edge_u[idx] = prev_owner as u32;
            edge_v[idx] = own as u32;
            lcp_cursor[cur_lcp] = idx + 1;
        }
        prev_owner = own;
    }

    // Bucket strings by length for downward activation
    let mut len_buckets: Vec<Vec<usize>> = vec![Vec::new(); l_max + 1];
    for (i, s) in strings.iter().enumerate() {
        len_buckets[s.len()].push(i);
    }

    // 2. Downward DSU sweep from k = l_max down to 1:
    // After activating strings of length k and merging edges with LCP == k,
    // `active_comps` equals cc(H_k(S)) == cc(G_{k+1}^0(S)) == cc[k + 1] (for k < l_max).
    let mut dsu = Dsu::new(n);
    let mut active_comps: usize = 0;
    let mut cc = vec![0usize; l_max + 1];
    cc[1] = 1; // V_0 = {""}, always 1 connected component

    for k in (1..=l_max).rev() {
        for &i in &len_buckets[k] {
            active_comps += 1;
            let _ = i;
        }
        for idx in lcp_offsets[k]..lcp_offsets[k + 1] {
            if dsu.union(edge_u[idx] as usize, edge_v[idx] as usize) {
                active_comps -= 1;
            }
        }
        if k < l_max {
            cc[k + 1] = active_comps;
        }
    }

    // 3. Accumulate LB_Rauzy(S) = max_m [|V_m| + (m - 1) + sum_{j=1}^m (cc_j - 1)]
    let mut lb_at_m = vec![0usize; l_max + 1];
    let mut cum: usize = 0;
    let mut lb_rauzy: usize = 0;
    let mut best_m: usize = 0;
    let mut comp_bonus_at_best_m: usize = 0;
    let mut v_only_lb: usize = 0;
    let mut v_only_m: usize = 0;
    let mut cc_jumps = Vec::new();

    for m in 1..=l_max {
        if m >= 2 && cc[m] > cc[m - 1] {
            cc_jumps.push(CcJump {
                j: m,
                cc_prev: cc[m - 1],
                cc_curr: cc[m],
                delta: cc[m] - cc[m - 1],
            });
        }
        cum += cc[m] - 1;
        let v_only = v_counts[m] + (m - 1);
        if v_only > v_only_lb {
            v_only_lb = v_only;
            v_only_m = m;
        }
        let val = v_only + cum;
        lb_at_m[m] = val;
        if val > lb_rauzy {
            lb_rauzy = val;
            best_m = m;
            comp_bonus_at_best_m = cum;
        }
    }

    RauzyResult {
        lb_rauzy,
        best_m,
        v_only_lb,
        v_only_m,
        comp_bonus_at_best_m,
        total_substrings,
        l_min,
        l_max,
        n_input: n,
        total_input_bytes,
        v_counts,
        cc,
        lb_at_m,
        cc_jumps,
    }
}

/// Exact O(N) substring-free preprocessing using generalized SA + LCP.
/// Removes empty strings, exact duplicates, and any string that is a substring of another.
/// Returns surviving strings in lexicographical order.
pub fn preprocess_substring_free(raw_strings: &[Vec<u8>]) -> Vec<Vec<u8>> {
    // 1. Remove empty strings and exact duplicates (keeping first occurrence)
    let mut seen: HashSet<&[u8]> = HashSet::with_capacity(raw_strings.len());
    let mut uniq: Vec<Vec<u8>> = Vec::with_capacity(raw_strings.len());
    for s in raw_strings {
        if s.is_empty() {
            continue;
        }
        if seen.insert(s.as_slice()) {
            uniq.push(s.clone());
        }
    }
    let n = uniq.len();
    if n <= 1 {
        return uniq;
    }

    let (concat, owner, rem, alpha) = build_generalized_input(&uniq);
    let sa = sais(&concat, alpha);
    let lcp = kasai_lcp(&concat, &sa);

    let start_rank = n + 1;
    let total_len = sa.len();

    // Forward pass: max LCP from each rank to any earlier rank with a DIFFERENT owner
    let mut max_lcp_other = vec![0usize; n];
    {
        let mut last_own = usize::MAX;
        let mut cur_lcp_other = 0usize;
        for r in start_rank..total_len {
            let p = sa[r];
            let own = owner[p];
            if r == start_rank {
                last_own = own;
                cur_lcp_other = 0;
            } else if own == last_own {
                cur_lcp_other = cur_lcp_other.min(lcp[r]);
            } else {
                cur_lcp_other = lcp[r];
                last_own = own;
            }
            if rem[p] == uniq[own].len() {
                if cur_lcp_other > max_lcp_other[own] {
                    max_lcp_other[own] = cur_lcp_other;
                }
            }
        }
    }

    // Backward pass: max LCP from each rank to any later rank with a DIFFERENT owner
    {
        let mut next_own = usize::MAX;
        let mut cur_lcp_other = 0usize;
        for r in (start_rank..total_len).rev() {
            let p = sa[r];
            let own = owner[p];
            if r + 1 == total_len {
                next_own = own;
                cur_lcp_other = 0;
            } else if own == next_own {
                cur_lcp_other = cur_lcp_other.min(lcp[r + 1]);
            } else {
                cur_lcp_other = lcp[r + 1];
                next_own = own;
            }
            if rem[p] == uniq[own].len() {
                if cur_lcp_other > max_lcp_other[own] {
                    max_lcp_other[own] = cur_lcp_other;
                }
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    for (i, s) in uniq.into_iter().enumerate() {
        if max_lcp_other[i] < s.len() {
            out.push(s);
        }
    }
    out.sort();
    out
}

/// Exact all-pairs suffix-prefix overlaps on a SUBSTRING-FREE set `strings`.
/// Computes the sparse nonzero overlap list `adj` in O(N + nnz) time and populates
/// the dense `ov[i * n + j]` table (O(N + n^2) time and space, including proper
/// self-overlap `ov[i * n + i]`).
pub fn all_pairs_overlaps(strings: &[Vec<u8>]) -> (Vec<u32>, Vec<Vec<(usize, u32)>>) {
    let n = strings.len();
    let mut ov = vec![0u32; n * n];
    let mut adj = vec![Vec::new(); n];
    if n == 0 {
        return (ov, adj);
    }

    let (concat, owner, rem, alpha) = build_generalized_input(strings);
    let sa = sais(&concat, alpha);
    let lcp = kasai_lcp(&concat, &sa);

    let start_rank = n + 1;
    let total_len = sa.len();

    // Global stack of active proper suffixes: (len, owner_i)
    let mut gstack: Vec<(usize, usize)> = Vec::new();
    // Per-owner stack of active lengths (strictly increasing)
    let mut ostack: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut active_owners: Vec<usize> = Vec::new();
    let mut pos_in_active: Vec<usize> = vec![usize::MAX; n];

    for r in start_rank..total_len {
        let cur_lcp = if r == start_rank { 0 } else { lcp[r] };
        while let Some(&(slen, own)) = gstack.last() {
            if slen > cur_lcp {
                gstack.pop();
                ostack[own].pop();
                if ostack[own].is_empty() {
                    let idx = pos_in_active[own];
                    let last = active_owners.pop().unwrap();
                    if idx < active_owners.len() {
                        active_owners[idx] = last;
                        pos_in_active[last] = idx;
                    }
                    pos_in_active[own] = usize::MAX;
                }
            } else {
                break;
            }
        }

        let p = sa[r];
        let own = owner[p];
        let rem_len = rem[p];
        let full_len = strings[own].len();

        if rem_len == full_len {
            // Full string `own` (= j): every active owner i has max overlap = ostack[i].last()
            let j = own;
            for &i in &active_owners {
                let best_ov = *ostack[i].last().unwrap() as u32;
                ov[i * n + j] = best_ov;
                if i != j && best_ov > 0 {
                    adj[i].push((j, best_ov));
                }
            }
        } else {
            // Proper suffix of `own` of length `rem_len`
            gstack.push((rem_len, own));
            if ostack[own].is_empty() {
                pos_in_active[own] = active_owners.len();
                active_owners.push(own);
            }
            ostack[own].push(rem_len);
        }
    }

    (ov, adj)
}
