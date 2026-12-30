//! Exact `O(n + B*k)` 2-bit packed De Bruijn solver and `W_sam` lower bound for
//! equal-length ACGT k-mer sets (`2 <= k <= 64`).
//!
//! For any substring-free set `S` of `n` distinct equal-length ACGT `k`-mers, every
//! internal `k`-mer edge `u -> v` has `u_0(s) = d_0(s) = 1`. By telescoping on
//! `rho(y) - lambda(y) = sum_c u_0(y c) - sum_a d_0(a y)`, the forced-count base graph
//! `G(m_0)` below length `k - 1` depends ONLY on the `B = sum max(0, outdeg - indeg)`
//! unbalanced `(k - 1)`-mers of `DBG(S)`.
//!
//! Running the exact `(u, d)` recurrence for `l = k - 1` down to `1` produces:
//!   1. Exact `W_sam_1` (`S(1)`) and `W_sam` (`max_{1 <= l <= k} ((l - 1) + S(l))`)
//!      matching `build_sam_model(&S).bounds` bit-for-bit without building a Suffix Automaton.
//!   2. The unified degree-balanced graph `DBG(S) U G_c` (`|V| <= |V(DBG)| + 2*B*(k - 1)`),
//!      whose single-pass Hierholzer Euler tour directly emits a verified common superstring
//!      in `O(n + B*k)` time and `O(n)` 2-bit memory.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct KmerDbgResult {
    pub superstring: Vec<u8>,
    pub w_sam_1: usize,
    pub w_sam: usize,
    pub n_nodes: usize,
    pub n_parts: usize,
}

#[inline]
pub fn acgt_to_bits(b: u8) -> Option<u8> {
    match b {
        b'A' => Some(0),
        b'C' => Some(1),
        b'G' => Some(2),
        b'T' => Some(3),
        _ => None,
    }
}

#[inline]
fn bits_to_acgt(v: u8) -> u8 {
    match v & 3 {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        _ => b'T',
    }
}

/// Returns `Some(k)` iff `req` is a non-empty slice of equal-length uppercase ACGT strings
/// with `2 <= k <= 64`.
pub fn detect_acgt_kmer_len(req: &[Vec<u8>]) -> Option<usize> {
    if req.is_empty() {
        return None;
    }
    let k = req[0].len();
    if !(2..=64).contains(&k) {
        return None;
    }
    for s in req {
        if s.len() != k {
            return None;
        }
        for &b in s {
            if acgt_to_bits(b).is_none() {
                return None;
            }
        }
    }
    Some(k)
}

trait KmerKey: Copy + Eq + Ord + std::hash::Hash {
    const EMPTY: Self;
    fn zero() -> Self;
    fn push_base(self, b: u8) -> Self;
    fn pop_last(self) -> Self;
    fn last_base(self) -> u8;
    fn mask_len(len: usize) -> Self;
    fn bit_and(self, mask: Self) -> Self;
    fn hash_mix(self) -> usize;
    fn decode_into(self, len: usize, out: &mut Vec<u8>);
}

impl KmerKey for u64 {
    const EMPTY: Self = u64::MAX;
    #[inline]
    fn zero() -> Self {
        0
    }
    #[inline]
    fn push_base(self, b: u8) -> Self {
        (self << 2) | (b as u64)
    }
    #[inline]
    fn pop_last(self) -> Self {
        self >> 2
    }
    #[inline]
    fn last_base(self) -> u8 {
        (self & 3) as u8
    }
    #[inline]
    fn mask_len(len: usize) -> Self {
        if len == 0 {
            0
        } else {
            (1u64 << (2 * len)) - 1
        }
    }
    #[inline]
    fn bit_and(self, mask: Self) -> Self {
        self & mask
    }
    #[inline]
    fn hash_mix(self) -> usize {
        let mut x = self.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (x ^ (x >> 31)) as usize
    }
    #[inline]
    fn decode_into(self, len: usize, out: &mut Vec<u8>) {
        for i in (0..len).rev() {
            out.push(bits_to_acgt(((self >> (2 * i)) & 3) as u8));
        }
    }
}

impl KmerKey for u128 {
    const EMPTY: Self = u128::MAX;
    #[inline]
    fn zero() -> Self {
        0
    }
    #[inline]
    fn push_base(self, b: u8) -> Self {
        (self << 2) | (b as u128)
    }
    #[inline]
    fn pop_last(self) -> Self {
        self >> 2
    }
    #[inline]
    fn last_base(self) -> u8 {
        (self & 3) as u8
    }
    #[inline]
    fn mask_len(len: usize) -> Self {
        if len == 0 {
            0
        } else {
            (1u128 << (2 * len)) - 1
        }
    }
    #[inline]
    fn bit_and(self, mask: Self) -> Self {
        self & mask
    }
    #[inline]
    fn hash_mix(self) -> usize {
        let lo = self as u64;
        let hi = (self >> 64) as u64;
        lo.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(hi.rotate_left(31))
            .hash_mix()
    }
    #[inline]
    fn decode_into(self, len: usize, out: &mut Vec<u8>) {
        for i in (0..len).rev() {
            out.push(bits_to_acgt(((self >> (2 * i)) & 3) as u8));
        }
    }
}

/// Compact open-addressed linear-probing map `K -> u32` using `K::EMPTY` as sentinel.
struct FlatMap<K: KmerKey> {
    keys: Vec<K>,
    vals: Vec<u32>,
    mask: usize,
    len: usize,
}

impl<K: KmerKey> FlatMap<K> {
    fn with_capacity(expected: usize) -> Self {
        let cap = (expected.saturating_mul(2).max(16)).next_power_of_two();
        Self {
            keys: vec![K::EMPTY; cap],
            vals: vec![0u32; cap],
            mask: cap - 1,
            len: 0,
        }
    }

    #[inline]
    fn get(&self, key: K) -> Option<u32> {
        let mut idx = key.hash_mix() & self.mask;
        loop {
            let k = self.keys[idx];
            if k == key {
                return Some(self.vals[idx]);
            }
            if k == K::EMPTY {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn get_or_insert_with<F: FnOnce() -> u32>(&mut self, key: K, f: F) -> u32 {
        if (self.len + 1) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut idx = key.hash_mix() & self.mask;
        loop {
            let k = self.keys[idx];
            if k == key {
                return self.vals[idx];
            }
            if k == K::EMPTY {
                let v = f();
                self.keys[idx] = key;
                self.vals[idx] = v;
                self.len += 1;
                return v;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let new_mask = new_cap - 1;
        let mut nkeys = vec![K::EMPTY; new_cap];
        let mut nvals = vec![0u32; new_cap];
        for i in 0..self.keys.len() {
            let k = self.keys[i];
            if k != K::EMPTY {
                let mut idx = k.hash_mix() & new_mask;
                while nkeys[idx] != K::EMPTY {
                    idx = (idx + 1) & new_mask;
                }
                nkeys[idx] = k;
                nvals[idx] = self.vals[i];
            }
        }
        self.keys = nkeys;
        self.vals = nvals;
        self.mask = new_mask;
    }
}

fn encode_slice<K: KmerKey>(s: &[u8]) -> K {
    let mut x = K::zero();
    for &b in s {
        x = x.push_base(acgt_to_bits(b).unwrap());
    }
    x
}

fn solve_kmer_dbg_typed<K: KmerKey>(req: &[Vec<u8>], k: usize) -> KmerDbgResult {
    let n = req.len();
    let km1 = k - 1;
    let mask_km1 = K::mask_len(km1);

    // Node 0 is reserved for the empty string `""` (length 0).
    // Nodes 1..=n_dbg are distinct (k-1)-mers of DBG(S).
    let mut dbg_map: FlatMap<K> = FlatMap::with_capacity(n + 16);
    let mut node_len: Vec<u8> = Vec::with_capacity(n + 64);
    let mut node_bits: Vec<K> = Vec::with_capacity(n + 64);
    let mut indeg: Vec<u32> = Vec::with_capacity(n + 64);
    let mut outdeg: Vec<u32> = Vec::with_capacity(n + 64);

    // Root node 0: empty word
    node_len.push(0);
    node_bits.push(K::zero());
    indeg.push(0);
    outdeg.push(0);

    let mut kmer_edges: Vec<(u32, u32, u8)> = Vec::with_capacity(n);
    for s in req {
        let u_bits = encode_slice::<K>(&s[..km1]);
        let last_b = acgt_to_bits(s[km1]).unwrap();
        let v_bits = u_bits.push_base(last_b).bit_and(mask_km1);
        let u_id = dbg_map.get_or_insert_with(u_bits, || {
            let id = node_len.len() as u32;
            node_len.push(km1 as u8);
            node_bits.push(u_bits);
            indeg.push(0);
            outdeg.push(0);
            id
        });
        let v_id = dbg_map.get_or_insert_with(v_bits, || {
            let id = node_len.len() as u32;
            node_len.push(km1 as u8);
            node_bits.push(v_bits);
            indeg.push(0);
            outdeg.push(0);
            id
        });
        outdeg[u_id as usize] += 1;
        indeg[v_id as usize] += 1;
        kmer_edges.push((u_id, v_id, s[km1]));
    }
    let n_dbg = node_len.len() - 1;

    // 2. Exact (u, d) recurrence from l = k - 1 down to 1 -> exact W_sam_1, W_sam, and G_c edges.
    let mut cur_u: Vec<(K, u32)> = Vec::new();
    let mut cur_d: Vec<(K, u32)> = Vec::new();
    for id in 1..=n_dbg {
        let od = outdeg[id];
        let idg = indeg[id];
        if od > idg {
            cur_u.push((node_bits[id], od - idg));
        } else if idg > od {
            cur_d.push((node_bits[id], idg - od));
        }
    }

    let mut short_map: HashMap<(u8, K), u32> = HashMap::new();
    let mut extra_edges: Vec<(u32, u32, u8, u32)> = Vec::new(); // (src, dst, emit_ch, mult)

    let get_node = |len: usize,
                        bits: K,
                        dbg_map: &FlatMap<K>,
                        short_map: &mut HashMap<(u8, K), u32>,
                        node_len: &mut Vec<u8>,
                        node_bits: &mut Vec<K>|
     -> u32 {
        if len == 0 {
            return 0;
        }
        if len == km1 {
            if let Some(id) = dbg_map.get(bits) {
                return id;
            }
        }
        *short_map.entry((len as u8, bits)).or_insert_with(|| {
            let id = node_len.len() as u32;
            node_len.push(len as u8);
            node_bits.push(bits);
            id
        })
    };

    let mut s_l = n;
    let mut w_sam = km1 + s_l;
    let mut deltas: Vec<(K, i64)> = Vec::new();

    for l in (1..=km1).rev() {
        let level_u: usize = cur_u.iter().map(|&(_, c)| c as usize).sum();
        s_l += level_u;
        let cand = (l - 1) + s_l;
        if cand > w_sam {
            w_sam = cand;
        }
        let mask_lm1 = K::mask_len(l - 1);
        for &(w_bits, cnt) in &cur_u {
            let w_id = get_node(l, w_bits, &dbg_map, &mut short_map, &mut node_len, &mut node_bits);
            let pw_bits = w_bits.pop_last();
            let pw_id = get_node(l - 1, pw_bits, &dbg_map, &mut short_map, &mut node_len, &mut node_bits);
            extra_edges.push((pw_id, w_id, bits_to_acgt(w_bits.last_base()), cnt));
        }
        for &(w_bits, cnt) in &cur_d {
            let w_id = get_node(l, w_bits, &dbg_map, &mut short_map, &mut node_len, &mut node_bits);
            let sw_bits = w_bits.bit_and(mask_lm1);
            let sw_id = get_node(l - 1, sw_bits, &dbg_map, &mut short_map, &mut node_len, &mut node_bits);
            extra_edges.push((w_id, sw_id, 0u8, cnt));
        }
        if l == 1 {
            break;
        }
        // Propagate to l - 1 via exact telescoping: u(y) - d(y) = sum_c u(y c) - sum_a d(a y).
        deltas.clear();
        deltas.reserve(cur_u.len() + cur_d.len());
        for &(w_bits, cnt) in &cur_u {
            deltas.push((w_bits.pop_last(), cnt as i64));
        }
        for &(w_bits, cnt) in &cur_d {
            deltas.push((w_bits.bit_and(mask_lm1), -(cnt as i64)));
        }
        deltas.sort_unstable_by_key(|&(key, _)| key);
        cur_u.clear();
        cur_d.clear();
        let mut idx = 0usize;
        while idx < deltas.len() {
            let key = deltas[idx].0;
            let mut sum = deltas[idx].1;
            idx += 1;
            while idx < deltas.len() && deltas[idx].0 == key {
                sum += deltas[idx].1;
                idx += 1;
            }
            if sum > 0 {
                cur_u.push((key, sum as u32));
            } else if sum < 0 {
                cur_d.push((key, (-sum) as u32));
            }
        }
    }
    drop(dbg_map);
    drop(short_map);
    drop(indeg);
    drop(outdeg);

    let w_sam_1 = s_l;
    let n_nodes = node_len.len();

    // 3. Build compact CSR adjacency for DBG(S) U G_c (zero per-node Vec allocations).
    let mut deg = vec![0u32; n_nodes];
    for &(u, _, _) in &kmer_edges {
        deg[u as usize] += 1;
    }
    for &(u, _, _, _) in &extra_edges {
        deg[u as usize] += 1;
    }
    let mut off = vec![0u32; n_nodes + 1];
    for i in 0..n_nodes {
        off[i + 1] = off[i] + deg[i];
    }
    let total_slots = off[n_nodes] as usize;
    let mut adj_dst = vec![0u32; total_slots];
    let mut adj_ch = vec![0u8; total_slots];
    let mut adj_cnt = vec![0u32; total_slots];
    let mut cur_pos = off[..n_nodes].to_vec();

    for (u, v, ch) in kmer_edges {
        let pos = cur_pos[u as usize] as usize;
        adj_dst[pos] = v;
        adj_ch[pos] = ch;
        adj_cnt[pos] = 1;
        cur_pos[u as usize] += 1;
    }
    for (u, v, ch, cnt) in extra_edges {
        let pos = cur_pos[u as usize] as usize;
        adj_dst[pos] = v;
        adj_ch[pos] = ch;
        adj_cnt[pos] = cnt;
        cur_pos[u as usize] += 1;
    }
    drop(deg);
    drop(cur_pos);

    // 4. Bucket-sort nodes by length ascending so Hierholzer visits root 0 first, then shortest cycles.
    let mut len_cnt = vec![0usize; k];
    for &l in &node_len {
        len_cnt[l as usize] += 1;
    }
    for l in 1..k {
        len_cnt[l] += len_cnt[l - 1];
    }
    let mut by_len = vec![0u32; n_nodes];
    for (id, &l) in node_len.iter().enumerate() {
        len_cnt[l as usize] -= 1;
        by_len[len_cnt[l as usize]] = id as u32;
    }

    // 5. Single-pass iterative Hierholzer over DBG(S) U G_c.
    let mut ptr = off[..n_nodes].to_vec();
    let mut stack: Vec<(u32, u8)> = Vec::new();
    let mut circuit: Vec<(u32, u8)> = Vec::new();
    let mut superstring: Vec<u8> = Vec::with_capacity(w_sam + k);
    let mut n_parts = 0usize;

    for &start_u32 in &by_len {
        let start = start_u32 as usize;
        let end_slot = off[start + 1];
        while ptr[start] < end_slot && adj_cnt[ptr[start] as usize] == 0 {
            ptr[start] += 1;
        }
        if ptr[start] >= end_slot {
            continue;
        }
        stack.clear();
        circuit.clear();
        stack.push((start_u32, 0u8));
        while let Some(&(u_u32, _)) = stack.last() {
            let u = u_u32 as usize;
            let u_end = off[u + 1];
            while ptr[u] < u_end && adj_cnt[ptr[u] as usize] == 0 {
                ptr[u] += 1;
            }
            if ptr[u] < u_end {
                let ei = ptr[u] as usize;
                adj_cnt[ei] -= 1;
                let v = adj_dst[ei];
                let ch = adj_ch[ei];
                stack.push((v, ch));
            } else {
                circuit.push(stack.pop().unwrap());
            }
        }
        circuit.reverse();

        if start == 0 {
            let mut has_chars = false;
            for &(node, ch) in &circuit[1..] {
                if ch != 0 {
                    superstring.push(ch);
                    has_chars = true;
                }
                if node == 0 && has_chars {
                    n_parts += 1;
                    has_chars = false;
                }
            }
            if has_chars {
                n_parts += 1;
            }
        } else {
            // Closed cycle starting at shortest vertex `start`: emit prefix `start` + cycle chars.
            node_bits[start].decode_into(node_len[start] as usize, &mut superstring);
            for &(_, ch) in &circuit[1..] {
                if ch != 0 {
                    superstring.push(ch);
                }
            }
            n_parts += 1;
        }
    }

    KmerDbgResult {
        superstring,
        w_sam_1,
        w_sam,
        n_nodes,
        n_parts,
    }
}

/// Solves an already deduplicated equal-length uppercase ACGT `k`-mer slice (`2 <= k <= 64`)
/// via the exact 2-bit De Bruijn + contracted `G_c` Eulerian solver. Returns `None` if `req`
/// is not an ACGT `k`-mer set with `2 <= k <= 64`.
pub fn solve_kmer_dbg(req: &[Vec<u8>]) -> Option<KmerDbgResult> {
    let k = detect_acgt_kmer_len(req)?;
    if k <= 32 {
        Some(solve_kmer_dbg_typed::<u64>(req, k))
    } else {
        Some(solve_kmer_dbg_typed::<u128>(req, k))
    }
}

/// Rolling 2-bit exact containment check for uppercase ACGT `k`-mers (`1 <= k <= 64`).
/// Returns `Some(Ok(()))` if all `k`-mers appear in `superstring`, `Some(Err(idx))` if
/// `raw_reads[idx]` is missing, or `None` if the input is not an uppercase ACGT `k`-mer set.
pub fn verify_kmer_contained_2bit(superstring: &[u8], raw_reads: &[Vec<u8>]) -> Option<Result<(), usize>> {
    let mut k = 0usize;
    for r in raw_reads {
        if !r.is_empty() {
            k = r.len();
            break;
        }
    }
    if !(1..=63).contains(&k) {
        return None;
    }
    for r in raw_reads {
        if r.is_empty() {
            continue;
        }
        if r.len() != k {
            return None;
        }
        for &b in r {
            if acgt_to_bits(b).is_none() {
                return None;
            }
        }
    }
    if superstring.len() < k {
        for (idx, r) in raw_reads.iter().enumerate() {
            if !r.is_empty() {
                return Some(Err(idx));
            }
        }
        return Some(Ok(()));
    }
    if k <= 31 {
        Some(verify_2bit_typed::<u64>(superstring, raw_reads, k))
    } else {
        Some(verify_2bit_typed::<u128>(superstring, raw_reads, k))
    }
}

fn verify_2bit_typed<K: KmerKey>(
    superstring: &[u8],
    raw_reads: &[Vec<u8>],
    k: usize,
) -> Result<(), usize> {
    let mask = K::mask_len(k);
    let n_win = superstring.len() - k + 1;
    let mut seen: FlatMap<K> = FlatMap::with_capacity(n_win.min(raw_reads.len() * 2 + 64).max(n_win));
    let mut cur = K::zero();
    let mut run = 0usize;
    for &b in superstring {
        if let Some(bits) = acgt_to_bits(b) {
            cur = cur.push_base(bits).bit_and(mask);
            run += 1;
            if run >= k {
                seen.get_or_insert_with(cur, || 1);
            }
        } else {
            cur = K::zero();
            run = 0;
        }
    }
    for (idx, r) in raw_reads.iter().enumerate() {
        if r.is_empty() {
            continue;
        }
        let key = encode_slice::<K>(r);
        if seen.get(key).is_none() {
            return Err(idx);
        }
    }
    Ok(())
}
