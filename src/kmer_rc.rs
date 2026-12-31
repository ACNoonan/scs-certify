//! Fast `O(n * k)` 2-bit packed Bidirected De Bruijn + Bidirectional `BiGreedy` solver,
//! exact 2-bit `W_sam_RC` telescoping lower bound, rolling 2-bit RC containment verifier,
//! and FMSI-compatible case-masked FASTA formatter (`min-one` / `max-one`) for canonical
//! ACGT `k`-mer sets (`2 <= k <= 63`).
//!
//! # Why this exists
//! Real bioinformatics `k`-mer indexers (`kmercamel` + `FMSI`) operate in bidirectional
//! (canonical `k`-mer) mode by default, representing a set `K` of canonical `k`-mers as a
//! DNA SCS-RC superstring `W` together with a case mask (UPPERCASE = true `k`-mer start,
//! lowercase = masked off-target position).
//!
//! This module computes:
//! 1. Exact `W_sam_RC = max((k - 1) + |K|, max_{1 <= l <= k} ((l - 1) + ceil(S_2(l) / 2)))`
//!    in `O(n + B*k)` time and `O(n)` 2-bit memory without building a Suffix Automaton
//!    (matching `compute_w_sam_rc` on palindrome-free sets and strictly tighter with palindromes).
//! 2. Bidirected simplitig compaction (`O(n)`) followed by bucketed bidirectional `BiGreedy`
//!    merging over overlaps `d = k - 1` down to `1` (`O(M * k)` using an `O(1)` mirror-chain
//!    invariant that guarantees no contig and its reverse complement ever enter the same chain).
//! 3. Exact `O(|W|)` rolling 2-bit canonical containment verification and FMSI-compatible
//!    `min-one` / `max-one` case-masked FASTA formatting (zero external dependencies, no GLPK).

use crate::kmer::{acgt_to_bits, detect_acgt_kmer_len};

#[derive(Debug, Clone)]
pub struct KmerRcResult {
    pub superstring: Vec<u8>,
    pub w_sam_rc: usize,
    pub w_sam_rc_cyc: usize,
    pub n_canon: usize,
    pub n_fwd_unique: usize,
    pub n_simplitigs: usize,
    pub k: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskMode {
    /// Mark each target k-mer uppercase exactly once (minimum ones, matches `kmercamel compute -o`).
    MinOnes,
    /// Mark every occurrence of every target k-mer uppercase (maximum ones, matches `kmercamel compute -M`).
    MaxOnes,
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

#[inline]
fn revcomp_u64(x: u64, len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let mut v = !x;
    v = ((v >> 2) & 0x3333_3333_3333_3333) | ((v & 0x3333_3333_3333_3333) << 2);
    v = ((v >> 4) & 0x0F0F_0F0F_0F0F_0F0F) | ((v & 0x0F0F_0F0F_0F0F_0F0F) << 4);
    v = v.swap_bytes();
    v >> (64 - 2 * len)
}

#[inline]
fn revcomp_u128(x: u128, len: usize) -> u128 {
    if len == 0 {
        return 0;
    }
    let lo = revcomp_u64(x as u64, 32) as u128;
    let hi = revcomp_u64((x >> 64) as u64, 32) as u128;
    let full = (lo << 64) | hi;
    full >> (128 - 2 * len)
}

trait RcKey: Copy + Eq + Ord {
    const EMPTY: Self;
    fn zero() -> Self;
    fn push_right(self, b: u8, mask: Self) -> Self;
    fn push_left(self, b: u8, shift_top: usize) -> Self;
    fn pop_right(self) -> Self;
    fn shift_right_bases(self, n_bases: usize) -> Self;
    fn mask_len(len: usize) -> Self;
    fn bit_and(self, mask: Self) -> Self;
    fn revcomp(self, len: usize) -> Self;
    fn hash_mix(self) -> usize;
    fn decode_into(self, len: usize, out: &mut Vec<u8>);
}

impl RcKey for u64 {
    const EMPTY: Self = u64::MAX;
    #[inline]
    fn zero() -> Self {
        0
    }
    #[inline]
    fn push_right(self, b: u8, mask: Self) -> Self {
        ((self << 2) | (b as u64)) & mask
    }
    #[inline]
    fn push_left(self, b: u8, shift_top: usize) -> Self {
        (self >> 2) | ((b as u64) << shift_top)
    }
    #[inline]
    fn pop_right(self) -> Self {
        self >> 2
    }
    #[inline]
    fn shift_right_bases(self, n_bases: usize) -> Self {
        self >> (2 * n_bases)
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
    fn revcomp(self, len: usize) -> Self {
        revcomp_u64(self, len)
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

impl RcKey for u128 {
    const EMPTY: Self = u128::MAX;
    #[inline]
    fn zero() -> Self {
        0
    }
    #[inline]
    fn push_right(self, b: u8, mask: Self) -> Self {
        ((self << 2) | (b as u128)) & mask
    }
    #[inline]
    fn push_left(self, b: u8, shift_top: usize) -> Self {
        (self >> 2) | ((b as u128) << shift_top)
    }
    #[inline]
    fn pop_right(self) -> Self {
        self >> 2
    }
    #[inline]
    fn shift_right_bases(self, n_bases: usize) -> Self {
        self >> (2 * n_bases)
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
    fn revcomp(self, len: usize) -> Self {
        revcomp_u128(self, len)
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

/// Compact open-addressed `K -> u32` hash map with `K::EMPTY` sentinel (valid for `len <= 31` in
/// `u64` and `len <= 63` in `u128`).
struct FlatMap<K: RcKey> {
    keys: Vec<K>,
    vals: Vec<u32>,
    mask: usize,
    len: usize,
}

impl<K: RcKey> FlatMap<K> {
    fn with_capacity(expected: usize) -> Self {
        let cap = (expected.saturating_mul(2).max(16)).next_power_of_two();
        Self {
            keys: vec![K::EMPTY; cap],
            vals: vec![0; cap],
            mask: cap - 1,
            len: 0,
        }
    }

    #[inline]
    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let new_mask = new_cap - 1;
        let mut nkeys = vec![K::EMPTY; new_cap];
        let mut nvals = vec![0u32; new_cap];
        for i in 0..self.keys.len() {
            let k = self.keys[i];
            if k != K::EMPTY {
                let mut p = k.hash_mix() & new_mask;
                while nkeys[p] != K::EMPTY {
                    p = (p + 1) & new_mask;
                }
                nkeys[p] = k;
                nvals[p] = self.vals[i];
            }
        }
        self.keys = nkeys;
        self.vals = nvals;
        self.mask = new_mask;
    }

    #[inline]
    fn get(&self, key: K) -> Option<u32> {
        let mut p = key.hash_mix() & self.mask;
        loop {
            let k = self.keys[p];
            if k == key {
                return Some(self.vals[p]);
            }
            if k == K::EMPTY {
                return None;
            }
            p = (p + 1) & self.mask;
        }
    }

    #[inline]
    fn get_or_insert_with<F: FnOnce() -> u32>(&mut self, key: K, f: F) -> (u32, bool) {
        if (self.len + 1) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut p = key.hash_mix() & self.mask;
        loop {
            let k = self.keys[p];
            if k == key {
                return (self.vals[p], false);
            }
            if k == K::EMPTY {
                let v = f();
                self.keys[p] = key;
                self.vals[p] = v;
                self.len += 1;
                return (v, true);
            }
            p = (p + 1) & self.mask;
        }
    }

    #[inline]
    fn get_mut_or_insert(&mut self, key: K, default: u32) -> &mut u32 {
        if (self.len + 1) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut p = key.hash_mix() & self.mask;
        loop {
            let k = self.keys[p];
            if k == key {
                return &mut self.vals[p];
            }
            if k == K::EMPTY {
                self.keys[p] = key;
                self.vals[p] = default;
                self.len += 1;
                return &mut self.vals[p];
            }
            p = (p + 1) & self.mask;
        }
    }

    fn iter(&self) -> impl Iterator<Item = (K, u32)> + '_ {
        self.keys
            .iter()
            .zip(self.vals.iter())
            .filter(|(&k, _)| k != K::EMPTY)
            .map(|(&k, &v)| (k, v))
    }
}

#[inline]
fn encode_kmer<K: RcKey>(s: &[u8]) -> K {
    let mut v = K::zero();
    let mask = K::mask_len(s.len());
    for &b in s {
        v = v.push_right(acgt_to_bits(b).unwrap(), mask);
    }
    v
}

#[inline]
fn canonical_key<K: RcKey>(x: K, k: usize) -> K {
    let r = x.revcomp(k);
    if x <= r { x } else { r }
}

/// Exact `O(n + B*k)` 2-bit telescoping `W_sam_RC` (open) and `W_sam_RC_cyc` (circular) lower
/// bounds on canonical `k`-mers.
fn compute_w_sam_rc_2bit<K: RcKey>(canon_kmers: &[K], k: usize) -> (usize, usize) {
    let n_canon = canon_kmers.len();
    if n_canon == 0 {
        return (0, 0);
    }
    if n_canon == 1 {
        return (k, 1);
    }

    let mask_km1 = K::mask_len(k - 1);
    let mut deg_map: FlatMap<K> = FlatMap::with_capacity(n_canon * 2);
    // Pack `(outdeg: u16, indeg: u16)` into `u32` (since each vertex in DBG has outdeg, indeg <= 4!).
    let mut s2_k = 0usize;
    for &c in canon_kmers {
        let rc = c.revcomp(k);
        let pair_count = if rc == c { 1 } else { 2 };
        let items = [c, rc];
        for &km in &items[..pair_count] {
            s2_k += 1;
            let u = km.pop_right();
            let v = km.bit_and(mask_km1);
            let du = deg_map.get_mut_or_insert(u, 0);
            *du += 1; // low 16 bits = outdeg
            let dv = deg_map.get_mut_or_insert(v, 0);
            *dv += 1 << 16; // high 16 bits = indeg
        }
    }

    // Level k: S_2(k) = |S_2|, plus exact `(k - 1) + n_canon` (strictly tighter with palindromes).
    let mut best_lb = (k - 1) + n_canon;
    let lb_k = (k - 1) + (s2_k + 1) / 2;
    if lb_k > best_lb {
        best_lb = lb_k;
    }
    let mut best_cyc = n_canon.max((s2_k + 1) / 2);

    // Collect unbalanced (k - 1)-mers: rho = outdeg, lam = indeg.
    let mut prev_u: Vec<(K, u32)> = Vec::new();
    let mut prev_d: Vec<(K, u32)> = Vec::new();
    let mut s2_cur = s2_k;

    for (node, packed) in deg_map.iter() {
        let out_d = packed & 0xFFFF;
        let in_d = packed >> 16;
        if out_d > in_d {
            let diff = out_d - in_d;
            prev_u.push((node, diff));
        } else if in_d > out_d {
            let diff = in_d - out_d;
            prev_d.push((node, diff));
            s2_cur += diff as usize;
        }
    }
    drop(deg_map);
    let half_km1 = (s2_cur + 1) / 2;
    let lb_km1 = (k - 2) + half_km1;
    if lb_km1 > best_lb {
        best_lb = lb_km1;
    }
    if half_km1 > best_cyc {
        best_cyc = half_km1;
    }

    // Telescope l = k - 2 down to 1 on ONLY the unbalanced strings!
    for l in (1..=(k - 2)).rev() {
        let mask_l = K::mask_len(l);
        let mut bal: FlatMap<K> = FlatMap::with_capacity(prev_u.len() + prev_d.len() + 4);
        let mut keys_l: Vec<K> = Vec::with_capacity(prev_u.len() + prev_d.len());
        let mut rho_l: Vec<u64> = Vec::with_capacity(prev_u.len() + prev_d.len());
        let mut lam_l: Vec<u64> = Vec::with_capacity(prev_u.len() + prev_d.len());

        for &(y, cnt) in &prev_u {
            let pref = y.pop_right();
            let (id, is_new) = bal.get_or_insert_with(pref, || keys_l.len() as u32);
            if is_new {
                keys_l.push(pref);
                rho_l.push(cnt as u64);
                lam_l.push(0);
            } else {
                rho_l[id as usize] += cnt as u64;
            }
        }
        for &(y, cnt) in &prev_d {
            let suff = y.bit_and(mask_l);
            let (id, is_new) = bal.get_or_insert_with(suff, || keys_l.len() as u32);
            if is_new {
                keys_l.push(suff);
                rho_l.push(0);
                lam_l.push(cnt as u64);
            } else {
                lam_l[id as usize] += cnt as u64;
            }
        }

        prev_u.clear();
        prev_d.clear();
        let mut added = 0u64;
        for idx in 0..keys_l.len() {
            let r = rho_l[idx];
            let lm = lam_l[idx];
            if r > lm {
                prev_u.push((keys_l[idx], (r - lm) as u32));
            } else if lm > r {
                let diff = lm - r;
                prev_d.push((keys_l[idx], diff as u32));
                added += diff;
            }
        }
        s2_cur += added as usize;
        let half_l = (s2_cur + 1) / 2;
        let lb_l = (l - 1) + half_l;
        if lb_l > best_lb {
            best_lb = lb_l;
        }
        if half_l > best_cyc {
            best_cyc = half_l;
        }
        if prev_u.is_empty() && prev_d.is_empty() {
            break;
        }
    }

    (best_lb, best_cyc)
}

#[inline]
fn max_overlap_2bit<K: RcKey>(suff: K, pref: K, km1: usize) -> u8 {
    for d in (1..=km1).rev() {
        let mask_d = K::mask_len(d);
        if suff.bit_and(mask_d) == pref.shift_right_bases(km1 - d) {
            return d as u8;
        }
    }
    0
}

/// Fast `O(M^2)` bidirected local search (single-contig strand flips + bidirected 2-opt segment
/// reversals + bidirected Or-Opt(1..3)) over the compacted simplitig order (`M <= 1200`).
fn polish_simplitig_order_rc<K: RcKey>(
    ord: &mut Vec<usize>,
    pref_km1: &[K],
    suff_km1: &[K],
    km1: usize,
    max_passes: usize,
) {
    let m = ord.len();
    if m <= 1 {
        return;
    }
    let m2 = pref_km1.len();
    let mut ov = vec![0u8; m2 * m2];
    for u in 0..m2 {
        let su = suff_km1[u];
        for v in 0..m2 {
            if (u >> 1) != (v >> 1) {
                ov[u * m2 + v] = max_overlap_2bit(su, pref_km1[v], km1);
            }
        }
    }
    let get_ov = |u: usize, v: usize| ov[u * m2 + v] as i32;

    for _pass in 0..max_passes {
        let mut improved = false;

        // 1. Single-simplitig strand flips (`u -> u ^ 1`).
        for i in 0..m {
            let u = ord[i];
            let fu = u ^ 1;
            let cur_o = (if i > 0 { get_ov(ord[i - 1], u) } else { 0 })
                + (if i + 1 < m { get_ov(u, ord[i + 1]) } else { 0 });
            let new_o = (if i > 0 { get_ov(ord[i - 1], fu) } else { 0 })
                + (if i + 1 < m { get_ov(fu, ord[i + 1]) } else { 0 });
            if new_o > cur_o {
                ord[i] = fu;
                improved = true;
            }
        }

        // 2. Bidirected 2-opt: reverse segment `ord[i..=j]` AND flip every simplitig in it
        //    (all internal overlaps of the segment are preserved identically!).
        'two_opt: for i in 0..m {
            for j in (i + 1)..m {
                let cur_o = (if i > 0 { get_ov(ord[i - 1], ord[i]) } else { 0 })
                    + (if j + 1 < m { get_ov(ord[j], ord[j + 1]) } else { 0 });
                let new_o = (if i > 0 { get_ov(ord[i - 1], ord[j] ^ 1) } else { 0 })
                    + (if j + 1 < m { get_ov(ord[i] ^ 1, ord[j + 1]) } else { 0 });
                if new_o > cur_o {
                    ord[i..=j].reverse();
                    for x in &mut ord[i..=j] {
                        *x ^= 1;
                    }
                    improved = true;
                    break 'two_opt;
                }
            }
        }

        // 3. Bidirected Or-Opt(1..3) relocation (forward or reversed+flipped).
        for blk in 1..=3usize {
            if blk >= m {
                break;
            }
            let mut i = 0usize;
            while i + blk <= m {
                let first = ord[i];
                let last = ord[i + blk - 1];
                let rem_gain = (if i > 0 && i + blk < m {
                    get_ov(ord[i - 1], ord[i + blk])
                } else {
                    0
                }) - (if i > 0 { get_ov(ord[i - 1], first) } else { 0 })
                    - (if i + blk < m { get_ov(last, ord[i + blk]) } else { 0 });

                let rev_first = last ^ 1;
                let rev_last = first ^ 1;
                let rem_len = m - blk;
                let mut best_gain = 0i32;
                let mut best_pos = usize::MAX;
                let mut best_rev = false;

                // Map index in remaining array (with `ord[i..i+blk]` removed) back to `ord`.
                let rem_at = |idx: usize| -> usize {
                    if idx < i { ord[idx] } else { ord[idx + blk] }
                };
                for pos in 0..=rem_len {
                    if pos == i {
                        continue;
                    }
                    let cut = if pos > 0 && pos < rem_len {
                        get_ov(rem_at(pos - 1), rem_at(pos))
                    } else {
                        0
                    };
                    let add_fwd = (if pos > 0 { get_ov(rem_at(pos - 1), first) } else { 0 })
                        + (if pos < rem_len { get_ov(last, rem_at(pos)) } else { 0 })
                        - cut;
                    if rem_gain + add_fwd > best_gain {
                        best_gain = rem_gain + add_fwd;
                        best_pos = pos;
                        best_rev = false;
                    }
                    let add_rev = (if pos > 0 { get_ov(rem_at(pos - 1), rev_first) } else { 0 })
                        + (if pos < rem_len { get_ov(rev_last, rem_at(pos)) } else { 0 })
                        - cut;
                    if rem_gain + add_rev > best_gain {
                        best_gain = rem_gain + add_rev;
                        best_pos = pos;
                        best_rev = true;
                    }
                }
                if best_gain > 0 {
                    let mut block: Vec<usize> = ord[i..i + blk].to_vec();
                    if best_rev {
                        block.reverse();
                        for x in &mut block {
                            *x ^= 1;
                        }
                    }
                    let mut next_ord = Vec::with_capacity(m);
                    for idx in 0..best_pos {
                        next_ord.push(rem_at(idx));
                    }
                    next_ord.extend_from_slice(&block);
                    for idx in best_pos..rem_len {
                        next_ord.push(rem_at(idx));
                    }
                    *ord = next_ord;
                    improved = true;
                } else {
                    i += 1;
                }
            }
        }

        if !improved {
            break;
        }
    }
}

/// Core 2-bit Bidirected Simplitigs + Bidirectional `BiGreedy` + `O(M^2)` Bidirected Local Search
/// + Exact 2-bit `W_sam_RC` on deduplicated canonical 2-bit `k`-mers.
fn solve_kmer_rc_from_canon<K: RcKey>(
    kmer_map: FlatMap<K>,
    canon_kmers: Vec<K>,
    n_fwd_unique: usize,
    k: usize,
) -> KmerRcResult {
    let n_canon = canon_kmers.len();
    if n_canon == 0 {
        return KmerRcResult {
            superstring: Vec::new(),
            w_sam_rc: 0,
            w_sam_rc_cyc: 0,
            n_canon: 0,
            n_fwd_unique: 0,
            n_simplitigs: 0,
            k,
        };
    }
    let mask_k = K::mask_len(k);
    let shift_top = 2 * (k - 1);

    // 2. Exact O(n + B*k) 2-bit W_sam_RC and W_sam_RC_cyc lower bounds.
    let (w_sam_rc, w_sam_rc_cyc) = compute_w_sam_rc_2bit(&canon_kmers, k);

    // 3. Stage A: O(n) Bidirected Simplitigs in deterministic canonical lexicographic order
    //    (invariant to input FASTA/read ordering).
    let mut seed_order: Vec<usize> = (0..n_canon).collect();
    seed_order.sort_unstable_by_key(|&i| canon_kmers[i]);

    let mut visited = vec![false; n_canon];
    let mut contigs: Vec<Vec<u8>> = Vec::new();
    let mut left_buf: Vec<u8> = Vec::new();
    let mut right_buf: Vec<u8> = Vec::new();

    for start_idx in seed_order {
        if visited[start_idx] {
            continue;
        }
        visited[start_idx] = true;
        let seed = canon_kmers[start_idx];

        // Extend right along (k-1)-overlaps.
        right_buf.clear();
        let mut cur_r = seed;
        loop {
            let mut found = None;
            for b in 0u8..4 {
                let nxt = cur_r.push_right(b, mask_k);
                let cn = canonical_key(nxt, k);
                if let Some(id) = kmer_map.get(cn) {
                    if !visited[id as usize] {
                        visited[id as usize] = true;
                        found = Some((b, nxt));
                        break;
                    }
                }
            }
            if let Some((b, nxt)) = found {
                right_buf.push(bits_to_acgt(b));
                cur_r = nxt;
            } else {
                break;
            }
        }

        // Extend left along (k-1)-overlaps.
        left_buf.clear();
        let mut cur_l = seed;
        loop {
            let mut found = None;
            for b in 0u8..4 {
                let prv = cur_l.push_left(b, shift_top);
                let cp = canonical_key(prv, k);
                if let Some(id) = kmer_map.get(cp) {
                    if !visited[id as usize] {
                        visited[id as usize] = true;
                        found = Some((b, prv));
                        break;
                    }
                }
            }
            if let Some((b, prv)) = found {
                left_buf.push(bits_to_acgt(b));
                cur_l = prv;
            } else {
                break;
            }
        }

        let mut contig = Vec::with_capacity(left_buf.len() + k + right_buf.len());
        for &ch in left_buf.iter().rev() {
            contig.push(ch);
        }
        seed.decode_into(k, &mut contig);
        contig.extend_from_slice(&right_buf);
        contigs.push(contig);
    }

    let n_simplitigs = contigs.len();
    if n_simplitigs == 1 {
        let sup = contigs.pop().unwrap();
        assert!(
            verify_kmer_rc_contained_with_map(&sup, &kmer_map, n_canon, k),
            "2-bit Bidirected k-mer RC single-contig output missing input k-mer!"
        );
        return KmerRcResult {
            superstring: sup,
            w_sam_rc,
            w_sam_rc_cyc,
            n_canon,
            n_fwd_unique,
            n_simplitigs: 1,
            k,
        };
    }

    // 4. Stage B: O(M * k) Bucketed Bidirectional BiGreedy over overlaps d = k - 1 down to 1.
    let m2 = 2 * n_simplitigs;
    let mut pref_km1: Vec<K> = vec![K::zero(); m2];
    let mut suff_km1: Vec<K> = vec![K::zero(); m2];
    for (i, ct) in contigs.iter().enumerate() {
        let pf: K = encode_kmer(&ct[..k - 1]);
        let sf: K = encode_kmer(&ct[ct.len() - (k - 1)..]);
        pref_km1[2 * i] = pf;
        suff_km1[2 * i] = sf;
        pref_km1[2 * i + 1] = sf.revcomp(k - 1);
        suff_km1[2 * i + 1] = pf.revcomp(k - 1);
    }

    let mut next_node = vec![usize::MAX; m2];
    let mut prev_node = vec![usize::MAX; m2];
    let mut chain_tail: Vec<usize> = (0..m2).collect();
    let mut chain_head: Vec<usize> = (0..m2).collect();
    let mut next_ov = vec![0usize; m2];

    let mut active_heads: Vec<usize> = (0..m2).collect();
    let mut active_tails: Vec<usize> = (0..m2).collect();

    for d in (1..=(k - 1)).rev() {
        if active_heads.len() <= 2 {
            break;
        }
        let mask_d = K::mask_len(d);
        let shift_pref = k - 1 - d;

        let mut bucket_map: FlatMap<K> = FlatMap::with_capacity(active_heads.len());
        let mut head_bucket: Vec<u32> = Vec::with_capacity(active_heads.len());
        let mut counts: Vec<u32> = Vec::new();
        for &h in &active_heads {
            let key = pref_km1[h].shift_right_bases(shift_pref);
            let (bid, is_new) = bucket_map.get_or_insert_with(key, || counts.len() as u32);
            if is_new {
                counts.push(1);
            } else {
                counts[bid as usize] += 1;
            }
            head_bucket.push(bid);
        }
        let nb = counts.len();
        let mut offsets = vec![0usize; nb + 1];
        for b in 0..nb {
            offsets[b + 1] = offsets[b] + counts[b] as usize;
        }
        let mut bucket_items = vec![0usize; active_heads.len()];
        let mut cursor = offsets[..nb].to_vec();
        for (idx, &h) in active_heads.iter().enumerate() {
            let b = head_bucket[idx] as usize;
            bucket_items[cursor[b]] = h;
            cursor[b] += 1;
        }
        let mut scan_pos = offsets[..nb].to_vec();

        let do_merge = |t: usize,
                        h: usize,
                        ov: usize,
                        next_node: &mut [usize],
                        prev_node: &mut [usize],
                        chain_head: &mut [usize],
                        chain_tail: &mut [usize],
                        next_ov: &mut [usize]| {
            let ht = chain_head[t];
            let th = chain_tail[h];
            next_node[t] = h;
            prev_node[h] = t;
            next_ov[t] = ov;
            chain_tail[ht] = th;
            chain_head[th] = ht;
        };

        for &t in &active_tails {
            if next_node[t] != usize::MAX {
                continue;
            }
            let key = suff_km1[t].bit_and(mask_d);
            let Some(bid) = bucket_map.get(key) else {
                continue;
            };
            let b = bid as usize;
            let end = offsets[b + 1];
            let ht = chain_head[t];
            let mirror_ht = t ^ 1;

            while scan_pos[b] < end && prev_node[bucket_items[scan_pos[b]]] != usize::MAX {
                scan_pos[b] += 1;
            }
            let mut chosen = usize::MAX;
            let mut pos = scan_pos[b];
            while pos < end {
                let h = bucket_items[pos];
                if prev_node[h] == usize::MAX && h != ht && h != mirror_ht {
                    chosen = h;
                    break;
                }
                pos += 1;
            }
            if chosen == usize::MAX {
                continue;
            }
            let h = chosen;
            let mt = h ^ 1;
            let mh = t ^ 1;
            debug_assert_eq!(next_node[mt], usize::MAX);
            debug_assert_eq!(prev_node[mh], usize::MAX);
            do_merge(
                t,
                h,
                d,
                &mut next_node,
                &mut prev_node,
                &mut chain_head,
                &mut chain_tail,
                &mut next_ov,
            );
            do_merge(
                mt,
                mh,
                d,
                &mut next_node,
                &mut prev_node,
                &mut chain_head,
                &mut chain_tail,
                &mut next_ov,
            );
        }

        active_heads.retain(|&h| prev_node[h] == usize::MAX);
        active_tails.retain(|&t| next_node[t] == usize::MAX);
    }

    // 5. Extract representative simplitig order, optionally polish with fast O(M^2) bidirected
    //    local search (flip + 2-opt + Or-Opt) when M <= 1200 and a gap remains, then assemble.
    let mut used_pair = vec![false; n_simplitigs];
    let mut order: Vec<usize> = Vec::with_capacity(n_simplitigs);
    let mut total_ct_len = 0usize;
    let mut total_ov = 0usize;

    for &h in &active_heads {
        if used_pair[h >> 1] {
            continue;
        }
        let mut cur = h;
        let mut prev_ov = 0usize;
        while cur != usize::MAX {
            used_pair[cur >> 1] = true;
            order.push(cur);
            total_ct_len += contigs[cur >> 1].len();
            total_ov += prev_ov;
            prev_ov = next_ov[cur];
            cur = next_node[cur];
        }
    }

    let est_len = total_ct_len - total_ov;
    if est_len > w_sam_rc && n_simplitigs <= 250 {
        polish_simplitig_order_rc(&mut order, &pref_km1, &suff_km1, k - 1, 12);
    }

    let mut superstring = Vec::with_capacity(est_len + 64);
    for (idx, &cur) in order.iter().enumerate() {
        let prev_ov = if idx == 0 {
            0
        } else {
            max_overlap_2bit(suff_km1[order[idx - 1]], pref_km1[cur], k - 1) as usize
        };
        let base_ct = &contigs[cur >> 1];
        if (cur & 1) == 0 {
            superstring.extend_from_slice(&base_ct[prev_ov..]);
        } else {
            let skip_end = base_ct.len() - prev_ov;
            for &b in base_ct[..skip_end].iter().rev() {
                superstring.push(match b {
                    b'A' => b'T',
                    b'C' => b'G',
                    b'G' => b'C',
                    _ => b'A',
                });
            }
        }
    }

    // Unconditional O(|W|) 2-bit verification reusing `kmer_map` (zero extra hash-table build!).
    assert!(
        verify_kmer_rc_contained_with_map(&superstring, &kmer_map, n_canon, k),
        "2-bit Bidirected k-mer RC output missing input k-mer!"
    );

    KmerRcResult {
        superstring,
        w_sam_rc,
        w_sam_rc_cyc,
        n_canon,
        n_fwd_unique,
        n_simplitigs,
        k,
    }
}

fn verify_kmer_rc_contained_with_map<K: RcKey>(
    superstring: &[u8],
    map: &FlatMap<K>,
    n_canon: usize,
    k: usize,
) -> bool {
    if n_canon == 0 {
        return true;
    }
    if superstring.len() < k {
        return false;
    }
    let mut seen = vec![false; n_canon];
    let mut seen_cnt = 0usize;
    let mask_k = K::mask_len(k);
    let shift_top = 2 * (k - 1);
    let mut fwd = K::zero();
    let mut rc = K::zero();
    let mut valid_run = 0usize;

    for &ch in superstring {
        if let Some(b) = acgt_to_bits(ch.to_ascii_uppercase()) {
            fwd = fwd.push_right(b, mask_k);
            rc = rc.push_left(3 ^ b, shift_top);
            valid_run += 1;
            if valid_run >= k {
                let c = if fwd <= rc { fwd } else { rc };
                if let Some(id) = map.get(c) {
                    let i = id as usize;
                    if !seen[i] {
                        seen[i] = true;
                        seen_cnt += 1;
                        if seen_cnt == n_canon {
                            return true;
                        }
                    }
                }
            }
        } else {
            fwd = K::zero();
            rc = K::zero();
            valid_run = 0;
        }
    }
    seen_cnt == n_canon
}

fn solve_kmer_rc_typed<K: RcKey>(req: &[Vec<u8>], k: usize) -> KmerRcResult {
    let n = req.len();
    let mut kmer_map: FlatMap<K> = FlatMap::with_capacity(n);
    let mut canon_kmers: Vec<K> = Vec::with_capacity(n);
    let mut strand_seen: Vec<u8> = Vec::with_capacity(n);
    let mut n_fwd_unique = 0usize;

    for s in req {
        let km: K = encode_kmer(s);
        let rc = km.revcomp(k);
        let (c, bit) = if km <= rc { (km, 1u8) } else { (rc, 2u8) };
        let (id, is_new) = kmer_map.get_or_insert_with(c, || canon_kmers.len() as u32);
        if is_new {
            canon_kmers.push(c);
            strand_seen.push(bit);
            n_fwd_unique += 1;
        } else if (strand_seen[id as usize] & bit) == 0 {
            strand_seen[id as usize] |= bit;
            n_fwd_unique += 1;
        }
    }
    solve_kmer_rc_from_canon(kmer_map, canon_kmers, n_fwd_unique, k)
}

fn solve_kmer_rc_from_seqs_typed<K: RcKey>(
    seqs: &[Vec<u8>],
    k: usize,
    acgt_only: bool,
) -> Option<KmerRcResult> {
    let mask_k = K::mask_len(k);
    let shift_top = 2 * (k - 1);
    let est: usize = seqs
        .iter()
        .map(|s| s.len().saturating_sub(k - 1))
        .sum::<usize>()
        .min(4_000_000);

    let mut kmer_map: FlatMap<K> = FlatMap::with_capacity(est.max(16));
    let mut canon_kmers: Vec<K> = Vec::with_capacity(est.min(1_000_000));
    let mut strand_seen: Vec<u8> = Vec::with_capacity(est.min(1_000_000));
    let mut n_fwd_unique = 0usize;

    for s in seqs {
        if s.len() < k {
            continue;
        }
        let mut fwd = K::zero();
        let mut rc = K::zero();
        let mut run = 0usize;
        for &raw_b in s {
            let up = raw_b.to_ascii_uppercase();
            let b_opt = acgt_to_bits(up);
            if !acgt_only && b_opt.is_none() {
                return None;
            }
            if let Some(b) = b_opt {
                fwd = fwd.push_right(b, mask_k);
                rc = rc.push_left(3 ^ b, shift_top);
                run += 1;
                if run >= k {
                    let (c, bit) = if fwd <= rc { (fwd, 1u8) } else { (rc, 2u8) };
                    let (id, is_new) = kmer_map.get_or_insert_with(c, || canon_kmers.len() as u32);
                    if is_new {
                        canon_kmers.push(c);
                        strand_seen.push(bit);
                        n_fwd_unique += 1;
                    } else if (strand_seen[id as usize] & bit) == 0 {
                        strand_seen[id as usize] |= bit;
                        n_fwd_unique += 1;
                    }
                }
            } else {
                fwd = K::zero();
                rc = K::zero();
                run = 0;
            }
        }
    }

    Some(solve_kmer_rc_from_canon(kmer_map, canon_kmers, n_fwd_unique, k))
}

/// Fast `O(n * k)` 2-bit Bidirected De Bruijn + Bidirectional `BiGreedy` + exact `W_sam_RC`
/// for equal-length ACGT `k`-mer sets (`2 <= k <= 63`). Returns `None` if `req` is not an
/// equal-length ACGT `k`-mer set in `2..=63`.
pub fn solve_kmer_dbg_rc(req: &[Vec<u8>]) -> Option<KmerRcResult> {
    let k = detect_acgt_kmer_len(req)?;
    if k > 63 {
        return None;
    }
    if k <= 31 {
        Some(solve_kmer_rc_typed::<u64>(req, k))
    } else {
        Some(solve_kmer_rc_typed::<u128>(req, k))
    }
}

/// Directly streams raw FASTA/FASTQ/line sequences into canonical 2-bit `k`-mers (`2 <= k <= 63`),
/// skipping all `Vec<Vec<u8>>` allocations and sorting, then runs degree-aware Bidirected
/// Simplitigs + Bidirectional `BiGreedy` + exact 2-bit `W_sam_RC`.
pub fn solve_kmer_dbg_rc_from_seqs(
    seqs: &[Vec<u8>],
    k: usize,
    acgt_only: bool,
) -> Option<KmerRcResult> {
    if !(2..=63).contains(&k) {
        return None;
    }
    if k <= 31 {
        solve_kmer_rc_from_seqs_typed::<u64>(seqs, k, acgt_only)
    } else {
        solve_kmer_rc_from_seqs_typed::<u128>(seqs, k, acgt_only)
    }
}

/// Format an FMSI/kmercamel-compatible case-masked superstring (`UPPERCASE` = start of a true
/// input `k`-mer, `lowercase` = masked/false-positive position, trailing `k - 1` bases lowercase)
/// by streaming target `k`-mers directly from raw FASTA/FASTQ sequences with zero per-`k`-mer
/// heap allocation.
pub fn format_masked_superstring_from_seqs(
    superstring: &[u8],
    seqs: &[Vec<u8>],
    k: usize,
    acgt_only: bool,
    is_rc: bool,
    mode: MaskMode,
) -> Result<(Vec<u8>, usize), String> {
    if !(2..=63).contains(&k) {
        return Err("--out-masked supports 2 <= k <= 63".to_string());
    }
    if k <= 31 {
        format_masked_from_seqs_typed::<u64>(superstring, seqs, k, acgt_only, is_rc, mode)
    } else {
        format_masked_from_seqs_typed::<u128>(superstring, seqs, k, acgt_only, is_rc, mode)
    }
}

/// Format an FMSI/kmercamel-compatible case-masked superstring (`UPPERCASE` = start of a true
/// input `k`-mer, `lowercase` = masked/false-positive position, trailing `k - 1` bases lowercase).
///
/// Works for both unidirectional (`is_rc == false`) and bidirectional canonical (`is_rc == true`)
/// equal-length ACGT `k`-mer sets (`2 <= k <= 63`). Verifies that every unique target `k`-mer is
/// emitted uppercase at least once (and exactly once in `MaskMode::MinOnes`).
pub fn format_masked_superstring(
    superstring: &[u8],
    raw_kmers: &[Vec<u8>],
    is_rc: bool,
    mode: MaskMode,
) -> Result<(Vec<u8>, usize), String> {
    let k = detect_acgt_kmer_len(raw_kmers)
        .ok_or_else(|| "--out-masked requires equal-length ACGT k-mers (2 <= k <= 63)".to_string())?;
    if k > 63 {
        return Err("--out-masked supports k <= 63".to_string());
    }
    if k <= 31 {
        format_masked_typed::<u64>(superstring, raw_kmers, k, is_rc, mode)
    } else {
        format_masked_typed::<u128>(superstring, raw_kmers, k, is_rc, mode)
    }
}

fn format_masked_from_seqs_typed<K: RcKey>(
    superstring: &[u8],
    seqs: &[Vec<u8>],
    k: usize,
    acgt_only: bool,
    is_rc: bool,
    mode: MaskMode,
) -> Result<(Vec<u8>, usize), String> {
    if superstring.len() < k {
        return Err("Superstring shorter than k".to_string());
    }
    let est: usize = seqs
        .iter()
        .map(|s| s.len().saturating_sub(k - 1))
        .sum::<usize>()
        .min(4_000_000);
    let mut map: FlatMap<K> = FlatMap::with_capacity(est.max(16));
    let mut n_target = 0usize;
    let mask_k = K::mask_len(k);
    let shift_top = 2 * (k - 1);

    for s in seqs {
        if s.len() < k {
            continue;
        }
        let mut fwd = K::zero();
        let mut rc = K::zero();
        let mut run = 0usize;
        for &raw_b in s {
            let b_opt = if acgt_only || is_rc {
                acgt_to_bits(raw_b.to_ascii_uppercase())
            } else {
                acgt_to_bits(raw_b)
            };
            if !acgt_only && b_opt.is_none() {
                return Err(format!("Non-ACGT byte '{}' in sequence for --out-masked", raw_b as char));
            }
            if let Some(b) = b_opt {
                fwd = fwd.push_right(b, mask_k);
                rc = rc.push_left(3 ^ b, shift_top);
                run += 1;
                if run >= k {
                    let key = if is_rc && rc < fwd { rc } else { fwd };
                    let (_, is_new) = map.get_or_insert_with(key, || n_target as u32);
                    if is_new {
                        n_target += 1;
                    }
                }
            } else {
                fwd = K::zero();
                rc = K::zero();
                run = 0;
            }
        }
    }
    format_masked_with_map(superstring, &map, n_target, k, is_rc, mode)
}

fn format_masked_typed<K: RcKey>(
    superstring: &[u8],
    raw_kmers: &[Vec<u8>],
    k: usize,
    is_rc: bool,
    mode: MaskMode,
) -> Result<(Vec<u8>, usize), String> {
    if superstring.len() < k {
        return Err("Superstring shorter than k".to_string());
    }
    let mut map: FlatMap<K> = FlatMap::with_capacity(raw_kmers.len());
    let mut n_target = 0usize;
    for s in raw_kmers {
        let km: K = encode_kmer(s);
        let key = if is_rc { canonical_key(km, k) } else { km };
        let (_, is_new) = map.get_or_insert_with(key, || n_target as u32);
        if is_new {
            n_target += 1;
        }
    }
    format_masked_with_map(superstring, &map, n_target, k, is_rc, mode)
}

fn format_masked_with_map<K: RcKey>(
    superstring: &[u8],
    map: &FlatMap<K>,
    n_target: usize,
    k: usize,
    is_rc: bool,
    mode: MaskMode,
) -> Result<(Vec<u8>, usize), String> {
    if n_target == 0 {
        return Ok((superstring.to_ascii_lowercase(), 0));
    }
    let mut emitted = vec![false; n_target];
    let mut emitted_unique = 0usize;
    let mut ones_count = 0usize;
    let mut out = Vec::with_capacity(superstring.len());

    let mask_k = K::mask_len(k);
    let shift_top = 2 * (k - 1);
    let mut fwd = K::zero();
    let mut rc = K::zero();
    let mut valid_run = 0usize;

    for (i, &ch) in superstring.iter().enumerate() {
        let up = ch.to_ascii_uppercase();
        let b = acgt_to_bits(up)
            .ok_or_else(|| format!("Non-ACGT byte '{}' in superstring at pos {}", ch as char, i))?;
        fwd = fwd.push_right(b, mask_k);
        rc = rc.push_left(3 ^ b, shift_top);
        valid_run += 1;
        if i + 1 >= k {
            let start_pos = i + 1 - k;
            let start_ch = superstring[start_pos].to_ascii_uppercase();
            let mut set_one = false;
            if valid_run >= k {
                let key = if is_rc && rc < fwd { rc } else { fwd };
                if let Some(id) = map.get(key) {
                    let idx = id as usize;
                    if !emitted[idx] {
                        emitted[idx] = true;
                        emitted_unique += 1;
                        set_one = true;
                    } else if mode == MaskMode::MaxOnes {
                        set_one = true;
                    }
                }
            }
            if set_one {
                out.push(start_ch);
                ones_count += 1;
            } else {
                out.push(start_ch.to_ascii_lowercase());
            }
        }
    }
    // Trailing k - 1 characters are always lowercase (FMSI/kmercamel mask convention).
    for &ch in &superstring[superstring.len() - (k - 1)..] {
        out.push(ch.to_ascii_lowercase());
    }

    if emitted_unique != n_target {
        return Err(format!(
            "Masked superstring verification failed: covered {}/{} unique target k-mers",
            emitted_unique, n_target
        ));
    }
    if mode == MaskMode::MinOnes && ones_count != n_target {
        return Err(format!(
            "MinOnes mask invariant failed: {} ones != {} unique k-mers",
            ones_count, n_target
        ));
    }
    Ok((out, ones_count))
}
