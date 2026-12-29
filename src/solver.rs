//! Sections 2.3 to 7 of the paper: the balanced base graph, periodic layers,
//! connection operations, period-group processing, cycle opening and the Euler tour.

use std::collections::BTreeMap;
use std::time::Instant;

use crate::counts::{compute_forced_counts, ForcedCounts};
use crate::strings::*;
use crate::vocab::{Vocab, NONE};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Edge {
    pub src: u32,
    pub dst: u32,
    pub is_up: bool,
}

pub fn build_base_edges(vocab: &Vocab, fc: &ForcedCounts) -> Vec<Edge> {
    let mut edges = Vec::with_capacity(fc.w_bound * 2);
    for vid in 1..vocab.size() {
        let u = fc.m[vid] - fc.left_sum[vid];
        let d = fc.m[vid] - fc.right_sum[vid];
        let p = vocab.pref[vid];
        let s = vocab.suf[vid];
        let v_u32 = vid as u32;
        for _ in 0..u {
            edges.push(Edge { src: p, dst: v_u32, is_up: true });
        }
        for _ in 0..d {
            edges.push(Edge { src: v_u32, dst: s, is_up: false });
        }
    }
    edges
}

pub fn verify_balanced(vocab: &Vocab, edges: &[Edge]) -> usize {
    let mut indeg = vec![0i64; vocab.size()];
    let mut outdeg = vec![0i64; vocab.size()];
    let mut up_cnt = 0usize;
    let mut down_cnt = 0usize;
    for &e in edges {
        outdeg[e.src as usize] += 1;
        indeg[e.dst as usize] += 1;
        if e.is_up {
            assert_eq!(vocab.pref[e.dst as usize], e.src);
            up_cnt += 1;
        } else {
            assert_eq!(vocab.suf[e.src as usize], e.dst);
            down_cnt += 1;
        }
    }
    assert_eq!(indeg, outdeg, "Graph not balanced!");
    assert_eq!(up_cnt, down_cnt);
    up_cnt
}

pub fn decompose_closed_walks(n_v: usize, edges: &[Edge]) -> Vec<Vec<Edge>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_v];
    for (idx, e) in edges.iter().enumerate() {
        adj[e.src as usize].push(idx);
    }
    let mut used = vec![false; edges.len()];
    let mut ptr = vec![0usize; n_v];
    let mut walks = Vec::new();

    for start_v in 0..n_v {
        while ptr[start_v] < adj[start_v].len() {
            let eidx = adj[start_v][ptr[start_v]];
            if used[eidx] {
                ptr[start_v] += 1;
                continue;
            }
            let mut stack_v: Vec<usize> = vec![start_v];
            let mut stack_e: Vec<Option<usize>> = vec![None];
            let mut circuit: Vec<Edge> = Vec::new();
            while let Some(&v) = stack_v.last() {
                while ptr[v] < adj[v].len() && used[adj[v][ptr[v]]] {
                    ptr[v] += 1;
                }
                if ptr[v] < adj[v].len() {
                    let ei = adj[v][ptr[v]];
                    ptr[v] += 1;
                    used[ei] = true;
                    stack_v.push(edges[ei].dst as usize);
                    stack_e.push(Some(ei));
                } else {
                    stack_v.pop();
                    if let Some(ei) = stack_e.pop().unwrap() {
                        circuit.push(edges[ei]);
                    }
                }
            }
            circuit.reverse();
            assert!(!circuit.is_empty() && circuit[0].src == circuit.last().unwrap().dst);
            walks.push(circuit);
        }
    }
    assert!(used.iter().all(|&u| u));
    walks
}

// ---------------------------------------------------------------------------
// Section 3: Ordered Periodic Layers
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct Layer {
    pub lid: usize,
    pub group_id: usize,
    pub prim: Vec<u8>,     // canonical lex-greatest rotation (t = 0 is distinguished)
    pub p: i64,
    pub z_table: Vec<i64>, // z(x) for x = 0..p-1
    pub rank_in_group: usize,
    pub rooted: bool,
}

impl Layer {
    #[inline]
    pub fn z(&self, x: i64) -> i64 {
        let r = x.rem_euclid(self.p);
        self.z_table[r as usize] + (x - r)
    }
    #[inline]
    pub fn f(&self, x: i64) -> i64 {
        self.z(x - 1)
    }
    #[inline]
    pub fn l(&self, x: i64) -> i64 {
        self.z(x)
    }
    pub fn min_vertex(&self, vocab: &Vocab) -> (i64, i64, u32) {
        let mut best: Option<(i64, i64, u32)> = None;
        for x in 0..self.p {
            let e = self.f(x);
            let ln = e - x;
            if best.is_none() || ln < best.unwrap().0 {
                let vid = vocab.lookup_periodic(&self.prim, x, e);
                assert!(vid != NONE);
                best = Some((ln, x, vid));
            }
        }
        best.unwrap()
    }
}

pub struct Group {
    pub gid: usize,
    pub prim: Vec<u8>,
    pub p: i64,
    pub layer_ids: Vec<usize>,
}

pub fn build_ordered_layers(vocab: &Vocab, base_edges: &[Edge]) -> (Vec<Group>, Vec<Layer>) {
    let walks = decompose_closed_walks(vocab.size(), base_edges);
    let mut grouped: BTreeMap<Vec<u8>, Vec<(usize, Vec<i64>)>> = BTreeMap::new();

    for walk in walks {
        let v0 = walk[0].src;
        let v0_len = vocab.len[v0 as usize] as i64;
        let mut x = 0i64;
        let mut e = v0_len;
        let p_j = walk.iter().filter(|ed| ed.is_up).count() as i64;
        assert!(p_j > 0 && p_j * 2 == walk.len() as i64);
        let mut cyc = vec![255u8; p_j as usize];
        let mut exit_end = vec![0i64; p_j as usize];

        for ed in &walk {
            if ed.is_up {
                let ch = vocab.last_ch[ed.dst as usize];
                let pos = e.rem_euclid(p_j) as usize;
                if cyc[pos] == 255 {
                    cyc[pos] = ch;
                } else {
                    assert_eq!(cyc[pos], ch);
                }
                e += 1;
            } else {
                exit_end[x as usize] = e;
                x += 1;
            }
        }
        assert!(x == p_j && e == v0_len + p_j);
        assert!(cyc.iter().all(|&c| c != 255));

        let p = least_period(&cyc);
        let (prim_canon, rot_shift) = lex_greatest_rotation(&cyc[..p]);
        let mut z_aligned = vec![0i64; p_j as usize];
        let rs = rot_shift as i64;
        for x_new in 0..p_j {
            let x_old_full = x_new + rs;
            let q_shift = x_old_full.div_euclid(p_j);
            let r_old = x_old_full.rem_euclid(p_j);
            let z_old_val = exit_end[r_old as usize] + q_shift * p_j;
            z_aligned[x_new as usize] = z_old_val - rs;
        }
        grouped.entry(prim_canon).or_default().push(((p_j as usize) / p, z_aligned));
    }

    let mut group_specs: Vec<(usize, Vec<u8>, Vec<u8>, Vec<(usize, Vec<i64>)>)> = grouped
        .into_iter()
        .map(|(pc, wl)| (pc.len(), lex_least_rotation(&pc), pc, wl))
        .collect();
    group_specs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut groups = Vec::with_capacity(group_specs.len());
    let mut all_layers = Vec::new();
    for (gid, (p, _ll, prim_canon, walk_list)) in group_specs.into_iter().enumerate() {
        let h: usize = walk_list.iter().map(|(dj, _)| *dj).sum();
        let mut z_tables = vec![vec![0i64; p]; h];
        let mut ex = Vec::with_capacity(h);
        for x in 0..p {
            ex.clear();
            for (dj, z_al) in &walk_list {
                for r in 0..*dj {
                    ex.push(z_al[x + r * p] - (r * p) as i64);
                }
            }
            ex.sort_unstable();
            for i in 0..h {
                z_tables[i][x] = ex[i];
            }
        }
        let mut lids = Vec::with_capacity(h);
        for i in 0..h {
            let lid = all_layers.len();
            let lay = Layer {
                lid,
                group_id: gid,
                prim: prim_canon.clone(),
                p: p as i64,
                z_table: std::mem::take(&mut z_tables[i]),
                rank_in_group: i,
                rooted: false,
            };
            for x in 0..(p as i64) {
                assert!(lay.f(x) <= lay.l(x) && lay.f(x) >= x);
            }
            lids.push(lid);
            all_layers.push(lay);
        }
        groups.push(Group {
            gid,
            prim: prim_canon,
            p: p as i64,
            layer_ids: lids,
        });
    }

    (groups, all_layers)
}

// ---------------------------------------------------------------------------
// Section 4: Connection Operations
// ---------------------------------------------------------------------------

pub fn follow_window_step(vocab: &Vocab, prim: &[u8], w1: (i64, i64), w2: (i64, i64), out: &mut Vec<Edge>) {
    let (a, b) = w1;
    let (c, d) = w2;
    assert!(a <= c && b <= d, "Windows not ordered: {:?} -> {:?}", w1, w2);
    let mut cur = vocab.lookup_periodic(prim, a, b);
    assert!(cur != NONE, "Start window not in V!");
    if c <= b {
        for _ in 0..(c - a) {
            let nxt = vocab.suf[cur as usize];
            out.push(Edge { src: cur, dst: nxt, is_up: false });
            cur = nxt;
        }
        for idx in b..d {
            let ch = text_char(prim, idx);
            let nxt = vocab.step(cur, ch);
            assert!(nxt != NONE);
            out.push(Edge { src: cur, dst: nxt, is_up: true });
            cur = nxt;
        }
    } else {
        for _ in 0..(b - a) {
            let nxt = vocab.suf[cur as usize];
            out.push(Edge { src: cur, dst: nxt, is_up: false });
            cur = nxt;
        }
        assert_eq!(cur, 0);
        for idx in b..c {
            let ch = text_char(prim, idx);
            let nxt = vocab.step(0, ch);
            assert!(nxt != NONE);
            out.push(Edge { src: 0, dst: nxt, is_up: true });
            out.push(Edge { src: nxt, dst: 0, is_up: false });
        }
        for idx in c..d {
            let ch = text_char(prim, idx);
            let nxt = vocab.step(cur, ch);
            assert!(nxt != NONE);
            out.push(Edge { src: cur, dst: nxt, is_up: true });
            cur = nxt;
        }
    }
    debug_assert_eq!(cur, vocab.lookup_periodic(prim, c, d));
}

pub fn follow_window_list(vocab: &Vocab, prim: &[u8], windows: &[(i64, i64)], out: &mut Vec<Edge>) {
    for i in 0..windows.len() - 1 {
        follow_window_step(vocab, prim, windows[i], windows[i + 1], out);
    }
    debug_assert_eq!(
        vocab.lookup_periodic(prim, windows[0].0, windows[0].1),
        vocab.lookup_periodic(prim, windows.last().unwrap().0, windows.last().unwrap().1)
    );
}

pub fn round_trip_eps(vocab: &Vocab, vid: u32, out: &mut Vec<Edge>) {
    let mut cur = vid;
    while cur != 0 {
        let nxt = vocab.suf[cur as usize];
        out.push(Edge { src: cur, dst: nxt, is_up: false });
        cur = nxt;
    }
    let slice = vocab.slice(vid).to_vec();
    for ch in slice {
        let nxt = vocab.step(cur, ch);
        assert!(nxt != NONE);
        out.push(Edge { src: cur, dst: nxt, is_up: true });
        cur = nxt;
    }
    assert_eq!(cur, vid);
}

pub fn join_ordered_band(vocab: &Vocab, layers: &[&Layer], t: i64, h: i64, out: &mut Vec<Edge>) {
    let p = layers[0].p;
    let prim = &layers[0].prim;
    assert!(h >= 0 && h % p == 0);
    let h_end = layers.last().unwrap().f(t);
    let e_end = layers[0].l(t);
    assert!(h_end - e_end <= h);
    if e_end >= h_end {
        return;
    }
    follow_window_list(vocab, prim, &[(t, e_end), (t, h_end), (t + h, e_end + h)], out);
}

pub fn collective_link_walk(vocab: &Vocab, layers: &[&Layer], a: i64, b: i64, out: &mut Vec<Edge>) {
    let k = layers.len() as i64;
    let p = layers[0].p;
    let prim = &layers[0].prim;
    let cap_k = k * p;
    let r_h = layers.last().unwrap().f(a);
    let r_l = layers[0].l(a);
    assert!(r_h <= b + cap_k && r_h - r_l <= cap_k && r_l + cap_k >= b);
    let y = b.max(r_h);
    let mut wins = Vec::with_capacity(layers.len() + 2);
    wins.push((a, b));
    for lay in layers.iter().rev() {
        let mut xi = a;
        while lay.z(xi) < y {
            xi += 1;
            assert!(xi <= a + cap_k);
        }
        assert!(lay.f(xi) <= y && y <= lay.l(xi));
        wins.push((xi, y));
    }
    wins.push((a + cap_k, b + cap_k));
    follow_window_list(vocab, prim, &wins, out);
}

pub struct HostRequestGroup {
    pub child_gid: usize,
    pub child_prim: Vec<u8>,
    pub child_p: i64,
    pub host_a: i64,
    pub host_b: i64,
    pub requesters: Vec<(usize, i64)>, // (child_lid, e_in_host_coords)
}

pub fn fulfill_host_requests(vocab: &Vocab, host: &Layer, req_groups: &[HostRequestGroup], out: &mut Vec<Edge>) {
    let q = host.p;
    let hprim = &host.prim;
    let j_idx = (0..req_groups.len())
        .min_by_key(|&idx| (req_groups[idx].child_p, req_groups[idx].child_gid))
        .unwrap();
    let rec_j = &req_groups[j_idx];
    let (aj, bj) = (rec_j.host_a, rec_j.host_b);
    let cap_t = aj + q;
    let pj = rec_j.child_p;

    let mut shifted_recs = Vec::with_capacity(req_groups.len());
    for (idx, rg) in req_groups.iter().enumerate() {
        let (ai, bi) = (rg.host_a, rg.host_b);
        let delta = if idx != j_idx && (ai, bi) < (aj, bj) { q } else { 0 };
        let ai_s = ai + delta;
        let bi_s = bi + delta;
        assert!(aj <= ai_s && ai_s <= cap_t && bj <= bi_s && bi_s <= bj + q);
        let mut es_s: Vec<i64> = rg.requesters.iter().map(|&(_, e)| e + delta).collect();
        es_s.sort_unstable();
        let pi = rg.child_p;
        let shift_mod = (-delta).rem_euclid(pi) as usize;
        let mut aligned_cprim = Vec::with_capacity(pi as usize);
        aligned_cprim.extend_from_slice(&rg.child_prim[shift_mod..]);
        aligned_cprim.extend_from_slice(&rg.child_prim[..shift_mod]);
        shifted_recs.push((ai_s, bi_s, idx == j_idx, aligned_cprim, pi, es_s));
    }

    shifted_recs.sort_by_key(|r| (if r.2 { 0 } else { 1 }, r.0, r.1));
    let mut host_wins: Vec<(i64, i64)> = Vec::new();
    let e0 = shifted_recs[0].5[0];
    for &e in &shifted_recs[0].5 {
        host_wins.push((aj, e));
    }
    host_wins.push((aj, bj));

    for (ai_s, _bi_s, _is_j, aligned_cprim, pi, es_s) in shifted_recs.iter().skip(1) {
        let si = (*ai_s + *pi).min(cap_t);
        for &e in es_s {
            let hi_e = e.max(bj);
            assert!(hi_e < cap_t + pj);
            host_wins.push((si, hi_e));
            follow_window_list(
                vocab,
                aligned_cprim,
                &[(si, hi_e), (*ai_s + *pi, e + *pi), (si + *pi, hi_e + *pi)],
                out,
            );
        }
    }

    let (_last_a, last_b) = *host_wins.last().unwrap();
    assert!(last_b < cap_t + pj && cap_t + pj < e0 + q);
    host_wins.push((cap_t, e0 + q));
    follow_window_list(vocab, hprim, &host_wins, out);

    if cap_t <= last_b {
        let short_vid = vocab.lookup_periodic(hprim, cap_t, last_b);
        assert!(short_vid != NONE && (vocab.len[short_vid as usize] as i64) < pj);
        round_trip_eps(vocab, short_vid, out);
    }
}

// ---------------------------------------------------------------------------
// Sections 5, 6, 7: Group Processing, Cycle Opening, Euler Tour
// ---------------------------------------------------------------------------

pub struct OutgoingBlock {
    pub bid: usize,
    pub group_id: usize,
    pub layer_ids: Vec<usize>,
    pub is_collective: bool,
    pub target_lid: usize,
    pub rec_a: i64,
    pub rec_b: i64,
}

pub fn find_different_alignment_record(
    src_group: &Group,
    w: &[u8],
    w_start_in_src: i64,
    w_end_in_src: i64,
    all_layers: &[Layer],
) -> (usize, i64, i64, i64) {
    let a_prim = &src_group.prim;
    let p = src_group.p;
    let lw = w.len();

    for d_lay in all_layers {
        for x_d in 0..d_lay.p {
            let f_x = d_lay.f(x_d);
            let l_x = d_lay.l(x_d);
            for e_d in f_x..=l_x {
                if ((e_d - x_d) as usize) < lw {
                    continue;
                }
                let win_bytes = text_slice(&d_lay.prim, x_d, e_d);
                let mut pos = 0usize;
                while let Some(found) = find_subslice(&win_bytes, w, pos) {
                    let shift = w_start_in_src - (x_d + found as i64);
                    let same_full_text = d_lay.group_id == src_group.gid && shift.rem_euclid(p) == 0;
                    if !same_full_text {
                        let a_src = x_d + shift;
                        let b_src = e_d + shift;
                        if text_slice(a_prim, a_src, b_src) == win_bytes {
                            assert!(a_src <= w_start_in_src && w_end_in_src <= b_src);
                            return (d_lay.lid, a_src, b_src, shift);
                        }
                    }
                    pos = found + 1;
                }
            }
        }
    }
    panic!("Failed to find different-alignment record (violates Lemma 3.3 / 5.1)!");
}

pub struct ScsResult {
    pub superstring: Vec<u8>,
    pub w_bound: usize,
    pub w_max: usize,
    pub v_size: usize,
    pub added_up: usize,
    pub num_groups: usize,
    pub num_layers: usize,
    pub num_blocks: usize,
}

pub fn solve_scs_2approx(strings: &[Vec<u8>]) -> ScsResult {
    let required = preprocess(strings);
    if required.is_empty() {
        return ScsResult {
            superstring: Vec::new(),
            w_bound: 0,
            w_max: 0,
            v_size: 1,
            added_up: 0,
            num_groups: 0,
            num_layers: 0,
            num_blocks: 0,
        };
    }

    let t_start = Instant::now();
    let vocab = Vocab::build(&required);
    let t_vocab = t_start.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let fc = compute_forced_counts(&vocab);
    let t_fc = t1.elapsed().as_secs_f64() * 1000.0;
    let t2 = Instant::now();
    let w_bound = fc.w_bound;
    let w_max = fc.w_max;

    let base_edges = build_base_edges(&vocab, &fc);
    assert_eq!(verify_balanced(&vocab, &base_edges), w_bound);

    let (groups, mut all_layers) = build_ordered_layers(&vocab, &base_edges);
    let t_layers = t2.elapsed().as_secs_f64() * 1000.0;
    let t3 = Instant::now();
    let mut added_edges: Vec<Edge> = Vec::new();
    let mut pending_requests: BTreeMap<usize, BTreeMap<usize, HostRequestGroup>> = BTreeMap::new();
    let mut outgoing_blocks: Vec<OutgoingBlock> = Vec::new();
    let mut layer_to_block: BTreeMap<usize, usize> = BTreeMap::new();

    for grp in &groups {
        let p = grp.p;
        let a_prim = &grp.prim;
        let t = 0i64;

        // 5.1 Incoming requests and baseline
        let mut recipients: Vec<usize> = Vec::new();
        let mut recipient_rec: BTreeMap<usize, (i64, i64)> = BTreeMap::new();
        for &lid in &grp.layer_ids {
            if let Some(req_map) = pending_requests.remove(&lid) {
                let req_list: Vec<HostRequestGroup> = req_map.into_values().collect();
                fulfill_host_requests(&vocab, &all_layers[lid], &req_list, &mut added_edges);
                all_layers[lid].rooted = true;
                for rg in &req_list {
                    for &(clid, _) in &rg.requesters {
                        all_layers[clid].rooted = true;
                    }
                }
                recipient_rec.insert(lid, (req_list[0].host_a, req_list[0].host_b));
                recipients.push(lid);
            }
        }

        let baseline: Option<usize> = recipients.last().copied();
        let upper: Vec<usize> = if let Some(base_lid) = baseline {
            let base_rank = all_layers[base_lid].rank_in_group;
            let (ba, bh) = recipient_rec[&base_lid];
            assert!(bh - ba < 2 * p);
            for &lid in &grp.layer_ids {
                if all_layers[lid].rank_in_group < base_rank && !all_layers[lid].rooted {
                    let (min_len, _, min_vid) = all_layers[lid].min_vertex(&vocab);
                    if min_len <= p {
                        round_trip_eps(&vocab, min_vid, &mut added_edges);
                    } else {
                        let e = all_layers[lid].l(ba).min(bh);
                        assert!(p < e - ba && e - ba <= bh - ba && bh - ba < 2 * p);
                        follow_window_list(
                            &vocab,
                            a_prim,
                            &[(ba, bh), (ba + p, e + p), (ba + p, bh + p)],
                            &mut added_edges,
                        );
                    }
                    all_layers[lid].rooted = true;
                }
            }
            grp.layer_ids
                .iter()
                .copied()
                .filter(|&lid| all_layers[lid].rank_in_group > base_rank)
                .collect()
        } else {
            grp.layer_ids.clone()
        };

        let n = upper.len();
        if n == 0 {
            continue;
        }
        let n_i64 = n as i64;

        // 5.2 Easy connections
        let top_lid = *upper.last().unwrap();
        let h_end = all_layers[top_lid].f(t);
        if h_end - t <= n_i64 * p {
            let vid = vocab.lookup_periodic(a_prim, t, h_end);
            round_trip_eps(&vocab, vid, &mut added_edges);
            for &lid in &upper {
                all_layers[lid].rooted = true;
            }
            continue;
        }
        if let Some(base_lid) = baseline {
            if all_layers[base_lid].l(t) >= h_end - n_i64 * p {
                let mut band: Vec<&Layer> = Vec::with_capacity(n + 1);
                band.push(&all_layers[base_lid]);
                for &lid in &upper {
                    band.push(&all_layers[lid]);
                }
                join_ordered_band(&vocab, &band, t, n_i64 * p, &mut added_edges);
                for &lid in &upper {
                    all_layers[lid].rooted = true;
                }
                continue;
            }
        }

        // 5.3 Threshold search for k
        let mut k = 1usize;
        loop {
            let qual = grp
                .layer_ids
                .iter()
                .filter(|&&lid| all_layers[lid].l(t) >= h_end - (k as i64) * p)
                .count();
            if qual > k {
                k += 1;
            } else {
                break;
            }
        }
        assert!(1 <= k && k <= n);
        let cap_k = (k as i64) * p;
        let l_star_lid = upper[n - k];
        let w_bytes = text_slice(a_prim, t, h_end - cap_k);
        assert!(!w_bytes.is_empty());

        let (d_lid, a, b, shift_d_to_src) =
            find_different_alignment_record(grp, &w_bytes, t, h_end - cap_k, &all_layers);
        let q = all_layers[d_lid].p;
        assert!(a <= t && b >= h_end - cap_k && b - a < p + q);

        // 5.4 Distribute budgets
        let r_h = all_layers[top_lid].f(a);
        let r_l = all_layers[l_star_lid].l(a);
        assert!(r_h - r_l <= cap_k && r_h <= h_end && h_end <= b + cap_k);

        let rem_upper: &[usize] = if r_l + cap_k >= b {
            let top_k = upper[n - k..].to_vec();
            let bid = outgoing_blocks.len();
            for &lid in &top_k {
                layer_to_block.insert(lid, bid);
            }
            outgoing_blocks.push(OutgoingBlock {
                bid,
                group_id: grp.gid,
                layer_ids: top_k,
                is_collective: true,
                target_lid: d_lid,
                rec_a: a,
                rec_b: b,
            });
            &upper[..n - k]
        } else {
            &upper[..]
        };

        for &lid in rem_upper {
            let (min_len, _, min_vid) = all_layers[lid].min_vertex(&vocab);
            if min_len <= p {
                round_trip_eps(&vocab, min_vid, &mut added_edges);
                all_layers[lid].rooted = true;
            } else if all_layers[lid].l(a) + p >= b {
                let bid = outgoing_blocks.len();
                layer_to_block.insert(lid, bid);
                outgoing_blocks.push(OutgoingBlock {
                    bid,
                    group_id: grp.gid,
                    layer_ids: vec![lid],
                    is_collective: false,
                    target_lid: d_lid,
                    rec_a: a,
                    rec_b: b,
                });
            } else {
                let e_src = all_layers[lid].f(a);
                assert!(a + p < e_src && e_src <= all_layers[lid].l(a) && all_layers[lid].l(a) < b - p);
                assert!(q > p);
                let a_d_raw = a - shift_d_to_src;
                let b_d_raw = b - shift_d_to_src;
                let e_d_raw = e_src - shift_d_to_src;
                let q_shift = a_d_raw.div_euclid(q) * q;
                let host_a = a_d_raw - q_shift;
                let host_b = b_d_raw - q_shift;
                let e_host = e_d_raw - q_shift;
                assert!(0 <= host_a && host_a < q);
                let off = (q_shift + shift_d_to_src).rem_euclid(p) as usize;
                let mut aligned_child_prim = Vec::with_capacity(p as usize);
                aligned_child_prim.extend_from_slice(&a_prim[off..]);
                aligned_child_prim.extend_from_slice(&a_prim[..off]);
                pending_requests
                    .entry(d_lid)
                    .or_default()
                    .entry(grp.gid)
                    .or_insert_with(|| HostRequestGroup {
                        child_gid: grp.gid,
                        child_prim: aligned_child_prim,
                        child_p: p,
                        host_a,
                        host_b,
                        requesters: Vec::new(),
                    })
                    .requesters
                    .push((lid, e_host));
            }
        }
    }
    assert!(pending_requests.is_empty());

    // Section 6: Cycle opening
    let exec_individual = |blk: &OutgoingBlock, out: &mut Vec<Edge>| -> u32 {
        let lay = &all_layers[blk.layer_ids[0]];
        let p = lay.p;
        let (a, b) = (blk.rec_a, blk.rec_b);
        let lo = b.max(lay.f(a + p));
        let hi = (b + p).min(lay.l(a + p));
        assert!(lo <= hi);
        follow_window_list(&vocab, &lay.prim, &[(a, b), (a + p, lo), (a + p, b + p)], out);
        if a + p <= b {
            vocab.lookup_periodic(&lay.prim, a + p, b)
        } else {
            0
        }
    };

    let exec_maximal = |blk: &OutgoingBlock, out: &mut Vec<Edge>| -> u32 {
        let q = all_layers[blk.target_lid].p;
        if !blk.is_collective {
            return exec_individual(blk, out);
        }
        let lays: Vec<&Layer> = blk.layer_ids.iter().map(|&id| &all_layers[id]).collect();
        for &lay in &lays {
            let (ml, _, mv) = lay.min_vertex(&vocab);
            if ml <= q {
                collective_link_walk(&vocab, &lays, blk.rec_a, blk.rec_b, out);
                return mv;
            }
        }
        let p = lays[0].p;
        let a_prim = &lays[0].prim;
        let cap_k = (lays.len() as i64) * p;
        let (a, b) = (blk.rec_a, blk.rec_b);
        assert!(b < q);
        let x = 0i64.min(a + cap_k);
        let contact = vocab.lookup_periodic(a_prim, x, b);
        assert!((vocab.len[contact as usize] as i64) < q);
        let f_val = lays.last().unwrap().f(x);
        follow_window_list(&vocab, a_prim, &[(a, b), (x, b), (x, f_val), (a + cap_k, b + cap_k)], out);
        contact
    };

    let join_internal = |blk: &OutgoingBlock, out: &mut Vec<Edge>| {
        if blk.layer_ids.len() <= 1 {
            return;
        }
        let lays: Vec<&Layer> = blk.layer_ids.iter().map(|&id| &all_layers[id]).collect();
        let p = lays[0].p;
        join_ordered_band(&vocab, &lays, 0, ((lays.len() - 1) as i64) * p, out);
    };

    let num_b = outgoing_blocks.len();
    let mut next_bid: Vec<Option<usize>> = Vec::with_capacity(num_b);
    for blk in &outgoing_blocks {
        if all_layers[blk.target_lid].rooted {
            next_bid.push(None);
        } else {
            next_bid.push(Some(layer_to_block[&blk.target_lid]));
        }
    }

    let mut state = vec![0u8; num_b];
    let mut executed = vec![false; num_b];
    for start in 0..num_b {
        if state[start] != 0 {
            continue;
        }
        let mut path = Vec::new();
        let mut pos_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut cur = Some(start);
        while let Some(u) = cur {
            if state[u] != 0 {
                break;
            }
            state[u] = 1;
            pos_map.insert(u, path.len());
            path.push(u);
            cur = next_bid[u];
        }
        if let Some(u) = cur {
            if state[u] == 1 {
                let cyc = &path[pos_map[&u]..];
                if cyc.len() == 1 {
                    let blk = &outgoing_blocks[cyc[0]];
                    join_internal(blk, &mut added_edges);
                    let r_vid = vocab.lookup_periodic(&groups[blk.group_id].prim, blk.rec_a, blk.rec_b);
                    round_trip_eps(&vocab, r_vid, &mut added_edges);
                    executed[blk.bid] = true;
                } else {
                    let mut best_i = 0;
                    for i in 1..cyc.len() {
                        if compare_periodic_texts(
                            &groups[outgoing_blocks[cyc[i]].group_id].prim,
                            &groups[outgoing_blocks[cyc[best_i]].group_id].prim,
                        ) > 0
                        {
                            best_i = i;
                        }
                    }
                    let sel_bid = cyc[best_i];
                    let tgt_bid = cyc[(best_i + 1) % cyc.len()];
                    let contact = exec_maximal(&outgoing_blocks[sel_bid], &mut added_edges);
                    join_internal(&outgoing_blocks[tgt_bid], &mut added_edges);
                    round_trip_eps(&vocab, contact, &mut added_edges);
                    executed[sel_bid] = true;
                    executed[tgt_bid] = true;
                    for &bid in cyc {
                        if !executed[bid] {
                            let blk = &outgoing_blocks[bid];
                            if blk.is_collective {
                                let lays: Vec<&Layer> = blk.layer_ids.iter().map(|&id| &all_layers[id]).collect();
                                collective_link_walk(&vocab, &lays, blk.rec_a, blk.rec_b, &mut added_edges);
                            } else {
                                exec_individual(blk, &mut added_edges);
                            }
                            executed[bid] = true;
                        }
                    }
                }
            }
        }
        for &u in &path {
            state[u] = 2;
        }
    }

    for blk in &outgoing_blocks {
        if !executed[blk.bid] {
            if blk.is_collective {
                let lays: Vec<&Layer> = blk.layer_ids.iter().map(|&id| &all_layers[id]).collect();
                collective_link_walk(&vocab, &lays, blk.rec_a, blk.rec_b, &mut added_edges);
            } else {
                exec_individual(blk, &mut added_edges);
            }
        }
    }

    let added_up = verify_balanced(&vocab, &added_edges);
    assert!(added_up <= w_bound, "Added up {} > W {}", added_up, w_bound);

    // Section 7: Euler tour from vid 0
    let mut all_edges = base_edges;
    all_edges.extend(added_edges);
    let total_up = verify_balanced(&vocab, &all_edges);
    assert!(total_up <= 2 * w_bound);

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); vocab.size()];
    for (idx, e) in all_edges.iter().enumerate() {
        adj[e.src as usize].push(idx);
    }
    assert!(!adj[0].is_empty());

    let mut used = vec![false; all_edges.len()];
    let mut ptr = vec![0usize; vocab.size()];
    let mut stack_v: Vec<usize> = vec![0];
    let mut stack_e: Vec<Option<usize>> = vec![None];
    let mut tour: Vec<Edge> = Vec::with_capacity(all_edges.len());
    while let Some(&v) = stack_v.last() {
        while ptr[v] < adj[v].len() && used[adj[v][ptr[v]]] {
            ptr[v] += 1;
        }
        if ptr[v] < adj[v].len() {
            let ei = adj[v][ptr[v]];
            ptr[v] += 1;
            used[ei] = true;
            stack_v.push(all_edges[ei].dst as usize);
            stack_e.push(Some(ei));
        } else {
            stack_v.pop();
            if let Some(ei) = stack_e.pop().unwrap() {
                tour.push(all_edges[ei]);
            }
        }
    }
    tour.reverse();
    assert_eq!(tour.len(), all_edges.len(), "Final graph not connected!");

    let mut out_bytes = Vec::with_capacity(total_up);
    for e in tour {
        if e.is_up {
            out_bytes.push(vocab.alpha[vocab.last_ch[e.dst as usize] as usize]);
        }
    }
    assert_eq!(out_bytes.len(), total_up);
    for s in &required {
        assert!(contains_subslice(&out_bytes, s), "Missing required string!");
    }

    let t_s57 = t3.elapsed().as_secs_f64() * 1000.0;
    if std::env::var("SCS_PROFILE").is_ok() {
        eprintln!(
            "  [PROFILE] |V|={} vocab={:.1}ms fc={:.1}ms layers={:.1}ms s5-7={:.1}ms groups={} layers={} blocks={}",
            vocab.size(), t_vocab, t_fc, t_layers, t_s57, groups.len(), all_layers.len(), outgoing_blocks.len()
        );
    }
    ScsResult {
        superstring: out_bytes,
        w_bound,
        w_max,
        v_size: vocab.size(),
        added_up,
        num_groups: groups.len(),
        num_layers: all_layers.len(),
        num_blocks: outgoing_blocks.len(),
    }
}
