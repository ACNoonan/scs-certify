//! Section 2 of the paper: forced occurrence counts `m(s)`, the lower bound `W`,
//! and the tightened bounds `W_max` and `W_comp`.

use crate::strings::{overlap, preprocess};
use crate::vocab::{Vocab, NONE};

pub struct ForcedCounts {
    pub m: Vec<u32>,
    pub left_sum: Vec<u32>,
    pub right_sum: Vec<u32>,
    pub w_bound: usize,
    pub w_max: usize,
}

pub fn compute_forced_counts(vocab: &Vocab) -> ForcedCounts {
    let n_v = vocab.size();
    let max_len = vocab.max_len;

    let mut by_len: Vec<Vec<u32>> = vec![Vec::new(); max_len + 1];
    for vid in 1..n_v {
        by_len[vocab.len[vid] as usize].push(vid as u32);
    }

    let is_bin = vocab.alpha.len() == 2;

    // Build CSR for by_inner only when alphabet > 2; for binary, use flat inner_m_bin[cur][2*fc + lc]
    let mut inner_off = Vec::new();
    let mut inner_data = Vec::new();
    if !is_bin {
        let mut inner_cnt = vec![0u32; n_v];
        for l in 3..=max_len {
            for &r in &by_len[l] {
                let inner = vocab.pref[vocab.suf[r as usize] as usize];
                inner_cnt[inner as usize] += 1;
            }
        }
        inner_off = vec![0u32; n_v + 1];
        for i in 0..n_v {
            inner_off[i + 1] = inner_off[i] + inner_cnt[i];
        }
        inner_data = vec![0u32; inner_off[n_v] as usize];
        let mut cur_pos = inner_off[..n_v].to_vec();
        for l in (3..=max_len).rev() {
            for &r in &by_len[l] {
                let inner = vocab.pref[vocab.suf[r as usize] as usize] as usize;
                let pos = cur_pos[inner] as usize;
                inner_data[pos] = r;
                cur_pos[inner] += 1;
            }
        }
    }
    let mut inner_m_bin: Vec<[u32; 4]> = if is_bin { vec![[0u32; 4]; n_v] } else { Vec::new() };

    let use_masks = vocab.use_flat;
    let eval_bv = |s_vid: u32,
                   p_prim_vid: u32,
                   limit: u32,
                   m: &[u32],
                   inner_m_bin: &[[u32; 4]],
                   inner_off: &[u32],
                   inner_data: &[u32],
                   cache: &mut Vec<(u32, u32)>|
     -> Option<u32> {
        if let Some(&(_, val)) = cache.iter().find(|e| e.0 == p_prim_vid) {
            return if val < limit { Some(val) } else { None };
        }
        let p_bytes = vocab.slice(p_prim_vid);
        let p0 = p_bytes.len();
        let s_len = vocab.len[s_vid as usize] as usize;
        let rpos_start = s_len % p0;

        let mut prev_idx = p0 - 1;
        let mut base = s_vid;
        let mut total = 0u32;

        if is_bin {
            while base != NONE {
                let prev_ch = p_bytes[prev_idx];
                let lm = vocab.left_mask[base as usize];
                if lm == 0 {
                    break;
                }
                let want_left = 1u8 - prev_ch;
                let want_left_bit = 1u16 << want_left;
                if (lm & want_left_bit) != 0 {
                    let mut cur = base;
                    let mut rpos = rpos_start;
                    let wl_shift = (want_left as usize) << 1;
                    while cur != NONE {
                        if (vocab.left_mask[cur as usize] & want_left_bit) == 0 {
                            break;
                        }
                        let rm = vocab.right_mask[cur as usize];
                        if rm == 0 {
                            break;
                        }
                        let next_ch = p_bytes[rpos];
                        let want_right = 1u8 - next_ch;
                        if (rm & (1u16 << want_right)) != 0 {
                            let val_r = inner_m_bin[cur as usize][wl_shift | (want_right as usize)];
                            if val_r > 0 {
                                total += val_r;
                                if total >= limit {
                                    return None;
                                }
                            }
                        }
                        if (rm & (1u16 << next_ch)) == 0 {
                            break;
                        }
                        cur = vocab.step(cur, next_ch);
                        rpos += 1;
                        if rpos == p0 {
                            rpos = 0;
                        }
                    }
                }
                if (lm & (1u16 << prev_ch)) == 0 {
                    break;
                }
                base = vocab.left_step(base, prev_ch);
                prev_idx = if prev_idx == 0 { p0 - 1 } else { prev_idx - 1 };
            }
        } else if use_masks {
            while base != NONE {
                let prev_ch = p_bytes[prev_idx];
                let lm = vocab.left_mask[base as usize];
                if lm == 0 {
                    break;
                }
                let not_prev = !(1u16 << prev_ch);
                if (lm & not_prev) != 0 {
                    let mut cur = base;
                    let mut rpos = rpos_start;
                    while cur != NONE {
                        if (vocab.left_mask[cur as usize] & not_prev) == 0 {
                            break;
                        }
                        let rm = vocab.right_mask[cur as usize];
                        if rm == 0 {
                            break;
                        }
                        let next_ch = p_bytes[rpos];
                        if (rm & !(1u16 << next_ch)) != 0 {
                            let st = inner_off[cur as usize] as usize;
                            let en = inner_off[cur as usize + 1] as usize;
                            if st < en {
                                for &r in &inner_data[st..en] {
                                    if vocab.first_ch[r as usize] != prev_ch
                                        && vocab.last_ch[r as usize] != next_ch
                                    {
                                        total += m[r as usize];
                                        if total >= limit {
                                            return None;
                                        }
                                    }
                                }
                            }
                        }
                        if (rm & (1u16 << next_ch)) == 0 {
                            break;
                        }
                        cur = vocab.step(cur, next_ch);
                        rpos += 1;
                        if rpos == p0 {
                            rpos = 0;
                        }
                    }
                }
                if (lm & (1u16 << prev_ch)) == 0 {
                    break;
                }
                base = vocab.left_step(base, prev_ch);
                prev_idx = if prev_idx == 0 { p0 - 1 } else { prev_idx - 1 };
            }
        } else {
            while base != NONE {
                let prev_ch = p_bytes[prev_idx];
                let mut cur = base;
                let mut rpos = rpos_start;
                while cur != NONE {
                    let next_ch = p_bytes[rpos];
                    let st = inner_off[cur as usize] as usize;
                    let en = inner_off[cur as usize + 1] as usize;
                    if st < en {
                        for &r in &inner_data[st..en] {
                            if vocab.first_ch[r as usize] != prev_ch
                                && vocab.last_ch[r as usize] != next_ch
                            {
                                total += m[r as usize];
                                if total >= limit {
                                    return None;
                                }
                            }
                        }
                    }
                    cur = vocab.step(cur, next_ch);
                    rpos += 1;
                    if rpos == p0 {
                        rpos = 0;
                    }
                }
                base = vocab.left_step(base, prev_ch);
                prev_idx = if prev_idx == 0 { p0 - 1 } else { prev_idx - 1 };
            }
        }
        if cache.len() < 64 {
            cache.push((p_prim_vid, total));
        }
        Some(total)
    };

    let mut m = vec![0u32; n_v];
    let mut left_sum = vec![0u32; n_v];
    let mut right_sum = vec![0u32; n_v];
    let mut active_triggers: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_v];

    // Parallelize large length levels across 8 threads when n_v >= 8192
    let allow_par = n_v >= 8192;
    let mut pi = vec![0usize; max_len + 1];
    let mut prefix_vids = vec![0u32; max_len + 1];
    let mut checked_prim: Vec<(u32, bool)> = Vec::new();
    let mut best_k_buf: Vec<(u32, u32)> = Vec::new();
    let mut w_bv_cache: Vec<(u32, u32)> = Vec::new();

    for length in (1..=max_len).rev() {
        let level = &by_len[length];
        if allow_par && level.len() >= 128 {
            // Pull active triggers for this level and evaluate all w in parallel across 8 threads
            let mut work: Vec<(u32, u32, Vec<(u32, u32)>)> = Vec::with_capacity(level.len());
            for &w in level {
                let wi = w as usize;
                let mut base_val = left_sum[wi].max(right_sum[wi]);
                if vocab.is_req[wi] && base_val < 1 {
                    base_val = 1;
                }
                let trigs = std::mem::take(&mut active_triggers[wi]);
                work.push((w, base_val, trigs));
            }
            let n_threads = 8usize.min(work.len());
            let chunk_size = (work.len() + n_threads - 1) / n_threads;
            let m_ref = &m;
            let imb_ref = &inner_m_bin;
            let io_ref = &inner_off;
            let id_ref = &inner_data;
            let eval_bv_ref = &eval_bv;
            let outputs: Vec<Vec<(u32, u32, Vec<(u32, u32, u32)>)>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for chunk in work.chunks_mut(chunk_size) {
                    handles.push(s.spawn(move || {
                        let mut pi_l = vec![0usize; length + 1];
                        let mut pv_l = vec![0u32; length + 1];
                        let mut cp_l: Vec<(u32, bool)> = Vec::new();
                        let mut bk_l: Vec<(u32, u32)> = Vec::new();
                        let mut bc_l: Vec<(u32, u32)> = Vec::new();
                        let mut out = Vec::with_capacity(chunk.len());
                        for (w_ref, bv_ref, trigs) in chunk.iter_mut() {
                            let w = *w_ref;
                            let mut val = *bv_ref;
                            bc_l.clear();
                            if !trigs.is_empty() {
                                trigs.sort_unstable();
                                bk_l.clear();
                                for &(p_vid, k) in trigs.iter() {
                                    if let Some(last) = bk_l.last_mut() {
                                        if last.0 == p_vid {
                                            if k > last.1 {
                                                last.1 = k;
                                            }
                                            continue;
                                        }
                                    }
                                    bk_l.push((p_vid, k));
                                }
                                for &(p_vid, k) in &bk_l {
                                    let bv_w = eval_bv_ref(w, p_vid, u32::MAX, m_ref, imb_ref, io_ref, id_ref, &mut bc_l).unwrap();
                                    let cand = bv_w + k + 1;
                                    if cand > val {
                                        val = cand;
                                    }
                                }
                            }
                            let mut pushes = Vec::new();
                            if length >= 2 && val > 0 {
                                let wb = vocab.slice(w);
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
                                    pv_l[0] = 0;
                                    for i in 0..length {
                                        cur = vocab.step(cur, wb[i]);
                                        pv_l[i + 1] = cur;
                                    }
                                    cp_l.clear();
                                    let mut b = pi_l[length - 1];
                                    while b > 0 {
                                        let p = length - b;
                                        let q = p - pi_l[p - 1];
                                        let p0 = if p % q == 0 { q } else { p };
                                        let p_prim_vid = pv_l[p0];
                                        let fired = if let Some(&(_, f)) = cp_l.iter().find(|e| e.0 == p_prim_vid) {
                                            f
                                        } else {
                                            let f = eval_bv_ref(w, p_prim_vid, val, m_ref, imb_ref, io_ref, id_ref, &mut bc_l).is_some();
                                            cp_l.push((p_prim_vid, f));
                                            f
                                        };
                                        if fired {
                                            let mut k = 1usize;
                                            while k * p < length {
                                                pushes.push((pv_l[length - k * p], p_prim_vid, k as u32));
                                                k += 1;
                                            }
                                        }
                                        b = pi_l[b - 1];
                                    }
                                }
                            }
                            out.push((w, val, pushes));
                        }
                        out
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for chunk_out in outputs {
                for (w, val, pushes) in chunk_out {
                    let wi = w as usize;
                    m[wi] = val;
                    let s_id = vocab.suf[wi] as usize;
                    let p_id = vocab.pref[wi] as usize;
                    if s_id != 0 {
                        left_sum[s_id] += val;
                    }
                    if p_id != 0 {
                        right_sum[p_id] += val;
                    }
                    if is_bin && length >= 3 {
                        let inn = vocab.pref[s_id] as usize;
                        let pair = ((vocab.first_ch[wi] as usize) << 1) | (vocab.last_ch[wi] as usize);
                        inner_m_bin[inn][pair] = val;
                    }
                    for (tw, pv, k) in pushes {
                        active_triggers[tw as usize].push((pv, k));
                    }
                }
            }
            continue;
        }

        for &w in level {
            let wi = w as usize;
            w_bv_cache.clear();
            let mut val = left_sum[wi].max(right_sum[wi]);
            if vocab.is_req[wi] && val < 1 {
                val = 1;
            }
            let mut trigs = std::mem::take(&mut active_triggers[wi]);
            if !trigs.is_empty() {
                trigs.sort_unstable();
                best_k_buf.clear();
                for (p_vid, k) in trigs {
                    if let Some(last) = best_k_buf.last_mut() {
                        if last.0 == p_vid {
                            if k > last.1 {
                                last.1 = k;
                            }
                            continue;
                        }
                    }
                    best_k_buf.push((p_vid, k));
                }
                for &(p_vid, k) in &best_k_buf {
                    let bv_w = eval_bv(w, p_vid, u32::MAX, &m, &inner_m_bin, &inner_off, &inner_data, &mut w_bv_cache).unwrap();
                    let cand = bv_w + k + 1;
                    if cand > val {
                        val = cand;
                    }
                }
            }
            m[wi] = val;

            let s_id = vocab.suf[wi] as usize;
            let p_id = vocab.pref[wi] as usize;
            if s_id != 0 {
                left_sum[s_id] += val;
            }
            if p_id != 0 {
                right_sum[p_id] += val;
            }
            if is_bin && length >= 3 {
                let inn = vocab.pref[s_id] as usize;
                let pair = ((vocab.first_ch[wi] as usize) << 1) | (vocab.last_ch[wi] as usize);
                inner_m_bin[inn][pair] = val;
            }

            if length >= 2 && val > 0 {
                let wb = vocab.slice(w);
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
                    prefix_vids[0] = 0;
                    for i in 0..length {
                        cur = vocab.step(cur, wb[i]);
                        prefix_vids[i + 1] = cur;
                    }
                    checked_prim.clear();
                    let mut b = pi[length - 1];
                    while b > 0 {
                        let p = length - b;
                        let q = p - pi[p - 1];
                        let p0 = if p % q == 0 { q } else { p };
                        let p_prim_vid = prefix_vids[p0];
                        let fired = if let Some(&(_, f)) = checked_prim.iter().find(|e| e.0 == p_prim_vid) {
                            f
                        } else {
                            let f = eval_bv(w, p_prim_vid, val, &m, &inner_m_bin, &inner_off, &inner_data, &mut w_bv_cache).is_some();
                            checked_prim.push((p_prim_vid, f));
                            f
                        };
                        if fired {
                            let mut k = 1usize;
                            while k * p < length {
                                let target_w = prefix_vids[length - k * p];
                                active_triggers[target_w as usize].push((p_prim_vid, k as u32));
                                k += 1;
                            }
                        }
                        b = pi[b - 1];
                    }
                }
            }
        }
    }

    let mut w_bound = 0usize;
    for &c in &by_len[1] {
        w_bound += m[c as usize] as usize;
    }
    let mut w_max = w_bound;
    for l in 1..=max_len {
        let mut s_cnt = 0usize;
        for &vid in &by_len[l] {
            s_cnt += m[vid as usize] as usize;
        }
        if s_cnt > 0 {
            let cand = (l - 1) + s_cnt;
            if cand > w_max {
                w_max = cand;
            }
        }
    }

    ForcedCounts {
        m,
        left_sum,
        right_sum,
        w_bound,
        w_max,
    }
}

pub fn compute_w_comp(strings: &[Vec<u8>]) -> usize {
    let req = preprocess(strings);
    let n = req.len();
    if n == 0 {
        return 0;
    }
    let mut visited = vec![false; n];
    let mut total = 0usize;
    let mut stack = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let mut comp = Vec::new();
        while let Some(u) = stack.pop() {
            comp.push(req[u].clone());
            for v in 0..n {
                if !visited[v] && (overlap(&req[u], &req[v]) > 0 || overlap(&req[v], &req[u]) > 0) {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        if comp.len() == n {
            let vocab = Vocab::build(&req);
            return compute_forced_counts(&vocab).w_max;
        }
        let vocab = Vocab::build(&comp);
        total += compute_forced_counts(&vocab).w_max;
    }
    total
}
