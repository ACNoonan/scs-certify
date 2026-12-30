//! Post-processing that can only shorten a superstring, so the factor-2 guarantee survives:
//! order-extraction trim, Or-Opt and Or-Opt+.

use crate::strings::{find_subslice, overlap, preprocess};

pub fn merge_order(order: &[Vec<u8>]) -> Vec<u8> {
    if order.is_empty() {
        return Vec::new();
    }
    let mut out = order[0].clone();
    for w in order.windows(2) {
        let ov = overlap(&w[0], &w[1]);
        out.extend_from_slice(&w[1][ov..]);
    }
    out
}

pub fn trim_superstring(superstring: &[u8], strings: &[Vec<u8>]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let req = preprocess(strings);
    let mut pairs: Vec<(usize, Vec<u8>)> = req
        .into_iter()
        .map(|s| (find_subslice(superstring, &s, 0).expect("missing"), s))
        .collect();
    pairs.sort_by_key(|p| p.0);
    let ord: Vec<Vec<u8>> = pairs.into_iter().map(|p| p.1).collect();
    let trimmed = merge_order(&ord);
    assert!(trimmed.len() <= superstring.len());
    (trimmed, ord)
}

/// O(n) cyclic rotation of a string ordering: cuts the implied cycle at the smallest
/// adjacent overlap so rotated Euler tours do not trap Or-Opt(1..3).
/// Strictly non-increasing in merged length (keeps the <= 2*OPT guarantee).
pub fn best_cyclic_rotation(order: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let n = order.len();
    if n <= 1 {
        return order.to_vec();
    }
    let mut best_c = n - 1;
    let mut min_drop = overlap(&order[n - 1], &order[0]);
    for c in 0..(n - 1) {
        let ov = overlap(&order[c], &order[c + 1]);
        if ov < min_drop {
            min_drop = ov;
            best_c = c;
        }
    }
    if best_c == n - 1 {
        return order.to_vec();
    }
    let start = best_c + 1;
    let mut out = Vec::with_capacity(n);
    out.extend_from_slice(&order[start..]);
    out.extend_from_slice(&order[..start]);
    out
}

pub fn improve_or_opt(order: &[Vec<u8>], max_seg: usize, max_passes: usize) -> (Vec<u8>, Vec<Vec<u8>>) {
    let n = order.len();
    if n <= 1 {
        return (merge_order(order), order.to_vec());
    }
    let mut ov = vec![0usize; n * n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                ov[i * n + j] = overlap(&order[i], &order[j]);
            }
        }
    }
    improve_or_opt_with_ov(order, &ov, max_seg, max_passes)
}

/// Faster `improve_or_opt` for an already substring-free ordering, using `O(N + nnz)` SA-IS
/// all-pairs overlap computation instead of `O(n^2 * r)` pairwise byte scans.
pub fn improve_or_opt_preprocessed(
    order: &[Vec<u8>],
    max_seg: usize,
    max_passes: usize,
) -> (Vec<u8>, Vec<Vec<u8>>) {
    let n = order.len();
    if n <= 1 {
        return (merge_order(order), order.to_vec());
    }
    let (ov_u32, _) = crate::rauzy::all_pairs_overlaps(order);
    let ov: Vec<usize> = ov_u32.into_iter().map(|x| x as usize).collect();
    improve_or_opt_with_ov(order, &ov, max_seg, max_passes)
}

fn improve_or_opt_with_ov(
    order: &[Vec<u8>],
    ov: &[usize],
    max_seg: usize,
    max_passes: usize,
) -> (Vec<u8>, Vec<Vec<u8>>) {
    let n = order.len();
    let mut seq: Vec<usize> = (0..n).collect();
    let mut cur_ov: usize = (0..n - 1).map(|k| ov[seq[k] * n + seq[k + 1]]).sum();
    let mut rem = Vec::with_capacity(n);

    for _ in 0..max_passes {
        let mut best_gain = 0isize;
        let mut best_move: Option<(usize, usize, usize)> = None; // (seg_len, i, insert_pos_in_rem)
        let ms = max_seg.min(n - 1);
        for seg_len in 1..=ms {
            for i in 0..=(n - seg_len) {
                let first = seq[i];
                let last = seq[i + seg_len - 1];
                let mut rem_delta = 0isize;
                if i > 0 {
                    rem_delta -= ov[seq[i - 1] * n + first] as isize;
                }
                if i + seg_len < n {
                    rem_delta -= ov[last * n + seq[i + seg_len]] as isize;
                }
                if i > 0 && i + seg_len < n {
                    rem_delta += ov[seq[i - 1] * n + seq[i + seg_len]] as isize;
                }
                rem.clear();
                rem.extend_from_slice(&seq[..i]);
                rem.extend_from_slice(&seq[i + seg_len..]);
                let rlen = rem.len();
                for j in 0..=rlen {
                    if j == i {
                        continue;
                    }
                    let mut ins_delta = 0isize;
                    if j > 0 {
                        ins_delta += ov[rem[j - 1] * n + first] as isize;
                    }
                    if j < rlen {
                        ins_delta += ov[last * n + rem[j]] as isize;
                    }
                    if j > 0 && j < rlen {
                        ins_delta -= ov[rem[j - 1] * n + rem[j]] as isize;
                    }
                    let gain = rem_delta + ins_delta;
                    if gain > best_gain {
                        best_gain = gain;
                        best_move = Some((seg_len, i, j));
                    }
                }
            }
        }
        if let Some((seg_len, i, j)) = best_move {
            let seg: Vec<usize> = seq[i..i + seg_len].to_vec();
            rem.clear();
            rem.extend_from_slice(&seq[..i]);
            rem.extend_from_slice(&seq[i + seg_len..]);
            seq.clear();
            seq.extend_from_slice(&rem[..j]);
            seq.extend_from_slice(&seg);
            seq.extend_from_slice(&rem[j..]);
            cur_ov = (cur_ov as isize + best_gain) as usize;
        } else {
            break;
        }
    }
    let _ = cur_ov;
    let out_ord: Vec<Vec<u8>> = seq.into_iter().map(|i| order[i].clone()).collect();
    (merge_order(&out_ord), out_ord)
}

/// Upgraded local search: Or-Opt(1..3) + pairwise swap(i, j) + 2-opt segment reversal.
/// Still O(n^2) per pass and strictly non-increasing in superstring length (preserves <= 2*OPT!).
pub fn improve_or_opt_plus(order: &[Vec<u8>], max_seg: usize, max_passes: usize) -> (Vec<u8>, Vec<Vec<u8>>) {
    let n = order.len();
    if n <= 1 {
        return (merge_order(order), order.to_vec());
    }
    let mut ov = vec![0usize; n * n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                ov[i * n + j] = overlap(&order[i], &order[j]);
            }
        }
    }
    let path_ov = |seq: &[usize]| -> usize {
        (0..seq.len() - 1).map(|k| ov[seq[k] * n + seq[k + 1]]).sum()
    };
    let mut seq: Vec<usize> = (0..n).collect();
    let mut cur_ov = path_ov(&seq);
    let mut rem = Vec::with_capacity(n);

    for _ in 0..max_passes {
        let mut best_gain = 0isize;
        let mut best_kind = 0u8; // 1 = or-opt, 2 = swap(i,j), 3 = reverse(i..=j)
        let mut b1 = 0usize;
        let mut b2 = 0usize;
        let mut b3 = 0usize;

        // 1. Or-Opt(1..=max_seg)
        let ms = max_seg.min(n - 1);
        for seg_len in 1..=ms {
            for i in 0..=(n - seg_len) {
                let first = seq[i];
                let last = seq[i + seg_len - 1];
                let mut rem_delta = 0isize;
                if i > 0 {
                    rem_delta -= ov[seq[i - 1] * n + first] as isize;
                }
                if i + seg_len < n {
                    rem_delta -= ov[last * n + seq[i + seg_len]] as isize;
                }
                if i > 0 && i + seg_len < n {
                    rem_delta += ov[seq[i - 1] * n + seq[i + seg_len]] as isize;
                }
                rem.clear();
                rem.extend_from_slice(&seq[..i]);
                rem.extend_from_slice(&seq[i + seg_len..]);
                let rlen = rem.len();
                for j in 0..=rlen {
                    if j == i {
                        continue;
                    }
                    let mut ins_delta = 0isize;
                    if j > 0 {
                        ins_delta += ov[rem[j - 1] * n + first] as isize;
                    }
                    if j < rlen {
                        ins_delta += ov[last * n + rem[j]] as isize;
                    }
                    if j > 0 && j < rlen {
                        ins_delta -= ov[rem[j - 1] * n + rem[j]] as isize;
                    }
                    let gain = rem_delta + ins_delta;
                    if gain > best_gain {
                        best_gain = gain;
                        best_kind = 1;
                        b1 = seg_len;
                        b2 = i;
                        b3 = j;
                    }
                }
            }
        }

        // 2. Pairwise swap(i, j) for non-adjacent i < j (adjacent is already 1-opt)
        for i in 0..n {
            for j in (i + 2)..n {
                let mut delta = 0isize;
                if i > 0 {
                    delta += ov[seq[i - 1] * n + seq[j]] as isize - ov[seq[i - 1] * n + seq[i]] as isize;
                }
                delta += ov[seq[j] * n + seq[i + 1]] as isize - ov[seq[i] * n + seq[i + 1]] as isize;
                delta += ov[seq[j - 1] * n + seq[i]] as isize - ov[seq[j - 1] * n + seq[j]] as isize;
                if j + 1 < n {
                    delta += ov[seq[i] * n + seq[j + 1]] as isize - ov[seq[j] * n + seq[j + 1]] as isize;
                }
                if delta > best_gain {
                    best_gain = delta;
                    best_kind = 2;
                    b1 = i;
                    b2 = j;
                }
            }
        }

        // 3. Asymmetric 2-opt segment reversal seq[i..=j] (exact O(j-i) delta; only for small/medium n <= 80)
        if n <= 80 {
            for i in 0..n {
                for j in (i + 2)..n {
                    let mut old_s = 0usize;
                    let mut new_s = 0usize;
                    if i > 0 {
                        old_s += ov[seq[i - 1] * n + seq[i]];
                        new_s += ov[seq[i - 1] * n + seq[j]];
                    }
                    if j + 1 < n {
                        old_s += ov[seq[j] * n + seq[j + 1]];
                        new_s += ov[seq[i] * n + seq[j + 1]];
                    }
                    for k in i..j {
                        old_s += ov[seq[k] * n + seq[k + 1]];
                        new_s += ov[seq[k + 1] * n + seq[k]];
                    }
                    let delta = new_s as isize - old_s as isize;
                    if delta > best_gain {
                        best_gain = delta;
                        best_kind = 3;
                        b1 = i;
                        b2 = j;
                    }
                }
            }
        }

        match best_kind {
            1 => {
                let (seg_len, i, j) = (b1, b2, b3);
                let seg: Vec<usize> = seq[i..i + seg_len].to_vec();
                rem.clear();
                rem.extend_from_slice(&seq[..i]);
                rem.extend_from_slice(&seq[i + seg_len..]);
                seq.clear();
                seq.extend_from_slice(&rem[..j]);
                seq.extend_from_slice(&seg);
                seq.extend_from_slice(&rem[j..]);
                cur_ov = (cur_ov as isize + best_gain) as usize;
            }
            2 => {
                seq.swap(b1, b2);
                cur_ov = (cur_ov as isize + best_gain) as usize;
            }
            3 => {
                seq[b1..=b2].reverse();
                cur_ov = (cur_ov as isize + best_gain) as usize;
            }
            _ => break,
        }
    }
    debug_assert_eq!(cur_ov, path_ov(&seq));
    let out_ord: Vec<Vec<u8>> = seq.into_iter().map(|i| order[i].clone()).collect();
    (merge_order(&out_ord), out_ord)
}
