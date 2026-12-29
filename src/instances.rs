//! Instance generators: the Greedy counterexample family, synthetic repeat-rich
//! shotgun reads, random instances and the fuzzer's mutation operator.

use crate::rng::Rng;
use crate::strings::preprocess;

pub fn gap_word(l: usize, gaps: &[usize], r: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.resize(l, b'0');
    out.push(b'1');
    for &g in gaps {
        out.resize(out.len() + g - 1, b'0');
        out.push(b'1');
    }
    out.resize(out.len() + r, b'0');
    out
}

pub fn counterexample_instance(r: usize, p_param: usize) -> (Vec<Vec<u8>>, usize, usize) {
    assert!(p_param >= r.saturating_sub(1));
    let m = p_param + 8 * r;
    let mut s = Vec::with_capacity(5 * r);
    for i in 1..=r {
        let pi = p_param + r + i;
        s.push(gap_word(p_param + 2 * r, &[pi, m, pi, m], p_param));
        s.push(gap_word(p_param, &[m, pi, m, pi], p_param + 4 * r));
        s.push(gap_word(p_param, &[m, m, pi, m], p_param));
        s.push(gap_word(p_param, &[m, pi, m, m], p_param + r));
        s.push(gap_word(p_param + r, &[m, m, pi], 0));
    }
    let opt_ub = 5 * p_param * r + 27 * r * r + 4 * p_param + 19 * r + 1;
    let gr_th = 12 * p_param * r + (115 * r * r + 7 * r) / 2;
    (s, opt_ub, gr_th)
}

pub fn dna_shotgun_reads(genome_len: usize, n_reads: usize, read_len: usize, repeat_len: usize, seed: u64) -> (Vec<Vec<u8>>, usize) {
    let mut rng = Rng::new(seed);
    let dna = b"ACGT";
    let motif: Vec<u8> = (0..repeat_len).map(|_| dna[rng.gen_range(4)]).collect();
    let mut genome = Vec::with_capacity(genome_len + 32);
    while genome.len() < genome_len {
        if rng.gen_f64() < 0.35 {
            let reps = 2 + rng.gen_range(4);
            for _ in 0..reps {
                genome.extend_from_slice(&motif);
            }
        } else {
            let cl = 4 + rng.gen_range(10);
            for _ in 0..cl {
                genome.push(dna[rng.gen_range(4)]);
            }
        }
    }
    genome.truncate(genome_len);
    let mut reads = Vec::with_capacity(n_reads);
    let step = ((genome_len.saturating_sub(read_len)) / n_reads.saturating_sub(1).max(1)).max(1);
    let mut pos = 0usize;
    while pos + read_len <= genome_len && reads.len() < n_reads {
        reads.push(genome[pos..pos + read_len].to_vec());
        pos += step;
    }
    while reads.len() < n_reads {
        let p = rng.gen_range(genome_len - read_len + 1);
        reads.push(genome[p..p + read_len].to_vec());
    }
    (reads, genome_len)
}

pub fn random_instance(rng: &mut Rng, alpha: &[u8], n_lo: usize, n_hi: usize, l_lo: usize, l_hi: usize) -> Vec<Vec<u8>> {
    let n = n_lo + rng.gen_range(n_hi - n_lo + 1);
    let mut res = Vec::with_capacity(n);
    if rng.gen_f64() < 0.45 {
        let nm = 2 + rng.gen_range(3);
        let motifs: Vec<Vec<u8>> = (0..nm)
            .map(|_| {
                let ml = 1 + rng.gen_range(3);
                (0..ml).map(|_| alpha[rng.gen_range(alpha.len())]).collect()
            })
            .collect();
        for _ in 0..n {
            let m = &motifs[rng.gen_range(nm)];
            let ln = l_lo + rng.gen_range(l_hi - l_lo + 1);
            let mut s: Vec<u8> = (0..ln).map(|i| m[i % m.len()]).collect();
            if rng.gen_f64() < 0.6 {
                let pos = rng.gen_range(ln);
                s[pos] = alpha[rng.gen_range(alpha.len())];
            }
            res.push(s);
        }
    } else {
        for _ in 0..n {
            let ln = l_lo + rng.gen_range(l_hi - l_lo + 1);
            res.push((0..ln).map(|_| alpha[rng.gen_range(alpha.len())]).collect());
        }
    }
    preprocess(&res)
}

pub fn mutate(inst: &[Vec<u8>], rng: &mut Rng, alpha: &[u8], max_n: usize, max_len: usize) -> Vec<Vec<u8>> {
    let mut cur = inst.to_vec();
    match rng.gen_range(7) {
        0 if !cur.is_empty() => {
            let i = rng.gen_range(cur.len());
            let p = rng.gen_range(cur[i].len());
            cur[i][p] = alpha[rng.gen_range(alpha.len())];
        }
        1 if !cur.is_empty() => {
            let i = rng.gen_range(cur.len());
            if cur[i].len() < max_len {
                let p = rng.gen_range(cur[i].len() + 1);
                cur[i].insert(p, alpha[rng.gen_range(alpha.len())]);
            }
        }
        2 if !cur.is_empty() => {
            let i = rng.gen_range(cur.len());
            if cur[i].len() > 2 {
                let p = rng.gen_range(cur[i].len());
                cur[i].remove(p);
            }
        }
        3 if cur.len() < max_n => {
            if !cur.is_empty() && rng.gen_f64() < 0.6 {
                let base = cur[rng.gen_range(cur.len())].clone();
                let sh = 1 + rng.gen_range(base.len().saturating_sub(1).max(1));
                let mut s = base[sh.min(base.len())..].to_vec();
                let extra = 1 + rng.gen_range(3);
                for _ in 0..extra {
                    s.push(alpha[rng.gen_range(alpha.len())]);
                }
                s.truncate(max_len);
                cur.push(s);
            } else {
                let ln = 3 + rng.gen_range(6);
                cur.push((0..ln).map(|_| alpha[rng.gen_range(alpha.len())]).collect());
            }
        }
        4 if cur.len() > 2 => {
            let i = rng.gen_range(cur.len());
            cur.remove(i);
        }
        5 if !cur.is_empty() && cur.len() < max_n => {
            let base = &cur[rng.gen_range(cur.len())];
            let k = 1 + rng.gen_range(base.len());
            let mut s = base[k % base.len()..].to_vec();
            s.extend_from_slice(&base[..k % base.len()]);
            s.truncate(max_len);
            cur.push(s);
        }
        _ if cur.len() >= 2 => {
            let i = rng.gen_range(cur.len());
            let mut j = rng.gen_range(cur.len());
            if j == i {
                j = (j + 1) % cur.len();
            }
            let a = &cur[i];
            let b = &cur[j];
            let mut s = a[..a.len() / 2 + 1].to_vec();
            s.extend_from_slice(&b[b.len() / 2..]);
            s.truncate(max_len);
            if cur.len() < max_n {
                cur.push(s);
            } else {
                let k = rng.gen_range(cur.len());
                cur[k] = s;
            }
        }
        _ => {}
    }
    let res = preprocess(&cur);
    if res.len() >= 2 && res.len() <= max_n { res } else { inst.to_vec() }
}
