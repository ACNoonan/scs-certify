//! Preprocessing, overlaps and periodic-text helpers.

pub fn preprocess(strings: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut unique: Vec<Vec<u8>> = strings.iter().filter(|s| !s.is_empty()).cloned().collect();
    unique.sort();
    unique.dedup();
    unique.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    let mut kept: Vec<Vec<u8>> = Vec::new();
    for s in unique {
        if !kept.iter().any(|t| contains_subslice(t, &s)) {
            kept.push(s);
        }
    }
    kept.sort();
    kept
}

pub fn contains_subslice(hay: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > hay.len() {
        return false;
    }
    hay.windows(needle.len()).any(|w| w == needle)
}

pub fn find_subslice(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() {
        return if from <= hay.len() { Some(from) } else { None };
    }
    if from + needle.len() > hay.len() {
        return None;
    }
    hay[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| from + p)
}

pub fn overlap(a: &[u8], b: &[u8]) -> usize {
    let m = a.len().min(b.len());
    for k in (1..=m).rev() {
        if &a[a.len() - k..] == &b[..k] {
            return k;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Periodic text helpers
// ---------------------------------------------------------------------------

pub fn least_period(w: &[u8]) -> usize {
    let n = w.len();
    let mut pi = vec![0usize; n];
    let mut j = 0;
    for i in 1..n {
        while j > 0 && w[i] != w[j] {
            j = pi[j - 1];
        }
        if w[i] == w[j] {
            j += 1;
        }
        pi[i] = j;
    }
    let p = n - pi[n - 1];
    if n % p == 0 { p } else { n }
}

pub fn lex_greatest_rotation(prim: &[u8]) -> (Vec<u8>, usize) {
    let p = prim.len();
    let mut best = prim.to_vec();
    let mut best_s = 0usize;
    let mut cand = vec![0u8; p];
    for s in 1..p {
        cand[..p - s].copy_from_slice(&prim[s..]);
        cand[p - s..].copy_from_slice(&prim[..s]);
        if cand > best {
            best.copy_from_slice(&cand);
            best_s = s;
        }
    }
    (best, best_s)
}

pub fn lex_least_rotation(prim: &[u8]) -> Vec<u8> {
    let p = prim.len();
    let mut best = prim.to_vec();
    let mut cand = vec![0u8; p];
    for s in 1..p {
        cand[..p - s].copy_from_slice(&prim[s..]);
        cand[p - s..].copy_from_slice(&prim[..s]);
        if cand < best {
            best.copy_from_slice(&cand);
        }
    }
    best
}

pub fn compare_periodic_texts(a: &[u8], b: &[u8]) -> i32 {
    let (pa, pb) = (a.len(), b.len());
    for i in 0..(pa + pb) {
        let ca = a[i % pa];
        let cb = b[i % pb];
        if ca < cb {
            return -1;
        }
        if ca > cb {
            return 1;
        }
    }
    0
}

#[inline]
pub fn text_char(prim: &[u8], idx: i64) -> u8 {
    let p = prim.len() as i64;
    prim[idx.rem_euclid(p) as usize]
}

pub fn text_slice(prim: &[u8], start: i64, end: i64) -> Vec<u8> {
    if end <= start {
        return Vec::new();
    }
    let p = prim.len() as i64;
    let mut out = Vec::with_capacity((end - start) as usize);
    for i in start..end {
        out.push(prim[i.rem_euclid(p) as usize]);
    }
    out
}
