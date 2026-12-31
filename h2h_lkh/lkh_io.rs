//! Converts a superstring instance to an ATSP for LKH, and an LKH tour back to a superstring.
//!
//!   rustc -O lkh_io.rs
//!   lkh_io matrix <strings> <out.atsp>             prints "<cities> <max overlap> <sum of lengths>"
//!   lkh_io assemble <strings> <tour> <out.txt>
//!
//! Cities are the strings plus one depot (last) with overlap 0 to everything. The cost of i -> j
//! is maxov - ov(i, j), so tour cost = cities * maxov - sum of lengths + superstring length.
use std::collections::HashMap;
use std::io::{BufWriter, Write};

const M: u128 = (1 << 61) - 1;
const B: u64 = 0x1234_5678_9abc_def;

fn mul(a: u64, b: u64) -> u64 {
    (a as u128 * b as u128 % M) as u64
}

fn read(path: &str) -> Vec<Vec<u8>> {
    std::fs::read(path).unwrap().split(|&c| c == b'\n').filter(|s| !s.is_empty()).map(|s| s.to_vec()).collect()
}

/// ov[i * n + j] = longest proper suffix of i that is a proper prefix of j (0 on the diagonal).
fn overlaps(s: &[Vec<u8>]) -> Vec<u32> {
    let n = s.len();
    let mut ov = vec![0u32; n * n];
    let mut ids: Vec<usize> = (0..n).collect();
    ids.sort_by_key(|&i| std::cmp::Reverse(s[i].len()));
    let (mut pre, mut suf) = (vec![0u64; n], vec![0u64; n]);
    let mut pow = 1u64; // B^(t-1)
    for t in 1.. {
        while ids.last().is_some_and(|&i| s[i].len() <= t) {
            ids.pop();
        }
        if ids.is_empty() {
            break;
        }
        let mut by: HashMap<u64, Vec<usize>> = HashMap::new();
        for &i in &ids {
            let l = s[i].len();
            pre[i] = ((mul(pre[i], B) as u128 + s[i][t - 1] as u128 + 1) % M) as u64;
            suf[i] = ((mul(s[i][l - t] as u64 + 1, pow) as u128 + suf[i] as u128) % M) as u64;
            by.entry(pre[i]).or_default().push(i);
        }
        for &i in &ids {
            for &j in by.get(&suf[i]).into_iter().flatten() {
                if i != j {
                    ov[i * n + j] = t as u32;
                }
            }
        }
        pow = mul(pow, B);
    }
    ov
}

fn build(s: &[Vec<u8>], t: &mut [usize]) -> Vec<u8> {
    let d = t.iter().position(|&x| x == s.len()).unwrap();
    t.rotate_left(d);
    let mut out: Vec<u8> = Vec::new();
    for &i in &t[1..] {
        let x = &s[i];
        // Longest overlap with what is written so far; at least the pairwise one.
        let k = (0..=x.len().min(out.len())).rev().find(|&k| out.ends_with(&x[..k])).unwrap();
        out.extend_from_slice(&x[k..]);
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let s = read(&a[2]);
    let n = s.len();
    if a[1] == "matrix" {
        let ov = overlaps(&s);
        let hi = ov.iter().copied().max().unwrap_or(0);
        let mut w = BufWriter::with_capacity(1 << 20, std::fs::File::create(&a[3]).unwrap());
        writeln!(w, "NAME: scs\nTYPE: ATSP\nDIMENSION: {}\nEDGE_WEIGHT_TYPE: EXPLICIT\nEDGE_WEIGHT_FORMAT: FULL_MATRIX\nEDGE_WEIGHT_SECTION", n + 1).unwrap();
        for i in 0..=n {
            for j in 0..=n {
                let o = if i < n && j < n { ov[i * n + j] } else { 0 };
                write!(w, "{} ", if i == j { 0 } else { hi - o }).unwrap();
            }
            writeln!(w).unwrap();
        }
        println!("{} {} {}", n + 1, hi, s.iter().map(|x| x.len()).sum::<usize>());
    } else {
        let text = std::fs::read_to_string(&a[3]).unwrap();
        let mut t: Vec<usize> = text.lines().skip_while(|l| l.trim() != "TOUR_SECTION").skip(1)
            .map(|l| l.trim().parse::<i64>().unwrap()).take_while(|&x| x > 0).map(|x| x as usize - 1).collect();
        assert_eq!(t.len(), n + 1);
        // LKH sometimes writes the tour backwards, so build both directions and keep the shorter.
        let forward = build(&s, &mut t);
        t.reverse();
        let backward = build(&s, &mut t);
        std::fs::write(&a[4], if forward.len() <= backward.len() { forward } else { backward }).unwrap();
    }
}
