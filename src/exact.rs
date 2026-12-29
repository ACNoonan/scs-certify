//! Exact optimum by Held-Karp dynamic programming over subsets (n <= 18).

use crate::strings::{overlap, preprocess};

pub fn solve_exact_dp(strings: &[Vec<u8>]) -> usize {
    let req = preprocess(strings);
    let n = req.len();
    if n == 0 {
        return 0;
    }
    if n == 1 {
        return req[0].len();
    }
    assert!(n <= 18);
    let mut ov = vec![0usize; n * n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                ov[i * n + j] = overlap(&req[i], &req[j]);
            }
        }
    }
    let inf = 1usize << 30;
    let states = 1usize << n;
    let mut dp = vec![inf; states * n];
    for i in 0..n {
        dp[(1 << i) * n + i] = req[i].len();
    }
    let full = states - 1;
    for mask in 1..states {
        let base = mask * n;
        for last in 0..n {
            let val = dp[base + last];
            if val == inf {
                continue;
            }
            let mut rem = full ^ mask;
            while rem != 0 {
                let nxt = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let cand = val + req[nxt].len() - ov[last * n + nxt];
                let idx = (mask | (1 << nxt)) * n + nxt;
                if cand < dp[idx] {
                    dp[idx] = cand;
                }
            }
        }
    }
    let base = full * n;
    (0..n).map(|i| dp[base + i]).min().unwrap()
}
