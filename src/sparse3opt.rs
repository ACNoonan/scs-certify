//! Or-3opt local search for orders of any size, in memory linear in the candidate lists.
//!
//! The dense searches in `improve` and `multicut` need an `n x n` overlap table. This one
//! looks only at each string's largest-overlap successors, which `solve_greedy_candidates`
//! reads off the automaton that Greedy already builds. Every accepted move shortens the
//! merged superstring, so the result is never longer than the order it starts from.

use crate::strings::overlap;

/// `(string, overlap)` pairs, largest overlap first.
pub type Candidates = Vec<Vec<(u32, u32)>>;

/// A path over strings `0..n`, stored as a cycle through a depot `n` that overlaps nothing.
struct Tour<'a> {
    req: &'a [Vec<u8>],
    seq: Vec<u32>,
    pos: Vec<u32>,
    /// Overlap of each node with its current successor.
    out_ov: Vec<u32>,
    buf: Vec<u32>,
}

impl Tour<'_> {
    #[inline]
    fn next(&self, v: usize) -> usize {
        let p = self.pos[v] as usize + 1;
        self.seq[if p == self.seq.len() { 0 } else { p }] as usize
    }

    #[inline]
    fn prev(&self, v: usize) -> usize {
        let p = self.pos[v] as usize;
        self.seq[if p == 0 { self.seq.len() - 1 } else { p - 1 }] as usize
    }

    fn ov(&self, a: usize, b: usize) -> i64 {
        let n = self.req.len();
        if a == n || b == n {
            0
        } else {
            overlap(&self.req[a], &self.req[b]) as i64
        }
    }

    /// Number of steps from `from` forward to `to`.
    #[inline]
    fn dist(&self, from: usize, to: usize) -> usize {
        let (a, b) = (self.pos[from] as usize, self.pos[to] as usize);
        if b >= a {
            b - a
        } else {
            b + self.seq.len() - a
        }
    }

    /// Exchanges the adjacent runs of `l1` and `l2` positions that begin at `start`.
    fn swap_runs(&mut self, start: usize, l1: usize, l2: usize) {
        let m = self.seq.len();
        self.buf.clear();
        for k in (l1..l1 + l2).chain(0..l1) {
            self.buf.push(self.seq[(start + k) % m]);
        }
        for k in 0..l1 + l2 {
            let p = (start + k) % m;
            self.seq[p] = self.buf[k];
            self.pos[self.buf[k] as usize] = p as u32;
        }
    }

    /// Replaces `a->na, px->x, y->ny` with `a->x, y->na, px->ny`, where the cycle reads
    /// `na..px, x..y, ny..a`. Moves the two shorter runs.
    fn apply(&mut self, a: usize, x: usize, y: usize) {
        let m = self.seq.len();
        let (na, px, ny) = (self.next(a), self.prev(x), self.next(y));
        let l1 = self.dist(na, x);
        let l2 = self.dist(x, y) + 1;
        let l3 = m - l1 - l2;
        let (start, p, q) = if l3 >= l1 && l3 >= l2 {
            (self.pos[na] as usize, l1, l2)
        } else if l1 >= l2 {
            (self.pos[x] as usize, l2, l3)
        } else {
            (self.pos[ny] as usize, l3, l1)
        };
        self.swap_runs(start, p, q);
        for v in [a, px, y] {
            self.out_ov[v] = self.ov(v, self.next(v)) as u32;
        }
    }

    /// Best improving move that adds an edge `a -> x` better than `a`'s current one.
    fn best_move(&self, succ: &Candidates, pred: &Candidates, a: usize) -> Option<(i64, usize, usize)> {
        let n = self.req.len();
        if a == n {
            return None;
        }
        let na = self.next(a);
        let old_a = self.out_ov[a] as i64;
        let mut best = (0i64, 0usize, 0usize);
        for &(x, ov_ax) in &succ[a] {
            let (x, g1) = (x as usize, ov_ax as i64 - old_a);
            if g1 <= 0 {
                break;
            }
            let px = self.prev(x);
            let g2 = g1 - self.out_ov[px] as i64;
            let x_to_a = self.dist(x, a);
            // `y` lies on x..a, excluding `a` itself.
            let mut consider = |y: usize, y_na: Option<i64>, px_ny: Option<i64>| {
                if y == a || self.dist(x, y) >= x_to_a {
                    return;
                }
                let g3 = g2 - self.out_ov[y] as i64;
                let gain = match (y_na, px_ny) {
                    (Some(o), _) => g3 + o + self.ov(px, self.next(y)),
                    (_, Some(o)) => g3 + o + self.ov(y, na),
                    _ => g3 + self.ov(px, self.next(y)) + self.ov(y, na),
                };
                if gain > best.0 {
                    best = (gain, x, y);
                }
            };
            if na != n {
                for &(y, o) in &pred[na] {
                    consider(y as usize, Some(o as i64), None);
                }
            }
            if px != n {
                for &(ny, o) in &succ[px] {
                    if ny as usize != x {
                        consider(self.prev(ny as usize), None, Some(o as i64));
                    }
                }
            }
            consider(n, None, None);
            consider(self.prev(n), None, None);
        }
        (best.0 > 0).then_some(best)
    }
}

/// Improves `order` (a permutation of `0..req.len()`) by Or-3opt over `succ` until no candidate
/// move helps. Deterministic. Returns the new order and the characters saved.
pub fn improve_order_sparse(
    req: &[Vec<u8>],
    order: &[usize],
    succ: &Candidates,
) -> (Vec<usize>, usize) {
    let n = req.len();
    assert_eq!(order.len(), n);
    if n < 3 {
        return (order.to_vec(), 0);
    }
    let mut pred: Candidates = vec![Vec::new(); n];
    for (u, list) in succ.iter().enumerate() {
        for &(v, o) in list {
            pred[v as usize].push((u as u32, o));
        }
    }

    let m = n + 1;
    let mut seq: Vec<u32> = order.iter().map(|&v| v as u32).collect();
    seq.push(n as u32);
    let mut pos = vec![0u32; m];
    for (i, &v) in seq.iter().enumerate() {
        pos[v as usize] = i as u32;
    }
    let mut t = Tour { req, seq, pos, out_ov: vec![0; m], buf: Vec::new() };
    for v in 0..m {
        t.out_ov[v] = t.ov(v, t.next(v)) as u32;
    }

    let mut saved = 0;
    let mut queue: Vec<u32> = Vec::with_capacity(m);
    let mut queued = vec![false; m];
    loop {
        // A move can make another valid far from its own cuts, so finish with a full pass
        // that finds nothing.
        let saved_before = saved;
        queue.extend(t.seq.iter().rev());
        queued.fill(true);
        while let Some(a) = queue.pop() {
            let a = a as usize;
            queued[a] = false;
            while let Some((gain, x, y)) = t.best_move(succ, &pred, a) {
                let touched = [t.prev(x), y, t.next(a), x, t.next(y)];
                t.apply(a, x, y);
                saved += gain as usize;
                for v in touched {
                    if !queued[v] {
                        queued[v] = true;
                        queue.push(v as u32);
                    }
                }
            }
        }
        if saved == saved_before {
            break;
        }
    }

    let d = t.pos[n] as usize;
    let out = (1..m).map(|k| t.seq[(d + k) % m] as usize).collect();
    (out, saved)
}
