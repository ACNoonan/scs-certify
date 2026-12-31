//! Pure-Rust, zero-dependency, exact-dual-certified Sparse Branch-and-Cut MILP solver
//! for Open SCS, Cyclic SCS, and DNA SCS-RC over the positive-overlap graph `E_+`.
//!
//! # Exactness guarantee (Zero trust in floating-point arithmetic)
//! Although the LP relaxations are solved with bounded-variable Dual Simplex in `f64`
//! for speed, **every single pruning bound, reported lower bound, and infeasibility claim**
//! is independently verified in **exact `i128` integer arithmetic** via the Neumaier–Shcherbina
//! safe dual bound:
//! - Given any dual vector `y >= 0` (converted to exact non-negative integers `Y_i = round(y_i * S)`
//!   with `S = 1_000_000`), for every feasible `x in [l, u]` satisfying `A x <= b`:
//!     `S * (c^T x) <= Y^T b + sum_{j fixed 1} r_j + sum_{j free} max(0, r_j)`
//!   where `r_j = S * c_j - (A^T Y)_j` is computed in exact `i128` arithmetic.
//! - Thus `OPT_ov <= floor(rhs / S)` is unconditionally sound even under arbitrary `f64` rounding
//!   error; if an infeasibility Farkas proof ever fails exact `i128` verification, the node is
//!   branched instead of pruned (zero false pruning).

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

use crate::bnb::BnbResult;
use crate::improve::merge_order;
use crate::linear::{preprocess_linear, verify_all_contained_linear};
use crate::strings::overlap;
use crate::variants::{
    assemble_cyclic_order, assemble_cyclic_rc_order, assemble_rc_order, cyclic_single_string,
    preprocess_rc, reverse_complement, verify_all_contained_cyclic, verify_all_contained_cyclic_rc,
    verify_all_contained_rc,
};

const DUAL_SCALE: i128 = 1_000_000;
const FEAS_TOL: f64 = 1e-7;
const PIV_TOL: f64 = 1e-9;

#[derive(Clone, Copy, PartialEq, Eq)]
enum NbState {
    Basic(usize),
    AtLower,
    AtUpper,
}

/// Sparse integer row `sum_{(col, coeff)} coeff * x[col] <= rhs` (`coeff` in `{-1, +1}`).
#[derive(Clone)]
struct SparseRow {
    terms: Vec<(usize, i8)>,
    rhs: i64,
}

/// Compact bounded-variable Dual Simplex tableau for `min sum (-w_j) x_j`
/// subject to `A x + s = b`, `l_j <= x_j <= u_j`, `s >= 0`.
#[derive(Clone)]
struct DualSimplex {
    n_var: usize,
    n_row: usize,
    /// Exact integer maximization weights `w[j]` (`0..n_var`, minimization cost is `-w[j]`).
    w_int: Vec<i64>,
    /// Exact integer rows for zero-trust `i128` dual verification.
    rows: Vec<SparseRow>,
    /// Variable bounds (`0..n_var + n_row`; slacks have `[0, +inf)`).
    lb: Vec<f64>,
    ub: Vec<f64>,
    /// Exact integer bounds for structural variables `0..n_var` (`0` or `1`).
    lb_int: Vec<i8>,
    ub_int: Vec<i8>,
    /// Current basic variable in each row (`0..n_row`).
    basis: Vec<usize>,
    /// Current nonbasic variable in each column (`0..n_var`).
    nb_vars: Vec<usize>,
    /// State of each variable (`0..n_var + n_row`).
    state: Vec<NbState>,
    /// Current value of each basic variable `basis[p]`.
    x_b: Vec<f64>,
    /// Dense `n_row x n_var` tableau: `x_{B[p]} + sum_q tab[p][q] * x_{N[q]} = const`.
    tab: Vec<Vec<f64>>,
    /// Reduced cost of each nonbasic variable `nb_vars[q]` (minimization objective `-w^T x`).
    rc: Vec<f64>,
}

enum SimplexStatus {
    Optimal,
    Infeasible(Vec<i128>), // certified exact Farkas ray if available (empty = uncertified)
    PivotLimit,
}

impl DualSimplex {
    fn new(w_int: Vec<i64>, rows: Vec<SparseRow>, lb_int: Vec<i8>, ub_int: Vec<i8>) -> Self {
        let n_var = w_int.len();
        let n_row = rows.len();
        let total = n_var + n_row;

        let mut lb = vec![0.0; total];
        let mut ub = vec![f64::INFINITY; total];
        let mut state = vec![NbState::AtLower; total];
        let mut nb_vars = Vec::with_capacity(n_var);
        let mut rc = Vec::with_capacity(n_var);

        for j in 0..n_var {
            lb[j] = lb_int[j] as f64;
            ub[j] = ub_int[j] as f64;
            nb_vars.push(j);
            let cj = -(w_int[j] as f64);
            rc.push(cj);
            if lb_int[j] == ub_int[j] {
                state[j] = NbState::AtLower;
            } else if cj < 0.0 {
                state[j] = NbState::AtUpper;
            } else {
                state[j] = NbState::AtLower;
            }
        }

        let mut basis = Vec::with_capacity(n_row);
        let mut x_b = Vec::with_capacity(n_row);
        let mut tab = vec![vec![0.0; n_var]; n_row];

        for (p, row) in rows.iter().enumerate() {
            let s_id = n_var + p;
            basis.push(s_id);
            state[s_id] = NbState::Basic(p);
            let mut val = row.rhs as f64;
            for &(col, coeff) in &row.terms {
                let cf = coeff as f64;
                tab[p][col] = cf;
                let xval = match state[col] {
                    NbState::AtLower => lb[col],
                    NbState::AtUpper => ub[col],
                    NbState::Basic(_) => unreachable!(),
                };
                val -= cf * xval;
            }
            x_b.push(val);
        }

        Self {
            n_var,
            n_row,
            w_int,
            rows,
            lb,
            ub,
            lb_int,
            ub_int,
            basis,
            nb_vars,
            state,
            x_b,
            tab,
            rc,
        }
    }

    /// Add a new `<=` cut while preserving dual feasibility immediately.
    fn add_cut(&mut self, row: SparseRow) {
        let p_new = self.n_row;
        let s_id = self.n_var + p_new;
        let mut new_row = vec![0.0; self.n_var];
        let mut val = row.rhs as f64;

        for &(col, coeff) in &row.terms {
            let cf = coeff as f64;
            match self.state[col] {
                NbState::Basic(p) => {
                    val -= cf * self.x_b[p];
                    let tp = &self.tab[p];
                    for q in 0..self.n_var {
                        new_row[q] -= cf * tp[q];
                    }
                }
                NbState::AtLower => {
                    val -= cf * self.lb[col];
                    // Find column q for nonbasic `col`.
                    let q = self.nb_vars.iter().position(|&v| v == col).unwrap();
                    new_row[q] += cf;
                }
                NbState::AtUpper => {
                    val -= cf * self.ub[col];
                    let q = self.nb_vars.iter().position(|&v| v == col).unwrap();
                    new_row[q] += cf;
                }
            }
        }

        self.rows.push(row);
        self.lb.push(0.0);
        self.ub.push(f64::INFINITY);
        self.basis.push(s_id);
        self.state.push(NbState::Basic(p_new));
        self.x_b.push(val);
        self.tab.push(new_row);
        self.n_row += 1;
    }

    /// Fix structural variable `col` to `val` (`0` or `1`), updating `x_b` if nonbasic.
    /// Preserves dual feasibility for every non-fixed variable.
    fn fix_var(&mut self, col: usize, val: i8) {
        let old_l = self.lb[col];
        let old_u = self.ub[col];
        let fv = val as f64;
        match self.state[col] {
            NbState::Basic(_) => {
                self.lb[col] = fv;
                self.ub[col] = fv;
                self.lb_int[col] = val;
                self.ub_int[col] = val;
            }
            NbState::AtLower => {
                let delta = fv - old_l;
                if delta != 0.0 {
                    let q = self.nb_vars.iter().position(|&v| v == col).unwrap();
                    for p in 0..self.n_row {
                        self.x_b[p] -= self.tab[p][q] * delta;
                    }
                }
                self.lb[col] = fv;
                self.ub[col] = fv;
                self.lb_int[col] = val;
                self.ub_int[col] = val;
            }
            NbState::AtUpper => {
                let delta = fv - old_u;
                if delta != 0.0 {
                    let q = self.nb_vars.iter().position(|&v| v == col).unwrap();
                    for p in 0..self.n_row {
                        self.x_b[p] -= self.tab[p][q] * delta;
                    }
                }
                self.lb[col] = fv;
                self.ub[col] = fv;
                self.lb_int[col] = val;
                self.ub_int[col] = val;
                self.state[col] = NbState::AtLower;
            }
        }
    }

    /// Run bounded-variable Dual Simplex to optimality or infeasibility.
    fn solve(&mut self, max_pivots: usize) -> SimplexStatus {
        let mut stale_count = 0usize;
        for _piv in 0..max_pivots {
            // 1. Choose leaving row `p` with largest bound violation (Bland's rule after 800 pivots).
            let mut leave_p = usize::MAX;
            let mut leave_dir = 0.0f64;
            let mut worst_viol = FEAS_TOL;

            if stale_count > 800 {
                // Bland's anti-cycling rule: smallest variable index violating bounds.
                let mut best_var = usize::MAX;
                for p in 0..self.n_row {
                    let k = self.basis[p];
                    let v_lo = self.lb[k] - self.x_b[p];
                    let v_hi = self.x_b[p] - self.ub[k];
                    if v_lo > FEAS_TOL && k < best_var {
                        best_var = k;
                        leave_p = p;
                        leave_dir = -1.0;
                    } else if v_hi > FEAS_TOL && k < best_var {
                        best_var = k;
                        leave_p = p;
                        leave_dir = 1.0;
                    }
                }
            } else {
                for p in 0..self.n_row {
                    let k = self.basis[p];
                    let v_lo = self.lb[k] - self.x_b[p];
                    let v_hi = self.x_b[p] - self.ub[k];
                    if v_lo > worst_viol {
                        worst_viol = v_lo;
                        leave_p = p;
                        leave_dir = -1.0;
                    }
                    if v_hi > worst_viol {
                        worst_viol = v_hi;
                        leave_p = p;
                        leave_dir = 1.0;
                    }
                }
            }

            if leave_p == usize::MAX {
                return SimplexStatus::Optimal;
            }

            // 2. Harris two-pass dual ratio test.
            let row_p = &self.tab[leave_p];
            let mut min_ratio = f64::INFINITY;
            for q in 0..self.n_var {
                let v = self.nb_vars[q];
                if self.lb[v] == self.ub[v] {
                    continue; // fixed nonbasic variable cannot move
                }
                let da = leave_dir * row_p[q];
                match self.state[v] {
                    NbState::AtLower => {
                        if da > PIV_TOL {
                            let r = (self.rc[q].max(0.0) + 1e-11) / da;
                            if r < min_ratio {
                                min_ratio = r;
                            }
                        }
                    }
                    NbState::AtUpper => {
                        if da < -PIV_TOL {
                            let r = ((-self.rc[q]).max(0.0) + 1e-11) / (-da);
                            if r < min_ratio {
                                min_ratio = r;
                            }
                        }
                    }
                    NbState::Basic(_) => unreachable!(),
                }
            }

            if !min_ratio.is_finite() {
                // Primal infeasible! Build candidate Farkas certificate from nonbasic slacks in row `leave_p`.
                let farkas = self.try_farkas_certificate(leave_p, leave_dir);
                return SimplexStatus::Infeasible(farkas);
            }

            // Pass 2: among candidates within `min_ratio`, pick largest |a| (numerical stability).
            let mut enter_q = usize::MAX;
            let mut best_abs_a = 0.0f64;
            for q in 0..self.n_var {
                let v = self.nb_vars[q];
                if self.lb[v] == self.ub[v] {
                    continue;
                }
                let da = leave_dir * row_p[q];
                let ok = match self.state[v] {
                    NbState::AtLower => da > PIV_TOL && (self.rc[q].max(0.0) / da) <= min_ratio,
                    NbState::AtUpper => da < -PIV_TOL && ((-self.rc[q]).max(0.0) / (-da)) <= min_ratio,
                    NbState::Basic(_) => unreachable!(),
                };
                if ok {
                    let ab = da.abs();
                    if ab > best_abs_a {
                        best_abs_a = ab;
                        enter_q = q;
                    }
                }
            }

            if enter_q == usize::MAX {
                let farkas = self.try_farkas_certificate(leave_p, leave_dir);
                return SimplexStatus::Infeasible(farkas);
            }

            if min_ratio < 1e-9 {
                stale_count += 1;
            } else {
                stale_count = 0;
            }

            // 3. Pivot on (leave_p, enter_q).
            let leave_var = self.basis[leave_p];
            let enter_var = self.nb_vars[enter_q];
            let a = self.tab[leave_p][enter_q];
            let inv_a = 1.0 / a;

            let (leave_bound, leave_new_state) = if leave_dir < 0.0 {
                (self.lb[leave_var], NbState::AtLower)
            } else {
                (self.ub[leave_var], NbState::AtUpper)
            };
            let enter_old = match self.state[enter_var] {
                NbState::AtLower => self.lb[enter_var],
                NbState::AtUpper => self.ub[enter_var],
                NbState::Basic(_) => unreachable!(),
            };

            let delta_enter = (self.x_b[leave_p] - leave_bound) * inv_a;
            self.x_b[leave_p] = enter_old + delta_enter;
            for i in 0..self.n_row {
                if i != leave_p {
                    let f = self.tab[i][enter_q];
                    if f != 0.0 {
                        self.x_b[i] -= f * delta_enter;
                    }
                }
            }

            // Gauss-Jordan row operations.
            for j in 0..self.n_var {
                if j != enter_q {
                    self.tab[leave_p][j] *= inv_a;
                }
            }
            self.tab[leave_p][enter_q] = inv_a;

            let piv_row = self.tab[leave_p].clone();
            for i in 0..self.n_row {
                if i == leave_p {
                    continue;
                }
                let f = self.tab[i][enter_q];
                if f.abs() > 1e-15 {
                    let ti = &mut self.tab[i];
                    for j in 0..self.n_var {
                        if j != enter_q {
                            ti[j] -= f * piv_row[j];
                        }
                    }
                    ti[enter_q] = -f * inv_a;
                } else {
                    self.tab[i][enter_q] = 0.0;
                }
            }

            let rq = self.rc[enter_q];
            for j in 0..self.n_var {
                if j != enter_q {
                    self.rc[j] -= rq * piv_row[j];
                }
            }
            self.rc[enter_q] = -rq * inv_a;

            // Clamp tiny numerical dual drift on non-fixed variables.
            self.basis[leave_p] = enter_var;
            self.nb_vars[enter_q] = leave_var;
            self.state[enter_var] = NbState::Basic(leave_p);
            self.state[leave_var] = leave_new_state;
        }
        SimplexStatus::PivotLimit
    }

    /// Exact `i128` Farkas infeasibility check: extracts non-negative scaled multipliers `F_i`
    /// from the infeasible row `leave_p` and verifies in exact `i128` arithmetic that
    /// `min_{x in [l, u]} (F^T A) x > F^T b`. Returns non-empty `F` iff 100% certified infeasible.
    fn try_farkas_certificate(&self, leave_p: usize, leave_dir: f64) -> Vec<i128> {
        // Row says: x_leave + sum_q T[p][q] * x_{N[q]} = const.
        // For every nonbasic slack s_i = n_var + i, its coefficient in `-dir * row` is `-dir * T[p][q] >= 0`
        // (since no AtLower variable had `dir * T[p][q] > 0`).
        // Wait: if `leave_var` is itself a slack s_k (only happens when dir = -1, s_k < 0),
        // then `-dir * 1 = +1` gives `F_k = 1`!
        let mut f_raw = vec![0.0f64; self.n_row];
        let leave_var = self.basis[leave_p];
        if leave_var >= self.n_var {
            let coeff = -leave_dir;
            if coeff > 0.0 {
                f_raw[leave_var - self.n_var] = coeff;
            }
        }
        for q in 0..self.n_var {
            let v = self.nb_vars[q];
            if v >= self.n_var {
                let coeff = -leave_dir * self.tab[leave_p][q];
                if coeff > 0.0 {
                    f_raw[v - self.n_var] = coeff;
                }
            }
        }
        let max_f = f_raw.iter().copied().fold(0.0f64, f64::max);
        if max_f <= 1e-12 {
            return Vec::new();
        }
        let scale = (DUAL_SCALE as f64) / max_f;
        let f_int: Vec<i128> = f_raw
            .iter()
            .map(|&v| if v > 0.0 { (v * scale).round().max(0.0) as i128 } else { 0 })
            .collect();

        // Exact i128 verification: compute `lhs_min = min_{x in [l,u]} (F^T A) x` vs `rhs = F^T b`.
        let mut f_a = vec![0i128; self.n_var];
        let mut f_b: i128 = 0;
        for (i, row) in self.rows.iter().enumerate() {
            let fi = f_int[i];
            if fi == 0 {
                continue;
            }
            f_b += fi * (row.rhs as i128);
            for &(col, coeff) in &row.terms {
                f_a[col] += fi * (coeff as i128);
            }
        }
        let mut lhs_min: i128 = 0;
        for j in 0..self.n_var {
            let a_j = f_a[j];
            if a_j > 0 {
                lhs_min += a_j * (self.lb_int[j] as i128);
            } else if a_j < 0 {
                lhs_min += a_j * (self.ub_int[j] as i128);
            }
        }
        if lhs_min > f_b {
            f_int
        } else {
            Vec::new()
        }
    }

    /// Exact `i128` Neumaier–Shcherbina safe upper bound on `max sum w_j x_j` over all
    /// `x in [lb_int, ub_int]` satisfying `A x <= b`.
    /// Unconditionally sound regardless of any `f64` rounding error in Dual Simplex!
    fn certified_ov_upper_bound(&self) -> i64 {
        let mut y_int = vec![0i128; self.n_row];
        for q in 0..self.n_var {
            let v = self.nb_vars[q];
            if v >= self.n_var && self.rc[q] > 0.0 {
                let row_id = v - self.n_var;
                y_int[row_id] = (self.rc[q] * (DUAL_SCALE as f64)).round().max(0.0) as i128;
            }
        }

        // Exact `r_j = S * w_j - (A^T Y)_j` and `Y^T b` in `i128`.
        let mut at_y = vec![0i128; self.n_var];
        let mut y_b: i128 = 0;
        for (i, row) in self.rows.iter().enumerate() {
            let yi = y_int[i];
            if yi == 0 {
                continue;
            }
            y_b += yi * (row.rhs as i128);
            for &(col, coeff) in &row.terms {
                at_y[col] += yi * (coeff as i128);
            }
        }

        let mut total = y_b;
        for j in 0..self.n_var {
            let rj = (self.w_int[j] as i128) * DUAL_SCALE - at_y[j];
            if self.lb_int[j] == 1 && self.ub_int[j] == 1 {
                total += rj;
            } else if self.lb_int[j] == 0 && self.ub_int[j] == 1 {
                if rj > 0 {
                    total += rj;
                }
            }
            // If fixed 0 (lb==0, ub==0): contributes 0.
        }
        // Floor division in exact i128 (handling negative safely via div_euclid).
        total.div_euclid(DUAL_SCALE) as i64
    }

    /// Extract current primal vector `x[0..n_var]`.
    fn primal_x(&self) -> Vec<f64> {
        let mut x = vec![0.0; self.n_var];
        for j in 0..self.n_var {
            x[j] = match self.state[j] {
                NbState::Basic(p) => self.x_b[p],
                NbState::AtLower => self.lb[j],
                NbState::AtUpper => self.ub[j],
            };
        }
        x
    }
}

/// Separate violated directed cycle inequalities `sum_{e in C} x_e <= |C| - 1`
/// on `n_nodes` vertices with edge variables `edge_vars: &[(u, v, var_idx)]`.
/// - When `full_cycle_len` is `Some(k_full)` (Cyclic SCS: `Some(n)`, Cyclic DNA-RC: `Some(n)`),
///   a cycle is valid (not cut) ONLY if `|C| == k_full` AND (when `rc_pair_mod` is `Some(n)`)
///   all vertices in `C` belong to distinct canonical pairs `u % n`.
/// - First extracts exact integer cycles (`x_e > 0.99`), then uses exact Dijkstra shortest-path
///   separation on weights `1 - x_e` to find violated fractional cycles (`sum (1 - x_e) < 1 - 1e-4`).
fn separate_cycle_cuts(
    n_nodes: usize,
    edge_vars: &[(usize, usize, usize)],
    x: &[f64],
    full_cycle_len: Option<usize>,
    rc_pair_mod: Option<usize>,
) -> (Vec<Vec<usize>>, bool) {
    let is_valid_full_cycle = |nodes: &[usize]| -> bool {
        let Some(k_full) = full_cycle_len else {
            return false;
        };
        if nodes.len() != k_full {
            return false;
        }
        if let Some(n_pairs) = rc_pair_mod {
            let mut seen_p = vec![false; n_pairs];
            for &u in nodes {
                let p = u % n_pairs;
                if seen_p[p] {
                    return false;
                }
                seen_p[p] = true;
            }
        }
        true
    };
    // Build adjacency of positive edges.
    let mut adj: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); n_nodes];
    let mut int_nxt = vec![usize::MAX; n_nodes];
    let mut is_integral = true;

    for &(u, v, vid) in edge_vars {
        let xv = x[vid].clamp(0.0, 1.0);
        if xv > 1e-4 && xv < 1.0 - 1e-4 {
            is_integral = false;
        }
        if xv > 0.5 {
            int_nxt[u] = v;
        }
        if xv > 1e-5 {
            adj[u].push((v, vid, xv));
        }
    }

    let mut cuts: Vec<Vec<usize>> = Vec::new();
    let mut seen_key: Vec<Vec<usize>> = Vec::new();

    // 1. Exact integer cycle detection when integral (or on 1-edges).
    let mut state = vec![0u8; n_nodes];
    let mut pos = vec![0usize; n_nodes];
    let mut path = Vec::new();
    for s in 0..n_nodes {
        if state[s] != 0 || int_nxt[s] == usize::MAX {
            continue;
        }
        path.clear();
        let mut cur = s;
        while cur != usize::MAX && state[cur] == 0 {
            pos[cur] = path.len();
            state[cur] = 1;
            path.push(cur);
            cur = int_nxt[cur];
        }
        if cur != usize::MAX && state[cur] == 1 {
            let cyc = &path[pos[cur]..];
            if !is_valid_full_cycle(cyc) {
                let mut eids = Vec::with_capacity(cyc.len());
                let mut sum_x = 0.0;
                let mut ok = true;
                for t in 0..cyc.len() {
                    let a = cyc[t];
                    let b = cyc[(t + 1) % cyc.len()];
                    if let Some(&(_, vid, xv)) = adj[a].iter().find(|&&(nb, _, _)| nb == b) {
                        eids.push(vid);
                        sum_x += xv;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && sum_x > (cyc.len() as f64 - 1.0) + 1e-4 {
                    let mut key = eids.clone();
                    key.sort_unstable();
                    if !seen_key.contains(&key) {
                        seen_key.push(key);
                        cuts.push(eids);
                    }
                }
            }
        }
        for &node in &path {
            state[node] = 2;
        }
    }

    if !cuts.is_empty() || is_integral {
        return (cuts, is_integral);
    }

    // 2. Exact fractional cycle separation via Dijkstra on edge lengths `1.0 - x_e`:
    //    Any cycle C with `sum_{e in C} (1 - x_e) < 1 - 1e-4` violates `sum_{e in C} x_e <= |C| - 1`!
    let mut dist = vec![f64::INFINITY; n_nodes];
    let mut prev_node = vec![usize::MAX; n_nodes];
    let mut prev_vid = vec![usize::MAX; n_nodes];
    let mut hop_cnt = vec![0usize; n_nodes];

    for &(u, v, vid) in edge_vars {
        let xv = x[vid].clamp(0.0, 1.0);
        if xv < 0.25 {
            continue;
        }
        let w_uv = (1.0 - xv).max(0.0);
        let budget = 1.0 - 1e-4 - w_uv;
        if budget <= 0.0 {
            continue;
        }

        // Shortest path from `v` back to `u` with weight `< budget`.
        dist.fill(f64::INFINITY);
        dist[v] = 0.0;
        hop_cnt[v] = 1;
        prev_node[v] = usize::MAX;
        let mut pq: BinaryHeap<(i64, usize)> = BinaryHeap::new();
        pq.push((0, v));

        while let Some((neg_d, cur)) = pq.pop() {
            let d = (-neg_d as f64) * 1e-9;
            if d > dist[cur] + 1e-8 || d >= budget {
                continue;
            }
            if cur == u {
                break;
            }
            for &(nxt, nvid, nxv) in &adj[cur] {
                let nd = dist[cur] + (1.0 - nxv).max(0.0);
                if nd < budget && nd + 1e-10 < dist[nxt] {
                    dist[nxt] = nd;
                    prev_node[nxt] = cur;
                    prev_vid[nxt] = nvid;
                    hop_cnt[nxt] = hop_cnt[cur] + 1;
                    pq.push((-((nd * 1e9).round() as i64), nxt));
                }
            }
        }

        if dist[u] < budget {
            let cyc_len = hop_cnt[u];
            if cyc_len >= 2 {
                let mut eids = vec![vid];
                let mut cnodes = vec![u];
                let mut cur = u;
                let mut guard = 0usize;
                while cur != v && cur != usize::MAX && guard <= n_nodes {
                    eids.push(prev_vid[cur]);
                    cur = prev_node[cur];
                    cnodes.push(cur);
                    guard += 1;
                }
                if cur == v && eids.len() == cyc_len && !is_valid_full_cycle(&cnodes) {
                    let mut key = eids.clone();
                    key.sort_unstable();
                    if !seen_key.contains(&key) {
                        seen_key.push(key);
                        cuts.push(eids);
                        if cuts.len() >= 12 {
                            break;
                        }
                    }
                }
            }
        }
    }

    (cuts, false)
}

#[derive(Clone)]
struct MilpNode {
    /// Certified exact integer upper bound on `OPT_ov` in this subtree.
    ov_ub: i64,
    depth: u16,
    id: usize,
    lp: DualSimplex,
}

impl PartialEq for MilpNode {
    fn eq(&self, other: &Self) -> bool {
        self.ov_ub == other.ov_ub && self.id == other.id
    }
}
impl Eq for MilpNode {}
impl PartialOrd for MilpNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MilpNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by `ov_ub` (tightest global dual bound = largest `ov_ub`), tie-break deepest first.
        self.ov_ub
            .cmp(&other.ov_ub)
            .then_with(|| self.depth.cmp(&other.depth))
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Core exact Branch-and-Cut driver over `DualSimplex` + `separate_cycle_cuts`.
///
/// `eval_integer_sol` receives a cycle-free (or full-cycle for Cyclic SCS) integer vector `x`
/// and returns `Some((exact_ov, superstring))` after verifying exact containment.
fn run_sparse_branch_and_cut<F>(
    mut root_lp: DualSimplex,
    n_nodes: usize,
    edge_vars: &[(usize, usize, usize)],
    branch_vars: &[usize],
    full_cycle_len: Option<usize>,
    rc_pair_mod: Option<usize>,
    tot_len: usize,
    initial_best_len: usize,
    initial_best_str: Option<Vec<u8>>,
    max_nodes: usize,
    time_limit_ms: f64,
    mut eval_integer_sol: F,
) -> BnbResult
where
    F: FnMut(&[f64]) -> Option<(i64, Vec<u8>)>,
{
    let t0 = Instant::now();
    let mut best_len = initial_best_len;
    let mut best_str = initial_best_str;
    let mut best_ov: i64 = if best_len < usize::MAX {
        (tot_len as i64) - (best_len as i64)
    } else {
        -1
    };

    // Solve root LP + root fractional/integer cycle separation.
    let mut root_ov_ub = tot_len as i64;
    for _round in 0..40 {
        match root_lp.solve(4000) {
            SimplexStatus::Optimal => {
                let ub = root_lp.certified_ov_upper_bound();
                if ub < root_ov_ub {
                    root_ov_ub = ub;
                }
                if root_ov_ub <= best_ov {
                    let lb = (tot_len as i64 - root_ov_ub).max(0) as usize;
                    return BnbResult {
                        proven_optimal: true,
                        superstring: best_str,
                        best_len,
                        root_lb: lb.min(best_len),
                        final_lb: best_len,
                        nodes: 1,
                        ms: t0.elapsed().as_secs_f64() * 1000.0,
                    };
                }
                let x = root_lp.primal_x();
                let (cuts, is_int) =
                    separate_cycle_cuts(n_nodes, edge_vars, &x, full_cycle_len, rc_pair_mod);
                if cuts.is_empty() {
                    if is_int {
                        if let Some((ov_val, cand)) = eval_integer_sol(&x) {
                            if cand.len() < best_len {
                                best_len = cand.len();
                                best_str = Some(cand);
                                best_ov = ov_val;
                            }
                            if root_ov_ub <= best_ov {
                                let lb = (tot_len as i64 - root_ov_ub).max(0) as usize;
                                return BnbResult {
                                    proven_optimal: true,
                                    superstring: best_str,
                                    best_len,
                                    root_lb: lb.min(best_len),
                                    final_lb: best_len,
                                    nodes: 1,
                                    ms: t0.elapsed().as_secs_f64() * 1000.0,
                                };
                            }
                        }
                    }
                    break;
                }
                for cyc_eids in cuts {
                    let rhs = (cyc_eids.len() - 1) as i64;
                    let terms: Vec<(usize, i8)> = cyc_eids.into_iter().map(|e| (e, 1)).collect();
                    root_lp.add_cut(SparseRow { terms, rhs });
                }
            }
            SimplexStatus::Infeasible(farkas) => {
                if !farkas.is_empty() && best_str.is_some() {
                    return BnbResult {
                        proven_optimal: true,
                        superstring: best_str,
                        best_len,
                        root_lb: best_len,
                        final_lb: best_len,
                        nodes: 1,
                        ms: t0.elapsed().as_secs_f64() * 1000.0,
                    };
                }
                break;
            }
            SimplexStatus::PivotLimit => break,
        }
    }

    let root_lb = (tot_len as i64 - root_ov_ub).max(0) as usize;

    let mut heap = BinaryHeap::new();
    let mut next_id = 1usize;
    heap.push(MilpNode {
        ov_ub: root_ov_ub,
        depth: 0,
        id: 0,
        lp: root_lp,
    });

    let mut nodes_explored = 1usize;
    let mut exhausted = true;

    while let Some(mut node) = heap.pop() {
        if node.ov_ub <= best_ov {
            // Since heap pops largest `ov_ub`, all remaining nodes have `ov_ub <= best_ov`!
            break;
        }
        if nodes_explored >= max_nodes || t0.elapsed().as_secs_f64() * 1000.0 >= time_limit_ms {
            heap.push(node);
            exhausted = false;
            break;
        }

        // Solve node LP + lazy/fractional cycle cuts.
        let mut solved_ok = false;
        let mut fathomed = false;
        let mut x = Vec::new();
        let mut is_int = false;
        let cut_rounds = if node.depth <= 6 { 12 } else { 6 };

        for _r in 0..cut_rounds {
            match node.lp.solve(2500) {
                SimplexStatus::Optimal => {
                    let ub = node.lp.certified_ov_upper_bound();
                    if ub < node.ov_ub {
                        node.ov_ub = ub;
                    }
                    if node.ov_ub <= best_ov {
                        fathomed = true;
                        break;
                    }
                    x = node.lp.primal_x();
                    let (cuts, all_edges_int) = separate_cycle_cuts(
                        n_nodes,
                        edge_vars,
                        &x,
                        full_cycle_len,
                        rc_pair_mod,
                    );
                    if cuts.is_empty() {
                        // Also check all branch variables (including `z_i` in RC) are integral.
                        is_int = all_edges_int
                            && branch_vars
                                .iter()
                                .all(|&v| x[v] <= 1e-4 || x[v] >= 1.0 - 1e-4);
                        solved_ok = true;
                        break;
                    }
                    for cyc_eids in cuts {
                        let rhs = (cyc_eids.len() - 1) as i64;
                        let terms: Vec<(usize, i8)> = cyc_eids.into_iter().map(|e| (e, 1)).collect();
                        node.lp.add_cut(SparseRow { terms, rhs });
                    }
                }
                SimplexStatus::Infeasible(farkas) => {
                    if !farkas.is_empty() {
                        fathomed = true;
                    }
                    break;
                }
                SimplexStatus::PivotLimit => {
                    // Use exact dual bound even if pivot limit hit; branch on unfixed variable.
                    let ub = node.lp.certified_ov_upper_bound();
                    if ub < node.ov_ub {
                        node.ov_ub = ub;
                    }
                    if node.ov_ub <= best_ov {
                        fathomed = true;
                    } else {
                        x = node.lp.primal_x();
                        solved_ok = true;
                    }
                    break;
                }
            }
        }

        if fathomed {
            continue;
        }
        if !solved_ok {
            // Uncertified infeasibility (rare numerical edge): pick first unfixed variable to branch safely.
            x = node.lp.primal_x();
        }

        if is_int {
            if let Some((ov_val, cand)) = eval_integer_sol(&x) {
                if cand.len() < best_len {
                    best_len = cand.len();
                    best_str = Some(cand);
                    best_ov = ov_val;
                }
                // An integral optimal LP solution with zero violated cuts solves this subtree!
                continue;
            }
        }

        // Pick branching variable: most-fractional among `branch_vars` (preferring higher weight on ties).
        let mut branch_var = usize::MAX;
        let mut best_score = -1.0f64;
        for &v in branch_vars {
            if node.lp.lb_int[v] == node.lp.ub_int[v] {
                continue;
            }
            let frac = x[v].clamp(0.0, 1.0);
            let dist_int = frac.min(1.0 - frac);
            if dist_int > 1e-4 {
                // Combine closeness to 0.5 with tiny weight bonus so high-impact edges/orientations branch first.
                let score = dist_int + 1e-4 * (node.lp.w_int[v] as f64 / 1000.0).min(1.0);
                if score > best_score {
                    best_score = score;
                    branch_var = v;
                }
            }
        }
        if branch_var == usize::MAX {
            // Fallback: pick first unfixed variable in `branch_vars`.
            for &v in branch_vars {
                if node.lp.lb_int[v] != node.lp.ub_int[v] {
                    branch_var = v;
                    break;
                }
            }
        }
        if branch_var == usize::MAX {
            // All branch variables fixed, yet infeasible or uncertified: cannot improve.
            continue;
        }

        // Strong-ish branching order: push both `x[v] = 1` and `x[v] = 0`.
        for &val in &[0i8, 1i8] {
            let mut child_lp = node.lp.clone();
            child_lp.fix_var(branch_var, val);
            nodes_explored += 1;

            // Quick 1-pass solve on child to compute tight `ov_ub` before pushing to heap.
            let mut ch_ov_ub = node.ov_ub;
            let mut ch_fathomed = false;
            match child_lp.solve(1500) {
                SimplexStatus::Optimal => {
                    let ub = child_lp.certified_ov_upper_bound();
                    if ub < ch_ov_ub {
                        ch_ov_ub = ub;
                    }
                    if ch_ov_ub <= best_ov {
                        ch_fathomed = true;
                    } else {
                        let cx = child_lp.primal_x();
                        let (cuts, all_e_int) = separate_cycle_cuts(
                            n_nodes,
                            edge_vars,
                            &cx,
                            full_cycle_len,
                            rc_pair_mod,
                        );
                        if cuts.is_empty()
                            && all_e_int
                            && branch_vars
                                .iter()
                                .all(|&v| cx[v] <= 1e-4 || cx[v] >= 1.0 - 1e-4)
                        {
                            if let Some((ov_val, cand)) = eval_integer_sol(&cx) {
                                if cand.len() < best_len {
                                    best_len = cand.len();
                                    best_str = Some(cand);
                                    best_ov = ov_val;
                                }
                                ch_fathomed = true;
                            }
                        }
                    }
                }
                SimplexStatus::Infeasible(farkas) => {
                    if !farkas.is_empty() {
                        ch_fathomed = true;
                    }
                }
                SimplexStatus::PivotLimit => {
                    let ub = child_lp.certified_ov_upper_bound();
                    if ub < ch_ov_ub {
                        ch_ov_ub = ub;
                    }
                    if ch_ov_ub <= best_ov {
                        ch_fathomed = true;
                    }
                }
            }
            if !ch_fathomed {
                heap.push(MilpNode {
                    ov_ub: ch_ov_ub,
                    depth: node.depth.saturating_add(1),
                    id: next_id,
                    lp: child_lp,
                });
                next_id += 1;
            }
        }
    }

    let final_lb = if exhausted {
        best_len
    } else if let Some(top) = heap.peek() {
        let lb = (tot_len as i64 - top.ov_ub).max(0) as usize;
        lb.min(best_len).max(root_lb)
    } else {
        best_len
    };
    let proven_optimal = exhausted || final_lb == best_len;

    BnbResult {
        proven_optimal,
        superstring: best_str,
        best_len,
        root_lb: root_lb.min(best_len),
        final_lb,
        nodes: nodes_explored,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Exact pure-Rust sparse `E_+` Branch-and-Cut MILP for **Open SCS** (returns `None` if `|E_+| > max_edges`).
pub fn solve_exact_milp_open(
    strings: &[Vec<u8>],
    initial_witness: Option<&[u8]>,
    max_edges: usize,
    max_nodes: usize,
    time_limit_ms: f64,
) -> Option<BnbResult> {
    let req = preprocess_linear(strings);
    let n = req.len();
    if n <= 1 {
        let w = if n == 0 { Vec::new() } else { req[0].clone() };
        let l = w.len();
        return Some(BnbResult {
            proven_optimal: true,
            superstring: Some(w),
            best_len: l,
            root_lb: l,
            final_lb: l,
            nodes: 1,
            ms: 0.0,
        });
    }

    let tot_len: usize = req.iter().map(|s| s.len()).sum();
    let mut edges: Vec<(usize, usize, i64)> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i != j {
                let ov = overlap(&req[i], &req[j]) as i64;
                if ov > 0 {
                    edges.push((i, j, ov));
                    if edges.len() > max_edges {
                        return None;
                    }
                }
            }
        }
    }
    let m_e = edges.len();
    if m_e == 0 {
        let w = merge_order(&req);
        let l = w.len();
        return Some(BnbResult {
            proven_optimal: true,
            superstring: Some(w),
            best_len: l,
            root_lb: l,
            final_lb: l,
            nodes: 1,
            ms: 0.0,
        });
    }

    let (init_len, init_str) = if let Some(w) = initial_witness {
        assert!(verify_all_contained_linear(w, &req).is_ok());
        (w.len(), Some(w.to_vec()))
    } else {
        (usize::MAX, None)
    };

    let mut out_inc = vec![Vec::new(); n];
    let mut in_inc = vec![Vec::new(); n];
    let mut w_int = Vec::with_capacity(m_e);
    let mut edge_vars = Vec::with_capacity(m_e);
    for (idx, &(u, v, w)) in edges.iter().enumerate() {
        out_inc[u].push(idx);
        in_inc[v].push(idx);
        w_int.push(w);
        edge_vars.push((u, v, idx));
    }

    let mut rows = Vec::new();
    for v in 0..n {
        if out_inc[v].len() > 1 {
            rows.push(SparseRow {
                terms: out_inc[v].iter().map(|&e| (e, 1)).collect(),
                rhs: 1,
            });
        }
        if in_inc[v].len() > 1 {
            rows.push(SparseRow {
                terms: in_inc[v].iter().map(|&e| (e, 1)).collect(),
                rhs: 1,
            });
        }
    }
    // Pre-add all 2-cycle cuts up front.
    for (idx, &(u, v, _)) in edges.iter().enumerate() {
        if u < v {
            if let Some(rev) = out_inc[v].iter().copied().find(|&e| edges[e].1 == u) {
                rows.push(SparseRow {
                    terms: vec![(idx, 1), (rev, 1)],
                    rhs: 1,
                });
            }
        }
    }

    let lp = DualSimplex::new(w_int, rows, vec![0; m_e], vec![1; m_e]);
    let branch_vars: Vec<usize> = (0..m_e).collect();

    Some(run_sparse_branch_and_cut(
        lp,
        n,
        &edge_vars,
        &branch_vars,
        None,
        None,
        tot_len,
        init_len,
        init_str,
        max_nodes,
        time_limit_ms,
        |x| {
            let mut nxt = vec![usize::MAX; n];
            let mut has_in = vec![false; n];
            for (idx, &(u, v, _)) in edges.iter().enumerate() {
                if x[idx] > 0.5 {
                    if nxt[u] != usize::MAX || has_in[v] {
                        return None;
                    }
                    nxt[u] = v;
                    has_in[v] = true;
                }
            }
            let mut ord = Vec::with_capacity(n);
            for s in 0..n {
                if !has_in[s] {
                    let mut cur = s;
                    while cur != usize::MAX {
                        ord.push(cur);
                        cur = nxt[cur];
                    }
                }
            }
            if ord.len() != n {
                return None;
            }
            let ordered: Vec<Vec<u8>> = ord.iter().map(|&i| req[i].clone()).collect();
            let cand = merge_order(&ordered);
            verify_all_contained_linear(&cand, &req).ok()?;
            let exact_ov = (tot_len as i64) - (cand.len() as i64);
            Some((exact_ov, cand))
        },
    ))
}

/// Exact pure-Rust sparse `E_+` Branch-and-Cut MILP for **Cyclic SCS** (returns `None` if `|E_+| > max_edges`).
pub fn solve_exact_milp_cyclic(
    strings: &[Vec<u8>],
    initial_witness: Option<&[u8]>,
    max_edges: usize,
    max_nodes: usize,
    time_limit_ms: f64,
) -> Option<BnbResult> {
    let req = preprocess_linear(strings);
    let n = req.len();
    if n <= 1 {
        let w = if n == 0 {
            Vec::new()
        } else {
            cyclic_single_string(&req[0])
        };
        let l = w.len();
        return Some(BnbResult {
            proven_optimal: true,
            superstring: Some(w),
            best_len: l,
            root_lb: l,
            final_lb: l,
            nodes: 1,
            ms: 0.0,
        });
    }

    let tot_len: usize = req.iter().map(|s| s.len()).sum();
    let mut edges: Vec<(usize, usize, i64)> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i != j {
                let ov = overlap(&req[i], &req[j]) as i64;
                if ov > 0 {
                    edges.push((i, j, ov));
                    if edges.len() > max_edges {
                        return None;
                    }
                }
            }
        }
    }
    let m_e = edges.len();
    if m_e == 0 {
        let ord: Vec<usize> = (0..n).collect();
        let w = assemble_cyclic_order(&req, &ord);
        let l = w.len();
        return Some(BnbResult {
            proven_optimal: true,
            superstring: Some(w),
            best_len: l,
            root_lb: l,
            final_lb: l,
            nodes: 1,
            ms: 0.0,
        });
    }

    let (init_len, init_str) = if let Some(w) = initial_witness {
        assert!(verify_all_contained_cyclic(w, &req).is_ok());
        (w.len(), Some(w.to_vec()))
    } else {
        (usize::MAX, None)
    };

    let mut out_inc = vec![Vec::new(); n];
    let mut in_inc = vec![Vec::new(); n];
    let mut w_int = Vec::with_capacity(m_e);
    let mut edge_vars = Vec::with_capacity(m_e);
    for (idx, &(u, v, w)) in edges.iter().enumerate() {
        out_inc[u].push(idx);
        in_inc[v].push(idx);
        w_int.push(w);
        edge_vars.push((u, v, idx));
    }

    let mut rows = Vec::new();
    for v in 0..n {
        if out_inc[v].len() > 1 {
            rows.push(SparseRow {
                terms: out_inc[v].iter().map(|&e| (e, 1)).collect(),
                rhs: 1,
            });
        }
        if in_inc[v].len() > 1 {
            rows.push(SparseRow {
                terms: in_inc[v].iter().map(|&e| (e, 1)).collect(),
                rhs: 1,
            });
        }
    }
    if n >= 3 {
        for (idx, &(u, v, _)) in edges.iter().enumerate() {
            if u < v {
                if let Some(rev) = out_inc[v].iter().copied().find(|&e| edges[e].1 == u) {
                    rows.push(SparseRow {
                        terms: vec![(idx, 1), (rev, 1)],
                        rhs: 1,
                    });
                }
            }
        }
    }

    let lp = DualSimplex::new(w_int, rows, vec![0; m_e], vec![1; m_e]);
    let branch_vars: Vec<usize> = (0..m_e).collect();

    Some(run_sparse_branch_and_cut(
        lp,
        n,
        &edge_vars,
        &branch_vars,
        Some(n),
        None,
        tot_len,
        init_len,
        init_str,
        max_nodes,
        time_limit_ms,
        |x| {
            let mut nxt = vec![usize::MAX; n];
            let mut has_in = vec![false; n];
            for (idx, &(u, v, _)) in edges.iter().enumerate() {
                if x[idx] > 0.5 {
                    if nxt[u] != usize::MAX || has_in[v] {
                        return None;
                    }
                    nxt[u] = v;
                    has_in[v] = true;
                }
            }
            let mut ord = Vec::with_capacity(n);
            let mut seen = vec![false; n];
            // First walk open paths.
            for s in 0..n {
                if !has_in[s] && !seen[s] {
                    let mut cur = s;
                    while cur != usize::MAX && !seen[cur] {
                        seen[cur] = true;
                        ord.push(cur);
                        cur = nxt[cur];
                    }
                }
            }
            // If all vertices are in a single full n-cycle, walk from 0.
            if ord.is_empty() {
                let mut cur = 0usize;
                while cur != usize::MAX && !seen[cur] {
                    seen[cur] = true;
                    ord.push(cur);
                    cur = nxt[cur];
                }
            }
            if ord.len() != n {
                return None;
            }
            let cand = assemble_cyclic_order(&req, &ord);
            verify_all_contained_cyclic(&cand, &req).ok()?;
            let exact_ov = (tot_len as i64) - (cand.len() as i64);
            Some((exact_ov, cand))
        },
    ))
}

/// Exact pure-Rust sparse `E_+` Branch-and-Cut MILP for **DNA SCS-RC**
/// (returns `Ok(None)` if `|E_+| > max_edges`).
///
/// Substitutes `z_{n+i} = 1 - z_i` directly so EVERY constraint is pure `<=` (`A x <= b`):
/// - `z_0 = 1` symmetry breaking (`W` and `rc(W)` have identical length),
/// - `sum_{out(i)} x - z_i <= 0`, `sum_{in(i)} x - z_i <= 0` for `+` strand `i in 0..n`,
/// - `sum_{out(n+i)} x + z_i <= 1`, `sum_{in(n+i)} x + z_i <= 1` for `-` strand `n+i`,
/// - 2-cycle cuts up front + exact lazy/fractional directed-cycle separation.
pub fn solve_exact_milp_rc(
    raw_reads: &[Vec<u8>],
    initial_witness: Option<&[u8]>,
    max_edges: usize,
    max_nodes: usize,
    time_limit_ms: f64,
) -> Result<Option<BnbResult>, String> {
    let req = preprocess_rc(raw_reads)?;
    let n = req.len();
    if n <= 1 {
        let w = if n == 0 { Vec::new() } else { req[0].clone() };
        let l = w.len();
        return Ok(Some(BnbResult {
            proven_optimal: true,
            superstring: Some(w),
            best_len: l,
            root_lb: l,
            final_lb: l,
            nodes: 1,
            ms: 0.0,
        }));
    }

    let tot_len: usize = req.iter().map(|s| s.len()).sum();
    let m = 2 * n;
    let mut all_2n = Vec::with_capacity(m);
    for s in &req {
        all_2n.push(s.clone());
    }
    for s in &req {
        all_2n.push(reverse_complement(s)?);
    }

    let mut edges: Vec<(usize, usize, i64)> = Vec::new();
    for u in 0..m {
        for v in 0..m {
            if (u % n) != (v % n) {
                let ov = overlap(&all_2n[u], &all_2n[v]) as i64;
                if ov > 0 {
                    edges.push((u, v, ov));
                    if edges.len() > max_edges {
                        return Ok(None);
                    }
                }
            }
        }
    }
    let m_e = edges.len();
    if m_e == 0 {
        let ord: Vec<usize> = (0..n).collect();
        let w = assemble_rc_order(&all_2n, &ord);
        let l = w.len();
        return Ok(Some(BnbResult {
            proven_optimal: true,
            superstring: Some(w),
            best_len: l,
            root_lb: l,
            final_lb: l,
            nodes: 1,
            ms: 0.0,
        }));
    }

    let (init_len, init_str) = if let Some(w) = initial_witness {
        verify_all_contained_rc(w, &req)?;
        (w.len(), Some(w.to_vec()))
    } else {
        (usize::MAX, None)
    };

    // Pair-component decomposition of `E_+` for exact symmetry breaking & strand-disjoint collapse:
    // Build undirected adjacency on pairs `0..n` from all edges `(u, v)` in `E_+`, tracking whether
    // each pair-component contains ANY cross-strand edge `(u < n) != (v < n)`.
    let mut pair_adj = vec![Vec::new(); n];
    let mut pair_has_cross = vec![false; n];
    for &(u, v, _) in &edges {
        let pu = u % n;
        let pv = v % n;
        pair_adj[pu].push(pv);
        pair_adj[pv].push(pu);
        if (u < n) != (v < n) {
            pair_has_cross[pu] = true;
            pair_has_cross[pv] = true;
        }
    }
    let mut comp_id = vec![usize::MAX; n];
    let mut comp_has_cross = Vec::new();
    let mut comp_rep = Vec::new();
    for s in 0..n {
        if comp_id[s] != usize::MAX {
            continue;
        }
        let cid = comp_rep.len();
        comp_rep.push(s);
        let mut cross = false;
        let mut stack = vec![s];
        comp_id[s] = cid;
        while let Some(cur) = stack.pop() {
            if pair_has_cross[cur] {
                cross = true;
            }
            for &nb in &pair_adj[cur] {
                if comp_id[nb] == usize::MAX {
                    comp_id[nb] = cid;
                    stack.push(nb);
                }
            }
        }
        comp_has_cross.push(cross);
    }

    // Exact theorem: for any pair-component `C` with ZERO cross-strand edges in `E_+`,
    // flipping the `-`-strand paths of `C` to their `+`-strand mirrors preserves overlap weight
    // and acyclicity (since `A` and `C \ A` are disjoint), so `z_i = 1` for ALL `i in C` is
    // 100% lossless! This collapses all `-`-strand edges of `C` and eliminates `2^|C|` symmetry.
    // For any component with cross-strand edges, fixing `z_rep = 1` breaks global W <-> rc(W) symmetry.
    let mut z_fixed_plus = vec![false; n];
    for i in 0..n {
        let cid = comp_id[i];
        if !comp_has_cross[cid] || i == comp_rep[cid] {
            z_fixed_plus[i] = true;
        }
    }

    // Filter out dead edges incident to inactive `-`-strand nodes `n + i` where `z_i` is fixed to 1.
    let active_edges: Vec<(usize, usize, i64)> = edges
        .into_iter()
        .filter(|&(u, v, _)| {
            let u_dead = u >= n && z_fixed_plus[u - n];
            let v_dead = v >= n && z_fixed_plus[v - n];
            !u_dead && !v_dead
        })
        .collect();
    let m_e = active_edges.len();
    if m_e == 0 {
        let ord: Vec<usize> = (0..n).collect();
        let w = assemble_rc_order(&all_2n, &ord);
        let l = w.len();
        return Ok(Some(BnbResult {
            proven_optimal: true,
            superstring: Some(w),
            best_len: l,
            root_lb: l,
            final_lb: l,
            nodes: 1,
            ms: 0.0,
        }));
    }

    // Map only unfixed orientation vars `z_i` (`!z_fixed_plus[i]`) to columns `0..n_z`,
    // followed by active edge vars `x_e` at columns `n_z..n_z + m_e`.
    let mut z_col = vec![usize::MAX; n];
    let mut n_z = 0usize;
    for i in 0..n {
        if !z_fixed_plus[i] {
            z_col[i] = n_z;
            n_z += 1;
        }
    }

    let n_var = n_z + m_e;
    let mut w_int = vec![0i64; n_var];
    let mut out_inc = vec![Vec::new(); m];
    let mut in_inc = vec![Vec::new(); m];
    let mut edge_vars = Vec::with_capacity(m_e);
    for (idx, &(u, v, w)) in active_edges.iter().enumerate() {
        let vid = n_z + idx;
        w_int[vid] = w;
        out_inc[u].push(vid);
        in_inc[v].push(vid);
        edge_vars.push((u, v, vid));
    }

    let mut rows = Vec::new();
    for i in 0..n {
        if z_fixed_plus[i] {
            // z_i == 1 fixed: pure Open SCS degree constraints on `+` node `i` (no `-` edges exist).
            if out_inc[i].len() > 1 {
                rows.push(SparseRow {
                    terms: out_inc[i].iter().map(|&vid| (vid, 1)).collect(),
                    rhs: 1,
                });
            }
            if in_inc[i].len() > 1 {
                rows.push(SparseRow {
                    terms: in_inc[i].iter().map(|&vid| (vid, 1)).collect(),
                    rhs: 1,
                });
            }
        } else {
            let zc = z_col[i];
            // + strand node i: sum_out x - z_i <= 0, sum_in x - z_i <= 0
            if !out_inc[i].is_empty() {
                let mut terms: Vec<(usize, i8)> = out_inc[i].iter().map(|&vid| (vid, 1)).collect();
                terms.push((zc, -1));
                rows.push(SparseRow { terms, rhs: 0 });
            }
            if !in_inc[i].is_empty() {
                let mut terms: Vec<(usize, i8)> = in_inc[i].iter().map(|&vid| (vid, 1)).collect();
                terms.push((zc, -1));
                rows.push(SparseRow { terms, rhs: 0 });
            }
            // - strand node n+i: sum_out x + z_i <= 1, sum_in x + z_i <= 1
            let ni = n + i;
            if !out_inc[ni].is_empty() {
                let mut terms: Vec<(usize, i8)> = out_inc[ni].iter().map(|&vid| (vid, 1)).collect();
                terms.push((zc, 1));
                rows.push(SparseRow { terms, rhs: 1 });
            }
            if !in_inc[ni].is_empty() {
                let mut terms: Vec<(usize, i8)> = in_inc[ni].iter().map(|&vid| (vid, 1)).collect();
                terms.push((zc, 1));
                rows.push(SparseRow { terms, rhs: 1 });
            }
        }
    }
    // Pre-add all 2-cycle cuts up front.
    for (idx, &(u, v, _)) in active_edges.iter().enumerate() {
        if u < v {
            let vid = n_z + idx;
            if let Some(&rvid) = out_inc[v].iter().find(|&&e| active_edges[e - n_z].1 == u) {
                rows.push(SparseRow {
                    terms: vec![(vid, 1), (rvid, 1)],
                    rhs: 1,
                });
            }
        }
    }

    let lp = DualSimplex::new(w_int, rows, vec![0; n_var], vec![1; n_var]);
    // Branch on orientation vars `z` and edge vars `x`.
    let branch_vars: Vec<usize> = (0..n_var).collect();

    let res = run_sparse_branch_and_cut(
        lp,
        m,
        &edge_vars,
        &branch_vars,
        None,
        Some(n),
        tot_len,
        init_len,
        init_str,
        max_nodes,
        time_limit_ms,
        |x| {
            let mut active = vec![false; m];
            for i in 0..n {
                if z_fixed_plus[i] || x[z_col[i]] > 0.5 {
                    active[i] = true;
                } else {
                    active[n + i] = true;
                }
            }
            let mut nxt = vec![usize::MAX; m];
            let mut has_in = vec![false; m];
            for (idx, &(u, v, _)) in active_edges.iter().enumerate() {
                if x[n_z + idx] > 0.5 {
                    if !active[u] || !active[v] || nxt[u] != usize::MAX || has_in[v] {
                        return None;
                    }
                    nxt[u] = v;
                    has_in[v] = true;
                }
            }
            let mut ord = Vec::with_capacity(n);
            for u in 0..m {
                if active[u] && !has_in[u] {
                    let mut cur = u;
                    while cur != usize::MAX {
                        ord.push(cur);
                        cur = nxt[cur];
                    }
                }
            }
            if ord.len() != n {
                return None;
            }
            let cand = assemble_rc_order(&all_2n, &ord);
            verify_all_contained_rc(&cand, &req).ok()?;
            let exact_ov = (tot_len as i64) - (cand.len() as i64);
            Some((exact_ov, cand))
        },
    );
    Ok(Some(res))
}

/// Exact pure-Rust sparse `E_+` Branch-and-Cut MILP for **Circular Double-Stranded DNA
/// (Cyclic SCS-RC)** over all `(n - 1)! * 2^n` oriented Hamiltonian cycles on the `2n`-vertex
/// doubled graph (returns `Ok(None)` if `|E_+| > max_edges`).
///
/// Shares the exact lossless pair-component strand-disjoint collapse of `solve_exact_milp_rc`
/// and permits a single valid `n`-cycle covering all `n` distinct canonical pairs while cutting
/// every proper subtour (`|C| != n` or duplicate canonical pair `{i, n+i}`).
pub fn solve_exact_milp_cyclic_rc(
    raw_reads: &[Vec<u8>],
    initial_witness: Option<&[u8]>,
    max_edges: usize,
    max_nodes: usize,
    time_limit_ms: f64,
) -> Result<Option<BnbResult>, String> {
    let req = preprocess_rc(raw_reads)?;
    let n = req.len();
    if n <= 1 {
        let w = if n == 0 {
            Vec::new()
        } else {
            cyclic_single_string(&req[0])
        };
        let l = w.len();
        return Ok(Some(BnbResult {
            proven_optimal: true,
            superstring: Some(w),
            best_len: l,
            root_lb: l,
            final_lb: l,
            nodes: 1,
            ms: 0.0,
        }));
    }

    let tot_len: usize = req.iter().map(|s| s.len()).sum();
    let m = 2 * n;
    let mut all_2n = Vec::with_capacity(m);
    for s in &req {
        all_2n.push(s.clone());
    }
    for s in &req {
        all_2n.push(reverse_complement(s)?);
    }

    let mut edges: Vec<(usize, usize, i64)> = Vec::new();
    for u in 0..m {
        for v in 0..m {
            if (u % n) != (v % n) {
                let ov = overlap(&all_2n[u], &all_2n[v]) as i64;
                if ov > 0 {
                    edges.push((u, v, ov));
                    if edges.len() > max_edges {
                        return Ok(None);
                    }
                }
            }
        }
    }
    let m_e = edges.len();
    if m_e == 0 {
        let ord: Vec<usize> = (0..n).collect();
        let w = assemble_cyclic_rc_order(&all_2n, &ord);
        let l = w.len();
        return Ok(Some(BnbResult {
            proven_optimal: true,
            superstring: Some(w),
            best_len: l,
            root_lb: l,
            final_lb: l,
            nodes: 1,
            ms: 0.0,
        }));
    }

    let (init_len, init_str) = if let Some(w) = initial_witness {
        verify_all_contained_cyclic_rc(w, &req)?;
        (w.len(), Some(w.to_vec()))
    } else {
        (usize::MAX, None)
    };

    // Exact lossless pair-component decomposition for Circular DNA-RC.
    let mut pair_adj = vec![Vec::new(); n];
    let mut pair_has_cross = vec![false; n];
    for &(u, v, _) in &edges {
        let pu = u % n;
        let pv = v % n;
        pair_adj[pu].push(pv);
        pair_adj[pv].push(pu);
        if (u < n) != (v < n) {
            pair_has_cross[pu] = true;
            pair_has_cross[pv] = true;
        }
    }
    let mut comp_id = vec![usize::MAX; n];
    let mut comp_has_cross = Vec::new();
    let mut comp_rep = Vec::new();
    for s in 0..n {
        if comp_id[s] != usize::MAX {
            continue;
        }
        let cid = comp_rep.len();
        comp_rep.push(s);
        let mut cross = false;
        let mut stack = vec![s];
        comp_id[s] = cid;
        while let Some(cur) = stack.pop() {
            if pair_has_cross[cur] {
                cross = true;
            }
            for &nb in &pair_adj[cur] {
                if comp_id[nb] == usize::MAX {
                    comp_id[nb] = cid;
                    stack.push(nb);
                }
            }
        }
        comp_has_cross.push(cross);
    }

    let mut z_fixed_plus = vec![false; n];
    for i in 0..n {
        let cid = comp_id[i];
        if !comp_has_cross[cid] || i == comp_rep[cid] {
            z_fixed_plus[i] = true;
        }
    }

    let active_edges: Vec<(usize, usize, i64)> = edges
        .into_iter()
        .filter(|&(u, v, _)| {
            let u_dead = u >= n && z_fixed_plus[u - n];
            let v_dead = v >= n && z_fixed_plus[v - n];
            !u_dead && !v_dead
        })
        .collect();
    let m_e = active_edges.len();
    if m_e == 0 {
        let ord: Vec<usize> = (0..n).collect();
        let w = assemble_cyclic_rc_order(&all_2n, &ord);
        let l = w.len();
        return Ok(Some(BnbResult {
            proven_optimal: true,
            superstring: Some(w),
            best_len: l,
            root_lb: l,
            final_lb: l,
            nodes: 1,
            ms: 0.0,
        }));
    }

    let mut z_col = vec![usize::MAX; n];
    let mut n_z = 0usize;
    for i in 0..n {
        if !z_fixed_plus[i] {
            z_col[i] = n_z;
            n_z += 1;
        }
    }

    let n_var = n_z + m_e;
    let mut w_int = vec![0i64; n_var];
    let mut out_inc = vec![Vec::new(); m];
    let mut in_inc = vec![Vec::new(); m];
    let mut edge_vars = Vec::with_capacity(m_e);
    for (idx, &(u, v, w)) in active_edges.iter().enumerate() {
        let vid = n_z + idx;
        w_int[vid] = w;
        out_inc[u].push(vid);
        in_inc[v].push(vid);
        edge_vars.push((u, v, vid));
    }

    let mut rows = Vec::new();
    for i in 0..n {
        if z_fixed_plus[i] {
            if out_inc[i].len() > 1 {
                rows.push(SparseRow {
                    terms: out_inc[i].iter().map(|&vid| (vid, 1)).collect(),
                    rhs: 1,
                });
            }
            if in_inc[i].len() > 1 {
                rows.push(SparseRow {
                    terms: in_inc[i].iter().map(|&vid| (vid, 1)).collect(),
                    rhs: 1,
                });
            }
        } else {
            let zc = z_col[i];
            if !out_inc[i].is_empty() {
                let mut terms: Vec<(usize, i8)> = out_inc[i].iter().map(|&vid| (vid, 1)).collect();
                terms.push((zc, -1));
                rows.push(SparseRow { terms, rhs: 0 });
            }
            if !in_inc[i].is_empty() {
                let mut terms: Vec<(usize, i8)> = in_inc[i].iter().map(|&vid| (vid, 1)).collect();
                terms.push((zc, -1));
                rows.push(SparseRow { terms, rhs: 0 });
            }
            let ni = n + i;
            if !out_inc[ni].is_empty() {
                let mut terms: Vec<(usize, i8)> = out_inc[ni].iter().map(|&vid| (vid, 1)).collect();
                terms.push((zc, 1));
                rows.push(SparseRow { terms, rhs: 1 });
            }
            if !in_inc[ni].is_empty() {
                let mut terms: Vec<(usize, i8)> = in_inc[ni].iter().map(|&vid| (vid, 1)).collect();
                terms.push((zc, 1));
                rows.push(SparseRow { terms, rhs: 1 });
            }
        }
    }
    // Pre-add 2-cycle cuts only when n >= 3 (for n == 2, a 2-cycle IS a valid full cycle!).
    if n >= 3 {
        for (idx, &(u, v, _)) in active_edges.iter().enumerate() {
            if u < v {
                let vid = n_z + idx;
                if let Some(&rvid) = out_inc[v].iter().find(|&&e| active_edges[e - n_z].1 == u) {
                    rows.push(SparseRow {
                        terms: vec![(vid, 1), (rvid, 1)],
                        rhs: 1,
                    });
                }
            }
        }
    }

    let lp = DualSimplex::new(w_int, rows, vec![0; n_var], vec![1; n_var]);
    let branch_vars: Vec<usize> = (0..n_var).collect();

    let res = run_sparse_branch_and_cut(
        lp,
        m,
        &edge_vars,
        &branch_vars,
        Some(n),
        Some(n),
        tot_len,
        init_len,
        init_str,
        max_nodes,
        time_limit_ms,
        |x| {
            let mut active = vec![false; m];
            for i in 0..n {
                if z_fixed_plus[i] || x[z_col[i]] > 0.5 {
                    active[i] = true;
                } else {
                    active[n + i] = true;
                }
            }
            let mut nxt = vec![usize::MAX; m];
            let mut has_in = vec![false; m];
            for (idx, &(u, v, _)) in active_edges.iter().enumerate() {
                if x[n_z + idx] > 0.5 {
                    if !active[u] || !active[v] || nxt[u] != usize::MAX || has_in[v] {
                        return None;
                    }
                    nxt[u] = v;
                    has_in[v] = true;
                }
            }
            let mut ord = Vec::with_capacity(n);
            let mut seen = vec![false; m];
            for u in 0..m {
                if active[u] && !has_in[u] && !seen[u] {
                    let mut cur = u;
                    while cur != usize::MAX && !seen[cur] {
                        seen[cur] = true;
                        ord.push(cur);
                        cur = nxt[cur];
                    }
                }
            }
            // If all n active vertices lie on a single closed n-cycle, walk from the first active vertex.
            if ord.is_empty() {
                if let Some(start) = (0..m).find(|&u| active[u]) {
                    let mut cur = start;
                    while cur != usize::MAX && !seen[cur] {
                        seen[cur] = true;
                        ord.push(cur);
                        cur = nxt[cur];
                    }
                }
            }
            if ord.len() != n {
                return None;
            }
            let cand = assemble_cyclic_rc_order(&all_2n, &ord);
            verify_all_contained_cyclic_rc(&cand, &req).ok()?;
            let exact_ov = (tot_len as i64) - (cand.len() as i64);
            Some((exact_ov, cand))
        },
    );
    Ok(Some(res))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Zero-trust soundness control for the exact `i128` Neumaier–Shcherbina dual bound:
    /// even if the floating-point Dual Simplex reduced costs `rc` are arbitrarily corrupted,
    /// `certified_ov_upper_bound()` MUST STILL return a mathematically valid upper bound `>= OPT_ov`.
    #[test]
    fn neumaier_shcherbina_dual_survives_corrupted_simplex_duals() {
        let w_int = vec![5, 4, 6, 3];
        let rows = vec![
            SparseRow { terms: vec![(0, 1), (1, 1)], rhs: 1 },
            SparseRow { terms: vec![(2, 1), (3, 1)], rhs: 1 },
            SparseRow { terms: vec![(0, 1), (2, 1)], rhs: 1 },
        ];
        // Optimal integral solution: x = (0, 1, 1, 0) -> ov = 4 + 6 = 10.
        let opt_ov = 10i64;
        let mut lp = DualSimplex::new(w_int, rows, vec![0; 4], vec![1; 4]);
        assert!(matches!(lp.solve(500), SimplexStatus::Optimal));
        assert_eq!(lp.certified_ov_upper_bound(), opt_ov);

        // Deliberately corrupt every reduced cost in `lp.rc` by huge +/- perturbations
        // (simulating catastrophic floating-point drift). Exact `i128` verification MUST
        // still absorb the error safely and NEVER return `< opt_ov`.
        for delta in [-1000.0, -7.5, -0.1, 0.1, 3.7, 500.0] {
            let mut bad = lp.clone();
            for r in &mut bad.rc {
                *r += delta;
            }
            let safe_ub = bad.certified_ov_upper_bound();
            assert!(
                safe_ub >= opt_ov,
                "Safe i128 dual bound violated OPT ({} < {}) under delta={}",
                safe_ub,
                opt_ov,
                delta
            );
        }
    }
}
