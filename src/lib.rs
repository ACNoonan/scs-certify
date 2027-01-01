//! A polynomial-time 2-approximation for Shortest Common Superstring.
//!
//! This crate implements the algorithm of OpenAI's paper *A Polynomial-Time
//! 2-Approximation for Shortest Common Superstring* (September 24, 2026), and adds:
//!
//! * `W_max` and `W_comp`, lower bounds on the optimum that are never weaker than the paper's
//!   `W` and come from the same forced counts ([`counts`]);
//! * `W_sam`, an `O(L)` linear-memory forced-count lower bound on a Generalized Suffix Automaton
//!   ([`sam`]);
//! * `LB_Rauzy` and `O(N + nnz)` exact all-pairs overlaps via SA-IS, Kasai LCP, and a downward
//!   DSU sweep ([`rauzy`]);
//! * `O(L)` Aho-Corasick preprocessing, linear Greedy, and `O(L + |T|)` containment verification
//!   ([`linear`]);
//! * `M_0` Multi-Cut cycle opening and dual-verified `AP_open` lower bound ([`multicut`]);
//! * pure-Rust exact `i128`-dual-certified Sparse Branch-and-Cut MILP ([`milp`]) and exact
//!   integer Held-Karp Lagrangian ATSP Branch-and-Bound ([`bnb`]);
//! * certified Cyclic SCS (`--cyclic`), double-stranded DNA SCS-RC (`--rc`), combined circular
//!   double-stranded DNA SCS (`--cyclic --rc`), streaming 2-bit `k`-mer ingestion, FMSI-compatible
//!   masked superstrings (`--out-masked`), and exact `O(L)` SAM substring complexity (`--delta`)
//!   ([`variants`], [`kmer`], [`kmer_rc`], [`sam`]);
//! * order-extraction trim, `O(n)` cyclic rotation, Or-Opt and Or-Opt+, which only ever shorten
//!   the output, so the factor-2 guarantee is kept ([`improve`]);
//! * the classical Greedy algorithm and the Greedy counterexample family of
//!   Chukhin et al., arXiv:2609.01365 ([`greedy`], [`instances`]);
//! * an exact Held-Karp solver used to check everything on small inputs ([`exact`]).
//!
//! The crate has no dependencies.
//!
//! ```
//! let reads: Vec<Vec<u8>> = ["GATTACA", "TACAGA", "AGATT"].iter().map(|s| s.as_bytes().to_vec()).collect();
//! let sol = scs2approx::solve(&reads);
//! assert!(reads.iter().all(|r| sol.superstring.windows(r.len()).any(|w| w == &r[..])));
//! // Every instance comes with its own certificate: lower_bound <= OPT <= |superstring|.
//! assert!(sol.lower_bound <= sol.superstring.len());
//! assert!(sol.superstring.len() <= 2 * sol.w);
//! ```

pub mod bnb;
pub mod counts;
pub mod exact;
pub mod greedy;
pub mod improve;
pub mod instances;
pub mod kmer;
pub mod kmer_rc;
pub mod linear;
pub mod milp;
pub mod multicut;
pub mod pack;
pub mod rauzy;
pub mod rng;
pub mod sam;
pub mod solver;
pub mod sparse3opt;
pub mod strings;
pub mod variants;
pub mod vocab;

/// A superstring together with the certificate that bounds how far it is from optimal.
pub struct Solution {
    /// A common superstring of the input.
    pub superstring: Vec<u8>,
    /// The paper's lower bound `W <= OPT`. The raw output satisfies `raw_len <= 2 * w`.
    pub w: usize,
    /// The tightened lower bound `W_max`, with `w <= lower_bound <= OPT`.
    pub lower_bound: usize,
    /// Length of the algorithm's output before trim and Or-Opt.
    pub raw_len: usize,
}

impl Solution {
    /// An upper bound on `|superstring| / OPT` that holds for this instance.
    pub fn certified_ratio(&self) -> f64 {
        if self.lower_bound == 0 {
            1.0
        } else {
            self.superstring.len() as f64 / self.lower_bound as f64
        }
    }

    /// True when the certificate proves the superstring is a shortest one.
    pub fn is_certified_optimal(&self) -> bool {
        self.superstring.len() == self.lower_bound
    }
}

/// Runs the full pipeline: the 2-approximation, then trim, then O(n) cyclic rotation, then Or-Opt(1..3).
pub fn solve(strings: &[Vec<u8>]) -> Solution {
    let res = solver::solve_scs_2approx(strings);
    let (_, order) = improve::trim_superstring(&res.superstring, strings);
    let rot_order = improve::best_cyclic_rotation(&order);
    let (superstring, _) = improve::improve_or_opt(&rot_order, 3, 50);
    Solution {
        superstring,
        w: res.w_bound,
        lower_bound: res.w_max,
        raw_len: res.superstring.len(),
    }
}
