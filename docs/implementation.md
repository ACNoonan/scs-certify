# Implementation

What the code contains and where. [theory.md](theory.md) has the statements and proofs, and
[STRUCTURE.md](../STRUCTURE.md) has the file map.

## What is implemented

- **Forced-count lower bounds:** `W` (paper), `W_max` (exact full period rule in `O(L)`
  memory on the Generalized Suffix Automaton, plus full-trie reference), `W_comp`, and
  `W_sam` (`O(L)` fast-path bound, plus an exact `O(n + B*k)` 2-bit De Bruijn fast path
  for equal-length ACGT `k`-mers with `2 <= k <= 64`).
- **Component-Rauzy lower bound (`LB_Rauzy`):** exact `O(N alpha(n))` time and `O(N)`
  memory via SA-IS, Kasai LCP, and a downward DSU sweep, without enumerating substrings.
- **Exact Sparse Branch-and-Cut MILP and Held-Karp BnB (`--exact`):** pure-Rust bounded-variable
  Dual Simplex + fractional Dijkstra cycle separation over the sparse positive-overlap graph `E_+`
  with zero floating-point trust (every pruning bound and Farkas infeasibility proof is verified in
  exact `i128` integer arithmetic via Neumaier–Shcherbina dual certification), plus exact `i64`
  Held-Karp Lagrangian ATSP Branch-and-Bound fallback for dense graphs.
- **Biological variants (`--cyclic`, `--rc`, and `--cyclic --rc`):** circular genome/plasmid
  SCS (`W_sam_1`, `CC_cyc`, `HK_dual_cyc`, closed 2-bit De Bruijn Euler tour, exact wrap
  verifier), double-stranded DNA reverse-complement SCS (`W_sam_RC`, `AP_RC`, depot-free
  `2n x 2n` `HK_dual_RC`, strand-disjoint component collapse, exact `W + '#' + rc(W)` verifier),
  and combined circular double-stranded DNA SCS (`--cyclic --rc`: `W_sam_RC_cyc`, `AP_cyc_RC`,
  exact `i128`-certified Circular DNA-RC Sparse MILP, exact wrap-around RC verifier).
- **Streaming 2-bit `k`-mer ingestion & FMSI masks (`--kmers <k>`, `--out-masked`):** streams
  FASTA/FASTQ bases directly into 2-bit `u64`/`u128` De Bruijn and bidirected simplitig tables
  with zero per-`k`-mer heap allocation, emitting verified `min-one` / `max-one` case-masked FASTA
  (zero GLPK dependency).
- **Substring complexity (`--delta`):** exact `O(L)` SAM spectrum `|V_m|`, `delta_sup = max_m |V_m|`,
  exact reduced rational Kempa–Prezza `delta_KP = max_m (|V_m| / m)`, and `LB_V` for both the
  input set and the certified superstring.
- **Heuristics:** 2-approximation + trim + `O(n)` cyclic rotation + Or-Opt/Or-Opt+,
  `O(L)` Aho-Corasick Greedy, Or-3opt over sparse candidate lists at any input size, and `M_0`
  Multi-Cut cycle opening.
- **Verification:** `O(L + |T|)` Aho-Corasick check that every output contains every input
  string, plus exact `u128` rational gap reporting.

## Components

| Component | Module | Role |
|---|---|---|
| 2-approximation (`<= 2W`) | `src/solver.rs` | Full-trie implementation of the paper's algorithm |
| `W_max`, `W_comp` | `src/counts.rs` | Per-length and per-component forced-count lower bounds ([docs/theory.md](theory.md)) |
| `W_sam`, `O(L)` `W_max`, `euler_sam`, `--delta` | `src/sam.rs` | `O(L)` Generalized Suffix Automaton bounds (`W_sam`, `W_sam_RC`, `W_sam_RC_cyc`, exact period-rule `W_max`), `O(L)` 2-cut cycle splicing, and exact `O(L)` substring-complexity spectrum (`delta_sup`, exact rational Kempa–Prezza `delta_KP`) |
| Streaming 2-bit De Bruijn `k`-mer fast path | `src/kmer.rs` | Direct streaming 2-bit (`u64`/`u128`) FASTA/FASTQ ingestion, exact `O(n + B*k)` `DBG(S) U G_c` Euler solver with zero-cost closed-cycle splicing, exact `W_sam`, and rolling 2-bit containment check (`2 <= k <= 64`) |
| Streaming 2-bit Bidirected `k`-mer RC & FMSI mask | `src/kmer_rc.rs` | Direct streaming 2-bit Bidirected simplitigs + bucketed `BiGreedy` + bidirected local search (`M <= 250`), exact 2-bit `W_sam_RC` / `W_sam_RC_cyc`, rolling 2-bit RC verifier, and streaming FMSI `min-one`/`max-one` case-masked FASTA (`--out-masked`, `2 <= k <= 63`) |
| `LB_Rauzy` & `O(N + nnz)` APSP | `src/rauzy.rs` | Exact `O(N alpha(n))` Component-Rauzy bound via SA-IS + LCP + DSU |
| `O(L)` preprocess, Greedy, verify | `src/linear.rs` | Aho-Corasick substring removal, linear Greedy, and `O(L + \|T\|)` verifier |
| `M_0` Multi-Cut & `AP_open` | `src/multicut.rs` | Iterated 2-cut cycle patching + `T_pair`/`T_3chain` opening + dual-verified `AP_open` |
| Exact Sparse Branch-and-Cut MILP | `src/milp.rs` | Pure-Rust bounded-variable Dual Simplex + Dijkstra fractional cycle separation + exact `i128` Neumaier–Shcherbina dual & Farkas verification for Open, Cyclic, DNA-RC, and Circular DNA-RC (`--exact`) |
| Held-Karp Lagrangian BnB | `src/bnb.rs` | Pure-Rust exact `i64` Held-Karp subtour dual + reduced-cost fixing + Carpaneto–Toth BnB fallback |
| Cyclic, DNA-RC & Circular DNA-RC | `src/variants.rs` | Circular genome (`--cyclic`), double-stranded DNA (`--rc`), and combined circular double-stranded DNA (`--cyclic --rc`) bounds, heuristics, exact solvers, and linear-time verifiers |
| Trim, cyclic cut, Or-Opt, Or-Opt+ | `src/improve.rs` | Monotone post-processing (preserves the factor-2 bound) |
| Sparse Or-3opt | `src/sparse3opt.rs` | Local search at any input size, over each string's 16 largest-overlap successors |
| Held-Karp exact DP (`n <= 18`) | `src/exact.rs` | Independent exact reference for small-instance verification |
