# Theory notes

This file holds the statements the code relies on, each with a proof or a pointer to one.
Section numbers such as "Lemma 2.1" refer to the paper: *A Polynomial-Time 2-Approximation
for Shortest Common Superstring*, OpenAI, September 24, 2026.

Notation. `S` is the input after preprocessing (no duplicates, no string contained in
another), except where noted. `V` is the set of all substrings of strings in `S`, and
`V_m` is the set of distinct substrings of length `m` (`V_0 = {""}`). `L = sum |s_i|` is
total input length and `L_max = max |s_i|`. `OPT` is the length of a shortest common
superstring. For a string `T`, `N_T(s)` is the number of occurrences of `s` in `T`. `m(s)`
is the forced occurrence count of Section 2.

## 1. What the paper gives us

- **Lemma 2.1.** For every common superstring `T` and every `s` in `V`, `m(s) <= N_T(s)`.
- **W.** Summing over single characters, `W = sum over c of m(c) <= |T|`, so `W <= OPT`.
- **Main theorem.** The algorithm outputs a superstring of length at most `2W <= 2 OPT`.

## 2. W_max: a stronger bound from the same counts

**Definition.** `W_max = max over l >= 1 of (l - 1) + sum over s in V with |s| = l of m(s)`.

**Claim.** `W <= W_max <= OPT`.

**Proof.** Take `l = 1` to get `W <= W_max`. For the upper bound, let `T` be any common
superstring and fix a length `l <= |T|`. `T` has exactly `|T| - l + 1` windows of length
`l`. Each window is an occurrence of exactly one string of length `l`, so

    sum over |s| = l of N_T(s)  <=  |T| - l + 1.

(Strings outside `V` only make the left side smaller when dropped.) By Lemma 2.1,
`m(s) <= N_T(s)` for every `s` in `V`. Therefore

    |T|  >=  (l - 1) + sum over |s| = l of m(s).

This holds for every `l`, so it holds for the maximum, and for `T` a shortest superstring. ∎

The paper's `W` is the `l = 1` term. On the 1,000 instances of `exact_dp/`, `W_max` is
strictly larger than `W` on 216 and equals `OPT` on 744.

**Consequence: a per-instance certificate.** The solver returns `W_max` with every
output. If the output length equals `W_max`, the output is a shortest superstring, and
the pair (superstring, counts) proves it without an exact solver. Otherwise
`output / W_max` bounds the true ratio from above.

**Cost.** None beyond the paper's algorithm: the counts `m(s)` are already computed for
every `s` in `V`.

## 3. W_comp: summing over components

Call two strings of `S` linked when one has a non-empty overlap with the other, in either
direction. Let `C_1, ..., C_k` be the connected components.

**Claim.** `OPT(S) = sum over i of OPT(C_i)`, so `W_comp = sum over i of W_max(C_i) <= OPT`.

**Proof.** For a substring-free set, a shortest superstring is an order of the strings
merged with maximum overlaps, and its length is the total length minus the overlaps of
adjacent pairs. Adjacent pairs from different components overlap by zero. Within one
component, the adjacent pairs of any order form a set of paths, whose total overlap is
at most that of the component's best order. Concatenating the best order of each
component achieves the sum. ∎

Whether `W_max <= W_comp` always holds is listed as an open item in Section 9.2; the code
computes `W_comp` as a separate bound, and the fuzzer targets `W_comp / OPT` directly
(`fuzz/`, "min W_comp / OPT").

## 4. Post-processing keeps the guarantee

Trim reads the order in which the required strings first occur in the output, then
re-merges that order with maximum overlaps. The result is never longer than the input
superstring. Cyclic rotation (`best_cyclic_rotation`), Or-Opt and Or-Opt+ accept a move
only when it shortens the merged string. So for the final output `T'`:
`T' <= T <= 2W <= 2 OPT`.

## 5. W_sam: linear-memory forced counts on a Generalized Suffix Automaton (`src/sam.rs`)

Building the full substring trie `V` takes up to `O(sum |s_i|^2)` memory. A trie-BFS
Generalized Suffix Automaton (SAM) over `S` has at most `2L` states (`L = sum |s_i|`).
Each state `v` represents an equivalence class of substrings of lengths in
`[len(link(v)) + 1, len(v)]` that share the same right-extension transitions.

Define `m_sam(v)` in decreasing order of `len(v)` by

    m_sam(v) = max( is_req(v), sum_{link(p) = v} m_sam(p), sum_a m_sam(next(v, a)) ),

where `is_req(v) = 1` if state `v` contains a string of `S` and `0` otherwise.

**Claim.** For a substring-free set `S`, every common superstring `T` of `S`, every
non-root state `v`, and every substring `w` in state `v`, `m_sam(v) <= m(w) <= N_T(w)`.
Consequently,

    W_sam = max_{1 <= l <= L_max} ( (l - 1) + sum_{v : l in [min_len(v), len(v)]} m_sam(v) )
          <= W_max <= OPT.

**Proof.** Let `u` be the longest string in state `v` (`|u| = len(v)`). We first prove
`m_sam(v) <= m(u)` by induction in decreasing order of `len(v)`:
- If `is_req(v) = 1`, state `v` contains a string `s` of `S`. Every string in `v` is a
  suffix of `u` (which is itself a substring of some string in `S`); because `S` is
  substring-free, no proper suffix of `u` can lie in `S`, so `s = u` and `m(u) >= 1`.
- For each right-extension transition `next(v, a)`, the string `u a` lies in `next(v, a)`
  with `len(next(v, a)) >= len(v) + 1 > len(v)`. By induction `m_sam(next(v, a)) <= m(u a)`,
  so `sum_a m_sam(next(v, a)) <= sum_a m(u a) <= m(u)`.
- For each child state `p` with `link(p) = v`, every string in `p` has longest proper
  suffix in `v` equal to `u`, so `p` contains a unique left-extension `c_p u` of length
  `len(v) + 1` with pairwise distinct characters `c_p` across distinct children `p`.
  Since `len(p) >= len(v) + 1 > len(v)`, induction gives `m_sam(p) <= m(c_p u)`, so
  `sum_{link(p) = v} m_sam(p) <= sum_c m(c u) <= m(u)`.
Hence `m_sam(v) <= m(u)`. For any shorter substring `w` in `v`, `w` is a suffix of `u`;
since `m(x) >= sum_c m(c x)` at every step from `w` up to `u`, we have
`m_sam(v) <= m(u) <= m(w) <= N_T(w)`. Summing `m_sam(v)` across all lengths in
`[len(link(v)) + 1, len(v)]` via a difference array takes `O(L)` time and memory and
yields `W_sam <= W_max <= OPT`. ∎

Because a SAM merges all substrings in a state `v` under one count `m_sam(v)`, `W_sam` can
be strictly smaller than `W_max` on short random strings (`435/1,000` exact matches in
`certify/certify_bench_RESULTS.txt`). On the `~10^6`-byte scaling inputs in
`certify/certify_bench_TIMINGS.txt` (up to `180.5M` distinct substrings), `W_sam` takes
`122.6–414.2 ms` (`365.6–845.4 ms` for the full compact pipeline).

## 6. LB_Rauzy: Component-Rauzy lower bound in O(N alpha(n)) (`src/rauzy.rs`)

For `1 <= j <= L_max`, let `G_j^0(S) = (V_{j-1}, E_j)` be the undirected multigraph on
`V_{j-1}` with one edge `{e[0..j-1], e[1..j]}` for each `e in V_j`, and let `cc_j` be the
number of connected components of `G_j^0(S)` (`cc_1 = 1`). Define

    LB_Rauzy(S) = max_{1 <= m <= L_max} ( |V_m| + (m - 1) + sum_{j=1}^m (cc_j - 1) ).

**Claim 6.1 (`LB_Rauzy(S) <= OPT(S)`).** For every finite non-empty set `S` of non-empty
strings and every common superstring `T` of `S`, `LB_Rauzy(S) <= |T|`.

**Proof.** Fix `1 <= m <= L_max`. For `1 <= j <= m`, let
`f_T(j) = |{ 0 <= t <= |T| - j : T[t..t+j] in V_j }|`.
Then `f_T(1) <= |T|` and `f_T(m) >= |V_m|` (every `w in V_m` occurs at least once in `T`).
For each `2 <= j <= m`, every `t` counted in `f_T(j)` has its prefix `T[t..t+j-1] in V_{j-1}`,
so it is also counted in `f_T(j - 1)`. Let `K_1, ..., K_{cc_j}` be the connected components
of `G_j^0(S)`. Each `K_r` is visited in `T`; let `t_r` be the largest index `t <= |T| - j + 1`
with `T[t..t+j-1] in K_r`. Because the components are disjoint, `t_1, ..., t_{cc_j}` are
pairwise distinct, every `t_r` is counted in `f_T(j - 1)`, and no `t_r` is counted in
`f_T(j)` (either `t_r + j > |T|` or `T[t_r..t_r+j] not in V_j`, else `T[t_r+1..t_r+j]`
would lie in `K_r`, contradicting maximality of `t_r`). Thus `f_T(j - 1) - f_T(j) >= cc_j`.
Summing `j = 2..m` gives

    |T| >= f_T(1) = f_T(m) + sum_{j=2}^m (f_T(j - 1) - f_T(j))
        >= |V_m| + sum_{j=2}^m cc_j = |V_m| + (m - 1) + sum_{j=1}^m (cc_j - 1).  ∎

**Claim 6.2 (String-Connectivity Equivalence).** For `2 <= j <= L_max`, let
`S_{>= j-1} = { i : |s_i| >= j - 1 }` and let `H_{j-1}(S)` be the graph on `S_{>= j-1}`
where `{i, i'}` is an edge iff `s_i` and `s_{i'}` share a length-`(j - 1)` substring. Then
`cc(G_j^0(S)) = cc(H_{j-1}(S))`.

**Proof.** Form the bipartite incidence graph `B_{j-1} = (V_{j-1} + S_{>= j-1}, F)` with
`{w, i} in F` iff `w` is a length-`(j - 1)` substring of `s_i`. Neither side has isolated
vertices. Distance-2 adjacency on `S_{>= j-1}` in `B_{j-1}` is identical to `H_{j-1}(S)`,
giving `cc(B_{j-1}) = cc(H_{j-1}(S))`. On `V_{j-1}`, every edge `e in V_j` occurs in some
`s_i` (`|s_i| >= j`), giving a path `e[0..j-1] - i - e[1..j]` in `B_{j-1}`; conversely, any
two `u, v in V_{j-1}` occurring in the same `s_i` at positions `a <= b` are joined in
`G_j^0(S)` by the walk of consecutive length-`j` windows `s_i[t..t+j]` (`a <= t < b`).
Hence `cc(G_j^0(S)) = cc(B_{j-1}) = cc(H_{j-1}(S))`. ∎

**Linear-time computation.** Concatenate `T_cat = s_1 sep_1 ... s_n sep_n 0` with pairwise
distinct 1-based sentinels `sep_i = i` (strictly larger than `0` and strictly smaller than
all real bytes; because the sentinels are pairwise distinct, no common prefix of two
distinct suffixes can cross a sentinel). Build its suffix array `SA` (SA-IS) and `LCP`
array (Kasai) in `O(N)` time (`N = |T_cat|`):
- Each non-sentinel suffix `SA[r]` contributes one distinct substring for each length in
  `(LCP[r], rem[SA[r]]]`, giving all `|V_m|` in `O(N)` via a difference array.
- Suffixes sharing a length-`k` prefix form a contiguous SA interval with internal
  `LCP >= k`, so adjacent SA pairs `(owner[SA[r-1]], owner[SA[r]])` with `LCP[r] >= k`
  span the exact connected components of `H_k(S)`. Sweeping `k` downward from `L_max` to `1`
  with a Disjoint Set Union gives every `cc_{k+1}` in `O(N alpha(n))` time and `O(N)` memory.

On `DualStair(M)` (`certify/certify_bench_RESULTS.txt`, Section 2), `LB_Rauzy = 6M = OPT`
while `W_max = W_comp = AP_open = 4M + 2`.

## 7. AP_open and exact ATSP Branch-and-Bound (`src/multicut.rs`, `src/bnb.rs`)

For substring-free `S = {s_0, ..., s_{n-1}}`, introduce a dummy depot node `0` with
`cost(i, j) = |s_{i-1}| - ov(s_{i-1}, s_{j-1})` (`i != j`), `cost(i, i) = INF`,
`cost(i, 0) = |s_{i-1}|`, `cost(0, j) = 0`, `cost(0, 0) = INF`. Every ordering
`(p_0, ..., p_{n-1})` of `S` defines a Hamiltonian cycle `0 -> p_0 -> ... -> p_{n-1} -> 0`
of cost equal to its merged superstring length, so minimum-cost assignment on this
`(n + 1) x (n + 1)` matrix yields a lower bound `AP_open <= OPT`. Both `multicut.rs` and
`bnb.rs` check exact integer dual feasibility `u[i] + v[j] <= cost[i][j]` and
`sum(u) + sum(v) == primal_val` unconditionally at runtime (including release builds).

`solve_exact_bnb` (`src/bnb.rs`) preprocesses raw inputs to a substring-free set, verifies
any caller-supplied `initial_witness` superstring in `O(L + |T|)` time before trusting its
length, and runs Carpaneto–Toth ATSP Branch-and-Bound, branching on the smallest non-depot
subtour with `O(n^2)` incremental Hungarian updates. Every root and child node's lower
bound is unconditionally dual-verified, so when the queue empties within the node/time
budget, `best_len == OPT` is exact.

## 8. M_0 Multi-Cut heuristic (`src/multicut.rs`)

`solve_m0_multicut` solves the depot-free minimum-cost cycle cover `M_0`, merges cycles via
iterated 2-cut cycle patching (Karp–Steele) plus `T_pair`/`T_3chain` cycle-chain opening,
and optionally runs sparse `Or-Opt(1..4)` and orientation-preserving 3-opt. It has no
standalone worst-case approximation guarantee of its own; when `scs-certify` runs in full
mode, it takes the shortest output across `2-approx + trim + rot + Or-Opt`, `Greedy + Or-Opt`,
and `M_0` Multi-Cut, keeping the factor-2 guarantee while recovering exact `OPT` directly
on the `3/2` local-search trap (`k = 3..8`) and `U5(r)` (`r = 10, 20, 50`).

## 9. Instance families and open items

### 9.1 Checked by `tests/witnesses.rs`, `tests/invariants.rs`, and `certify/certify_bench.rs`

Each statement below is checked computationally on the listed sizes, not proved here.

- **Exact optimum on the Greedy counterexample family.** For the instance `S(r, P)` of
  arXiv:2609.01365, Theorem 4.1: `W = 5Pr + 27r^2 + r` and
  `OPT = W_max = 5Pr + 27r^2 + 4P + 18r + 2`. That is `r - 1` below the superstring length
  `5Pr + 27r^2 + 4P + 19r + 1` the paper uses as an upper bound. The test covers five small
  instances, and all nine rows of `greedy_counterexample_full_RESULTS.txt`, up to
  `(r, P) = (10, 60)`, match the same formula.
- **The factor 2 is tight for the raw algorithm.** On `{0 1 0^k, 1 0^(k+1)}` the 2-approximation
  and trim both return `2k + 3` characters and the optimum is `k + 3`. Or-Opt repairs it.
  Tested for `k` from 2 to 64.
- **A local-search trap approaching 3/2.** On the six binary strings
  `0 1^k 0`, `1 0 1^(k-1) 0`, `1^(k-1) 0 1^(2k)`, `1^k 0 1^(2k-1)`, `1^(2k-2) 0 1^(k-1)`,
  `1^(2k-1) 0 1^(k-2)`, the optimum equals `W_max = 4k + 3`, and Or-Opt and Or-Opt+ both stop
  at `6k + 2`, starting from the 2-approximation or from Greedy. Tested for `k` from 3 to 8.
  `M_0` Multi-Cut recovers `4k + 3` directly (`certify/certify_bench_RESULTS.txt`, Section 3a).
- **Multi-scale periodic staircase `DualStair(M)`.** `LB_Rauzy = 6M = OPT` while
  `W_max = W_comp = AP_open = 4M + 2`. `W_max` and `LB_Rauzy` are asserted for `M in {5, 8}`
  in `tests/invariants.rs`, and all four bounds (`W_max`, `W_comp`, `AP_open`, `LB_Rauzy`)
  are asserted for `M in {5, 8, 12, 15}` in `certify/certify_bench.rs` (exact `OPT` via
  Held-Karp at `M = 5`, and certified directly by `LB_Rauzy == |M_0 Multi-Cut|` on all four).

### 9.2 Not in this repository yet

- How small `W_max / OPT` and `W_comp / OPT` can get. The fuzzer's worst case is in
  `fuzz/fuzz_RESULTS.txt`; the conjectured infimum is 1/2, which would mean no approximation
  factor below 2 can be proved from the forced counts alone.
- Whether `W_max <= W_comp` always holds.
- How `W_max` and `LB_Rauzy` compare with the Held-Karp linear-programming bound.

Nothing in the code or the committed results depends on these.
