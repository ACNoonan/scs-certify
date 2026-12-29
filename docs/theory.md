# Theory notes

This file holds the statements the code relies on, each with a proof or a pointer to one.
Section numbers such as "Lemma 2.1" refer to the paper: *A Polynomial-Time 2-Approximation
for Shortest Common Superstring*, OpenAI, September 24, 2026.

Notation. `S` is the input after preprocessing (no duplicates, no string contained in
another). `V` is the set of all substrings of strings in `S`. `OPT` is the length of a
shortest common superstring. For a string `T`, `N_T(s)` is the number of occurrences of
`s` in `T`. `m(s)` is the forced occurrence count of Section 2.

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

`W_comp` is not always at least `W_max(S)`; the code uses it as a separate bound, and the
fuzzer targets it directly (`fuzz/`, "min W_comp / OPT").

## 4. Post-processing keeps the guarantee

Trim reads the order in which the required strings first occur in the output, then
re-merges that order with maximum overlaps. The result is never longer than the input
superstring. Or-Opt and Or-Opt+ accept a move only when it shortens the merged string.
So for the final output `T'`: `T' <= T <= 2W <= 2 OPT`.

## 5. Instance families and open items

### 5.1 Checked by `tests/witnesses.rs`

Each statement below is asserted by a test on small members of the family. A test is not a
proof; the proofs are being written up separately.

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

### 5.2 Not in this repository yet

- How small `W_max / OPT` and `W_comp / OPT` can get. The fuzzer's worst case is in
  `fuzz/fuzz_RESULTS.txt`; the conjectured infimum is 1/2, which would mean no approximation
  factor below 2 can be proved from the forced counts alone.
- Whether `W_max <= W_comp` always holds.
- How `W_max` compares with the Held-Karp linear-programming bound.

Nothing in the code or the committed results depends on these.
