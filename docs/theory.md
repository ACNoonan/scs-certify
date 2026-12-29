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

## 5. Open items

These are being written up separately and will land here:

- the gap between `W_max` and `OPT`: how small `W_max / OPT` can get, and whether 1/2 is a barrier
  for any bound built from the forced counts (the fuzzer's worst case so far is in
  `fuzz/fuzz_RESULTS.txt`);
- tightness of the factor 2 for the raw algorithm;
- stronger bounds, and instance families that trap the local search.

Nothing in the code or the committed results depends on these.
