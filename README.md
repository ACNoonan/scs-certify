# scs-2approx

A Rust implementation of the polynomial-time 2-approximation for **Shortest Common
Superstring** from OpenAI's paper [*A Polynomial-Time 2-Approximation for Shortest Common
Superstring*](https://github.com/openai/math/tree/main/preprints/A-Polynomial-Time-2-Approximation-for-Shortest-Common-Superstring-September-24-2026) (September 24, 2026), with one addition:
a **stronger lower bound on the optimum**, `W_max`, built from the paper's own counts. With it
the solver can often prove its output is a shortest superstring, including on instances where
the paper's bound `W` cannot.

Shortest Common Superstring: given strings, find the shortest string that contains each
of them. It is NP-hard. The paper gives the first algorithm guaranteed to be within a
factor 2 of the shortest. This repository implements that algorithm, tests it against an
exact solver, and measures it.

No dependencies. Stable Rust.

```
cargo test          # 11 tests, a few seconds
./reproduce.sh      # rebuilds the result files below, about 1 minute
```

## Use it

```rust
let reads: Vec<Vec<u8>> = ["GATTACA", "TACAGA", "AGATT"]
    .iter().map(|s| s.as_bytes().to_vec()).collect();

let sol = scs2approx::solve(&reads);

sol.superstring;              // contains every input string
sol.lower_bound;              // W_max: no superstring is shorter than this
sol.certified_ratio();        // |superstring| / lower_bound, an upper bound on the true ratio
sol.is_certified_optimal();   // true when the two meet
```

## What is here beyond the paper

| | Source | What it does |
|---|---|---|
| The 2-approximation | the paper | Outputs a superstring of length at most `2W`, where `W <= OPT` |
| `W_max` | this repository | A lower bound with `W <= W_max <= OPT`, from counts the algorithm already computes. Proof in [docs/theory.md](docs/theory.md) |
| Trim, Or-Opt, Or-Opt+ | standard local search | Shorten the output. They never lengthen it, so the factor 2 is kept |
| Exact solver, Greedy, fuzzer | this repository | The checks |

The paper proves its guarantee against `W`, a lower bound it builds from forced
occurrence counts of single characters. The same counts exist for every substring length,
and each length gives its own lower bound. `W_max` is the best of them. On the instances
in section 2 it is the difference between "within 7% to 35% of optimal" and "optimal".

## Results

Every number here is in a committed file that `./reproduce.sh` rebuilds byte for byte.
Timings are from one laptop (Apple M5) and will differ on yours.

### 1. The inequalities hold against the exact optimum

[exact_dp/exact_dp_RESULTS.txt](exact_dp/exact_dp_RESULTS.txt). 1,000 random instances
of 3 to 10 strings, with the true optimum from a Held-Karp solver.
`W <= W_max <= OPT <= output <= 2W` held on all 1,000.

| | mean / OPT | worst / OPT | exactly optimal |
|---|---|---|---|
| Lower bound `W` (paper) | 0.967 | | |
| Lower bound `W_max` | 0.983 | | 744 of 1,000 |
| 2-approximation, raw | 1.171 | 1.733 | 155 |
| after trim + Or-Opt | 1.001 | 1.080 | 975 |
| Greedy | 1.006 | 1.357 | 891 |

On 727 of the 1,000 the output length equals `W_max`. Those are proven optimal without
the exact solver.

![Share of instances solved optimally](figures/exact_optimal.svg)

### 2. Where Greedy exceeds 2x, this pipeline is provably optimal

[greedy_counterexample/](greedy_counterexample/). Greedy (merge the two strings with the
largest overlap, repeat) was conjectured for decades to be a 2-approximation.
Chukhin et al. ([arXiv:2609.01365](https://arxiv.org/abs/2609.01365), Theorem 4.1)
disproved that with a family of `5r` binary strings on which a valid Greedy run
approaches 2.4x as `r` grows. The program builds the family, replays the adversarial
Greedy run (asserting every merge is a true maximum overlap, and that the final length
matches the theorem's formula), and runs this pipeline on the same strings.

| (r, P) | strings | substrings | W | W_max | output | Greedy | Greedy / OPT | time |
|---|---|---|---|---|---|---|---|---|
| (2,4) | 10 | 4,959 | 150 | 202 | **202** | 333 | 1.649x | 7 ms |
| (3,6) | 15 | 15,566 | 336 | 413 | **413** | 744 | 1.801x | 38 ms |
| (4,8) | 20 | 35,527 | 596 | 698 | **698** | 1,318 | 1.888x | 269 ms |
| (5,15) | 25 | 89,199 | 1,055 | 1,202 | **1,202** | 2,355 | 1.959x | 1.2 s |
| (6,21) | 30 | 172,001 | 1,608 | 1,796 | **1,796** | 3,603 | 2.006x | 4.2 s |
| (6,40) | 30 | 328,371 | 2,178 | 2,442 | **2,442** | 4,971 | 2.036x | 24.2 s |
| (8,50) | 40 | 711,005 | 3,736 | 4,074 | **4,074** | 8,508 | 2.088x | 123.1 s |
| (8,60) | 40 | 881,355 | 4,136 | 4,514 | **4,514** | 9,468 | 2.097x | 164.2 s |
| (10,60) | 50 | 1,313,079 | 5,710 | 6,122 | **6,122** | 12,985 | 2.121x | 277.1 s |

The first six rows are the default run; `./reproduce.sh --full` adds the last three (about 10 minutes).

On every instance the output length equals `W_max`, so it is a shortest superstring.
It is also 1 to 9 characters shorter than the superstring constructed in the theorem,
which is an upper bound there, not a claimed optimum.

![Ratio to the optimum on the counterexample family](figures/greedy_family.svg)

![Bounds and outputs on one instance](figures/certificate.svg)

### 3. Shotgun reads

[dna_shotgun/dna_shotgun_RESULTS.txt](dna_shotgun/dna_shotgun_RESULTS.txt). Synthetic
genomes with tandem repeats, evenly tiled reads, 5 seeds per row. No exact solver is
possible at this size, so ratios are against `W_max` and are upper bounds on the true ratio.

| genome | reads | substrings | raw / W_max | trim + Or-Opt / W_max | Greedy / W_max |
|---|---|---|---|---|---|
| 100 | 35 | 644 | 1.1264 | 1.0350 | 1.0510 |
| 250 | 70 | 2,316 | 1.0594 | 1.0289 | 1.0717 |
| 500 | 120 | 6,580 | 1.0457 | 1.0179 | 1.0058 |
| 1,000 | 180 | 11,415 | 1.0307 | 1.0023 | 1.0023 |
| 2,000 | 320 | 24,470 | 1.0169 | 1.0086 | 1.0172 |
| 5,000 | 600 | 58,999 | 1.0080 | 1.0034 | 1.0066 |

The largest row takes 27.1 ms per instance.

![Output length over the lower bound](figures/dna_shotgun.svg)

### 4. Adversarial fuzzing

[fuzz/fuzz_RESULTS.txt](fuzz/fuzz_RESULTS.txt). Eight threads evolve small instances
toward a worse score against the exact optimum. 449,420 evaluations, no inequality violated.

| Search target | Worst found |
|---|---|
| trim + Or-Opt output / OPT | 1.429 |
| trim + Or-Opt+ output / OPT | 1.400 |
| best of (this pipeline, Greedy + Or-Opt) / OPT | 1.389 |
| `W_comp` / OPT (lower is worse) | 0.654 |

The worst instances are printed in the results file.

### 5. Against the cycle cover bound

[cycle_cover/cycle_cover_RESULTS.txt](cycle_cover/cycle_cover_RESULTS.txt). The classical
lower bound for this problem is the minimum-weight cycle cover of the prefix graph (`CC`).
`CC+` adds the smallest pairwise overlap, which is the least the closing edge of an optimal
ordering can save. On the same 1,000 instances as section 1:

| | below | equal | above |
|---|---|---|---|
| `W` against `CC` | 0 | 423 | 577 |
| `W_max` against `CC+` | 0 | 340 | 660 |

`W_max` equals the optimum on 744 instances and `CC+` on 305. `CC+` did not beat `W_max`
on any of the 1,000, but the two bounds are incomparable: on
`{0111011, 011110111, 111001}` `CC+` is 16, the optimum, and `W_max` is 15. That happens
when a string's own border (1 for `111001`) is shorter than the smallest overlap between
two different strings (2). `W = CC` on every Greedy counterexample instance, and there
`W_max` is the optimum while `CC+` stays at `W`.

## Limits

- **The local search has no guarantee of its own.** The fuzzer finds 5-string instances
  where trim + Or-Opt stops 43% above optimal. The factor 2 always holds; "near optimal"
  is an observation about these benchmarks.
- **The certificate can be loose.** `W_max` equals OPT on 744 of 1,000 small instances,
  and the fuzzer drives the bound down to 0.654 of OPT. A ratio above 1 means "not proven",
  not "not optimal".
- **Memory and time grow with the number of distinct substrings.** That is up to quadratic
  in the total input length. The largest instance here has 28,335 input characters and
  1,313,079 substrings and takes 4.6 minutes. This is a reference implementation, not an assembler.
- **Greedy reaches 2.4x only in the limit.** At the sizes tested here the adversarial
  Greedy run is 1.65x to 2.12x of optimal.
- **The exact solver stops at 18 strings.**
- The DNA instances are synthetic and error-free.

## Layout

See [STRUCTURE.md](STRUCTURE.md). One directory per claim; each holds its program and its
committed output.

## References

- OpenAI. [*A Polynomial-Time 2-Approximation for Shortest Common Superstring.*](https://github.com/openai/math/tree/main/preprints/A-Polynomial-Time-2-Approximation-for-Shortest-Common-Superstring-September-24-2026) September 24, 2026.
- Chukhin, Gajjala, Harviainen, Kulikov, Mihajlin, Shibata, Smal. *The Greedy Superstring
  Conjecture Is False.* [arXiv:2609.01365](https://arxiv.org/abs/2609.01365).

## Other implementations

This is a small reference implementation that stores every distinct substring. If you want
speed or a machine-checked artifact, look at these (descriptions from their READMEs):

- [rob-p/practical-scs-2opt](https://github.com/rob-p/practical-scs-2opt), Rust and Python:
  computes the counts on prefixes and suffixes only and reports inputs of 10^7 characters in seconds.
- [MicaelZaretsky/scs2core](https://github.com/MicaelZaretsky/scs2core), C and Python.
- [bkarak/shortest-superstring-js](https://github.com/bkarak/shortest-superstring-js), JavaScript.
- [buberlo/veriscs](https://github.com/buberlo/veriscs), an executable packaging of the Lean proof
  in [openai/math](https://github.com/openai/math).

All of them report the paper's bound `W`. What this repository adds is `W_max`, the comparison
with the cycle cover bound, and the instance families in `tests/witnesses.rs`.

`W_max` does not need the full substring table. Write `u(s)` for the number of up edges into
`s` in the paper's base graph. The level sum at length `l` equals the sum of `u(s)` over all
`s` of length at least `l`, so `W_max` is one pass over the up-edge counts that a compact
implementation already holds (`w_max_from_up_edge_counts` in `tests/witnesses.rs`).

## License

MIT.
