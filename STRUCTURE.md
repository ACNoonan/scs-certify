# STRUCTURE

**Kind: artifact.** Everything here runs for a stranger from a clean checkout:
`cargo test`, then `./reproduce.sh`.

The repository is organised by claim. Each claim directory holds the program that
tests the claim and the output it produced, committed.

```
src/                      the library (no dependencies)
  strings.rs                preprocessing, overlaps, periodic-text helpers
  vocab.rs                  the substring trie V
  counts.rs                 forced counts m(s); the bounds W, W_max, W_comp
  solver.rs                 the paper's algorithm, Sections 2.3 to 7
  improve.rs                trim, Or-Opt, Or-Opt+
  greedy.rs                 Greedy, and the adversarial tie-breaking of Theorem 4.1
  exact.rs                  Held-Karp exact solver, n <= 18
  instances.rs              instance generators and the fuzzer's mutation
  rng.rs                    deterministic xorshift64*
  lib.rs                    solve(): the whole pipeline plus its certificate

exact_dp/                 claim: every inequality holds against the exact optimum
greedy_counterexample/    claim: Greedy exceeds 2x where this pipeline is provably optimal
dna_shotgun/              claim: within about 1% of the lower bound on shotgun reads
fuzz/                     claim: adversarial search finds no violation
cycle_cover/              claim: W >= cycle cover; W_max usually beats cycle cover + min overlap, not always
  <claim>.rs                the program
  <claim>_RESULTS.txt       its output, deterministic, committed
  <claim>_TIMINGS.txt       wall-clock times from one machine, committed, expected to differ

tests/invariants.rs       cargo test
tests/witnesses.rs        instance families with closed forms (tightness, local-search trap)
figures/                  figures.rs draws the SVGs here from the RESULTS files
docs/theory.md            statements and proofs the code relies on
reproduce.sh              rebuilds every RESULTS file
```

Root (closed set): `README.md`, `STRUCTURE.md`, `LICENSE`, `Cargo.toml`, `Cargo.lock`,
`reproduce.sh`, `.gitignore`.

Rules:

- A number in `README.md` or `docs/` comes from a committed `*_RESULTS.txt`.
- A new claim gets its own directory with a program and a committed result.
- Results go to stdout and must be deterministic. Timings go to stderr.
