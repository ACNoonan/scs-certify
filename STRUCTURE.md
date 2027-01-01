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
  sam.rs                    linear-memory O(L) SAM bounds (W_sam, W_max, W_sam_RC, W_sam_RC_cyc) and --delta spectrum
  kmer.rs                   streaming 2-bit De Bruijn k-mer fast path, W_sam, and rolling 2-bit verifier
  kmer_rc.rs                streaming 2-bit Bidirected k-mer RC, BiGreedy, W_sam_RC, and FMSI masked FASTA
  linear.rs                 O(L) Aho-Corasick preprocessing, linear Greedy, and O(L + |T|) verifier
  rauzy.rs                  O(N alpha(n)) exact LB_Rauzy via SA-IS + LCP + DSU, and O(N + nnz) APSP
  multicut.rs               M_0 Multi-Cut cycle opening + dual-verified AP_open lower bound
  pack.rs                   O(L) zero-copy (offset, len) string-table packer & Rust/C/TS/JSON codegen (--pack)
  milp.rs                   pure-Rust exact i128-dual-certified Sparse Branch-and-Cut MILP (Open, Cyclic, RC, Cyclic-RC)
  bnb.rs                    pure-Rust exact integer Carpaneto-Toth ATSP Branch-and-Bound
  variants.rs               certified Cyclic (--cyclic), DNA-RC (--rc), and Circular DNA-RC (--cyclic --rc) pipelines
  solver.rs                 the paper's algorithm, Sections 2.3 to 7
  improve.rs                trim, O(n) cyclic rotation, Or-Opt, Or-Opt+
  sparse3opt.rs             Or-3opt over candidate lists, for orders of any size
  greedy.rs                 Greedy, fast O(n^2) Greedy, and Theorem 4.1 adversarial tie-breaking
  exact.rs                  Held-Karp exact solver, n <= 18
  instances.rs              instance generators and the fuzzer's mutation
  rng.rs                    deterministic xorshift64*
  lib.rs                    solve(): the 2-approx pipeline plus its certificate

exact_dp/                 claim: every inequality holds against the exact optimum
greedy_counterexample/    claim: Greedy exceeds 2x where this pipeline is provably optimal
dna_shotgun/              claim: within 0.2% to 3.5% of W_max on synthetic shotgun reads
fuzz/                     claim: adversarial search finds no violation
cycle_cover/              claim: W >= cycle cover; W_max usually beats cycle cover + min overlap, not always
certify/                  CLI binary (scs-certify) and certify_bench claim
  scs_certify.rs            CLI solver with exact rational certificates, compact mode, and --exact BnB
  certify_bench.rs          claim: W_sam, LB_Rauzy, M_0 Multi-Cut, and exact BnB scaling and separation
  certify_bench_RESULTS.txt deterministic output, committed
  certify_bench_TIMINGS.txt wall-clock times from one machine, committed, expected to differ
h2h_lazy_scs/             claim: output no longer than lazy-scs on 15 datasets
  bench.py                  runs both tools and checks every output; needs the lazy-scs binary and
                            RefSeq files, so reproduce.sh does not run it
h2h_lkh/                  claim: matches or beats LKH-3 on length, far faster on unmerged real data
  bench.py, lkh_io.rs       rules and runner; conversion to and from LKH's format (rustc -O lkh_io.rs)
h2h_scs2/                 claim: never longer than practical-scs-2opt on its inputs, ours, and fresh ones
  make_heldout.py           writes the held-out inputs
h2h_concorde/             claim: --exact answers match Concorde's proven optimum on 12 instances

<other claims>/           same layout: <claim>.rs, <claim>_RESULTS.txt, <claim>_TIMINGS.txt

tests/invariants.rs       cargo test (all bounds, solvers, verifiers, and negative controls)
tests/witnesses.rs        instance families with closed forms (tightness, local-search trap)
figures/                  figures.rs draws the SVGs here from the RESULTS files
docs/theory.md            statements and proofs the code relies on
docs/results.md           every benchmark table, one section per claim (README has the summary)
docs/implementation.md    the bounds, solvers and modules, in detail
.github/social-preview.png   the 1280x640 image for GitHub's social preview setting
reproduce.sh              rebuilds every RESULTS file and runs scs-certify --self-test
```

Root (closed set): `README.md`, `STRUCTURE.md`, `LICENSE`, `Cargo.toml`, `Cargo.lock`,
`reproduce.sh`, `.gitignore`.

Rules:

- A number in `README.md` or `docs/` comes from a committed `*_RESULTS.txt`.
- A new claim gets its own directory with a program and a committed result.
- Results go to stdout and must be deterministic. Timings go to stderr.
