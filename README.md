# scs-certify

Give it a pile of strings. It finds a short string that contains all of them, and tells you
how far that answer can be from the shortest one possible. Often the answer is zero.

```bash
brew install ACNoonan/tap/scs-certify   # or: cargo install scs-certify
printf "GATTACA\nTACAGA\nAGATT\n" | scs-certify
```

```
AGATTACAGA
status:       CERTIFIED OPTIMAL (0% gap)
length:       10
lower_bound:  10
```

(Summary shortened.) The problem is called Shortest Common Superstring, and it is NP-hard.
For each input, `scs-certify` computes a lower bound that no superstring can beat. When its
answer meets that bound, the answer is proven shortest. When it doesn't, you get the
remaining gap.

On reads covering the whole 4.64 Mb *E. coli* genome (309,443 reads, 46.4 million
characters), its answer is within 4 characters of the shortest possible. That run took
47 seconds and 5.3 GB of memory ([section 13](#13-against-practical-scs-2opt)). The released v0.6.0
gets within 53.

On 12 smaller inputs, the exact solver Concorde independently confirmed that the `--exact` answer
is the shortest possible ([section 14](#14-against-concorde)).

It is a Rust library and command line tool with no dependencies. It works on any text and has
extra modes for DNA: k-mers, circular genomes and reverse complements. It is not a genome
assembler, because it assumes the reads contain no errors.

```bash
scs-certify genome.fa --kmers 31 --acgt --out-fasta superstring.fa
scs-certify --self-test
```

It builds on OpenAI's
[*A Polynomial-Time 2-Approximation for Shortest Common Superstring*](https://github.com/openai/math/tree/main/preprints/A-Polynomial-Time-2-Approximation-for-Shortest-Common-Superstring-September-24-2026)
(September 24, 2026). The paper's guarantee of at most twice the optimum holds here only on
smaller inputs, where the full algorithm runs. Above that size you rely on the per-input
bound; see [Limits](#limits).

From a local clone:

```bash
cargo test                                         # 33 tests (invariants, witnesses, unit, doc-test)
cargo run --release --bin scs-certify -- --self-test
./reproduce.sh                                     # rebuilds all *_RESULTS.txt files
```

## Use it

### Library (package `scs-certify`, library `scs2approx`)

```rust
let reads: Vec<Vec<u8>> = ["GATTACA", "TACAGA", "AGATT"]
    .iter().map(|s| s.as_bytes().to_vec()).collect();

let sol = scs2approx::solve(&reads);

sol.superstring;              // contains every input string
sol.lower_bound;              // W_max: no superstring is shorter than this
sol.certified_ratio();        // |superstring| / lower_bound, an upper bound on the true ratio
sol.is_certified_optimal();   // true when the two meet
```

`scs2approx::solve` runs the full-trie 2-approximation followed by trim, `O(n)` cyclic
rotation, and `Or-Opt(1..3)`, returning `W_max`. It does not auto-switch to compact mode or
invoke `LB_Rauzy`, `M_0` Multi-Cut, or exact BnB; those are orchestrated in `scs-certify`
or called directly through `scs2approx::sam`, `scs2approx::rauzy`, `scs2approx::linear`,
`scs2approx::multicut`, `scs2approx::pack`, and `scs2approx::bnb`.

### CLI (`scs-certify`)

```bash
# Line-delimited strings on stdin (writes JSON certificate to stdout)
printf "GATTACA\nTACAGA\nAGATT\n" | cargo run --release --bin scs-certify -- --json

# Write superstring to a file (summary stays on stderr)
cargo run --release --bin scs-certify -- --compact reads.fa --fasta --out superstring.txt

# Extract unique ACGT 31-mers from a FASTA/FASTQ genome and write a wrapped FASTA superstring
cargo run --release --bin scs-certify -- --fasta --kmers 31 --acgt genome.fa --out-fasta superstring.fa

# Enable pure-Rust exact i128-certified Sparse MILP / Held-Karp BnB when a gap remains
cargo run --release --bin scs-certify -- --exact input.txt --json

# Circular genome / plasmid SCS (wrap-around containment verified)
cargo run --release --bin scs-certify -- --cyclic --fasta --kmers 31 --acgt plasmid.fa --json

# Double-stranded DNA SCS with reverse complements (exact Sparse MILP optional via --exact)
cargo run --release --bin scs-certify -- --rc --exact reads.fa --json

# Combined circular + double-stranded DNA SCS (bacterial/plasmid genomes, exact MILP via --exact)
cargo run --release --bin scs-certify -- --cyclic --rc --exact reads.fa --json

# FMSI-compatible canonical k-mer masked superstring (streaming 2-bit, min-one or max-one, zero GLPK)
cargo run --release --bin scs-certify -- --rc --fasta --kmers 31 --acgt genome.fa --out-masked masked.fa --mask-mode min

# Exact O(L) SAM substring-complexity spectrum (delta_sup and exact rational Kempa-Prezza delta_KP)
cargo run --release --bin scs-certify -- --delta --json input.txt

# Zero-copy (offset, len) string-table packer & codegen (Rust no_std, C, TypeScript, or JSON)
cargo run --release --bin scs-certify -- --pack rust --prefix VOCAB --out vocab_packed.rs input.txt
```

(`reads.fa`, `genome.fa`, `plasmid.fa`, and `input.txt` above are example paths to your own UTF-8 input files.)
Without `--json`, `scs-certify` writes the superstring to stdout (or to `<file>` with
`-o` / `--out <file>`, `--out-fasta <file>`, or `--out-masked <file>`) and the certificate summary to stderr.
File inputs automatically detect `.fa`/`.fna`/`.fasta` as FASTA and `.fq`/`.fastq` as
FASTQ unless overridden; stdin defaults to line-delimited strings.
Flags: `--compact`, `--cyclic`, `--rc` (combinable as `--cyclic --rc` for circular double-stranded
DNA), `--exact` (pure-Rust exact Sparse MILP for `|E_+| <= 600` plus Held-Karp BnB fallback for
`n_req <= 400`, or `n_req <= 200` for `--rc`), `--delta`,
`--pack rust|c|ts|json` (with `--prefix <NAME>`, emits zero-relocation `POOL` + parallel `u32` offsets / `u16` lengths with built-in round-trip check),
`--fasta`, `--fastq` (standard 4-line FASTQ; pipe gzipped files with `gunzip -c reads.fq.gz | scs-certify --fastq`),
`--kmers <k>`, `--acgt`, `--json`, `-o` / `--out <file>`, `--out-fasta <file>`,
`--out-masked <file>`, `--mask-mode min|max`, `--no-greedy`, `--no-multicut`, `--self-test`, `--help`.
`scs-certify` checks containment of every raw input string before printing a result and
reports exact rational ratio (`len / lb`) and gap (`(len - lb) / lb`) in `u128` arithmetic.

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
| `W_max`, `W_comp` | `src/counts.rs` | Per-length and per-component forced-count lower bounds ([docs/theory.md](docs/theory.md)) |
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

## Results

Deterministic counts, lengths, and ratios below come from committed `*_RESULTS.txt` files
that `./reproduce.sh` rebuilds byte for byte (`--full` adds rows 7–9 of section 2).
Timings come from committed `*_TIMINGS.txt` files on one laptop (Apple M5) and will differ
on yours.

### 1. The inequalities hold against the exact optimum

[exact_dp/exact_dp_RESULTS.txt](exact_dp/exact_dp_RESULTS.txt). 1,000 random instances
of 3 to 10 strings, with the true optimum from a Held-Karp solver.
`W <= W_max <= OPT <= output <= 2W` held on all 1,000. Sections 1–4 benchmark the
original `trim + Or-Opt` pipeline (without the `O(n)` cyclic rotation added in
`scs2approx::solve()` and section 6).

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
The `time` column above comes from `greedy_counterexample/greedy_counterexample_full_TIMINGS.txt`.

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

The largest row takes 56.2 ms per instance (`dna_shotgun/dna_shotgun_TIMINGS.txt`).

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
two different strings (2). `W = CC` on all five tested Greedy counterexample instances
(`(2,4)` through `(6,21)`), and there `W_max` is the optimum while `CC+` stays at `W`.

### 6. Certify pipeline: `W_sam`, `LB_Rauzy`, `M_0` Multi-Cut, and exact BnB

[certify/certify_bench_RESULTS.txt](certify/certify_bench_RESULTS.txt) and
[certify/certify_bench_TIMINGS.txt](certify/certify_bench_TIMINGS.txt).

**1,000 random instances (`n = 3..10`, same seed as section 1):**
All six lower bounds (`W`, `W_max`, `W_comp`, `W_sam`, `LB_Rauzy`, `AP_open`) hold
`<= OPT` on `1,000 / 1,000`. Note: adding cyclic rotation before `Or-Opt` changes
`2-approx` exact-OPT hits on this random set from `975` (section 1) to `969`, while the
`744` certified-optimal count via `W_max` reflects taking the best of all three heuristics
(which hits `OPT` on all `1,000`).

| Metric | Count (of 1,000) |
|---|---:|
| `W_sam == W_max` | 435 |
| `LB_Rauzy > W_max` | 38 |
| `AP_open > W_max` | 26 |
| `2-approx + rot + Or-Opt == OPT` | 969 |
| `Greedy + rot + Or-Opt == OPT` | 963 |
| `M_0` Multi-Cut `== OPT` | 995 |
| Best of the three heuristics `== OPT` | 1,000 |
| Certified 0% gap via `W_max` alone | 744 |
| Certified 0% gap via `max(W_max, W_comp, LB_Rauzy, AP_open)` | 838 |
| Certified 0% gap with `--exact` BnB (`1,791` total nodes) | 1,000 |

**Multi-scale periodic staircases (`DualStair(M)`):** `LB_Rauzy` matches exact `OPT = 6M`
directly where `W_max`, `W_comp`, and `AP_open` all stop at `4M + 2`:

| `M` | `n` | `W` | `W_max` | `W_comp` | `AP_open` | `LB_Rauzy` | `Gr+OrO` | `M_0` Multi-Cut | Gap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 17 | 17 | 22 | 22 | 22 | **30** | **30** | **30** | 0% |
| 8 | 26 | 26 | 34 | 34 | 34 | **48** | **48** | **48** | 0% |
| 12 | 38 | 38 | 50 | 50 | 50 | **72** | **72** | **72** | 0% |
| 15 | 47 | 47 | 62 | 62 | 62 | **90** | **90** | **90** | 0% |

**Local-search and single-cut traps:**
- On the `3/2` local-search trap (`k = 3..8`, `OPT = 4k + 3`), both `2-approx + Or-Opt+`
  and `Greedy + Or-Opt+` stall at `6k + 2` (`20, 26, 32, 38, 44, 50`). `M_0` Multi-Cut
  hits exact `OPT` (`15, 19, 23, 27, 31, 35`) on all 6. When `M_0` Multi-Cut is omitted
  (as in `certify_bench`, or with `--no-multicut --exact` in `scs-certify`), exact BnB
  proves each in 1 node.
- On the `U5(r)` tandem-repeat flank trap (`r = 10, 20, 50`), Greedy outputs `157, 297, 717`
  against exact `OPT = 92, 162, 372`; `M_0` Multi-Cut (run with 0 local-search passes)
  outputs `92, 162, 372` on all 3.

**Linear-memory `O(L)` compact scaling (`W_sam + LB_Rauzy + Aho-Corasick Greedy + verify`):**
Inputs up to `10^6` bytes and `180.5M` distinct substrings run without building a full
substring trie (note: the benchmark table below runs only the linear-memory pipeline;
the `scs-certify` CLI additionally runs sparse Or-3opt at any size, `Or-Opt` for `n_req <= 1,500` and `M_0` Multi-Cut
/ `AP_open` when a gap remains and `n_req <= 1,000`, unless `--no-multicut` is passed):

| Instance | `n_req` | Bytes | Distinct substrings | SAM states | `W_sam` | `LB_Rauzy` | `Gr+rot` | Ratio | Total time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rand_n1000_L100` | 1,000 | 100,000 | 4,330,155 | 149,488 | 95,424 | 89,085 | 95,425 | 1.0000x | 60.0 ms |
| `rand_n10000_L100` | 10,000 | 1,000,000 | 41,779,039 | 1,469,806 | **938,132** | 874,490 | **938,132** | **1.0000x** | 845.4 ms |
| `vntr_n200_L1000` | 200 | 200,000 | 17,411,549 | 210,132 | 19,840 | 19,825 | 19,880 | 1.0020x | 61.7 ms |
| `vntr_n500_L2000` | 500 | 1,000,000 | 180,539,617 | 1,055,651 | 99,580 | **99,627** | 99,700 | 1.0007x | 418.4 ms |
| `vntr_n1000_L1000` | 997 | 997,000 | 90,506,194 | 1,049,464 | **99,440** | 99,409 | **99,440** | **1.0000x** | 365.6 ms |

### 7. Head-to-head comparison against other implementations

**The `scs2` results here are for v0.3.0 on inputs up to 7 million characters. [Section 13](#13-against-practical-scs-2opt) is current and includes larger inputs, some where
`scs2` is faster.**

![Head-to-head speedup and certified gap](figures/h2h_benchmark.svg)

*Note: Unlike sections 1–6, this external comparison depends on pinned third-party
repositories and NCBI RefSeq FASTAs and is not rebuilt by `./reproduce.sh`.*

Interleaved runs on one Apple Silicon laptop against
[rob-p/practical-scs-2opt](https://github.com/rob-p/practical-scs-2opt) (`scs2 solve`,
commit `9ca0b352`, single-threaded `RAYON_NUM_THREADS=1` and default multi-threaded) and
[MicaelZaretsky/scs2core](https://github.com/MicaelZaretsky/scs2core) (`a92853b8`, C11
Stage-2 + Python), with independent containment verification of every output and peak RSS
from `/usr/bin/time -l`. For `scs2 solve`, reported lengths are its final `-o` output file
lengths (`len_om`, after `scs2`'s own built-in `order-merge` post-pass, matching
`practical-scs-2opt`'s README tables) rather than its longer pre-`order-merge` raw Euler-tour
`len` field (e.g., `5,386` vs `5,416` raw on `phiX174_k31_full`, and `90,237` vs `92,032` raw
on `HiFi_VNTR_n500_r1000`). Real genomes come from NCBI RefSeq (`NC_001422.1` phiX174,
`NM_002111.8` *H. sapiens HTT*, `NC_045512.2` SARS-CoV-2, `NC_001133.9` *S. cerevisiae* chrI).

| Dataset | `n` | `L` | `scs-certify` len (gap) | `scs2 solve` len (gap) | `scs-certify` | `scs2` 1t / mt |
|---|---:|---:|---|---|---:|---:|
| `phiX174_k31_full` | 5,356 | 166k | 5,386 (0.000%) | 5,386 (0.000%) | 25 ms / 3 MB | 233 ms / 268 ms (42 MB) |
| `HTT_human_k31_full` | 13,436 | 417k | 13,468 (0.000%) | 13,468 (0.000%) | 23 ms / 5 MB | 1.29 s / 1.03 s (97 MB) |
| `SARS2_k31_full` | 29,871 | 926k | **29,901** (0.000%) | 29,930 (0.100%) | 35 ms / 8 MB | 2.59 s / 2.99 s (207 MB) |
| `SARS2_k31_70pct` | 20,910 | 648k | 29,899 (0.000%) | 29,899 (0.000%) | 34 ms / 8 MB | 1.07 s / 529 ms (155 MB) |
| `Scer_chrI_k31_full` | 226,993 | 7.04M | 227,910 (0.000%) | 227,910 (0.000%) | 160 ms / 51 MB | 19.73 s / 11.19 s (1.46 GB) |
| `HTT_SpCas9_23nt` | 948 | 21.8k | 10,047 (0.000%) | 10,047 (0.000%) | 23 ms / 4 MB | 159 ms / 42 ms (10 MB) |
| `SARS2_reads_3k_r100` | 3,000 | 300k | 29,880 (0.000%) | 29,880 (0.000%) | 67 ms / 29 MB | 682 ms / 563 ms (82 MB) |
| `Scer_chrI_23k_r100` | 23,000 | 2.30M | **229,664** (0.000%) | 229,848 (0.080%) | 1.53 s / 239 MB | 7.09 s / 2.83 s (515 MB) |
| `Chukhin_r4_P8` | 20 | 2.8k | **698** (0.000%) | 706 (18.456%) | 14 ms / 2 MB | 20 ms / 23 ms (3 MB) |
| `Chukhin_r6_P21` | 30 | 7.7k | **1,796** (0.000%) | 1,817 (12.998%) | 12 ms / 3 MB | 48 ms / 65 ms (5 MB) |
| `LocalTrap_k8` | 6 | 112 | **35** (0.000%) | 50 (47.059%) | 11 ms / 2 MB | 13 ms / 15 ms (2 MB) |
| `HiFi_VNTR_n500_r1000` | 500 | 500k | **89,390** (0.000%) | 90,237 (0.948%) | 203 ms / 54 MB | 3.64 s / 1.85 s (159 MB) |
| `MachO_strings_n500` | 500 | 27.3k | 26,410 (0.000%) | 26,410 (0.000%) | 25 ms / 9 MB | 50 ms / 58 ms (14 MB) |
| `MachO_strings_n1500` | 1,500 | 82.4k | **75,581** (0.000%) | 75,594 (0.017%) | 84 ms / 20 MB | 131 ms / 102 ms (35 MB) |
| `intersp_n80_r32` | 80 | 2.6k | **618** (0.000%) | 640 (3.560%) | 12 ms / 2 MB | 12 ms / 14 ms (3 MB) |
| `intersp_n180_r32` | 180 | 5.8k | 1,396 (0.000%) | 1,396 (0.000%) | 10 ms / 2 MB | 13 ms / 16 ms (5 MB) |

Summary across all 16 datasets (`v0.3.0` interleaved runs):
- **Superstring length vs `scs2 solve`:** shorter on 8/16, tied on 8/16, longer on 0/16.
- **Optimality certificates:** `scs-certify` certifies `0.000%` OPT on **16/16 (100%)**,
  compared with 8/16 for `scs2 solve` (max reported gap `47.059%` on `LocalTrap_k8`).
- **Speed and memory:** `scs-certify` is faster than both single-threaded and
  multi-threaded `scs2 solve` on **16/16** core datasets (up to **123x faster 1t / 70x faster
  mt** on `Scer_chrI_k31_full`), with lower or equal peak RSS on **16/16** (up to **28.5x
  less RAM** on `Scer_chrI_k31_full` and **2.2x–2.9x less RAM** on large read sets).
- **`rob-p`'s synthetic 30%-microsatellite generator (`seed=11`, `l=100`):**
  - `random_G20000_n1000_l100`: tie `19,793` (`0.000%` OPT, 27 ms / 13 MB vs `scs2` 104 ms 1t / 270 ms mt, 32 MB).
  - `repeats_G20000_n1000_l100`: `scs-certify` is **69 bp shorter** (`17,302` vs `17,371`) with a `0.017%` certified gap (`W_max = 17,299`, 990 ms / 42 MB) vs `scs2`'s `0.416%` gap (202 ms 1t / 123 ms mt, 33 MB).
  - `random_G200000_n20000_l100`: tie `199,987` (`0.000%` OPT in 1.32 s / 190 MB vs `scs2` `0.001%` gap in 12.67 s 1t / 11.12 s mt, 493 MB).
  - `repeats_G200000_n20000_l100`: `scs2 solve` wins by 4 bp (`183,692` / `0.000%` OPT, 9.54 s 1t / 14.09 s mt, 504 MB), while `scs-certify` reaches `183,696` (+4 bp / **`0.002%`** certified gap via `O(L)` `W_max = 183,692`) faster (`6.96 s`) and with 174 MB less RAM (`330 MB`).
- **Fixed-`k` DNA k-mer specialist ([masked-superstrings/kmercamel](https://github.com/OndrejSladky/kmercamel), `be9aa2d0`, unidirectional `-u`, `k = 31`):**
  - `phiX174` (5,356 31-mers): tie `5,386` (both `0.000%`; `scs-certify` **25 ms / 3 MB** vs `kmercamel` 43 ms / 2 MB).
  - `HTT_human` (13,436 31-mers): `scs-certify` is **27 bp shorter** (`13,468` `0.000%` OPT, 23 ms / 5 MB vs `kmercamel` `13,495`, `0.200%` gap, 12 ms / 2 MB).
  - `SARS2` (29,871 31-mers): tie `29,901`, `scs-certify` certifies `0.000%` OPT (35 ms / 8 MB) vs `kmercamel lowerbound` `29,900` (`0.003%` gap, 19 ms / 2 MB).
  - `Scer_chrI` (226,993 31-mers): `scs-certify` is **98 bp shorter** (`227,910` `0.000%` OPT, 160 ms / 51 MB vs `kmercamel` `228,008`, `0.043%` gap, 84 ms / 10 MB).
  - Tradeoff: `kmercamel` reads the raw 230 KB FASTA directly into 2-bit simplitigs (`~2x` faster on `Scer_chrI`), while `scs-certify` handles arbitrary variable-length strings/reads/alphabets and certifies `0.000%` OPT where greedy simplitigs lose length.
- **`scs2core` (tested on the 4 small/adversarial datasets):** timed out (`>30 s`) on both
  Chukhin instances, and returned length 59 (`73.5%` gap) on `LocalTrap_k8` and 645 (`4.4%`
  gap) on `intersp_n80_r32`.

### 8. DNA SCS-RC (`--rc`), Cyclic SCS (`--cyclic`), and pure-Rust exact Sparse MILP

`v0.4.0` extends `scs-certify` to circular genomes (`--cyclic`) and double-stranded DNA
reads (`--rc`), backed by the zero-dependency `i128`-certified Sparse Branch-and-Cut MILP
(`src/milp.rs`) and exact `i64` Held-Karp dual bounds (`HK_dual_cyc`, `HK_dual_RC`).

- **Real circular bacteriophage & double-stranded DNA reads (`phiX174`, `NC_001422.1`):**
  - `phiX174_circular_k31` (`n = 5,386` circular 31-mers): `--cyclic` certifies **`5,386 / 5,386`
    (`0.000%` OPT, `-30 bp` vs open `5,416`) in `3.4 ms`** via `euler_dbg_cyc` and `W_sam_1`.
  - `phiX174_ds_reads_250_r100` (`250` 100-bp reads, 50/50 +/- strands, `seed=42`): `--rc`
    certifies **`5,349 / 5,349` (`0.000%` OPT, `-4,258 bp` / `44.3%` shorter than open `9,607`)
    in `170 ms`** via `W_sam_RC`.
- **Adversarial `N = 54` 3-XOR integrality-gap benchmarks (`P4b`, SAT/UNSAT/mixed) vs HiGHS
  (`scipy.optimize.milp` on the same sparse `E_+` formulation, same laptop):**
  Every `N = 54` P4b instance (6 DNA-RC + 3 Cyclic + Open UNSAT) plus the `N = 48` closed ring
  (`NC_V2b`) and cross-strand/triangle negative controls (`NC_V1b`, `NC_V2a`) certifies
  **`0.000%` exact OPT** in `0.1–131 ms` (`0–79` BnC nodes), **`5.3x` to `398x` faster than HiGHS**:

| Instance | Mode | `n`, `L` | HiGHS MILP OPT (ms) | `scs-certify --exact` `\|W\| / LB` (gap, nodes, ms) | Speedup vs HiGHS |
|---|---|---:|---:|---:|---:|
| `P4b_AC_N54_b0000` (SAT) | `--rc` | `54`, `336` | `11,816` (`1,285 ms`) | **`11,816 / 11,816` (`0.000%`, `3n`, `65.7 ms`)** | **`19.6x`** |
| `P4b_AC_N54_b0011` (UNSAT) | `--rc` | `54`, `336` | `11,928` (`1,500 ms`) | **`11,928 / 11,928` (`0.000%`, `79n`, `61.2 ms`)** | **`24.5x`** |
| `P4b_AC_N54_b0001` | `--rc` | `54`, `336` | `11,872` (`479 ms`) | **`11,872 / 11,872` (`0.000%`, `15n`, `90.0 ms`)** | **`5.3x`** |
| `P4b_All4Base_N54_b0000` (SAT) | `--rc` | `54`, `576` | `20,256` (`649 ms`) | **`20,256 / 20,256` (`0.000%`, `3n`, `109.4 ms`)** | **`5.9x`** |
| `P4b_All4Base_N54_b0011` (UNSAT) | `--rc` | `54`, `576` | `20,448` (`2,991 ms`) | **`20,448 / 20,448` (`0.000%`, `79n`, `113.8 ms`)** | **`26.3x`** |
| `P4b_All4Base_N54_b0001` | `--rc` | `54`, `576` | `20,352` (`800 ms`) | **`20,352 / 20,352` (`0.000%`, `15n`, `130.5 ms`)** | **`6.1x`** |
| `P4b_Bin_N54_b0000` (SAT) | `--cyclic` | `54`, `336` | `11,816` (`290 ms`) | **`11,816 / 11,816` (`0.000%`, `3n`, `28.8 ms`)** | **`10.1x`** |
| `P4b_Bin_N54_b0011` (UNSAT) | `--cyclic` | `54`, `336` | `11,928` (`3,118 ms`) | **`11,928 / 11,928` (`0.000%`, `79n`, `29.7 ms`)** | **`105.0x`** |
| `P4b_Bin_N54_b0001` | `--cyclic` | `54`, `336` | `11,872` (`11,272 ms`) | **`11,872 / 11,872` (`0.000%`, `15n`, `28.3 ms`)** | **`398.3x`** |
| `NC_V2b_closed_ring_N48` | `--cyclic` | `48`, `336` | `10,304` (`860 ms`) | **`10,304 / 10,304` (`0.000%`, `0n`, `12.3 ms`)** | **`69.9x`** |
| `P4b_Bin_N54_b0011` (UNSAT) | Open | `54`, `336` | `11,928` | **`11,928 / 11,928` (`0.000%`, `79n`, `63.8 ms`)** | — |

### 9. Masked Superstrings (`--out-masked`) vs `kmercamel` (Bidirectional & Unidirectional)

`v0.5.0` adds `src/kmer_rc.rs` (2-bit Bidirected De Bruijn + `BiGreedy` + 2-bit `W_sam_RC`
+ `euler_dbg_rc`) and FMSI-compatible case-masked FASTA output (`--out-masked <file>
--mask-mode min|max`, zero GLPK dependency). Across 18 full and subsampled (`25%`, `10%`,
`seed = 42`) NCBI RefSeq `k = 31` datasets (9 bidirectional canonical + 9 unidirectional,
every output masked FASTA independently decoded with `0` FN and `0` FP):

- **Certified `0.000%` OPT:** **`11/18`** (`3/9` BIDIR + `8/9` UNIDIR) vs `kmercamel`'s **`2/18`** (`0/9` BIDIR + `2/9` UNIDIR).
- **Length:** **`5W–12T–1L`** (shorter on `HTT_100pct` BIDIR `-23 bp`, `HTT_100pct` UNIDIR `-27 bp`, `SARS2_10pct` UNIDIR `-1 bp`, `Scer_chrI_100pct` UNIDIR `-98 bp`, `Scer_chrI_25pct` UNIDIR `-27 bp`; 1 loss of `4 bp` / `0.002%` on `Scer_chrI_100pct` BIDIR).
- **Lower-bound tightness:** **`7W–11T–0L`** vs `kmercamel lowerbound` (never weaker).

| Dataset | Mode | `n_unique` | `kmercamel` `len/LB` (gap, ms) | `scs-certify` `len/LB` (gap, ms) |
|---|---|---:|---:|---:|
| `phiX174_100pct` | BIDIR | `5,356` | `5,386 / 5,384` (`0.037%`, `14.0 ms`) | **`5,386 / 5,386` (`0.000%` OPT, `12.4 ms`)** |
| `phiX174_25pct` | BIDIR | `1,339` | `5,383 / 5,381` (`0.037%`, `15.2 ms`) | **`5,383 / 5,382` (`0.019%`, `12.9 ms`)** |
| `HTT_100pct` | BIDIR | `13,436` | `13,491 / 13,467` (`0.178%`, `13.3 ms`) | **`13,468 / 13,468` (`0.000%` OPT, `-23 bp`, `23.7 ms`)** |
| `HTT_25pct` | BIDIR | `3,359` | `13,455 / 13,451` (`0.030%`, `22.1 ms`) | **`13,455 / 13,452` (`0.022%`, `22.8 ms`)** |
| `HTT_25pct` | UNIDIR | `3,359` | `13,455 / 13,452` (`0.022%`, `17.0 ms`) | **`13,455 / 13,455` (`0.000%` OPT, `47.1 ms`)** |
| `SARS2_100pct` | BIDIR | `29,871` | `29,901 / 29,900` (`0.003%`, `21.1 ms`) | **`29,901 / 29,901` (`0.000%` OPT, `61.2 ms`)** |
| `SARS2_10pct` | UNIDIR | `2,987` | `28,296 / 28,295` (`0.004%`, `25.1 ms`) | **`28,295 / 28,295` (`0.000%` OPT, `-1 bp`, `21.1 ms`)** |
| `Scer_chrI_100pct` | BIDIR | `221,918` | `225,247 / 225,192` (`0.024%`, `83.6 ms`) | `225,251` sorted / `225,273` stream (`0.026%–0.036%`, `235–421 ms`) |
| `Scer_chrI_100pct` | UNIDIR | `226,993` | `228,008 / 227,910` (`0.043%`, `53.9–66.7 ms`) | **`227,910 / 227,910` (`0.000%` OPT, `-98 bp`, `48.1 ms` solver / `0.07 s` wall / `26 MB` RSS)** |
| `Scer_chrI_25pct` | BIDIR | `56,410` | `224,082 / 224,061` (`0.009%`, `258–608 ms`) | **`224,082 / 224,061` (`0.009%`, `532–721 ms`)** |
| `Scer_chrI_25pct` | UNIDIR | `56,748` | `227,483 / 227,456` (`0.012%`, `238–362 ms`) | **`227,456 / 227,456` (`0.000%` OPT, `-27 bp`)** |

### 10. Streaming 2-bit ingestion, Circular DNA-RC (`--cyclic --rc`), and `--delta` (`v0.6.0`)

- **Direct streaming 2-bit FASTA/FASTQ ingestion (`--kmers <k>`):** Eliminates per-`k`-mer
  `Vec<Vec<u8>>` heap allocation, sorting, and Aho-Corasick preprocessing on `2 <= k <= 63`.
  On `Scer_chrI` (`226,993` 31-mers, UNIDIR with `--out-masked`), solver time drops from
  `719 ms` (`v0.5.0`) to **`48.1 ms`** (`0.07 s` wall-clock, `26 MB` peak RSS), matching
  `kmercamel`'s `0.05 s` wall-clock while certifying `0.000%` OPT and `-98 bp` shorter length.
- **Combined Circular + Double-Stranded DNA (`--cyclic --rc`):**
  - Real circular bacteriophage `phiX174` (`NC_001422.1`, `5,386` 50/50 +/- circular 31-mers):
    certifies **`5,386 / 5,386` (`0.000%` OPT)** in **`4.8 ms`** solver time (`14.1 ms` wall) via
    `W_sam_RC_cyc` and KMP circular border closure.
  - Adversarial compact staggered Circular DNA-RC benchmarks (`m = 4, N = 38, k = 54`, SAT & UNSAT)
    vs HiGHS (`scipy.optimize.milp` on the same sparse formulation):
    - `N38_SAT_0000`: **`1,395 / 1,395` (`0.000%`, `1` node, `17.6 ms`)** vs HiGHS `592.1 ms` (**`33.6x` faster**).
    - `N38_UNSAT_1000`: **`1,404 / 1,404` (`0.000%`, `17` nodes, `18.6 ms`)** vs HiGHS `667.1 ms` (**`35.8x` faster**).
    - `N38_UNSAT_1100`: **`1,404 / 1,404` (`0.000%`, `11` nodes, `23.9 ms`)** vs HiGHS `255.7 ms` (**`10.7x` faster**).
    - `N38_UNSAT_1110`: **`1,404 / 1,404` (`0.000%`, `17` nodes, `27.7 ms`)** vs HiGHS `716.5 ms` (**`25.9x` faster**).
- **Exact `O(L)` SAM substring complexity (`--delta`):** Reports `delta_sup = max_m |V_m|`, exact
  reduced rational Kempa–Prezza `delta_KP = max_m (|V_m| / m)`, total distinct substrings `|V|`,
  and `LB_V = max_m (|V_m| + m - 1)` for both input strings and the certified output superstring.

### 11. Against `lazy-scs`

[h2h_lazy_scs/lazy_scs_RESULTS.txt](h2h_lazy_scs/lazy_scs_RESULTS.txt).
[lazy-scs](https://github.com/nurric-ai/lazy-scs) (`4ee8672`) is another Rust implementation
of the same paper that also reports a lower bound for each input. Both tools read the same
files, and the benchmark script checked separately that every output contains every input.
A length in bold is proven shortest by that tool's own bound.

| Dataset | strings | `scs-certify` length | `lazy-scs` length | `scs-certify` | `lazy-scs` |
|---|---:|---:|---:|---:|---:|
| `phiX174_k31_full` | 5,356 | **5,386** | **5,386** | 5 ms / 4 MB | 28 ms / 24 MB |
| `HTT_human_k31_full` | 13,436 | **13,468** | 13,471 | 6 ms / 5 MB | 83 ms / 51 MB |
| `SARS2_k31_full` | 29,871 | **29,901** | 29,930 | 11 ms / 8 MB | 250 ms / 106 MB |
| `Scer_chrI_k31_full` | 226,993 | **227,910** | 228,140 | 70 ms / 44 MB | 2.99 s / 715 MB |
| `HTT_SpCas9_23nt` | 948 | **10,047** | 11,745 | 5 ms / 5 MB | 13 ms / 9 MB |
| `SARS2_reads_3k_r100` | 3,000 | **29,880** | **29,880** | 19 ms / 25 MB | 81 ms / 49 MB |
| `Scer_chrI_23k_r100` | 23,000 | **229,664** | 230,000 | 470 ms / 196 MB | 1.17 s / 339 MB |
| `Ecoli_30kb_10x_r150` | 2,000 | **29,959** | **29,959** | 20 ms / 26 MB | 82 ms / 50 MB |
| `Ecoli_100kb_10x_r150` | 6,667 | **99,993** | **99,993** | 80 ms / 78 MB | 382 ms / 154 MB |
| `Ecoli_300kb_10x_r150` | 20,000 | **298,883** | 299,018 | 379 ms / 268 MB | 1.56 s / 446 MB |
| `Chukhin_r4_P8` | 20 | **698** | 871 | 3 ms / 3 MB | 4 ms / 3 MB |
| `Chukhin_r6_P21` | 30 | **1,796** | 2,317 | 4 ms / 3 MB | 5 ms / 4 MB |
| `LocalTrap_k8` | 6 | **35** | 51 | 2 ms / 3 MB | 2 ms / 2 MB |
| `HiFi_VNTR_n500_r1000` | 500 | **89,390** | 90,222 | 64 ms / 48 MB | 176 ms / 94 MB |
| `Ecoli_full_10x_r150` | 309,443 | 4,602,071 | 4,602,949 | 43.52 s / 5,266 MB | 47.08 s / 6,794 MB |

These runs used v0.6.0, before the sparse Or-3opt search was added. The current source gives
4,602,022 on `Ecoli_full_10x_r150` ([section 13](#13-against-practical-scs-2opt)).

- **Length:** `scs-certify` is shorter on 11 of 15 and ties on the other 4.
- **Proven shortest:** 14 of 15 for `scs-certify`, 4 of 15 for `lazy-scs`.
- **Lower bound:** the same on 11 of 15, higher for `scs-certify` on 4. Most of the
  difference in length comes from the search for a short answer, not from the bound.
- **Speed:** on one core, `scs-certify` is 2.5 to 4.8 times faster on the read sets up to
  3 million characters, and 43 times faster on the yeast 31-mers, which take its k-mer fast
  path. On the full *E. coli* genome the two are close: 43.5 s against 47.1 s, one run each.
- **What `lazy-scs` has that this does not:** its output is at most twice the optimum at every
  input size, and the core of its lower-bound argument is checked in Lean. Here that guarantee
  stops above the size cutoff in [Limits](#limits).

We chose these datasets, and the two `Chukhin` rows and `LocalTrap_k8` are built to be hard.
Times are medians of 5 interleaved runs pinned to one core of an AMD Ryzen AI MAX+ 395, except
the full genome (one run, default threading). `./reproduce.sh` does not rebuild this section;
[h2h_lazy_scs/bench.py](h2h_lazy_scs/bench.py) does, given both binaries and the RefSeq files.

### 12. Against LKH-3

[h2h_lkh/lkh_RESULTS.txt](h2h_lkh/lkh_RESULTS.txt). A superstring instance converts exactly to
an asymmetric travelling salesman problem, so
[LKH-3](https://github.com/keldhelsgaun/LKH) (3.0.15), a leading heuristic for that problem, is a
strong general-purpose baseline. These are the datasets of section 11.

| Dataset | LKH cities | `scs-certify` length | LKH length | `scs-certify` | LKH |
|---|---:|---:|---:|---:|---:|
| `phiX174_k31_full` | 5,357 | 5,386 | 5,386 | 5 ms | 12 s |
| `HTT_human_k31_full` | 13,437 | 13,468 | 13,468 | 6 ms | 181 s |
| `SARS2_k31_full` | 2 (merged) | 29,901 | 29,901 | 11 ms | not needed |
| `Scer_chrI_k31_full` | 174 (merged) | 227,910 | 227,910 | 70 ms | 0.05 s |
| `HTT_SpCas9_23nt` | 949 | 10,047 | 10,047 | 5 ms | 32 s |
| `SARS2_reads_3k_r100` | 2,851 | 29,880 | 29,880 | 19 ms | 2.88 s |
| `Scer_chrI_23k_r100` | 36 (merged) | 229,664 | 229,664 | 470 ms | 0.01 s |
| `Ecoli_30kb_10x_r150` | 1,929 | 29,959 | 29,959 | 20 ms | 1.13 s |
| `Ecoli_100kb_10x_r150` | 6,437 | 99,993 | 99,993 | 80 ms | 17 s |
| `Ecoli_300kb_10x_r150` | 19,325 | 298,883 | none | 379 ms | over 900 s |
| `Chukhin_r4_P8` | 21 | 698 | 698 | 3 ms | under 0.01 s |
| `Chukhin_r6_P21` | 31 | 1,796 | 1,796 | 4 ms | under 0.01 s |
| `LocalTrap_k8` | 7 | 35 | 35 | 2 ms | under 0.01 s |
| `HiFi_VNTR_n500_r1000` | 491 | 89,390 | 89,390 | 64 ms | 0.39 s |
| `Ecoli_full_10x_r150` | 162 (merged) | 4,602,071 | 4,602,122 | 43.5 s | 1.80 s |

These runs used v0.6.0, before the sparse Or-3opt search was added.

- **Length:** 13 ties, one shorter answer for `scs-certify` (the full *E. coli* genome, by 51),
  and one input where LKH returned nothing within 15 minutes.
- **The hard instances are not hard for LKH.** It solves both `Chukhin` rows and `LocalTrap_k8`
  in about 10 ms or less.
- **Merged rows:** LKH reads at most 20,000 cities, so for four larger inputs we first joined
  strings that are each other's unique longest overlap. That can rule out the best answer, so the
  *E. coli* result may reflect the merging and not LKH. The times in these rows leave out the
  merging step, so they are not a speed comparison.
- **Speed on the other rows:** on real data LKH took from 1.1 seconds to over 15 minutes, against
  5 to 379 ms.

LKH had two settings with one run each, and the shorter answer counts (the faster on a tie). It
was given our proven lower bound so it could stop on reaching it, and its time leaves out
converting the input. Both tools were pinned to one core, except `scs-certify` on the full genome.
[h2h_lkh/bench.py](h2h_lkh/bench.py) has the rules and one setting we changed after a smoke test.

### 13. Against `practical-scs-2opt`

[h2h_scs2/scs2_RESULTS.txt](h2h_scs2/scs2_RESULTS.txt). These runs use the current source, which is
v0.6.0 plus a new local search that is not in a release yet. This replaces the v0.3.0 comparison in
section 7 on more and larger inputs. The first six rows are
[practical-scs-2opt](https://github.com/rob-p/practical-scs-2opt)'s own synthetic inputs, written
by its script and seed. The other 15 are the datasets of section 11. We fixed the list before
running. The shorter length is in bold.

| Dataset | `scs-certify` | `scs2 solve` | our lower bound | `scs-certify`, one core / default | `scs2`, one core / default |
|---|---:|---:|---:|---:|---:|
| `repeats_G20000_n1000_l100` | **17,302** | 17,371 | 17,299 | 302 ms / 311 ms | 51 ms / 75 ms |
| `random_G20000_n1000_l100` | 19,793 | 19,793 | 19,793 | 11 ms / 13 ms | 36 ms / 42 ms |
| `repeats_G200000_n20000_l100` | 183,692 | 183,692 | 183,692 | 1.0 s / 950 ms | 1.9 s / 937 ms |
| `random_G200000_n20000_l100` | 199,987 | 199,987 | 199,987 | 206 ms / 206 ms | 1.5 s / 550 ms |
| `repeats_G1000000_n100000_l100` | **910,889** | 910,975 | 910,809 | 12.1 s / 10.9 s | 15.2 s / 5.3 s |
| `random_G1000000_n100000_l100` | **999,937** | 999,940 | 999,937 | 2.1 s / 2.2 s | 10.9 s / 2.9 s |
| `phiX174_k31_full` | 5,386 | 5,386 | 5,386 | 5 ms / 4 ms | 61 ms / 45 ms |
| `HTT_human_k31_full` | 13,468 | 13,468 | 13,468 | 6 ms / 7 ms | 204 ms / 120 ms |
| `SARS2_k31_full` | **29,901** | 29,930 | 29,901 | 11 ms / 11 ms | 607 ms / 274 ms |
| `Scer_chrI_k31_full` | 227,910 | 227,910 | 227,910 | 72 ms / 73 ms | 10.4 s / 3.2 s |
| `HTT_SpCas9_23nt` | 10,047 | 10,047 | 10,047 | 3 ms / 3 ms | 11 ms / 14 ms |
| `SARS2_reads_3k_r100` | 29,880 | 29,880 | 29,880 | 20 ms / 22 ms | 119 ms / 95 ms |
| `Scer_chrI_23k_r100` | **229,664** | 229,848 | 229,664 | 477 ms / 509 ms | 1.8 s / 635 ms |
| `Ecoli_30kb_10x_r150` | 29,959 | 29,959 | 29,959 | 21 ms / 27 ms | 116 ms / 89 ms |
| `Ecoli_100kb_10x_r150` | 99,993 | 99,993 | 99,993 | 82 ms / 82 ms | 516 ms / 261 ms |
| `Ecoli_300kb_10x_r150` | **298,883** | 298,981 | 298,883 | 381 ms / 387 ms | 2.3 s / 768 ms |
| `Ecoli_full_10x_r150` | **4,602,022** | 4,602,275 | 4,602,018 | 46.7 s / 46.5 s | 63.5 s / 14.6 s |
| `Chukhin_r4_P8` | **698** | 706 | 698 | 3 ms / 1 ms | 6 ms / 11 ms |
| `Chukhin_r6_P21` | **1,796** | 1,817 | 1,796 | 2 ms / 2 ms | 15 ms / 29 ms |
| `LocalTrap_k8` | **35** | 50 | 35 | 1 ms / 1 ms | 1 ms / 3 ms |
| `HiFi_VNTR_n500_r1000` | **89,390** | 90,237 | 89,390 | 66 ms / 68 ms | 1.3 s / 638 ms |

- **Length:** `scs-certify` is shorter on 11 of 21, ties on 10 and is longer on none.
- **What changed since v0.6.0:** v0.6.0 lost on two of `scs2`'s own repeat-heavy inputs, by 4
  characters at 20,000 reads and by 1,459 (0.16%) at 100,000. It had no local search above 1,500
  strings. `src/sparse3opt.rs` adds one that works at any size, and we wrote it because of those
  two losses.
- **Proven shortest by its own bound:** 18 of 21 for `scs-certify`, 9 of 21 for `scs2`.
- **Speed on one core:** `scs-certify` is faster on 19 of 21, and one is too short to tell apart.
- **Speed with default threading:** `scs2` makes good use of many cores and `scs-certify` does not.
  On this 16-core machine `scs2` is faster on 4 of 21, including the full *E. coli* genome (15 s
  against 47 s).
- **Memory:** `scs2` needs about twice as much on the largest inputs.

**Held-out inputs.** Because the new search was written while looking at the inputs above, we also
ran 10 fresh repeat-heavy inputs from `scs2`'s own generator, with seeds 101 to 105
([h2h_scs2/heldout_RESULTS.txt](h2h_scs2/heldout_RESULTS.txt), one run each).

| Dataset | `scs-certify` | `scs2 solve` | our lower bound | `scs-certify`, one core / default | `scs2`, one core / default |
|---|---:|---:|---:|---:|---:|
| `heldout_s101_G1000000_n100000` | **909,309** | 909,335 | 909,199 | 12.0 s / 11.0 s | 15.3 s / 5.3 s |
| `heldout_s101_G200000_n20000` | **182,000** | 182,150 | 182,000 | 849 ms / 671 ms | 2.0 s / 951 ms |
| `heldout_s102_G1000000_n100000` | **902,673** | 902,791 | 902,665 | 10.3 s / 9.2 s | 15.4 s / 5.4 s |
| `heldout_s102_G200000_n20000` | **181,191** | 181,336 | 181,185 | 1.6 s / 1.4 s | 1.9 s / 1.0 s |
| `heldout_s103_G1000000_n100000` | **906,003** | 906,009 | 905,994 | 9.6 s / 8.3 s | 15.6 s / 5.4 s |
| `heldout_s103_G200000_n20000` | 178,886 | 178,886 | 178,886 | 1.1 s / 973 ms | 2.0 s / 999 ms |
| `heldout_s104_G1000000_n100000` | **903,833** | 903,930 | 903,829 | 9.5 s / 8.6 s | 15.4 s / 5.4 s |
| `heldout_s104_G200000_n20000` | **181,445** | 181,623 | 181,444 | 1.7 s / 1.6 s | 1.9 s / 980 ms |
| `heldout_s105_G1000000_n100000` | **906,358** | 906,515 | 906,336 | 11.6 s / 10.2 s | 15.3 s / 5.3 s |
| `heldout_s105_G200000_n20000` | 180,310 | 180,310 | 180,310 | 655 ms / 535 ms | 1.9 s / 990 ms |

`scs-certify` is shorter on 8, ties on 2 and is longer on none. It is faster on all 10 on one core,
and slower on 7 of 10 with default threading.

### 14. Against Concorde

[h2h_concorde/concorde_RESULTS.txt](h2h_concorde/concorde_RESULTS.txt).
[Concorde](https://www.math.uwaterloo.ca/tsp/concorde/) is an exact travelling salesman solver.
It got the symmetric form of each instance with no hint of our answer, so it is an independent
check of the certificates as well as a rival. The 12 cases were fixed before the run.

| Dataset | strings | Concorde optimum | `--exact` length | proven by `--exact` | `--exact` | Concorde |
|---|---:|---:|---:|---|---:|---:|
| `P4b_Bin_N54_b0000` | 54 | 11,816 | 11,816 | yes | 12 ms | 77 ms |
| `P4b_Bin_N54_b0001` | 54 | 11,872 | 11,872 | yes | 12 ms | 225 ms |
| `P4b_Bin_N54_b0011` | 54 | 11,928 | 11,928 | yes | 13 ms | 5.5 s |
| `random_G20000_n1000_l100` | 979 | 19,793 | 19,793 | yes | 12 ms | 632 ms |
| `repeats_G20000_n1000_l100` | 917 | 17,302 | 17,302 | no (bound 17,299) | 317 ms | 463 ms |
| `HTT_SpCas9_23nt` | 948 | 10,047 | 10,047 | yes | 5 ms | 669 ms |
| `SARS2_reads_3k_r100` | 2,850 | 29,880 | 29,880 | yes | 25 ms | 3.8 s |
| `Ecoli_30kb_10x_r150` | 1,928 | 29,959 | 29,959 | yes | 30 ms | 2.6 s |
| `Chukhin_r4_P8` | 20 | 698 | 698 | yes | 3 ms | 8 ms |
| `Chukhin_r6_P21` | 30 | 1,796 | 1,796 | yes | 3 ms | 14 ms |
| `LocalTrap_k8` | 6 | 35 | 35 | yes | 2 ms | 4 ms |
| `HiFi_VNTR_n500_r1000` | 490 | 89,390 | 89,390 | yes | 123 ms | 455 ms |

These runs used v0.6.0, before the sparse Or-3opt search was added.

- **Every `--exact` answer is the true optimum**, confirmed by Concorde on all 12.
- **Proof:** `--exact` proves 11 of 12. On `repeats_G20000_n1000_l100` it finds the shortest
  answer but stops with a gap of 3, while Concorde proves it in under half a second.
- **Without `--exact`,** the answer is longer than the optimum on two of the three `P4b` instances
  (by 168 and 56), and the bound is about 10% low on all three.
- **Speed:** `--exact` took less time on all 12, though on the unproven case it did not finish the
  proof. Concorde is a 2003 release with its default LP solver, QSopt, and its time leaves out
  converting the input.

The three `P4b` input files are not in this repository, so those rows can't be rerun from it yet.
[h2h_concorde/bench.py](h2h_concorde/bench.py) runs the rest.

## Limits

- **Worst-case 2x guarantee applies only when the full-trie 2-approximation runs; `euler_sam`
  has no standalone `<= 2W` guarantee above `n_req = 3,500`.** The full-trie 2-approximation
  (`src/solver.rs`) stores every distinct substring (up to `O(sum |s_i|^2)` memory). In
  `--compact` mode, or when `sum |s_i|(|s_i| + 1) / 2 > 2.5M` or `n_req > 3,500`,
  `scs-certify` skips the full-trie 2-approximation, relying instead on the `O(L)`
  balanced-SAM Eulerian solver with 2-cut cycle splicing (`euler_sam`), `O(L)` Greedy, and
  the per-instance lower-bound certificate (`max(W_sam, W_max, LB_Rauzy)`, where `W_max` now
  applies the exact full OpenAI period rule in `O(L)` memory on the SAM, plus `AP_open` when
  a gap remains and `n_req <= 1,000` and `--no-multicut` is not set). Because `euler_sam`
  does not run the paper's full connection phase above that cutoff, it has no standalone
  worst-case `<= 2W` theorem there.
- **Local search and `M_0` Multi-Cut have no standalone worst-case guarantee.** The fuzzer
  finds 5-string instances where trim + Or-Opt stops 43% above optimal.
- **Lower-bound certificates can be loose.** `W_sam` can be strictly weaker than `W_max`
  on short strings (`435/1,000` exact matches in section 6). `LB_Rauzy` counts each
  distinct `m`-mer once, so it loosens on forced-multiplicity shared repeats and on short
  variable-length string tables. A ratio above 1 means "not proven", not "not optimal".
- **Exact solvers have practical size limits.** Held-Karp DP stops at `n = 18` (`n = 11` for
  DNA-RC). The pure-Rust Sparse MILP (`--exact`) handles sparse positive-overlap graphs up to
  `|E_+| <= 600` (with Held-Karp BnB fallback up to `n <= 400`, or `n <= 200` for `--rc`),
  bounded by node/time limits; large dense or high-integrality-gap instances can still exhaust
  the budget without closing the gap.
- **Error-free exact SCS only.** This tool solves exact, error-free Open SCS, Cyclic SCS
  (`--cyclic`), double-stranded DNA SCS-RC (`--rc`), and circular double-stranded DNA SCS
  (`--cyclic --rc`, ACGT alphabet). It is not a noisy long-read genome assembler and does not
  handle sequencing errors.

## Layout

See [STRUCTURE.md](STRUCTURE.md). One directory per claim; each holds its program and its
committed output.

## References

- OpenAI. [*A Polynomial-Time 2-Approximation for Shortest Common Superstring.*](https://github.com/openai/math/tree/main/preprints/A-Polynomial-Time-2-Approximation-for-Shortest-Common-Superstring-September-24-2026) September 24, 2026.
- Chukhin, Gajjala, Harviainen, Kulikov, Mihajlin, Shibata, Smal. *The Greedy Superstring
  Conjecture Is False.* [arXiv:2609.01365](https://arxiv.org/abs/2609.01365).

## Other implementations

Other implementations of the September 24, 2026 2-approximation (descriptions from their
READMEs):

- [rob-p/practical-scs-2opt](https://github.com/rob-p/practical-scs-2opt), Rust and Python:
  computes the counts on prefixes and suffixes only and reports inputs of 10^7 characters in seconds.
- [nurric-ai/lazy-scs](https://github.com/nurric-ai/lazy-scs), Rust and Python: suffix-automaton
  counts with periodic rules added only when needed, a lower bound for each input, and a Lean
  proof of the bound's core. Compared in [section 11](#11-against-lazy-scs).
- [MicaelZaretsky/scs2core](https://github.com/MicaelZaretsky/scs2core), C and Python.
- [bkarak/shortest-superstring-js](https://github.com/bkarak/shortest-superstring-js), JavaScript.
- [buberlo/veriscs](https://github.com/buberlo/veriscs), an executable packaging of the Lean proof
  in [openai/math](https://github.com/openai/math).

This repository focuses on per-instance optimality certification (`W_max`, `W_comp`,
`W_sam`, `LB_Rauzy`, `AP_open`, and `--exact` ATSP BnB), `M_0` Multi-Cut, linear-time
containment verification, and committed reproducible benchmarks.

## License

MIT.
