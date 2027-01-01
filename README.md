# scs-certify

[![crates.io](https://img.shields.io/crates/v/scs-certify.svg)](https://crates.io/crates/scs-certify)
[![docs.rs](https://img.shields.io/docsrs/scs-certify)](https://docs.rs/scs-certify)
[![CI](https://github.com/ACNoonan/scs-certify/actions/workflows/ci.yml/badge.svg)](https://github.com/ACNoonan/scs-certify/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A shortest common superstring (SCS) solver that proves how close each answer is to optimal.**
Rust command line tool and library, no dependencies.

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

(Summary shortened.) Shortest Common Superstring is NP-hard. For each input, `scs-certify`
computes a lower bound that no superstring can beat. When its answer meets that bound, the
answer is proven shortest. When it doesn't, you get the remaining gap.

It works on any text and has extra modes for DNA: k-mers, circular genomes and reverse
complements. It is not a genome assembler, because it assumes the reads contain no errors.

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [What it is for](#what-it-is-for)
- [Results](#results)
- [Command line reference](#command-line-reference)
- [Library](#library)
- [How it works](#how-it-works)
- [Limits](#limits)
- [Reproduce the results](#reproduce-the-results)

## Install

| Method | Command |
|---|---|
| Homebrew | `brew install ACNoonan/tap/scs-certify` |
| Cargo | `cargo install scs-certify` |
| Prebuilt binary | Download from [Releases](https://github.com/ACNoonan/scs-certify/releases): macOS arm64, macOS x86_64, Linux x86_64 |
| From source | `git clone https://github.com/ACNoonan/scs-certify && cd scs-certify && cargo build --release` |

Check the install with `scs-certify --self-test`.

## Quick start

```bash
# Strings, one per line, on stdin. The superstring goes to stdout, the certificate to stderr.
printf "GATTACA\nTACAGA\nAGATT\n" | scs-certify

# The same certificate as JSON
printf "GATTACA\nTACAGA\nAGATT\n" | scs-certify --json

# Every distinct 31-mer of a genome, packed into one FASTA superstring
scs-certify genome.fa --kmers 31 --acgt --out-fasta superstring.fa

# Keep searching with the exact solver when a gap remains
scs-certify --exact input.txt --json
```

The JSON certificate carries the answer, the bound, and which bound proved it:

```json
{"length":10,"lb":10,"lb_source":"W_sam","certified_optimal":true,"exact_ratio":"1/1","exact_gap":"0/1","superstring":"AGATTACAGA"}
```

(Fields shortened.) Before printing anything, `scs-certify` checks that the output contains
every input string.

## What it is for

- **Compressing a k-mer set.** `--kmers <k>` turns the k-mers of a FASTA or FASTQ file into one
  superstring, and `--out-masked` writes it as an FMSI-compatible masked superstring.
- **Packing a string table.** `--pack rust|c|ts|js|json` stores a list of strings as one
  overlapping pool plus `(offset, length)` pairs, and writes the code to read it back.
- **Circular and double-stranded DNA.** `--cyclic` handles plasmids and circular genomes,
  `--rc` treats a read and its reverse complement as the same string, and the two combine.
- **Measuring a heuristic.** The lower bound holds for any superstring of the input, so it
  tells you how far another tool's answer is from optimal.
- **Exact answers on small inputs.** `--exact` runs a branch-and-cut solver whose pruning
  bounds are checked in integer arithmetic.

## Results

The full tables, with the setup and the losses, are in [docs/results.md](docs/results.md). Each number
there comes from a committed results file.

| Test | Outcome | Version |
|---|---|---|
| Reads covering the 4.64 Mb *E. coli* genome (309,443 reads, 46.4 million characters) | Answer within 4 characters of the shortest possible, in 47 seconds and 5.3 GB | v0.7.0 search, [section 13](docs/results.md#13-against-practical-scs-2opt) |
| Against [practical-scs-2opt](https://github.com/rob-p/practical-scs-2opt), 21 inputs | Shorter on 11, tied on 10, longer on none. Faster on 19 of 21 on one core. With all 16 cores `scs2` is faster on 4, including *E. coli* (15 s against 47 s) | v0.7.0 search, [section 13](docs/results.md#13-against-practical-scs-2opt) |
| Same, 10 held-out inputs generated after the search was written | Shorter on 8, tied on 2, longer on none | v0.7.0 search, [section 13](docs/results.md#13-against-practical-scs-2opt) |
| Against [lazy-scs](https://github.com/nurric-ai/lazy-scs), 15 inputs | Shorter on 11, tied on 4. Proven shortest on 14, against 4 for `lazy-scs` | v0.6.0, [section 11](docs/results.md#11-against-lazy-scs) |
| Against [LKH-3](https://github.com/keldhelsgaun/LKH), 15 inputs | 13 ties, 1 shorter, and 1 input where LKH returned nothing in 15 minutes | v0.6.0, [section 12](docs/results.md#12-against-lkh-3) |
| Against [Concorde](https://www.math.uwaterloo.ca/tsp/concorde/), 12 inputs | Concorde confirmed every `--exact` answer as optimal. `--exact` proved 11 of the 12 itself | v0.6.0, [section 14](docs/results.md#14-against-concorde) |
| Against [kmercamel](https://github.com/OndrejSladky/kmercamel), 18 k-mer sets at k = 31 | Proven shortest on 11, against 2 for `kmercamel`. Shorter on 5, tied on 12, longer on 1 (by 4 bp) | v0.5.0, [section 9](docs/results.md) |
| 1,000 random small instances with a known optimum | Every lower bound held. 838 proven shortest by the bounds alone, all 1,000 with `--exact` | [section 6](docs/results.md) |
| The family that disproved the Greedy conjecture, 9 instances | Proven shortest on all 9, where Greedy reaches 2.12 times the optimum | [section 2](docs/results.md#2-where-greedy-exceeds-2x-this-pipeline-is-provably-optimal) |

We chose most of these inputs, and some are built to be hard for other tools. Timings are from
one machine.

![Ratio to the optimum on the Greedy counterexample family](figures/greedy_family.svg)

`scs-certify` builds on OpenAI's
[*A Polynomial-Time 2-Approximation for Shortest Common Superstring*](https://github.com/openai/math/tree/main/preprints/A-Polynomial-Time-2-Approximation-for-Shortest-Common-Superstring-September-24-2026)
(September 24, 2026). The paper's guarantee of at most twice the optimum holds here only on
smaller inputs, where the full algorithm runs. Above that size you rely on the per-input
bound; see [Limits](#limits).

## Command line reference

```
scs-certify [flags] [file]
```

With no file, `scs-certify` reads strings from stdin, one per line. File names ending in
`.fa`, `.fna` or `.fasta` are read as FASTA, and `.fq` or `.fastq` as FASTQ. For gzipped reads,
pipe them in: `gunzip -c reads.fq.gz | scs-certify --fastq`.

| Flag | What it does |
|---|---|
| `--fasta`, `--fastq` | Set the input format by hand |
| `--kmers <k>` | Use the distinct k-mers of the input as the strings (`2 <= k <= 64`) |
| `--acgt` | Keep only k-mers made of A, C, G and T |
| `--cyclic` | Solve for a circular superstring (plasmids, circular genomes) |
| `--rc` | Count a string as covered if it or its reverse complement appears. Combines with `--cyclic` |
| `--exact` | Run the exact solver when a gap remains. Limits are under [Limits](#limits) |
| `--compact` | Force the linear-memory pipeline |
| `--json` | Write the certificate and the superstring as JSON on stdout |
| `-o`, `--out <file>` | Write the superstring to a file |
| `--out-fasta <file>` | Write the superstring as wrapped FASTA |
| `--out-masked <file>`, `--mask-mode min\|max` | Write an FMSI-compatible masked superstring |
| `--delta` | Report the substring complexity of the input and of the answer |
| `--pack rust\|c\|ts\|js\|json`, `--prefix <NAME>` | Write a packed string table and the code to read it |
| `--no-greedy`, `--no-multicut` | Skip one of the search stages |
| `--self-test` | Run the built-in checks and exit |
| `--help` | Print the usage line |

More examples:

```bash
# Circular genome or plasmid
scs-certify --cyclic --fasta --kmers 31 --acgt plasmid.fa --json

# Double-stranded reads, exact solver on
scs-certify --rc --exact reads.fa --json

# Circular and double-stranded together
scs-certify --cyclic --rc --exact reads.fa --json

# Masked superstring of canonical 31-mers
scs-certify --rc --fasta --kmers 31 --acgt genome.fa --out-masked masked.fa --mask-mode min

# String table as a Rust module
scs-certify --pack rust --prefix VOCAB --out vocab_packed.rs input.txt
```

The ratio (`length / bound`) and the gap are reported as exact fractions.

## Library

The package is `scs-certify` and the library crate is `scs2approx`.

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

## How it works

1. **Lower bounds.** Several bounds are computed from counts of how often each substring must
   appear in any superstring. The largest one is the certificate.
2. **Search.** The paper's 2-approximation, Greedy and an Eulerian-path solver each propose an
   ordering, and local search (Or-Opt, Or-3opt, Multi-Cut) shortens it.
3. **Exact solver, on request.** `--exact` closes the remaining gap on small inputs with
   branch-and-cut. Each pruning bound is re-checked in exact integer arithmetic.
4. **Verification.** Every output is checked to contain every input string.

[docs/implementation.md](docs/implementation.md) lists each bound, solver and module.
[docs/theory.md](docs/theory.md) has the statements and proofs the code relies on.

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

## Reproduce the results

```bash
cargo test                       # 40 tests: invariants, witnesses, unit, doc-test
cargo run --release --bin scs-certify -- --self-test
./reproduce.sh                   # rebuilds the *_RESULTS.txt files byte for byte
```

`./reproduce.sh --full` adds the three largest Greedy counterexample rows (about 10 minutes).
The comparisons against other tools need those tools and the RefSeq files, so each has its own
`bench.py`. [STRUCTURE.md](STRUCTURE.md) maps the repository: one directory per claim, holding
the program and its committed output.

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
