#!/bin/sh
# Rebuilds every committed result from a clean checkout.
#
#   ./reproduce.sh          about 1 minute plus the fuzzer
#   ./reproduce.sh --full   also runs the three largest Greedy counterexample instances
#
# Results (deterministic) go to <claim>/<out>_RESULTS.txt.
# Timings (machine-dependent) go to <claim>/<out>_TIMINGS.txt.
set -eu
cd "$(dirname "$0")"
cargo build --release

run() {
    dir=$1
    bin=$2
    out=$3
    shift 3
    echo "== $bin $*"
    cargo run --release --quiet --bin "$bin" -- "$@" > "$dir/${out}_RESULTS.txt" 2> "$dir/${out}_TIMINGS.txt"
    cat "$dir/${out}_TIMINGS.txt"
}

run exact_dp exact_dp exact_dp
run dna_shotgun dna_shotgun dna_shotgun
run greedy_counterexample greedy_counterexample greedy_counterexample
run fuzz fuzz fuzz
run cycle_cover cycle_cover cycle_cover
run certify certify_bench certify_bench
echo "== scs-certify --self-test"
cargo run --release --quiet --bin scs-certify -- --self-test
if [ "${1:-}" = "--full" ]; then
    run greedy_counterexample greedy_counterexample greedy_counterexample_full --full
fi
echo "done. git diff --stat '*_RESULTS.txt' should be empty."
