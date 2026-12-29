#!/bin/sh
# Rebuilds every committed result from a clean checkout.
#
#   ./reproduce.sh          about 1 minute plus the fuzzer
#   ./reproduce.sh --full   also runs the three largest Greedy counterexample instances
#
# Results (deterministic) go to <claim>/<claim>_RESULTS.txt.
# Timings (machine-dependent) go to <claim>/<claim>_TIMINGS.txt.
set -eu
cd "$(dirname "$0")"
cargo build --release

run() {
    claim=$1
    out=$2
    shift 2
    echo "== $claim $*"
    cargo run --release --quiet --bin "$claim" -- "$@" > "$claim/${out}_RESULTS.txt" 2> "$claim/${out}_TIMINGS.txt"
    cat "$claim/${out}_TIMINGS.txt"
}

run exact_dp exact_dp
run dna_shotgun dna_shotgun
run greedy_counterexample greedy_counterexample
run fuzz fuzz
run cycle_cover cycle_cover
if [ "${1:-}" = "--full" ]; then
    run greedy_counterexample greedy_counterexample_full --full
fi
echo "done. git diff --stat '*_RESULTS.txt' should be empty."
