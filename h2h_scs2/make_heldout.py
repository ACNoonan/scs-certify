#!/usr/bin/env python3
"""Fresh repeat-heavy inputs, not used while the sparse Or-3opt was written.

    python3 make_heldout.py SCS2_REPO OUT_DIR
    python3 bench.py ... --theirs OUT_DIR --only '^heldout' --repeats 1

Uses practical-scs-2opt's own genome and read generators with seeds 101 to 105.
"""
import os, random, sys

sys.path.insert(0, os.path.join(sys.argv[1], "scs"))
from bench import reads, repgenome

os.makedirs(sys.argv[2], exist_ok=True)
for seed in range(101, 106):
    for G, n in ((200000, 20000), (1000000, 100000)):
        rng = random.Random(seed)
        genome = repgenome(rng, G)
        with open(os.path.join(sys.argv[2], f"heldout_s{seed}_G{G}_n{n}.txt"), "w") as f:
            f.write("\n".join(reads(rng, 0, n, 100, genome)) + "\n")
