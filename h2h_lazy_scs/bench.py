#!/usr/bin/env python3
"""Head-to-head: scs-certify vs nurric-ai/lazy-scs (its Rust command line, scs-rs).

    python3 bench.py --scs-certify PATH --lazy PATH --refseq DIR [--repeats 3]

DIR holds the NCBI RefSeq FASTAs NC_001422.1, NM_002111.8, NC_045512.2, NC_001133.9 and
NC_000913.3, each named <accession>.fa. Standard library only.

Both tools read the same line-delimited file and write their superstring to a file. Runs
alternate tool by tool, and the starting tool alternates by repeat. This script, not either
tool, checks that every input string occurs in every output. The lower bound is the one each
tool reports for itself; no bound may exceed either tool's length.

Lengths and bounds go to stdout (deterministic). Median wall time and peak RSS go to stderr.
"""
import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time

MAC = sys.platform == "darwin"


def fasta(directory, accession):
    with open(os.path.join(directory, accession + ".fa")) as f:
        return "".join(l.strip().upper() for l in f if not l.startswith(">"))


def acgt(s):
    return set(s) <= set("ACGT")


def kmers(seq, k):
    return sorted({seq[i:i + k] for i in range(len(seq) - k + 1) if acgt(seq[i:i + k])})


def guides(seq):
    """Unique 23-nt SpCas9 sites (20-nt protospacer + NGG) on the forward strand."""
    return [w for w in kmers(seq, 23) if w.endswith("GG")]


def reads(seq, n, length, seed):
    rng = random.Random(seed)
    starts = [rng.randrange(len(seq) - length + 1) for _ in range(n)]
    return [seq[p:p + length] for p in starts if acgt(seq[p:p + length])]


def chukhin(r, p):
    """The 5r-string family of arXiv:2609.01365, Theorem 4.1."""
    m = p + 8 * r

    def word(left, gaps, right):
        return "0" * left + "1" + "".join("0" * (g - 1) + "1" for g in gaps) + "0" * right

    out = []
    for i in range(1, r + 1):
        q = p + r + i
        out += [
            word(p + 2 * r, [q, m, q, m], p),
            word(p, [m, q, m, q], p + 4 * r),
            word(p, [m, m, q, m], p),
            word(p, [m, q, m, m], p + r),
            word(p + r, [m, m, q], 0),
        ]
    return out


def local_trap(k):
    z, o = "0", "1"
    return [
        z + o * k + z,
        o + z + o * (k - 1) + z,
        o * (k - 1) + z + o * (2 * k),
        o * k + z + o * (2 * k - 1),
        o * (2 * k - 2) + z + o * (k - 1),
        o * (2 * k - 1) + z + o * (k - 2),
    ]


def vntr_reads(n, length, seed):
    """Reads from a synthetic 100 kb genome with tandem blocks of one 40-nt motif."""
    rng = random.Random(seed)
    motif = [rng.choice("ACGT") for _ in range(40)]
    genome = []
    while len(genome) < 100_000:
        if rng.random() < 0.35:
            genome.extend(motif * rng.randint(5, 25))
        else:
            genome.extend(rng.choice("ACGT") for _ in range(rng.randint(200, 800)))
    return reads("".join(genome[:100_000]), n, length, seed + 1)


def datasets(d):
    phix, htt, sars2, yeast, ecoli = (
        fasta(d, a) for a in
        ("NC_001422.1", "NM_002111.8", "NC_045512.2", "NC_001133.9", "NC_000913.3"))
    yield "phiX174_k31_full", kmers(phix, 31)
    yield "HTT_human_k31_full", kmers(htt, 31)
    yield "SARS2_k31_full", kmers(sars2, 31)
    yield "Scer_chrI_k31_full", kmers(yeast, 31)
    yield "HTT_SpCas9_23nt", guides(htt)
    yield "SARS2_reads_3k_r100", reads(sars2, 3000, 100, 2)
    yield "Scer_chrI_23k_r100", reads(yeast, 23000, 100, 3)
    yield "Ecoli_30kb_10x_r150", reads(ecoli[:30_000], 2000, 150, 4)
    yield "Ecoli_100kb_10x_r150", reads(ecoli[:100_000], 6667, 150, 5)
    yield "Ecoli_300kb_10x_r150", reads(ecoli[:300_000], 20000, 150, 6)
    yield "Ecoli_full_10x_r150", reads(ecoli, 309443, 150, 7)
    yield "Chukhin_r4_P8", chukhin(4, 8)
    yield "Chukhin_r6_P21", chukhin(6, 21)
    yield "LocalTrap_k8", local_trap(8)
    yield "HiFi_VNTR_n500_r1000", vntr_reads(500, 1000, 42)


def missing_from(text, strings):
    """How many distinct strings do not occur in text. Exact: one window set per length."""
    by_length = {}
    for s in set(strings):
        by_length.setdefault(len(s), set()).add(s)
    return sum(len(want - {text[i:i + n] for i in range(len(text) - n + 1)})
               for n, want in by_length.items())


def timed(cmd, limit):
    t = time.perf_counter()
    try:
        p = subprocess.run(["/usr/bin/time", "-l" if MAC else "-v"] + cmd, capture_output=True, text=True,
                           timeout=limit)
    except subprocess.TimeoutExpired:
        return None
    secs = time.perf_counter() - t
    if p.returncode != 0:
        raise SystemExit(f"{cmd} failed:\n{p.stderr[-2000:]}")
    if MAC:
        rss = int(re.search(r"(\d+)\s+maximum resident set size", p.stderr).group(1)) / 2**20
    else:
        rss = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", p.stderr).group(1)) / 2**10
    return secs, rss, p.stdout, p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scs-certify", required=True)
    ap.add_argument("--lazy", required=True)
    ap.add_argument("--refseq", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--only")
    a = ap.parse_args()

    print("dataset\tn\tL\tcertify_len\tcertify_lb\tlazy_len\tlazy_lb")
    print("dataset\tcertify_ms\tcertify_mb\tlazy_ms\tlazy_mb", file=sys.stderr)
    with tempfile.TemporaryDirectory() as td:
        for name, strings in datasets(a.refseq):
            if a.only and not re.search(a.only, name):
                continue
            src, out = os.path.join(td, "in.txt"), os.path.join(td, "out.txt")
            with open(src, "w") as f:
                f.write("\n".join(strings) + "\n")
            answer, cost = {}, {"certify": [], "lazy": []}
            for rep in range(a.repeats):
                order = ["certify", "lazy"] if rep % 2 == 0 else ["lazy", "certify"]
                for tool in order:
                    if answer.get(tool) == "timeout":
                        continue
                    cmd = ([a.scs_certify, src, "--out", out] if tool == "certify"
                           else [a.lazy, src, "-o", out])
                    r = timed(cmd, a.timeout)
                    if r is None:
                        answer[tool] = "timeout"
                        continue
                    secs, rss, stdout, stderr = r
                    if tool == "certify":
                        lb = int(re.search(r"lower_bound:\s+(\d+)", stderr).group(1))
                    else:
                        # W is the final bound; W_ext is the first-round bound, before any periodic rule.
                        lb = json.loads(stdout)["W"]
                    with open(out) as f:
                        sup = f.read().rstrip("\n")
                    os.remove(out)
                    if rep == 0:
                        missing = missing_from(sup, strings)
                        assert missing == 0, f"{tool} misses {missing} strings on {name}"
                    got = (len(sup), lb)
                    assert answer.setdefault(tool, got) == got, f"{tool} varies on {name}"
                    cost[tool].append((secs, rss))
            done = [v for v in answer.values() if v != "timeout"]
            if done:
                assert max(v[1] for v in done) <= min(v[0] for v in done), f"bound > length: {name}"

            def show(t):
                return "timeout\t-" if answer[t] == "timeout" else "%d\t%d" % answer[t]

            def spent(t):
                if answer[t] == "timeout":
                    return f">{a.timeout * 1000:.0f}\t-"
                return "%.0f\t%.0f" % (1000 * statistics.median(c[0] for c in cost[t]),
                                       statistics.median(c[1] for c in cost[t]))

            print(name, len(strings), sum(map(len, strings)), show("certify"), show("lazy"),
                  sep="\t", flush=True)
            print(name, spent("certify"), spent("lazy"), sep="\t", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
