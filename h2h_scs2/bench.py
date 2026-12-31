#!/usr/bin/env python3
"""Head-to-head: scs-certify vs rob-p/practical-scs-2opt (`scs2 solve`).

    python3 bench.py --scs-certify PATH --scs2 PATH --refseq DIR --theirs DIR [--repeats 3]

Fixed before the first run:
  - Inputs: all six synthetic inputs of their README, written by their own
    scs/make_bench_data.py (DIR for --theirs), then the 15 datasets of ../h2h_lazy_scs.
    Their three real-data inputs need files their repository does not ship, so they are not run.
  - scs2's length is its final output, after its built-in order-merge. Its bound is its own W.
  - Each tool runs pinned to one core, then with default threading. Runs alternate.
  - Every result is kept, whichever tool it favours.

Lengths and bounds go to stdout; median wall seconds and peak MB go to stderr.
"""
import argparse, glob, importlib.util, json, os, re, statistics, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "h2h", os.path.join(HERE, "..", "h2h_lazy_scs", "bench.py"))
h2h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h2h)


def inputs(a):
    for path in sorted(glob.glob(os.path.join(a.theirs, "*.txt")), key=os.path.getsize):
        yield os.path.basename(path)[:-4], open(path).read().split()
    yield from h2h.datasets(a.refseq)


def main():
    ap = argparse.ArgumentParser()
    for x in ("--scs-certify", "--scs2", "--refseq", "--theirs"):
        ap.add_argument(x, required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--core", default="2")
    ap.add_argument("--only")
    a = ap.parse_args()
    print("dataset\tn\tL\tcertify_len\tcertify_lb\tscs2_len\tscs2_lb")
    print("dataset\tthreads\tcertify_s\tcertify_mb\tscs2_s\tscs2_mb", file=sys.stderr)
    for name, strings in inputs(a):
        if a.only and not re.search(a.only, name):
            continue
        with tempfile.TemporaryDirectory(dir=".") as td:
            src, out = os.path.join(td, "in.txt"), os.path.join(td, "out.txt")
            open(src, "w").write("\n".join(strings) + "\n")
            answer, seen = {}, set()
            for threads, pin in (("one", ["taskset", "-c", a.core]), ("default", [])):
                cost = {"certify": [], "scs2": []}
                for rep in range(a.repeats):
                    for tool in (("certify", "scs2") if rep % 2 == 0 else ("scs2", "certify")):
                        cmd = ([a.scs_certify, src, "--out", out] if tool == "certify"
                               else [a.scs2, "solve", src, "-o", out])
                        r = h2h.timed(pin + cmd, a.timeout)
                        if r is None:
                            cost[tool].append((float("inf"), 0))
                            continue
                        text = open(out).read().rstrip("\n")
                        os.remove(out)
                        if tool == "certify":
                            lb = int(re.search(r"lower_bound:\s+(\d+)", r[3]).group(1))
                        else:
                            lb = json.loads(r[2].strip().splitlines()[-1])["W"]
                        if text not in seen:
                            assert h2h.missing_from(text, strings) == 0, f"{tool} misses strings on {name}"
                            seen.add(text)
                        answer.setdefault(tool, set()).add((len(text), lb))
                        cost[tool].append(r[:2])
                med = lambda t, k: statistics.median(c[k] for c in cost[t])
                print(name, threads, *("%.3f\t%.0f" % (med(t, 0), med(t, 1)) for t in cost),
                      sep="\t", file=sys.stderr, flush=True)
            show = lambda t: "timeout\t-" if t not in answer else "%s\t%s" % tuple(
                "/".join(str(v) for v in sorted({x[k] for x in answer[t]})) for k in (0, 1))
            print(name, len(strings), sum(map(len, strings)), show("certify"), show("scs2"),
                  sep="\t", flush=True)


if __name__ == "__main__":
    main()
