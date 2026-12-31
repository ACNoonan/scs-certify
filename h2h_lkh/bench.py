#!/usr/bin/env python3
"""Head-to-head: scs-certify vs LKH-3 (Helsgaun) on the 15 datasets of ../h2h_lazy_scs.

    python3 bench.py --lkh PATH --io PATH --refseq DIR [--only REGEX]     (Linux)

Rules, written before the first LKH result (one change since, marked):
  - LKH solves the exact ATSP form of the instance: strings plus a depot, cost = -overlap + const.
  - Two settings, one run each, pinned to one core; the shorter answer counts.
      stock    LKH defaults
      strong   8 candidates per city, tour patching, trials until the time limit
    (Changed after a smoke test: strong first used INITIAL_TOUR_ALGORITHM = GREEDY, but
    LKH-3.0.15 then wrote tours whose real cost was far above the cost it reported.)
  - LKH is given the lower bound scs-certify proved (from lazy_scs_RESULTS.txt) as OPTIMUM, so
    it can stop as soon as it gets there. Reported time is LKH's process only, not conversion.
  - LKH reads at most 20,000 ATSP cities. Larger inputs are first contracted: i and j are joined
    when each is the other's unique longest overlap. That may exclude every optimal answer.
  - Every answer is rebuilt as a string and checked against every input string.
"""
import argparse, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "h2h_lazy_scs"))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "h2h", os.path.join(HERE, "..", "h2h_lazy_scs", "bench.py"))
h2h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h2h)

LIMIT = 20_000
SETTINGS = {
    "stock": "",
    "strong": "MAX_CANDIDATES = 8\nPATCHING_C = 3\nPATCHING_A = 2\nMAX_TRIALS = 100000\n",
}


def required(strings):
    """Distinct strings, minus any contained in another."""
    s = sorted(set(strings))
    if len({len(x) for x in s}) == 1:
        return s
    text = "\n" + "\n".join(s) + "\n"
    return [x for x in s if text.find(x, text.find(x) + 1) < 0]


def contract(s):
    """Join i -> j where each is the other's unique longest overlap."""
    n, r = len(s), len(s[0])

    def best(mine, other):
        found, todo = {}, set(range(n))
        for t in range(r - 1, 19, -1):
            if not todo:
                break
            want = {}
            for i in todo:
                want.setdefault(mine(s[i], t), []).append(i)
            hits = {}
            for j in range(n):
                key = other(s[j], t)
                if key in want:
                    hits.setdefault(key, []).append(j)
            for key, js in hits.items():
                for i in want[key]:
                    c = [j for j in js if j != i]
                    if c:
                        found[i] = (t, c[0] if len(c) == 1 else None)
                        todo.discard(i)
        return found

    out = best(lambda x, t: x[r - t:], lambda x, t: x[:t])
    inn = best(lambda x, t: x[:t], lambda x, t: x[r - t:])
    nxt = {i: (j, t) for i, (t, j) in out.items() if j is not None and inn.get(j) == (t, i)}
    starts = set(range(n)) - {j for j, _ in nxt.values()}
    done, result = set(), []

    def walk(i):
        parts = [s[i]]
        done.add(i)
        while i in nxt and nxt[i][0] not in done:
            i, t = nxt[i]
            done.add(i)
            parts.append(s[i][t:])
        result.append("".join(parts))

    for i in sorted(starts):
        walk(i)
    for i in range(n):          # pure cycles, cut at an arbitrary point
        if i not in done:
            walk(i)
    return required(result)


def main():
    ap = argparse.ArgumentParser()
    for x in ("--lkh", "--io", "--refseq"):
        ap.add_argument(x, required=True)
    ap.add_argument("--only")
    ap.add_argument("--core", default="2")
    ap.add_argument("--trial-limit", type=int, default=120, help="LKH TIME_LIMIT, seconds")
    ap.add_argument("--kill", type=int, default=900, help="hard limit per run, seconds")
    a = ap.parse_args()
    known = {}
    for line in open(os.path.join(HERE, "..", "h2h_lazy_scs", "lazy_scs_RESULTS.txt")):
        f = line.rstrip().split("\t")
        if f[0] != "dataset":
            known[f[0]] = (int(f[3]), int(f[4]))
    print("dataset\tcities\tcontracted\tcertify_len\tcertify_lb\tstock_len\tstrong_len")
    print("dataset\tsetting\tseconds\tmb", file=sys.stderr)
    for name, strings in h2h.datasets(a.refseq):
        if a.only and not re.search(a.only, name):
            continue
        with tempfile.TemporaryDirectory(dir=".") as td:
            p = lambda x: os.path.join(td, x)
            nodes = required(strings)
            small = len(nodes) + 1 > LIMIT
            if small:
                nodes = contract(nodes)
            with open(p("s"), "w") as f:
                f.write("\n".join(nodes) + "\n")
            length, bound = known[name]
            if len(nodes) + 1 > LIMIT:
                print(name, len(nodes) + 1, "still too large", length, bound, "-", "-", sep="\t", flush=True)
                continue
            answers = []
            if len(nodes) == 1:      # contraction alone solved it; nothing left for LKH
                assert h2h.missing_from(nodes[0], strings) == 0
                print(name, 2, "yes", length, bound, len(nodes[0]), len(nodes[0]), sep="\t", flush=True)
                continue
            cities, hi, total = map(int, subprocess.check_output([a.io, "matrix", p("s"), p("a")]).split())
            for setting, extra in SETTINGS.items():
                with open(p("par"), "w") as f:
                    f.write(f"PROBLEM_FILE = {p('a')}\nOUTPUT_TOUR_FILE = {p('t')}\nRUNS = 1\nSEED = 1\n"
                            f"OPTIMUM = {cities * hi - total + bound}\nTIME_LIMIT = {a.trial_limit}\n"
                            f"TRACE_LEVEL = 1\n{extra}")
                r = h2h.timed(["taskset", "-c", a.core, a.lkh, p("par")], a.kill)
                if r is None or not os.path.exists(p("t")):
                    answers.append("timeout")
                    print(name, setting, f">{a.kill}", "-", sep="\t", file=sys.stderr, flush=True)
                    continue
                subprocess.check_call([a.io, "assemble", p("s"), p("t"), p("o")])
                text = open(p("o")).read()
                os.remove(p("t"))
                assert h2h.missing_from(text, strings) == 0, f"LKH answer misses strings on {name}"
                claimed = int(re.search(r"Cost\.min = (-?\d+)", r[2]).group(1)) - cities * hi + total
                assert len(text) <= claimed, f"rebuilt {len(text)} but LKH claims {claimed} on {name}"
                assert len(text) >= bound, f"shorter than the proven bound on {name}"
                answers.append(len(text))
                print(name, setting, f"{r[0]:.2f}", f"{r[1]:.0f}", sep="\t", file=sys.stderr, flush=True)
            print(name, cities, "yes" if small else "no", length, bound, *answers, sep="\t", flush=True)


if __name__ == "__main__":
    main()
