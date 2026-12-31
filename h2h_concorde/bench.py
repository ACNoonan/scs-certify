#!/usr/bin/env python3
"""scs-certify (default and --exact) vs Concorde, an exact TSP solver.

    python3 bench.py --concorde PATH --scs-certify PATH --io PATH --refseq DIR --theirs DIR --extra DIR

Fixed before the first run:
  - Cases: every h2h dataset with at most 3,000 required strings, the two 1,000-read inputs of
    practical-scs-2opt, and three 54-string adversarial instances (DIR for --extra).
  - Concorde gets the symmetric form (two cities per string, plus a depot) and no hint of our
    answer or bound. The clock covers Concorde only, not the conversion.
  - One run each, pinned to one core, 300 s limit. Only a finished Concorde run counts as proof.
  - A Concorde tour is accepted if it uses all in/out pairs and its rebuilt string contains
    every input and is no longer than the tour says.
"""
import argparse, glob, importlib.util, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "..", rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


h2h = load("h2h", "h2h_lazy_scs/bench.py")
lkh = load("lkhb", "h2h_lkh/bench.py")
NAMES = {"HTT_SpCas9_23nt", "SARS2_reads_3k_r100", "Ecoli_30kb_10x_r150", "Chukhin_r4_P8",
         "Chukhin_r6_P21", "LocalTrap_k8", "HiFi_VNTR_n500_r1000"}


def cases(a):
    for path in sorted(glob.glob(a.extra + "/*.txt")) + sorted(glob.glob(a.theirs + "/*_n1000_*.txt")):
        yield os.path.basename(path)[:-4], open(path).read().split()
    for name, s in h2h.datasets(a.refseq):
        if name in NAMES:
            yield name, s


def symmetric(atsp, path):
    """Cities 0..N-1 are 'in' ends, N..2N-1 'out' ends. Returns (N, K)."""
    rows = [list(map(int, l.split())) for l in
            open(atsp).read().split("EDGE_WEIGHT_SECTION\n")[1].strip().split("\n")]
    n, k = len(rows), 5 * (max(map(max, rows)) + 1)
    far = 3 * k
    with open(path, "w") as f:
        f.write(f"NAME: s\nTYPE: TSP\nDIMENSION: {2 * n}\nEDGE_WEIGHT_TYPE: EXPLICIT\n"
                "EDGE_WEIGHT_FORMAT: FULL_MATRIX\nEDGE_WEIGHT_SECTION\n")
        for j in range(n):
            f.write(" ".join(["0" if i == j else str(far) for i in range(n)]
                             + ["0" if i == j else str(k + rows[i][j]) for i in range(n)]) + "\n")
        for i in range(n):
            f.write(" ".join(["0" if i == j else str(k + rows[i][j]) for j in range(n)]
                             + ["0" if i == j else str(far) for j in range(n)]) + "\n")
        f.write("EOF\n")
    return n, k


def main():
    ap = argparse.ArgumentParser()
    for x in ("--concorde", "--scs-certify", "--io", "--refseq", "--theirs", "--extra"):
        ap.add_argument(x, required=True)
    ap.add_argument("--limit", type=float, default=300)
    ap.add_argument("--core", default="2")
    ap.add_argument("--only")
    a = ap.parse_args()
    pin = ["taskset", "-c", a.core]
    exe = {k: os.path.abspath(getattr(a, k)) for k in ("concorde", "scs_certify", "io")}
    print("dataset\tstrings\tconcorde_opt\tdefault_len\tdefault_lb\texact_len\texact_lb")
    print("dataset\tconcorde_s\tdefault_s\texact_s", file=sys.stderr)
    todo = [(n, s) for n, s in cases(a) if not a.only or re.search(a.only, n)]
    home = os.getcwd()
    for name, strings in todo:
        nodes = lkh.required(strings)
        with tempfile.TemporaryDirectory(dir=home) as td:
            os.chdir(td)
            open("s", "w").write("\n".join(nodes) + "\n")
            open("raw", "w").write("\n".join(strings) + "\n")
            _, hi, total = map(int, subprocess.check_output([exe["io"], "matrix", "s", "a"]).split())
            n, k = symmetric("a", "t.tsp")
            ours, secs = [], []
            for flags in ([], ["--exact"]):
                r = h2h.timed(pin + [exe["scs_certify"], "raw", "--out", "o"] + flags, a.limit)
                if r is None:
                    ours += ["timeout", "-"]
                    secs.append(f">{a.limit:.0f}")
                    continue
                text = open("o").read().rstrip("\n")
                assert h2h.missing_from(text, strings) == 0, name
                ours += [len(text), int(re.search(r"lower_bound:\s+(\d+)", r[3]).group(1))]
                secs.append(f"{r[0]:.3f}")
            # Concorde exits 255 even on success; "Optimal Solution" below is the real test.
            r = h2h.timed(pin + ["sh", "-c", '"$0" -x -s 99 -o sol t.tsp; true', exe["concorde"]], a.limit)
            if r is None:
                opt, ct = "timeout", f">{a.limit:.0f}"
                subprocess.run(["pkill", "-x", "concorde"])
            else:
                claimed = float(re.search(r"Optimal Solution:\s+([\d.]+)", r[2]).group(1))
                t = list(map(int, open("sol").read().split()))[1:]
                assert sorted(t) == list(range(2 * n))
                if abs(t[0] - t[1]) != n:
                    t = t[1:] + t[:1]
                assert all(abs(t[i] - t[i + 1]) == n for i in range(0, 2 * n, 2)), "pair split"
                order = [x % n for x in t[::2]]
                open("tour", "w").write("TOUR_SECTION\n" + "\n".join(str(x + 1) for x in order) + "\n-1\n")
                subprocess.check_call([exe["io"], "assemble", "s", "tour", "o"])
                text = open("o").read()
                opt = round(claimed) - n * k - n * hi + total
                assert h2h.missing_from(text, strings) == 0 and len(text) <= opt, (name, len(text), opt)
                ct = f"{r[0]:.3f}"
                for length, lb in (ours[:2], ours[2:]):
                    if length != "timeout":
                        assert lb <= opt <= length, f"bound or optimum wrong on {name}: {ours} {opt}"
            print(name, len(nodes), opt, *ours, sep="\t", flush=True)
            print(name, ct, *secs, sep="\t", file=sys.stderr, flush=True)
            os.chdir(home)


if __name__ == "__main__":
    main()
