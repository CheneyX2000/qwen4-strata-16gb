#!/usr/bin/env python3
"""s4b_table.py - the first table of section 7, recomputed from the engine's request lines (s4b-serve-lines.txt).

Stdlib only:  python3 s4b_table.py [s4b-serve-lines.txt]
"""
import math
import os
import re
import statistics
import sys
from collections import defaultdict

PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "s4b-serve-lines.txt")
LINE = re.compile(r"^(s4b_[pm]\d):\d+:.*prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
                  r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)")


def gmean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))


def rows(reqs):
    """The table's rows for one start: decode tok/s at each point and the two prompt reads."""
    d = [r["decode"] for r in reqs]
    return {"Decode, first request": d[0],
            "Decode, five kinds (geometric mean)": gmean(d[1:6]),
            f"Decode after a {reqs[6]['prompt']:,}-token prompt": d[6],
            f"Decode after an {reqs[7]['prompt']:,}-token prompt": d[7],
            "Decode, the five kinds again after those": gmean(d[8:13]),
            f"Prompt read, {reqs[6]['prompt']:,} tokens": reqs[6]["read"],
            f"Prompt read, {reqs[7]['prompt']:,} tokens": reqs[7]["read"]}


def main():
    starts = defaultdict(list)
    for line in open(PATH, encoding="utf-8"):
        m = LINE.match(line)
        if m:
            starts[m[1]].append({"prompt": int(m[2]), "read": float(m[6]), "decode": float(m[9])})
    assert all(len(v) == 13 for v in starts.values()) and len(starts) == 6, {k: len(v) for k, v in starts.items()}
    table = {s: rows(v) for s, v in starts.items()}
    names = list(table["s4b_p1"])
    print(f"{'':44s} {'Plain':>8s} {'MTP':>8s}   MTP / plain, rounds 1-3")
    for n in names:
        p = statistics.median(table[f"s4b_p{i}"][n] for i in (1, 2, 3))
        m = statistics.median(table[f"s4b_m{i}"][n] for i in (1, 2, 3))
        ratios = ", ".join(f"{table[f's4b_m{i}'][n] / table[f's4b_p{i}'][n]:.2f}" for i in (1, 2, 3))
        print(f"{n:44s} {p:8.1f} {m:8.1f}   {ratios}")
    print("Medians of the three starts per arm; each round's ratio compares the two starts of that round.")


if __name__ == "__main__":
    main()
