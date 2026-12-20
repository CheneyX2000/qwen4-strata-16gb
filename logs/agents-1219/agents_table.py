#!/usr/bin/env python3
"""Recompute the agent numbers of sections 3 and 8 (December 19) from results.jsonl, and check them against the post.

results.jsonl has one line per run of K concurrent agents, written by bench/agents2.py: label (the build or arm), pass,
case (kK), wall seconds, and every request with its timings, token counts and reply text. Passes F1 and F2 use new
conversations (seed bases 1 and 2); pass O is the original agent test, which replays the same conversations in every
run. Within one build, the passes ran in one server process in the order F1, O, F2, each over K = 1, 2, 4, 6.
Labels: agU is Ultra, agN the hybrid and agC Compact-v3, in default mode with the launcher's Ultra 256K config
otherwise, as in section 3. agM1 to agM3 are the hybrid with STRATA_PREFILL_CPU_SHARE=0 (M1), also with the suffix
drafter and prompt lookup off (M2), and also with --deterministic (M3), pass O at K = 1, 2, 4 only.
Engine 0.1.83, December 19. Start lines: logs/start-lines.txt, under ag/.
Run: python3 -I logs/agents-1219/agents_table.py [results.jsonl]      (standard library only)
"""
import json
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results.jsonl")
REC = {}
for line in open(PATH, encoding="utf-8"):
    r = json.loads(line)
    key = (r["label"], r["pass"], int(r["case"][1:]))
    assert key not in REC, key
    REC[key] = r
BUILDS = (("agU", "Ultra"), ("agN", "Hybrid"), ("agC", "Compact-v3"))
KS = (1, 2, 4, 6)
FAILED = []


def check(what, got, want):
    ok = got == want
    if not ok:
        FAILED.append(what)
    print(f"  {'ok' if ok else 'MISMATCH'}  {what}: {got}" + ("" if ok else f" (post: {want})"))


def dec(x):
    """The logged decimal, exactly (walls are logged to 2 places, timings to 3)."""
    return Fraction(repr(x))


def half_up(x, places=0):
    """Round half away from zero, as the post does."""
    q = Fraction(10) ** places
    n = abs(x) * q
    k = int(n) + (1 if n - int(n) >= Fraction(1, 2) else 0)
    return Fraction(k if x >= 0 else -k) / q


def fmt(x, places):
    return f"{float(half_up(x, places)):.{places}f}"


def wall(lab, p, k):
    return dec(REC[(lab, p, k)]["wall"])


def mean_f(lab, k):
    return (wall(lab, "F1", k) + wall(lab, "F2", k)) / 2


def main_steps(r):
    return [s for s in r["steps"] if s["kind"] == "main"]


def reusing(r):
    """Agents whose turns 1-3 each re-read at most 50 prompt tokens, i.e. that continued a parked conversation."""
    per = {}
    for s in main_steps(r):
        if s["turn"] >= 1:
            per.setdefault(s["agent"], []).append((s["prompt_tokens"] or 0) - (s["cached_tokens"] or 0))
    return sorted(a for a, v in per.items() if max(v) <= 50)


def identical_turns(lab):
    """Pass O: the agents that also ran at the previous K, turn by turn, against their replies there."""
    ks = sorted(k for (l, p, k) in REC if l == lab and p == "O")
    same = total = 0
    for prev, k in zip(ks, ks[1:]):
        a = {(s["agent"], s["turn"]): s["text"] for s in main_steps(REC[(lab, "O", prev)])}
        b = {(s["agent"], s["turn"]): s["text"] for s in main_steps(REC[(lab, "O", k)])}
        for key in a:
            if key in b:
                total += 1
                same += a[key] == b[key]
    return f"{same} of {total}"


print("Section 3, 'Agents': total seconds with new conversations in every run, the mean of passes F1 and F2\n")
print("| Total seconds | 1 agent | 2 agents | 4 agents | 6 agents |")
print("|---|---|---|---|---|")
rows = {"F": {}, "O": {}}
for lab, name in BUILDS:
    rows["F"][lab] = [fmt(mean_f(lab, k), 0) for k in KS]
    rows["O"][lab] = [fmt(wall(lab, "O", k), 0) for k in KS]
    print(f"| {name} | " + " | ".join(rows["F"][lab]) + " |")
print("\nSection 8, the replayed suite (pass O), total seconds for 1 / 2 / 4 / 6 agents:")
for lab, name in BUILDS:
    print(f"  {name:11} " + " / ".join(rows["O"][lab]))
print("\nPer run (F1 / F2 / O):")
for lab, name in BUILDS:
    print(f"  {name:11} " + "   ".join(f"k{k} " + " / ".join(f"{float(wall(lab, p, k)):.2f}" for p in ("F1", "F2", "O"))
                                      for k in KS))

print("\nChecks against the post:")
check("section 3, Ultra / hybrid / Compact-v3", [rows["F"][lab] for lab, _ in BUILDS],
      [["32", "35", "66", "100"], ["24", "26", "43", "66"], ["28", "31", "56", "84"]])
check("section 3, the hybrid is the fastest at every agent count",
      all(mean_f("agN", k) < min(mean_f("agU", k), mean_f("agC", k)) for k in KS), True)
for other, want in (("agU", "1.50–1.52"), ("agC", "1.27–1.31")):
    r = [mean_f(other, k) / mean_f("agN", k) for k in (4, 6)]
    check(f"{dict(BUILDS)[other]} time / hybrid time at 4–6 agents", f"{fmt(min(r), 2)}–{fmt(max(r), 2)}", want)
shares = []
for lab, _ in BUILDS:
    for p in ("F1", "F2"):
        for k in (4, 6):
            m = main_steps(REC[(lab, p, k)])
            shares.append(sum(dec(s["ttft"]) for s in m) / sum(dec(s["total"]) for s in m))
print(f"  (time to first token / time of the agents' turns at 4–6 agents: {fmt(min(shares), 3)}–{fmt(max(shares), 3)})")
check("the first token's wait is over nine tenths of the turns' time at 4–6 agents", min(shares) > Fraction(9, 10), True)
check("no agent continues a parked conversation in passes F1 and F2",
      [key for key, r in REC.items() if key[1] in ("F1", "F2") and reusing(r)], [])
for lab, name in BUILDS:
    extra = (REC[(lab, "F1", 1)]["reread_tokens"] - REC[(lab, "F2", 1)]["reread_tokens"])
    print(f"  ({name}: the first run's 1-agent case reads {extra:,} more prompt tokens than the second's)")
check("the first run's 1-agent case also reads the shared system prompt (over 15,000 more tokens, every build)",
      all(REC[(lab, "F1", 1)]["reread_tokens"] - REC[(lab, "F2", 1)]["reread_tokens"] > 15000 for lab, _ in BUILDS), True)
check("section 8, the replayed suite at 6 agents, seconds: Ultra / hybrid / Compact-v3",
      [rows["O"][lab][-1] for lab, _ in BUILDS], ["57", "47", "47"])
check("section 8, pass O, repeated turns with the same reply: Ultra / Compact-v3 / hybrid",
      [identical_turns(l) for l in ("agU", "agC", "agN")], ["28 of 28", "28 of 28", "3 of 28"])
check("pass O, agents continuing a parked conversation at K = 2 / 4 / 6: Ultra",
      [reusing(REC[("agU", "O", k)]) for k in (2, 4, 6)], [[0], [0, 1], [0, 1, 2, 3]])
check("the same for Compact-v3", [reusing(REC[("agC", "O", k)]) for k in (2, 4, 6)], [[0], [0, 1], [0, 1, 2, 3]])
check("the same for the hybrid", [reusing(REC[("agN", "O", k)]) for k in (2, 4, 6)], [[], [], [0]])
check("section 8, the hybrid's arms: repeated turns with the same reply, M1 / M2 / M3",
      [identical_turns(l) for l in ("agM1", "agM2", "agM3")], ["0 of 12", "0 of 12", "12 of 12"])
check("M3 (--deterministic) continues parked conversations as Ultra does, at K = 2 / 4",
      [reusing(REC[("agM3", "O", k)]) for k in (2, 4)], [[0], [0, 1]])
gap = max(abs(wall(lab, "F1", k) - wall(lab, "F2", k)) for lab, _ in BUILDS for k in (2, 4, 6))
check("largest difference between a build's two runs at 2–6 agents, seconds (post: up to 7)", fmt(gap, 0), "7")
tpt = [Fraction(sum(s["completion_tokens"] for s in main_steps(REC[(lab, p, 6)])), len(main_steps(REC[(lab, p, 6)])))
       for lab, _ in BUILDS for p in ("F1", "F2")]
check("reply tokens per turn at 6 agents, both runs, all three builds", f"{fmt(min(tpt), 0)}–{fmt(max(tpt), 0)}", "63–104")
print("\n" + ("all checks agree with the post" if not FAILED else f"{len(FAILED)} MISMATCH: {FAILED}"))
sys.exit(1 if FAILED else 0)
