#!/usr/bin/env python3
"""Re-derive the numbers of the placement post (blog C) that come from the agent runs of December 19 and from the
request sequences of December 20.

    python3 -I check_claims_c.py

Reads ../logs/agents-1219/results.jsonl (windows ag1-ag3: agU, agN, agC with passes F1, F2 and O; agM1-agM3 with pass
O), agents-ag4.jsonl (window ag4: agM4-agM7, pass O), decode-arms.jsonl (the decode runs of agM1, agM2, agM3 and agM6)
and engine-lines.txt (the engine's lines of every run). Each check prints the value the data give and the value the
post states; DIFF marks a mismatch. Rounding is half away from zero, done exactly (Fraction), so float error never
decides a half. Standard library only.

Arms: agM1 the hybrid with STRATA_PREFILL_CPU_SHARE=0; agM2 also the suffix and lookup drafters off; agM3 agM2 with
--deterministic; agM4 share 0 and --adapt-every 0; agM5 share 0 and --deterministic with the drafters on; agM6 share 0
and --pcie-frac 1; agM7 share 0 and --pcie-frac 0. Engine 0.1.83, one fresh start each.

d9547-replays.jsonl (windows d9547, d9547h, d9547s, d9547t and d9547u, engine 0.1.84): the same 14 requests in one
process per start, one at a time, temperature 0, answers by hash, with decode time. Settings: ultra-default (the
launcher's Ultra config: CPU share auto, no --deterministic); ultra-det (--deterministic --pcie-frac 0, CPU share 0);
ultra-recipe (ultra-det plus STRATA_PREFILL_GROUP_GATHER=0; two starts); ultra-recipe-mtp-only (--suffix-draft 0
--lookup-max-t 0); ultra-recipe-no-drafting (also without --mtp); hybrid-det (the NVFP4 hybrid, --deterministic, CPU
share 0, MTP with --spec 4 and the suffix and lookup drafters; two starts, the second in window d9547u);
hybrid-det-mtp-only (hybrid-det with --suffix-draft 0 --lookup-max-t 0); hybrid-det-frozen (hybrid-det with
--adapt-every 0); hybrid-det-mtp2 (hybrid-det with --spec 2); hybrid-det-mtp2-frozen (that with --adapt-every 0);
hybrid-det-mtp2-only (hybrid-det-mtp2 with --suffix-draft 0 --lookup-max-t 0, window d9547u);
hybrid-det-mtp2-only-frozen (that with --adapt-every 0); hybrid-det-no-drafting (without --mtp, --suffix-draft 0
--lookup-max-t 0) and hybrid-det-no-drafting-frozen (that with --adapt-every 0). d9547-engine-lines.txt has each start's engine lines: the start line, the deterministic-mode
line, the verify window and one cache line per request; lookups minus hits on that line are the missed experts that
were not read over PCIe, which run on the CPU.
"""
import json
import math
import os
import re
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
FAILED = []
REC = {}
for path in (os.path.join(HERE, "..", "logs", "agents-1219", "results.jsonl"), os.path.join(HERE, "agents-ag4.jsonl")):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        key = (r["label"], r["pass"], int(r["case"][1:]))
        assert key not in REC, key
        REC[key] = r


def F(x):
    return Fraction(repr(x))


def rnd(x, places=0):
    q = Fraction(10) ** places
    n = abs(Fraction(x)) * q
    k = int(n) + (1 if n - int(n) >= Fraction(1, 2) else 0)
    return Fraction(k if x >= 0 else -k) / q


def fmt(x, places=0):
    v = rnd(x, places)
    return f"{float(v):,.{places}f}"


def check(what, got, post):
    ok = got == post
    if not ok:
        FAILED.append(what)
    print(f"  {'ok  ' if ok else 'DIFF'} {what}: {got}" + ("" if ok else f"   (post: {post})"))


def main_steps(r):
    return [s for s in r["steps"] if s["kind"] == "main"]


def repeats(lab):
    """Pass O: turns of agents that also ran at the previous count, identical to that run's (as ag_an.py counts)."""
    ks = sorted(k for (l, p, k) in REC if l == lab and p == "O")
    same = tot = t0same = t0tot = full = agents = 0
    first_diff = []
    for prev, k in zip(ks, ks[1:]):
        a = {(s["agent"], s["turn"]): s["text"] for s in main_steps(REC[(lab, "O", prev)])}
        b = {(s["agent"], s["turn"]): s["text"] for s in main_steps(REC[(lab, "O", k)])}
        for i in range(prev):
            turns = sorted(t for (ai, t) in a if ai == i and (i, t) in b)
            if not turns:
                continue
            eq = [a[(i, t)] == b[(i, t)] for t in turns]
            agents += 1; same += sum(eq); tot += len(eq); t0tot += 1; t0same += eq[0]; full += all(eq)
            if not all(eq):
                first_diff.append(turns[eq.index(False)])
    return same, tot, t0same, t0tot, full, agents, first_diff


def reusing(r):
    per = {}
    for s in main_steps(r):
        if s["turn"] >= 1:
            per.setdefault(s["agent"], []).append((s["prompt_tokens"] or 0) - (s["cached_tokens"] or 0))
    return sorted(a for a, v in per.items() if v and max(v) <= 50)


BUILDS = (("agU", "Ultra"), ("agN", "hybrid"), ("agC", "Compact-v3"))
KS = (1, 2, 4, 6)
fmean = {(lab, k): (F(REC[(lab, "F1", k)]["wall"]) + F(REC[(lab, "F2", k)]["wall"])) / 2 for lab, _ in BUILDS for k in KS}
owall = {(lab, k): F(REC[(lab, "O", k)]["wall"]) for lab, _ in BUILDS for k in KS}

print("Section 5 and TL;DR: the agent suite, new conversations against replayed ones")
check("new conversations, seconds, Ultra / hybrid / Compact-v3",
      [" / ".join(fmt(fmean[(lab, k)]) for k in KS) for lab, _ in BUILDS],
      ["32 / 35 / 66 / 100", "24 / 26 / 43 / 66", "28 / 31 / 56 / 84"])
check("replayed, seconds, Ultra / hybrid / Compact-v3",
      [" / ".join(fmt(owall[(lab, k)]) for k in KS) for lab, _ in BUILDS],
      ["30 / 29 / 48 / 57", "23 / 22 / 35 / 47", "24 / 27 / 40 / 47"])
check("seconds replaying took off the 6-agent time, Ultra / Compact-v3 / hybrid",
      [fmt(fmean[(lab, 6)] - owall[(lab, 6)]) for lab in ("agU", "agC", "agN")], ["43", "37", "20"])
check("TL;DR: hybrid and Compact-v3 replayed at 6 agents; with new conversations",
      [fmt(owall[("agN", 6)]), fmt(owall[("agC", 6)]), fmt(fmean[("agN", 6)]), fmt(fmean[("agC", 6)])],
      ["47", "47", "66", "84"])
rep = {lab: repeats(lab) for lab in ("agU", "agC", "agN", "agM1", "agM2", "agM3", "agM4", "agM5", "agM6", "agM7")}
check("Ultra and Compact-v3: repeated turns with the same reply",
      [f"{rep[l][0]} of {rep[l][1]}" for l in ("agU", "agC")], ["28 of 28", "28 of 28"])
check("hybrid: repeated turns whose reply differed", f"{rep['agN'][1] - rep['agN'][0]} of {rep['agN'][1]}", "25 of 28")
check("hybrid: repeated agents whose first reply differed", f"{rep['agN'][3] - rep['agN'][2]} of {rep['agN'][3]}", "6 of 7")
check("Ultra at 6 agents, replayed: agents that continue a parked conversation", len(reusing(REC[("agU", "O", 6)])), 4)
reread_f = (REC[("agU", "F1", 6)]["reread_tokens"] + REC[("agU", "F2", 6)]["reread_tokens"]) / Fraction(2)
check("Ultra at 6 agents: prompt tokens re-read, replayed / new conversations (to the hundred)",
      [f"{REC[('agU', 'O', 6)]['reread_tokens']:,}", f"{int(rnd(reread_f / 100)) * 100:,}"], ["44,165", "132,800"])
check("hybrid at 6 agents, replayed: prompt tokens re-read", f"{REC[('agN', 'O', 6)]['reread_tokens']:,}", "78,111")

print("\nSections 1 and 3: where the hybrid's experts ran (engine lines)")
blocks = {}
for blk in open(os.path.join(HERE, "engine-lines.txt"), encoding="utf-8").read().split("=== ")[1:]:
    blocks[blk.split(" ", 1)[0]] = blk
HYB = ("agN", "agM1", "agM2", "agM3", "agM4", "agM5", "agM6", "agM7")
slots = [int(m) for lab in HYB for m in re.findall(r"expert cache (\d+) slots", blocks[lab])]
check("hybrid runs: expert cache slots", f"{min(slots):,}–{max(slots):,}", "3,924–3,948")
starts = sorted({m for lab in HYB for m in re.findall(r"PCIe share: start ([0-9.]+)", blocks[lab])})
check("hybrid runs with an automatic PCIe share: its start", starts, ["0.15"])
LINE = re.compile(r"hit rate: [0-9.]+% \((\d+) hits / (\d+) lookups\)(?:; (\d+) more read by the GPU over PCIe or from "
                  r"another GPU \([0-9.]+% of all (\d+) routed\))?")


def shares(lab):
    """Over the run's requests: shares of the routed experts found in the cache, read over PCIe, and missed in the
    cache without a PCIe read (on the CPU in default mode)."""
    cache = pcie = miss = routed = 0
    for m in LINE.finditer(blocks[lab]):
        hits, lookups, p = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        r = int(m.group(4)) if m.group(3) else lookups
        assert lookups + p == r
        cache += hits; pcie += p; miss += lookups - hits; routed += r
    return [Fraction(100 * x, routed) for x in (cache, pcie, miss)]


def pct(x):
    if x == 0:
        return "0"
    return "under 0.01%" if x < Fraction(1, 100) else f"{fmt(x, 1)}%"


ARMS = (("agM1", "default", "89.2% / 0.6% / 10.2%", "0 of 12"),
        ("agM2", "suffix and lookup drafters off", "89.5% / 0.5% / 10.0%", "0 of 12"),
        ("agM4", "--adapt-every 0", "58.0% / 2.4% / 39.5%", "4 of 12"),
        ("agM7", "--pcie-frac 0", "88.8% / 0 / 11.2%", "0 of 12"),
        ("agM6", "--pcie-frac 1", "90.5% / 9.3% / 0.2%", "12 of 12"),
        ("agM3", "--deterministic, drafters off", "90.7% / 9.3% / under 0.01%", "12 of 12"),
        ("agM5", "--deterministic, drafters on", "90.5% / 9.3% / 0.2%", "12 of 12"))
for lab, name, post_shares, post_rep in ARMS:
    check(f"{name}: routed experts in the cache / read over PCIe / missed, not read over PCIe",
          " / ".join(pct(x) for x in shares(lab)), post_shares)
    check(f"{name}: repeated turns identical", f"{rep[lab][0]} of {rep[lab][1]}", post_rep)
worst = max(Fraction(100 * (int(m.group(2)) - int(m.group(1))), int(m.group(4)))
            for lab in ("agM5", "agM6") for m in LINE.finditer(blocks[lab]) if m.group(3))
check("--pcie-frac 1 and deterministic with drafters on: the most missed without a PCIe read in one request",
      f"up to {fmt(worst)}%", "up to 2%")
check("--adapt-every 0: repeated agents that differed from their first reply on",
      f"{rep['agM4'][5] - rep['agM4'][4]} of {rep['agM4'][5]}, first difference at turn {sorted(set(rep['agM4'][6]))}",
      "2 of 3, first difference at turn [0]")
check("deterministic mode's start line: every missed expert on the GPU",
      all("every missed expert is computed on the GPU" in blocks[l] for l in ("agM3", "agM5")), True)

print("\nSection 3: decode, geometric mean of the five kinds, one run each (client tok/s, as the main post)")
dec = {}
for line in open(os.path.join(HERE, "decode-arms.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    dec.setdefault(r["label"][:-4], {})[r["case"]] = r["decode_tps"]
g = {lab: math.exp(sum(math.log(v) for v in d.values()) / len(d)) for lab, d in dec.items()}
assert all(len(d) == 5 for d in dec.values())
check("default / --pcie-frac 1 / drafters off / --deterministic drafters off",
      [fmt(g[l], 1) for l in ("agM1", "agM6", "agM2", "agM3")], ["183.8", "131.6", "174.7", "127.1"])
check("change: --pcie-frac 1 against the default; deterministic against drafters off",
      [f"{fmt(100 * (g['agM6'] / g['agM1'] - 1))}%", f"{fmt(100 * (g['agM3'] / g['agM2'] - 1))}%"], ["-28%", "-27%"])

print("\nSections 4 and 6 and TL;DR: the request sequence of #9547 in one process (windows d9547, d9547h, d9547s, "
      "d9547t, d9547u; engine 0.1.84)")
SEQ = {}
for line in open(os.path.join(HERE, "d9547-replays.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    SEQ.setdefault((r["setting"], r["start"]), []).append(r)
order = [r["case"] for r in SEQ[("ultra-recipe", 1)]]
check("every start sends the same 14 requests", all([r["case"] for r in v] == order for v in SEQ.values()), True)
check("the sequence: prompt 1 four times with another prompt between the 2nd and 3rd, prompt 2 likewise, the thinking "
      "prompt twice, the document, then one more round", " ".join(order), "P1 P1 Q P1 P2 P2 Q P2 T T L P1 P2 T")
check("the document, prompt tokens", f"{SEQ[('ultra-recipe', 1)][order.index('L')]['prompt_tokens']:,}", "3,732")
letters = {}
for case in ("P1", "P2", "T"):  # one letter per distinct answer, in the order the window ran the starts
    seen = {}
    for v in SEQ.values():
        for r in v:
            if r["case"] == case:
                seen.setdefault(r["answer_sha1_16"], "ABCDEFGHIJ"[len(seen)])
    letters[case] = seen


def seq_row(key):
    return " | ".join("".join(letters[c][r["answer_sha1_16"]] for r in SEQ[key] if r["case"] == c) for c in ("P1", "P2", "T"))


for name, keys, post in (
        ("Ultra, default", [("ultra-default", 1)], "AAAA | AAAA | BBC"),
        ("Ultra, --deterministic --pcie-frac 0, CPU share 0", [("ultra-det", 1)], "AAAA | AAAA | DDE"),
        ("the same plus GROUP_GATHER=0, two starts", [("ultra-recipe", 1), ("ultra-recipe", 2)], "AAAA | AAAA | AAA"),
        ("the same, MTP drafting only", [("ultra-recipe-mtp-only", 1)], "AAAA | AAAA | AAA"),
        ("the same, no drafting", [("ultra-recipe-no-drafting", 1)], "AAAA | AAAA | AAA")):
    check(f"{name}: prompt 1 x4 | prompt 2 x4 | thinking x3", sorted({seq_row(k) for k in keys}), [post])
check("no drafting: draft tokens offered", sorted({r["drafts_offered"] for r in SEQ[("ultra-recipe-no-drafting", 1)]}), [0])
p1 = [r for r in SEQ[("ultra-recipe", 1)] if r["case"] == "P1"]
check("Ultra: the second request reused ... of its ... prompt tokens", f"{p1[1]['cached_tokens']} of {p1[1]['prompt_tokens']}",
      "38 of 43")
th = [r for r in SEQ[("ultra-recipe", 1)] if r["case"] == "T"]
check("Ultra's thinking prompt: draft tokens offered, first time / next two (same answer)",
      ([r["drafts_offered"] for r in th], len({r["answer_sha1_16"] for r in th})), ([579, 575, 575], 1))
det_t = [r for r in SEQ[("ultra-det", 1)] if r["case"] == "T"]
check("without GROUP_GATHER=0: the thinking answer that changed is the one after the document",
      [r["answer_sha1_16"] == det_t[0]["answer_sha1_16"] for r in det_t] == [True, True, False]
      and order.index("L") < [i for i, c in enumerate(order) if c == "T"][2], True)
ENG = {}
for block in open(os.path.join(HERE, "d9547-engine-lines.txt"), encoding="utf-8").read().split("\n=== ")[1:]:
    head, _, body = block.partition("\n")
    m = re.match(r"(\S+) \(start (\d+)\)$", head)
    hl = [(int(h), int(lk)) for h, lk in re.findall(r"hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)", body)]
    ENG[(m.group(1), int(m.group(2)))] = {"cpu": [lk - h for h, lk in hl], "body": body,
                                          "window": sorted({int(w) for w in re.findall(r"verify: window up to (\d+) tokens", body)})}
check("every start has its engine lines, one cache line per request",
      sorted(ENG) == sorted(SEQ) and all(len(v["cpu"]) == 14 for v in ENG.values()), True)
HYB = (("drafting on: MTP (--spec 4), suffix and lookup, two starts", [("hybrid-det", 1), ("hybrid-det", 2)],
        "BBCD | BBBB | FFF", "0–12"),
       ("MTP only (--spec 4)", [("hybrid-det-mtp-only", 1)], "BBCD | BBBB | FFF", "0–12"),
       ("drafting on, cache frozen", [("hybrid-det-frozen", 1)], "EFFF | CCCD | GGG", "12–1,732"),
       ("MTP at --spec 2, suffix and lookup on", [("hybrid-det-mtp2", 1)], "BBBB | BBBB | FFF", "0"),
       ("the same, cache frozen", [("hybrid-det-mtp2-frozen", 1)], "BBBB | BBBB | HIH", "0–644"),
       ("MTP only at --spec 2", [("hybrid-det-mtp2-only", 1)], "BBBB | BBBB | FFF", "0"),
       ("MTP only at --spec 2, cache frozen", [("hybrid-det-mtp2-only-frozen", 1)], "BBBB | BBBB | FFF", "0"),
       ("no drafting", [("hybrid-det-no-drafting", 1)], "BBBB | BBBB | FFF", "0"),
       ("no drafting, cache frozen", [("hybrid-det-no-drafting-frozen", 1)], "BBBB | BBBB | FFF", "0"))


def span(v):
    return f"{min(v):,}" if min(v) == max(v) else f"{min(v):,}–{max(v):,}"


for name, keys, post_letters, post_cpu in HYB:
    check(f"Hybrid, {name}: prompt 1 x4 | prompt 2 x4 | thinking x3", sorted({seq_row(k) for k in keys}), [post_letters])
    check(f"Hybrid, {name}: misses run on the CPU, per request", span([c for k in keys for c in ENG[k]["cpu"]]), post_cpu)
check("every hybrid start in the data is in the table",
      sorted(k for _, keys, _, _ in HYB for k in keys) == sorted(k for k in SEQ if k[0].startswith("hybrid")), True)
NODRAFT = [k for _, keys, _, _ in HYB for k in keys if "no-drafting" in k[0]]
DRAFTED = [k for _, keys, _, _ in HYB for k in keys if "no-drafting" not in k[0]]
check("hybrid rows: draft tokens offered, with drafting (each start) / without",
      [all(sum(r["drafts_offered"] for r in SEQ[k]) > 0 for k in DRAFTED),
       sorted({r["drafts_offered"] for k in NODRAFT for r in SEQ[k]})], [True, [0]])
check("hybrid: starts with drafting", len(DRAFTED), 8)
TOP = [("hybrid-det", 1), ("hybrid-det", 2), ("hybrid-det-mtp-only", 1)]
check("hybrid: the first two rows, three fresh starts, give the same 14 answers in the same order",
      len({tuple(r["answer_sha1_16"] for r in SEQ[k]) for k in TOP}), 1)
ref ={r["case"]: r["answer_sha1_16"] for r in SEQ[NODRAFT[0]]}
first = {}
for r in SEQ[("hybrid-det", 1)]:
    first.setdefault(r["case"], r["answer_sha1_16"])
check("hybrid without drafting: every answer repeats, cache adapting or frozen; they are the first row's first answers",
      [all(r["answer_sha1_16"] == ref[r["case"]] for k in NODRAFT for r in SEQ[k]), ref == first], [True, True])
MTP2 = [("hybrid-det-mtp2-only", 1), ("hybrid-det-mtp2-only-frozen", 1)]
check("MTP only at --spec 2, cache adapting / frozen: every answer is the one without drafting",
      [all(r["answer_sha1_16"] == ref[r["case"]] for r in SEQ[k]) for k in MTP2], [True, True])
check("MTP only at --spec 2, cache adapting / frozen: draft tokens offered, accepted",
      [[f"{sum(r['drafts_offered'] for r in SEQ[k]):,}", f"{sum(r['drafts_accepted'] for r in SEQ[k]):,}"] for k in MTP2],
      [["2,801", "2,656"], ["2,801", "2,656"]])
fz = [r for r in SEQ[("hybrid-det-frozen", 1)] if r["case"] in ("P1", "P2", "T")]
check("drafting on, cache frozen: answers in the table that differ from no drafting",
      f"{sum(r['answer_sha1_16'] != ref[r['case']] for r in fz)} of {len(fz)}", "11 of 11")
per = set()
for k in NODRAFT:
    routed = [int(x) for x in re.findall(r"of all (\d+) routed", ENG[k]["body"])]
    per |= {Fraction(n, r["decode_tokens"] * 40) for n, r in zip(routed, SEQ[k])}
check("section 1: routed experts per decoded token in each of the 40 layers (hybrid without drafting)",
      sorted({int(x) if x.denominator == 1 else float(x) for x in per}), [8])
check("deterministic mode's start line (every hybrid start): every missed expert is computed on the GPU",
      all("every missed expert is computed on the GPU" in v["body"] for k, v in ENG.items() if k[0].startswith("hybrid")), True)
ADAPT = [("hybrid-det", 1), ("hybrid-det", 2), ("hybrid-det-mtp-only", 1), ("hybrid-det-mtp2", 1),
         ("hybrid-det-mtp2-only", 1)]
FROZEN = [("hybrid-det-frozen", 1), ("hybrid-det-mtp2-frozen", 1), ("hybrid-det-mtp2-only-frozen", 1)]
check("starts with drafting: cache adapting and frozen together are all of them", sorted(ADAPT + FROZEN), sorted(DRAFTED))
check("misses run on the CPU: the most in one request without drafting / drafting, cache adapting / drafting, frozen",
      [max(max(ENG[k]["cpu"]) for k in NODRAFT), max(max(ENG[k]["cpu"]) for k in ADAPT),
       f"{max(max(ENG[k]['cpu']) for k in FROZEN):,}"], [0, 12, "1,732"])
check("MTP only at --spec 2: misses run on the CPU, cache adapting and frozen, all requests",
      sorted({c for k in MTP2 for c in ENG[k]["cpu"]}), [0])
pairs = [(c > 0, r["answer_sha1_16"] != ref[r["case"]]) for k in DRAFTED for r, c in zip(SEQ[k], ENG[k]["cpu"])]
check("starts with drafting: requests with misses on the CPU whose answer differs from no drafting; requests without",
      [f"{sum(m and d for m, d in pairs)} of {sum(m for m, _ in pairs)}",
       f"{sum((not m) and d for m, d in pairs)} of {sum(not m for m, _ in pairs)}"], ["21 of 54", "0 of 58"])
check("verify window, tokens at most: MTP alone at --spec 4 / with suffix and lookup (two starts) / MTP alone at "
      "--spec 2 (cache adapting, frozen) / --spec 2 with suffix and lookup",
      [ENG[("hybrid-det-mtp-only", 1)]["window"], ENG[("hybrid-det", 1)]["window"], ENG[("hybrid-det", 2)]["window"],
       ENG[MTP2[0]]["window"], ENG[MTP2[1]]["window"], ENG[("hybrid-det-mtp2", 1)]["window"]],
      [[4], [12], [12], [2], [2], [12]])


def gm_decode(key):  # geometric mean over the requests of decode tokens per second
    v = [r["decode_tokens"] * 1000 / r["decode_ms"] for r in SEQ[key]]
    return math.exp(sum(math.log(x) for x in v) / len(v))


hd = [gm_decode(("hybrid-det", 1)), gm_decode(("hybrid-det", 2))]
hm4, hm2 = gm_decode(("hybrid-det-mtp-only", 1)), gm_decode(("hybrid-det-mtp2-only", 1))
hn = gm_decode(("hybrid-det-no-drafting", 1))
u = [gm_decode(("ultra-recipe", 1)), gm_decode(("ultra-recipe", 2))]


def rng(v, suffix=""):
    a, b = fmt(min(v)), fmt(max(v))
    return a + suffix if a == b else f"{a}–{b}{suffix}"


check("hybrid in deterministic mode, decode cost against all drafters on (two starts): MTP alone at --spec 2 with the "
      "cache adapting; no drafting (geometric means over the 14 requests)",
      [rng([100 * (1 - hm2 / x) for x in hd], "%"), rng([100 * (1 - hn / x) for x in hd], "%")], ["15–16%", "38–39%"])
check("decode tok/s, geometric means: hybrid with all drafters on (two starts) / MTP alone at --spec 4 / MTP alone at "
      "--spec 2 / no drafting; Ultra with section 6's settings and drafting, two starts",
      [rng(hd), fmt(hm4), fmt(hm2), fmt(hn), rng(u)], ["127–128", "127", "108", "78", "113–115"])


def fisher(a, n1, c, n2):  # two-sided Fisher exact test for a/n1 against c/n2 identical
    k, tot = a + c, math.comb(n1 + n2, a + c)
    pr = [Fraction(math.comb(n1, x) * math.comb(n2, k - x), tot) for x in range(max(0, k - n2), min(k, n1) + 1)]
    p0 = Fraction(math.comb(n1, a) * math.comb(n2, k - a), tot)
    return sum(x for x in pr if x <= p0)


check("main post's replays: MTP and suffix 10/15 against none 19/19; against MTP only 14/15 (Fisher p)",
      [fmt(fisher(10, 15, 19, 19), 2), fmt(fisher(10, 15, 14, 15), 2)], ["0.01", "0.17"])

print()
print("all checks agree with the post" if not FAILED else f"{len(FAILED)} mismatches: {FAILED}")
