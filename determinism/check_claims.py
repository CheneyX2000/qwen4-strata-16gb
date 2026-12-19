#!/usr/bin/env python3
"""check_claims.py - recompute every determinism count and speed in the post from reply-hashes.csv.

Stdlib only:  python3 check_claims.py [reply-hashes.csv]

Rows are matched by (set, item), never by position, so runs in reverse order compare question by question.
"Identical" means the same sha256 of the reply text. The request hashes are compared too, to show that both runs
were sent byte-identical prompts.
Speeds are completion_tokens / decode_ms, not the server's decode_tok_s: that one is rounded to 0.1, so the median
of 20 of them can fall exactly between two tenths and round the wrong way.
"""
import csv
import os
import statistics
import sys
from collections import defaultdict

PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "reply-hashes.csv")

# (section, what, runs, what the post says). Two runs: a pair. More: identical across all of them.
# first20: compare on the first 20 questions of a 40-question run (the 20-question set is their prefix).
CLAIMS = [
    ("5", "share auto kept (setup's config): Ultra, automatic slots", ["u_det_e4_b_ua", "u_det_e4_b_ub"], "0 of 40"),
    ("5", "share auto kept: Ultra, 2,276 slots", ["u_det_e4_b_fa", "u_det_e4_b_fb"], "0 of 40"),
    ("5", "share auto kept: hybrid, automatic slots", ["n_det_e4_b_na", "n_det_e4_b_nb"], "0 of 40"),
    ("5", "share auto kept: hybrid, 4,000 against 4,001 slots", ["n_det_e4_b_np", "n_det_e4_b_nq"], "0 of 40"),
    ("5", "share 0: Ultra, 2,276 slots", ["u_det_x2_p_fa", "u_det_x2_p_fb"], "40 of 40"),
    ("5", "share 0: hybrid, automatic slots", ["n_det_x2_p_na", "n_det_x2_p_nb"], "40 of 40"),
    ("5", "share 0: hybrid, 4,000 against 4,001 slots", ["n_det_x2_p_np", "n_det_x2_p_nq"], "40 of 40"),
    ("5", "share 0: hybrid, slot counts 250 apart (4,250 against 4,000)", ["n_det_x2_p_na", "n_det_x2_p_np"], "40 of 40"),
    ("5 table", "no GROUP_GATHER=0: automatic slots (2,482) against 2,276", ["u_det_m_rec_a", "u_det_x2_p_fa"], "1/20"),
    ("5 table", "no GROUP_GATHER=0: 2,276 slots, reverse order", ["u_det_f7_f_d", "u_det_x2_p_fa"], "0/20"),
    ("5 table", "GROUP_GATHER=0: 2,276 slots against automatic (2,479)", ["u_det_f7_f_a", "u_det_f7_f_b"], "20/20"),
    ("5 table", "GROUP_GATHER=0: 2,276 slots, reverse order", ["u_det_f7_f_a", "u_det_f7_f_c"], "20/20"),
    ("5", "GROUP_GATHER=0: 35 requests, six starts on 0.1.83 and four on 0.1.84",
     ["u_det_g_A1", "u_det_g_B1", "u_det_g_A2", "u_det_g_B2", "u_det_g_A3", "u_det_g_B3",
      "u_det_v_vA", "u_det_v_vR", "u_det_v_vB", "u_det_v_vF"], "byte-identical"),
    ("5", "no GROUP_GATHER=0: no drafting against the Control's MTP", ["u_det_s4c_s4c_plain", "u_det_s4c_s4c_ctl"],
     "the first question only"),
    ("5", "GROUP_GATHER=0: no drafting against the Control's MTP", ["u_det_s4d_s4d_plain", "u_det_s4d_s4d_ctl"], "the same 20"),
    ("5", "hybrid, default mode, share 0, two starts", ["n_def_g_p3a", "n_def_g_p3b"], "13 of 20 differed"),
    ("6 table", "every 0.1.83 and 0.1.84 run of the table, and REPEATABLE + --deterministic with share 0",
     ["u_det_dt_e83", "u_det_dt_e84", "u_det_rp_det", "u_det_dt_e83p0", "u_det_dt_e84p0", "u_det_dt_e84p0b",
      "u_def_rp_rep0", "u_def_rp_rep0b", "u_det_rp_repdet0"], "the same 20"),
    ("6", "0.1.79 (two starts) and 0.1.83 with the tier off", ["u_det_m2_r79_a", "u_det_m2_r79_b", "u_det_dt_e83t0"],
     "byte for byte"),
    ("6", "0.1.79 against 0.1.83 with the tier on", ["u_det_m2_r79_a", "u_det_dt_e83"], "differ"),
    ("6", "GROUP_GATHER=0: with (vA) and without (vF) --pcie-frac 0", ["u_det_v_vA", "u_det_v_vF"], "the same 35"),
    ("6", "STRATA_REPEATABLE=1 keeping setup's auto, two starts", ["u_def_rp_rep", "u_def_rp_rep2"], "0 of 20"),
    ("6", "with (vB) and without (e84p0) GROUP_GATHER=0, otherwise the same", ["u_det_v_vB", "u_det_dt_e84p0"], "0 of 20"),
    ("7", "full recipe: no drafting, the Control's MTP, our tuned MTP",
     ["u_det_s4d_s4d_plain", "u_det_s4d_s4d_ctl", "u_det_v_vB"], "the same 20"),
]

# (section, what, run, what the post says): median decode tok/s over the run's C-Eval replies
SPEEDS = [
    ("6 table", "0.1.79, --deterministic", "u_det_m2_r79_a", "109.3"),
    ("6 table", "0.1.83, --deterministic", "u_det_dt_e83", "73.9"),
    ("6 table", "0.1.84, --deterministic", "u_det_dt_e84", "74.1"),
    ("6 table", "0.1.84, --deterministic (window rp)", "u_det_rp_det", "73.7"),
    ("6 table", "0.1.83, --deterministic --pcie-frac 0", "u_det_dt_e83p0", "117.7"),
    ("6 table", "0.1.84, --deterministic --pcie-frac 0", "u_det_dt_e84p0", "116.7"),
    ("6 table", "0.1.84, --deterministic --pcie-frac 0, second start", "u_det_dt_e84p0b", "117.2"),
    ("6 table", "0.1.84, STRATA_REPEATABLE=1, share 0", "u_def_rp_rep0", "115.7"),
    ("6 table", "0.1.84, STRATA_REPEATABLE=1, share 0, second start", "u_def_rp_rep0b", "116.6"),
    ("7", "full recipe, no drafting", "u_det_s4d_s4d_plain", "72.0"),
    ("7", "full recipe, the Control's MTP", "u_det_s4d_s4d_ctl", "105.7"),
]

# (section, what, faster run, slower run, what the post says): per-question decode speed ratio
RATIOS = [
    ("6", "0.1.83 --pcie-frac 0 against forced 1, per question", "u_det_dt_e83p0", "u_det_dt_e83", "every answer faster, median 1.5"),
    ("6", "GROUP_GATHER=0 window: --pcie-frac 0 (vA) against forced 1 (vF), per request", "u_det_v_vA", "u_det_v_vF",
     "about 1.4 times"),
]


def load(path):
    runs = defaultdict(dict)
    for r in csv.DictReader(open(path, encoding="utf-8")):
        runs[r["label"]][(r["set"], r["item"])] = r
    return runs


def speed(r):
    return int(r["completion_tokens"]) / float(r["decode_ms"]) * 1000


def keys_of(runs, labels, n=None):
    ks = [k for k in runs[labels[0]] if all(k in runs[l] for l in labels[1:])]
    return ks[:n] if n else ks


def main():
    runs = load(PATH)
    print(f"{PATH}: {sum(len(v) for v in runs.values())} replies from {len(runs)} runs\n")
    print("Identical replies")
    for sec, what, labels, post in CLAIMS:
        missing = [l for l in labels if l not in runs]
        if missing:
            print(f"  section {sec}: {what}: MISSING {missing}")
            continue
        ks = keys_of(runs, labels)
        same = [k for k in ks if len({runs[l][k]["reply_sha256_16"] for l in labels}) == 1]
        req = all(len({runs[l][k]["request_sha16"] for l in labels}) == 1 for k in ks)
        sets = sorted({k[0] for k in ks})
        tag = "pair" if len(labels) == 2 else f"all {len(labels)} runs"
        extra = ""
        if 0 < len(same) < len(ks) and len(same) <= 3:
            extra = " (" + ", ".join(k[1] for k in same) + ")"
        print(f"  section {sec}: {what}\n      {len(same)}/{len(ks)} identical across {tag}{extra};"
              f" requests identical: {'yes' if req else 'NO'}; sets: {'+'.join(sets)}; post: {post}")
    print("\nDecode speed, median of the run's C-Eval replies (tok/s)")
    for sec, what, label, post in SPEEDS:
        v = [speed(r) for k, r in runs[label].items() if k[0] == "ceval"]
        print(f"  section {sec}: {what}: {statistics.median(v):.1f} over {len(v)} replies; post: {post}")
    print("\nPer-question speed ratios")
    for sec, what, fast, slow, post in RATIOS:
        ks = keys_of(runs, [fast, slow])
        q = sorted(speed(runs[fast][k]) / speed(runs[slow][k]) for k in ks)
        print(f"  section {sec}: {what}: median {statistics.median(q):.2f}, range {q[0]:.2f}-{q[-1]:.2f},"
              f" {sum(x > 1 for x in q)} of {len(q)} faster; post: {post}")


if __name__ == "__main__":
    main()
