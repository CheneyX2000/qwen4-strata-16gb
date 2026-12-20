#!/usr/bin/env python3
"""Re-derive the numbers of the quality post (../quality.md) from the data in this folder.

    python3 -I check_claims_b.py [--runs DIR] [--npz FILE]

DIR   default runs/: results.jsonl (task runs, December 15), h2_results_1217.jsonl (AlignBench rounds 4-6),
      judge_all.jsonl (rounds 1-3, MT-Bench, same-model nulls), judge_s345.jsonl (rounds 4-6).
FILE  default kl2_positions.npz: the per-position table of the logits comparison (December 16).

The files here are the public copy: no question, answer key or reply text. Where a check compared replies or extracted
answers, it compares the keys that stand for them (reply_key, pred_key, bfcl_key; see README.md); where it measured a
reply's length, it reads content_chars. Run on our unredacted files, the script gives the same output.

Every check prints the value the data give and the value the post states; DIFF marks a mismatch at the post's
precision.  The rules follow the analysis scripts of the runs: analyze.py (paired bootstrap over items, 4,000
resamples, seed 0, percentiles at index 100 and 3900), noise_table.py, judge_pool.py and pool_cats.py (index 3899).
Standard library only (the npz reader handles 1-D little-endian arrays), so it runs without numpy.
"""
import argparse, array, ast, collections, hashlib, json, math, os, random, struct, zipfile
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
HERE_RUNS = os.path.join(HERE, "runs")
HERE_NPZ = os.path.join(HERE, "kl2_positions.npz")
TASKS9 = ["mmlupro", "ceval", "mgsm_zh", "mgsm_en", "lcb", "bfcl", "lcb_agent", "ruler", "longbench2"]
FAILS = []


def r1(x):
    """Round half away from zero at one decimal, exactly (Fraction), so float error never decides a half."""
    f = Fraction(x).limit_denominator(10 ** 9) * 10
    n = math.floor(abs(f) + Fraction(1, 2))
    return math.copysign(n, f) / 10 if n else 0.0


def r0(x):
    """Round half away from zero to an integer, exactly."""
    f = Fraction(x).limit_denominator(10 ** 9)
    n = math.floor(abs(f) + Fraction(1, 2))
    return int(math.copysign(n, f)) if n else 0


def check(name, got, want):
    ok = got == want
    if not ok:
        FAILS.append(name)
    print(f"  {'ok  ' if ok else 'DIFF'} {name}: data {got} | post {want}")


# ---------------------------------------------------------------- task runs (analyze.py rules)
def load_rows(paths):
    rows = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if r.get("error"):
                continue
            rows[(r["task"], str(r["id"]), r["label"], r.get("sample", 0))] = r
    return rows


def reply(r):
    """What stands for the reply: its key in the public copy, else the text with its tool calls and final code."""
    if "reply_key" in r:
        return r["reply_key"]
    return hashlib.md5((r.get("content", "") + json.dumps(r.get("tool_calls")) + str(r.get("final_code"))).encode()).hexdigest()


def pred(r):
    """The extracted answer, or its key in the public copy (None where none was extracted)."""
    return r["pred_key"] if "pred_key" in r else r.get("g_pred")


def chars(r):
    """The reply's length in characters."""
    return r["content_chars"] if "content_chars" in r else len(r.get("content") or "")


def boot_ci(diffs, n_boot=4000, seed=0):
    rnd = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rnd.choice(diffs) for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def pairs_of(rows, task, a, b, keep=None):
    out = []
    for (t, i, lab, s), ra in rows.items():
        if t != task or lab != a:
            continue
        rb = rows.get((t, i, b, s))
        if rb is None or ra.get("score") is None or rb.get("score") is None:
            continue
        if keep and not keep(ra, rb):
            continue
        out.append((float(ra["score"]), float(rb["score"]), ra, rb))
    return out


def summary(pairs):
    d = [x - y for x, y, *_ in pairs]
    lo, hi = boot_ci(d)
    n = len(pairs)
    return dict(n=n, a=100 * sum(x for x, *_ in pairs) / n, b=100 * sum(y for _, y, *_ in pairs) / n,
                d=100 * sum(d) / n, lo=100 * lo, hi=100 * hi,
                only_a=sum(1 for x, y, *_ in pairs if x > y), only_b=sum(1 for x, y, *_ in pairs if y > x))


def fmt_ci(s):
    return f"{r1(s['d']):+.1f} [{r1(s['lo']):+.1f}, {r1(s['hi']):+.1f}]"


def section3(rows):
    print("\n§3 table: hybrid (n_det) against Ultra (u_det)")
    want = {  # n, hybrid, ultra, diff [ci], only hybrid / only ultra
        "mmlupro": (560, "79.6", "80.0", "-0.4 [-3.0, +2.3]", "29 / 31"),
        "ceval": (560, "89.6", "88.9", "+0.7 [-1.4, +2.9]", "21 / 17"),
        "mgsm_zh": (250, "91.2", "92.0", "-0.8 [-3.6, +2.0]", "6 / 8"),
        "mgsm_en": (250, "96.8", "96.8", "+0.0 [-2.4, +2.4]", "5 / 5"),
        "lcb": (100, "60.0", "54.0", "+6.0 [-2.0, +14.0]", "11 / 5"),
        "bfcl": (837, "78.9", "76.9", "+1.9 [-0.7, +4.4]", "68 / 52"),
        "lcb_agent": (32, "46.9", "46.9", "+0.0 [-18.8, +18.8]", "4 / 4"),
        "ruler": (120, "96.7", "99.2", "-2.5 [-6.7, +0.8]", "1 / 4"),
        "longbench2": (160, "54.4", "49.4", "+5.0 [-1.3, +11.3]", "18 / 10"),
    }
    allp = []
    for t in TASKS9:
        p = pairs_of(rows, t, "n_det", "u_det")
        allp.append(p)
        s = summary(p)
        w = want[t]
        got = (s["n"], f"{r1(s['a']):.1f}", f"{r1(s['b']):.1f}", fmt_ci(s), f"{s['only_a']} / {s['only_b']}")
        check(t, got, w)
    flat = [x for p in allp for x in p]
    s = summary(flat)
    check("pooled, items concatenated in table order", (s["n"], fmt_ci(s), f"{s['only_a']} / {s['only_b']}"),
          (2869, "+0.9 [-0.2, +2.1]", "163 / 136"))
    # stratified: resample within each benchmark, so each keeps its size
    rnd = random.Random(0)
    ds = [[x - y for x, y, *_ in p] for p in allp]
    n = sum(len(d) for d in ds)
    bs = sorted(sum(sum(rnd.choice(d) for _ in range(len(d))) for d in ds) / n for _ in range(4000))
    print(f"  info pooled, stratified bootstrap: [{r1(100 * bs[100]):+.1f}, {r1(100 * bs[3900]):+.1f}]")
    return allp


def section3_bullets(rows):
    print("\n§3 bullets")
    ag = [(ra, rb) for *_, ra, rb in pairs_of(rows, "lcb_agent", "n_det", "u_det")]
    sub = (sum(bool(ra.get("g_submitted")) for ra, _ in ag), sum(bool(rb.get("g_submitted")) for _, rb in ag))
    turns = (r1(sum(ra.get("g_turns") or 0 for ra, _ in ag) / len(ag)), r1(sum(rb.get("g_turns") or 0 for _, rb in ag) / len(ag)))
    bad = (sum(ra.get("g_bad_calls") or 0 for ra, _ in ag), sum(rb.get("g_bad_calls") or 0 for _, rb in ag))
    check("agent submissions hybrid / Ultra", sub, (16, 18))
    check("agent mean turns", turns, (5.9, 5.6))
    check("agent malformed tool calls", bad, (0, 0))
    bf = pairs_of(rows, "bfcl", "n_det", "u_det")
    def why(r):
        w = r.get("g_why") or ""
        return "count" if " calls for " in w else "mismatch" if w == "mismatch" else "other"
    cnt = {side: collections.Counter(why(r) for *_, ra, rb in bf for r in [ra if side == 0 else rb] if not r["score"]) for side in (0, 1)}
    check("BFCL wrong number of calls", (cnt[0]["count"], cnt[1]["count"]), (69, 81))
    check("BFCL wrong arguments or function", (cnt[0]["mismatch"], cnt[1]["mismatch"]), (64, 64))
    print(f"  info BFCL other failures (no reason recorded): {cnt[0]['other']} / {cnt[1]['other']}")
    ru = [(ra, rb) for x, y, ra, rb in pairs_of(rows, "ruler", "n_det", "u_det") if x != y]
    kinds = collections.Counter(ra.get("g_kind") for ra, _ in ru)
    print(f"  info RULER discordant items by kind: {sorted(kinds.items())}")
    check("RULER discordant items", len(ru), 5)
    lb = pairs_of(rows, "longbench2", "n_det", "u_det")
    cut = (sum(ra.get("finish") == "length" for *_, ra, rb in lb), sum(rb.get("finish") == "length" for *_, ra, rb in lb))
    check("LongBench cut at the answer limit", cut, (31, 45))
    lbk = [p for p in lb if p[2].get("finish") != "length" and p[3].get("finish") != "length"]
    s = summary(lbk)
    check("LongBench, neither cut", (s["n"], fmt_ci(s)), (107, "-0.9 [-7.5, +4.7]"))
    print("  default-mode subsets, n_def against u_def")
    want = {"ceval": (300, "+1.3 [-1.7, +4.3]"), "bfcl": (399, "+2.3 [-2.0, +6.5]"),
            "ruler": (40, "+5.0 [+0.0, +12.5]"), "lcb": (40, "-7.5 [-20.0, +5.0]")}
    for t, w in want.items():
        s = summary(pairs_of(rows, t, "n_def", "u_def"))
        check(f"default {t}", (s["n"], fmt_ci(s)), w)
    inc = []
    for t in want:
        for a, b in (("n_def", "n_det"), ("u_def", "u_det")):
            s = summary(pairs_of(rows, t, a, b))
            inc.append(s["lo"] <= 0 <= s["hi"])
            print(f"  info {t} {a} - {b}: n {s['n']} {fmt_ci(s)}")
    check("mode comparisons that include zero", f"{sum(inc)}/{len(inc)}", "8/8")
    # identical C-Eval answers across deterministic restarts
    h = reply
    rep = {}
    for a, b in (("n_det_r2", "n_det"), ("n_det_r3", "n_det"), ("n_det_r3", "n_det_r2"), ("u_det_r2", "u_det"),
                 ("u_det_r3", "u_det_r2"), ("u_det_r3", "u_det"), ("u_det_a0_h2", "u_det_a0_h1")):
        pr = [(ra, rb) for (t, i, lab, s), ra in rows.items() if t == "ceval" and lab == a
              for rb in [rows.get((t, i, b, s))] if rb]
        rep[a, b] = (sum(h(x) == h(y) for x, y in pr), sum(str(pred(x)) != str(pred(y)) for x, y in pr), len(pr))
        print(f"  info C-Eval {a} vs {b}: identical text {rep[a, b][0]}/{rep[a, b][2]}, answers changed {rep[a, b][1]}")
    check("hybrid det restart, same order: identical texts", rep["n_det_r3", "n_det_r2"][0], 40)
    check("Ultra det restarts (auto share): identical texts, answers changed (max over pairs)",
          (max(rep[k][0] for k in (("u_det_r2", "u_det"), ("u_det_r3", "u_det_r2"), ("u_det_r3", "u_det")))
           , min(rep[k][1] for k in (("u_det_r2", "u_det"), ("u_det_r3", "u_det_r2"), ("u_det_r3", "u_det"))),
           max(rep[k][1] for k in (("u_det_r2", "u_det"), ("u_det_r3", "u_det_r2"), ("u_det_r3", "u_det")))), (2, 1, 2))
    check("Ultra det restart with the share at 0: identical texts", rep["u_det_a0_h2", "u_det_a0_h1"][0], 40)


def section2(rows):
    print("\n§2 table")
    lcb = collections.Counter(r.get("g_difficulty") for (t, i, lab, s), r in rows.items() if t == "lcb" and lab == "n_det")
    check("LCB difficulty", (lcb["easy"], lcb["medium"], lcb["hard"]), (20, 50, 30))
    for t, want in (("bfcl", 11), ("mmlupro", 14), ("ceval", 52)):
        c = {r.get("g_cat") for (tt, i, lab, s), r in rows.items() if tt == t and lab == "n_det"}
        check(f"{t} categories", len(c), want)
    ru = collections.Counter((r.get("g_length"), r.get("g_lang")) for (t, i, lab, s), r in rows.items() if t == "ruler" and lab == "n_det")
    print(f"  info RULER length x language: {sorted(ru.items())}")
    lang = collections.Counter(r.get("g_lang") for (t, i, lab, s), r in rows.items() if t == "longbench2" and lab == "n_det")
    check("LongBench v2 languages", dict(lang), {"en": 160})
    sec = sum((r.get("elapsed") or 0) + (r.get("elapsed2") or 0) for r in rows.values())
    print(f"  info sum of request times over all task-run rows: {sec / 3600:.1f} h (post: about 20 GPU hours)")


# ---------------------------------------------------------------- noise floor (noise_table.py rules)
def section4(path):
    print("\n§4 noise table (items both default-mode reruns covered)")
    tasks = ("ceval", "bfcl", "lcb")
    rec = {}
    for line in open(path):
        r = json.loads(line)
        if r["task"] in tasks and r.get("sample", 0) in (0, None):
            rec[(r["label"], r["task"], str(r["id"]))] = r

    def answer(r):
        if r["task"] == "bfcl" and "bfcl_key" in r:
            return r["bfcl_key"]
        if r["task"] == "bfcl":
            out = []
            for c in r.get("tool_calls") or []:
                try:
                    args = json.loads(c.get("arguments") or "{}")
                except ValueError:
                    args = c.get("arguments")
                out.append(json.dumps([c.get("name"), args], sort_keys=True, ensure_ascii=False))
            return json.dumps(sorted(out))
        return None if pred(r) is None else str(pred(r))

    items = {t: {i for (l, tt, i) in rec if tt == t and l == "u_def_r2"} & {i for (l, tt, i) in rec if tt == t and l == "n_def_r2"}
             for t in tasks}
    check("items per task", tuple(len(items[t]) for t in tasks), (150, 200, 20))
    res = {}
    for name, a, b in (("rerun U def", "u_def_r2", "u_def"), ("rerun N def", "n_def_r2", "n_def"),
                       ("N vs U def", "n_def", "u_def"), ("N vs U def reruns", "n_def_r2", "u_def_r2"),
                       ("N vs U det", "n_det", "u_det"), ("def vs det U", "u_def", "u_det"), ("def vs det N", "n_def", "n_det")):
        tot_d = tot_n = 0
        ans = {}
        for t in tasks:
            d = n = ch = na = 0
            for i in items[t]:
                ra, rb = rec.get((a, t, i)), rec.get((b, t, i))
                if ra is None or rb is None:
                    continue
                n += 1; d += (ra.get("score") or 0) != (rb.get("score") or 0)
                xa, xb = answer(ra), answer(rb)
                if xa is not None and xb is not None:
                    na += 1; ch += xa != xb
            tot_d += d; tot_n += n
            ans[t] = f"{ch}/{na}"
        res[name] = (f"{r1(100 * tot_d / tot_n):.1f}%", ans["ceval"], ans["bfcl"])
    check("restart, Ultra default", res["rerun U def"], ("10.3%", "10/150", "42/200"))
    check("restart, hybrid default", res["rerun N def"], ("10.0%", "13/149", "36/200"))
    check("hybrid vs Ultra default (two pairs)", sorted([res["N vs U def"], res["N vs U def reruns"]]),
          [("12.2%", "12/149", "54/200"), ("9.7%", "10/150", "43/200")])
    check("hybrid vs Ultra det", res["N vs U det"], ("10.0%", "12/150", "51/200"))
    check("default vs det, same build (Ultra, hybrid)", (res["def vs det U"], res["def vs det N"]),
          (("8.9%", "10/150", "37/200"), ("10.0%", "11/149", "41/200")))
    return res


# ---------------------------------------------------------------- AlignBench (judge_pool.py / pool_cats.py rules)
def outcome(v):
    wa = (v["ab"] == "A") + (v["ba"] == "B")
    wb = (v["ab"] == "B") + (v["ba"] == "A")
    return 1 if wa > wb else -1 if wb > wa else 0


def jp_ci(xs, n_boot=4000, seed=0):
    rnd, n = random.Random(seed), len(xs)
    b = sorted(sum(rnd.choice(xs) for _ in range(n)) / n for _ in range(n_boot))
    return 100 * b[int(0.025 * n_boot)], 100 * b[int(0.975 * n_boot) - 1]


def corr(x, y):
    n = len(x); mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = sum((a - mx) ** 2 for a in x) ** 0.5; sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sxy / (sx * sy) if sx and sy else float("nan")


def section7(runs):
    print("\n§7 AlignBench")
    by = {}
    for f in ("judge_all.jsonl", "judge_s345.jsonl"):
        for line in open(f"{runs}/{f}"):
            j = json.loads(line)
            if j["task"] == "alignbench" and j.get("verdict"):
                by.setdefault((j["a"], j["b"], str(j["id"])), {})[j["order"]] = j["verdict"]
    rounds = [("n_det", "u_det")] + [(f"n_det_s{k}", f"u_det_s{k}") for k in range(1, 6)]
    per = []
    for a, b in rounds:
        per.append({i: outcome(v) for (aa, bb, i), v in by.items() if (aa, bb) == (a, b) and len(v) == 2})

    def net(outs):
        xs = list(outs.values()); lo, hi = jp_ci(xs)
        return f"{r1(100 * sum(xs) / len(xs)):+.1f} [{r1(lo):+.1f}, {r1(hi):+.1f}]"

    def pooled(ks):
        items = {}
        for k in ks:
            for i, o in per[k].items():
                items.setdefault(i, []).append(o)
        m = [sum(v) / len(v) for v in items.values()]
        lo, hi = jp_ci(m)
        return f"{r1(100 * sum(m) / len(m)):+.1f} [{r1(lo):+.1f}, {r1(hi):+.1f}]", len(m)

    x0 = list(per[0].values())
    check("round 1 wins / ties / losses", (x0.count(1), x0.count(0), x0.count(-1)), (69, 34, 97))
    check("round 1 net", net(per[0]), "-14.0 [-26.5, -2.0]")
    check("rounds 2, 3", [f"{r1(100 * sum(per[k].values()) / len(per[k])):+.1f}" for k in (1, 2)], ["-1.0", "-3.5"])
    check("rounds 1-3 pooled", pooled([0, 1, 2])[0], "-6.2 [-14.2, +1.8]")
    check("rounds 4-6", [f"{r1(100 * sum(per[k].values()) / len(per[k])):+.1f}" for k in (3, 4, 5)], ["+8.5", "-10.0", "-2.5"])
    check("rounds 4-6 pooled", pooled([3, 4, 5])[0], "-1.3 [-8.8, +6.5]")
    allx = [o for p in per for o in p.values()]
    check("six rounds wins / ties / losses", (allx.count(1), allx.count(0), allx.count(-1)), (452, 251, 497))
    check("six rounds pooled", pooled(range(6)), ("-3.8 [-9.6, +2.1]", 200))
    rs = []
    for k in range(6):
        for m in range(k + 1, 6):
            common = sorted(set(per[k]) & set(per[m]))
            rs.append(corr([per[k][i] for i in common], [per[m][i] for i in common]))
    check("between-round correlations: range", (f"{min(rs):+.2f}", f"{max(rs):+.2f}"), ("-0.06", "+0.21"))
    rbar = sum(rs) / len(rs)
    check("mean between-round correlation", f"{rbar:.2f}", "0.08")
    mu = sum(allx) / len(allx)
    var = sum((x - mu) ** 2 for x in allx) / len(allx)
    lim = 1.96 * math.sqrt(max(rbar, 0) * var / 200) * 100
    check("half-width with endless rounds, 1.96 sqrt(r var / 200)", f"{r1(lim):.1f}", "3.4")
    # same model, new seed
    nulls = []
    for a, b in (("n_det_s1", "n_det"), ("u_det_s1", "u_det")):
        outs = {i: outcome(v) for (aa, bb, i), v in by.items() if (aa, bb) == (a, b) and len(v) == 2}
        nulls.append(f"{r1(100 * sum(outs.values()) / len(outs)):+.1f}")
    print(f"  info same model against itself, new seed (hybrid, Ultra): {nulls}")
    check("same model against itself moves 3-6 points", all(3 <= abs(float(x)) <= 6 for x in nulls), True)
    # knowledge categories (pool_cats.py)
    cat = {}
    for line in open(f"{runs}/results.jsonl"):
        r = json.loads(line)
        if r["task"] == "alignbench":
            cat[str(r["id"])] = r.get("g_cat")
    know = {"角色扮演", "专业能力", "综合问答", "中文理解"}
    for ks, want in (([0, 1, 2], "-12.7 [-24.3, -0.7]"), ([3, 4, 5], "-3.3 [-14.7, +7.7]")):
        items = collections.defaultdict(list)          # pool_cats.py order: items, then grouped by category
        for k in ks:
            for i, o in per[k].items():
                items[i].append(o)
        percat = collections.defaultdict(list)
        for i, v in items.items():
            percat[cat[i]].append(sum(v) / len(v))
        kx = [x for c in percat if c in know for x in percat[c]]
        rnd = random.Random(1)
        b = sorted(sum(rnd.choice(kx) for _ in range(len(kx))) / len(kx) for _ in range(4000))
        check(f"knowledge categories, rounds {ks[0] + 1}-{ks[-1] + 1}",
              f"{r1(100 * sum(kx) / len(kx)):+.1f} [{r1(100 * b[100]):+.1f}, {r1(100 * b[3899]):+.1f}]", want)
    # answer length
    for ks, want in ((rounds[:3], (991, 998)), (rounds[3:], (999, 1008))):
        nchars = collections.defaultdict(list)
        for f in ("results.jsonl", "h2_results_1217.jsonl"):
            for line in open(f"{runs}/{f}"):
                r = json.loads(line)
                if r["task"] == "alignbench" and r["label"] in {x for p in ks for x in p}:
                    nchars[r["label"][0]].append(chars(r))
        check(f"mean answer length, hybrid / Ultra, {ks[0][0]}..{ks[-1][0]} (characters)",
              (r0(sum(nchars["n"]) / len(nchars["n"])), r0(sum(nchars["u"]) / len(nchars["u"]))), want)


# ---------------------------------------------------------------- per token (E3 npz)
CODES = {"<f4": "f", "<f8": "d", "|b1": "B", "|u1": "B", "<i4": "i", "<i8": "q"}


def load_npz(path):
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            buf = z.read(name)
            assert buf[:6] == b"\x93NUMPY"
            if buf[6] == 1:
                hl, st = struct.unpack("<H", buf[8:10])[0], 10
            else:
                hl, st = struct.unpack("<I", buf[8:12])[0], 12
            hdr = ast.literal_eval(buf[st:st + hl].decode("latin1"))
            assert not hdr["fortran_order"] and len(hdr["shape"]) == 1
            a = array.array(CODES[hdr["descr"]])
            a.frombytes(buf[st + hl:])
            assert len(a) == hdr["shape"][0]
            out[name[:-4]] = a
    return out


def sections56(path):
    z = load_npz(path)
    T = ("en", "zh", "code")

    def g(t, ctx, pair, f):
        return z[f"{t}__{ctx}__{pair}__{f}"]

    for k in z:
        if k.endswith("__idx"):
            assert list(z[k]) == list(range(len(z[k]))), k    # positions in order, so [:1200] is the new text

    def mean(xs):
        xs = list(xs); return sum(xs) / len(xs)

    P = "n_det_vs_u_det"
    print("\n§5 per token, 1K context")
    kl = {t: mean(g(t, "short", P, "kl")) for t in T}
    check("KL per text", tuple(f"{kl[t]:.3f}" for t in T), ("0.065", "0.073", "0.031"))
    check("KL mean", f"{mean(kl.values()):.3f}", "0.056")
    agree = sum(sum(g(t, "short", P, "agree")) for t in T) / 6000
    check("top-1 agreement, all positions", f"{r1(100 * agree):.1f}%", "89.3%")
    fl = {}
    for pair in ("u_def_vs_u_det", "n_def_vs_n_det"):
        fl[pair] = (mean(mean(g(t, "short", pair, "kl")) for t in T), sum(sum(g(t, "short", pair, "agree")) for t in T) / 6000)
        print(f"  info floor {pair}: KL {fl[pair][0]:.4f}, agreement {100 * fl[pair][1]:.2f}%")
    fk = mean(v[0] for v in fl.values()); fa = mean(v[1] for v in fl.values())
    check("floor KL and agreement, Ultra then hybrid",
          tuple((f"{fl[p][0]:.3f}", f"{r1(100 * fl[p][1]):.1f}%") for p in ("u_def_vs_u_det", "n_def_vs_n_det")),
          (("0.015", "94.4%"), ("0.018", "94.1%")))
    ratios = sorted(mean(kl.values()) / fl[p][0] for p in fl)
    print(f"  info ratios to the floors: {[round(x, 4) for x in ratios]}")
    check("builds apart, times either floor", tuple(f"{r1(x):.1f}" for x in ratios), ("3.2", "3.8"))
    print(f"  info floor, both builds averaged: KL {fk:.4f}, agreement {100 * fa:.2f}%; ratio KL {mean(kl.values()) / fk:.2f}, "
          f"Ultra-only ratio {mean(kl.values()) / fl['u_def_vs_u_det'][0]:.2f}")
    # perplexity ratio and accuracy from nll / acc
    pr, ad = [], []
    for t in T:
        nr, ns = g(t, "short", P, "nll_r"), g(t, "short", P, "nll_s")
        pr.append(math.exp(mean(ns)) / math.exp(mean(nr)))
        ad.append(100 * (mean(g(t, "short", P, "acc_s")) - mean(g(t, "short", P, "acc_r"))))
    check("perplexity ratio (mean of three)", f"{mean(pr):.3f}", "1.005")
    print(f"  info accuracy gaps hybrid - Ultra, points: {[round(x, 2) for x in ad]}")
    check("largest accuracy gap within 0.6 points", max(abs(x) for x in ad) <= 0.6, True)
    # agreement and KL by Ultra confidence, all positions
    bins = (("<0.5", 0, 0.5), ("0.5-0.9", 0.5, 0.9), (">=0.9", 0.9, 1.01))
    hi, lo = [], []
    for t in T:
        pm, ag, k = g(t, "short", P, "pmax_r"), g(t, "short", P, "agree"), g(t, "short", P, "kl")
        row = []
        for name, a, b in bins:
            ix = [i for i in range(len(pm)) if a <= pm[i] < b]
            row.append(f"{name}: n {len(ix)} agree {100 * mean(ag[i] for i in ix):.1f}% KL {mean(k[i] for i in ix):.4f}")
            if name == ">=0.9":
                hi.append(100 * mean(ag[i] for i in ix))
            if name == "<0.5":
                lo.append(100 * mean(ag[i] for i in ix))
        print(f"  info {t}: " + "; ".join(row))
    sure = [(sum(1 for i in range(2000) if g(t, "short", P, "pmax_r")[i] >= 0.9 and g(t, "short", P, "agree")[i]),
             sum(1 for i in range(2000) if g(t, "short", P, "pmax_r")[i] >= 0.9)) for t in T]
    check("positions with Ultra >= 0.9: agreeing / all", (sum(a for a, _ in sure), sum(n for _, n in sure)), (1749, 1749))
    unsure = sum(1 for t in T for x in g(t, "short", P, "pmax_r") if x < 0.5)
    check("positions with Ultra < 0.5", unsure, 2601)
    check("agreement where Ultra < 0.5 (range over texts)", (r0(min(lo)), r0(max(lo))), (76, 78))
    klb = {name: [mean(g(t, "short", P, "kl")[i] for i in range(2000) if a <= g(t, "short", P, "pmax_r")[i] < b) for t in T]
           for name, a, b in bins}
    check("KL where Ultra >= 0.9, range", (f"{min(klb['>=0.9']):.3f}", f"{max(klb['>=0.9']):.3f}"), ("0.003", "0.008"))
    check("KL where Ultra < 0.5, range", (f"{min(klb['<0.5']):.3f}", f"{max(klb['<0.5']):.3f}"), ("0.084", "0.110"))
    rw = sum(1 for t in T for a, b in zip(g(t, "short", P, "acc_r"), g(t, "short", P, "acc_s")) if a and not b)
    wr = sum(1 for t in T for a, b in zip(g(t, "short", P, "acc_r"), g(t, "short", P, "acc_s")) if b and not a)
    both = mean([mean(g(t, "short", P, "acc_r")) for t in T])
    check("Ultra right and hybrid wrong / the reverse", (rw, wr), (104, 123))
    hyb = mean([mean(g(t, "short", P, "acc_s")) for t in T])
    check("next-token accuracy, Ultra / hybrid, mean of texts", (f"{r1(100 * both):.1f}", f"{r1(100 * hyb):.1f}"), ("55.6", "55.9"))

    print("\n§6 long context")
    for ctx, want in (("short", ("89.3%", "0.056")), ("long", ("94.5%", "0.030"))):
        a = sum(sum(g(t, ctx, P, "agree")) for t in T) / 6000
        k = mean(mean(g(t, ctx, P, "kl")) for t in T)
        check(f"{ctx}: agreement, mean KL (all positions)", (f"{r1(100 * a):.1f}%", f"{k:.3f}"), want)
    for ctx, want in (("short", ("87.3", "86.0", "95.1")), ("long", ("88.3", "88.3", "97.1"))):
        check(f"{ctx}: agreement on new text (first 1,200)",
              tuple(f"{r1(100 * mean(list(g(t, ctx, P, 'agree'))[:1200])):.1f}" for t in T), want)
    for ctx, want in (("short", ("84.6", "94.6")), ("long", ("98.9", "99.8"))):
        v = [100 * mean(list(g(t, ctx, P, "agree"))[1200:]) for t in T]
        check(f"{ctx}: agreement on copied text (last 800), range", (f"{r1(min(v)):.1f}", f"{r1(max(v)):.1f}"), want)
    kn = [(mean(list(g(t, "short", P, "kl"))[:1200]), mean(list(g(t, "long", P, "kl"))[:1200])) for t in T]
    print("  info KL on new text 1K -> 120K: " + ", ".join(f"{t} {a:.4f} -> {b:.4f} ({100 * (b / a - 1):+.0f}%)" for t, (a, b) in zip(T, kn)))
    gain = [100 * (mean(list(g(t, "long", P, "agree"))[:1200]) - mean(list(g(t, "short", P, "agree"))[:1200])) for t in T]
    check("new-text agreement gain, range (points)", (f"{r1(min(gain)):.1f}", f"{r1(max(gain)):.1f}"), ("0.9", "2.3"))
    check("new-text KL drop, range (%)", (round(min(100 * (1 - b / a) for a, b in kn)), round(max(100 * (1 - b / a) for a, b in kn))), (10, 23))
    n90 = tuple(sum(1 for x in list(g("en", c, P, "pmax_r"))[:1200] if x >= 0.9) for c in ("short", "long"))
    check("English new text, positions with Ultra >= 0.9, 1K -> 120K", n90, (146, 175))
    for t, want in (("en", ("79.2", "80.1", "98.0", "97.8", "100.0", "100.0")), ("zh", ("74.3", "78.5")), ("code", ("73.5", "83.5"))):
        out = []
        for name, a, b in bins:
            for c in ("short", "long"):
                pm, ag = list(g(t, c, P, "pmax_r"))[:1200], list(g(t, c, P, "agree"))[:1200]
                ix = [i for i in range(1200) if a <= pm[i] < b]
                out.append(f"{r1(100 * mean(ag[i] for i in ix)):.1f}")
        check(f"{t} new text, agreement by bin (1K, 120K)", tuple(out[:len(want)]), want)
        print(f"  info {t} all bins (1K, 120K): {out}")
    for ctx, want in (("short", ("42.30 / 42.40", "47.55 / 48.10", "76.95 / 77.25")),
                      ("long", ("67.35 / 67.40", "69.75 / 69.70", "89.10 / 89.15"))):
        acc = tuple(f"{100 * mean(g(t, ctx, P, 'acc_r')):.2f} / {100 * mean(g(t, ctx, P, 'acc_s')):.2f}" for t in T)
        check(f"{ctx} next-token accuracy, Ultra / hybrid", acc, want)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=HERE_RUNS)
    ap.add_argument("--npz", default=HERE_NPZ)
    args = ap.parse_args()
    runs, npz = os.path.expanduser(args.runs), os.path.expanduser(args.npz)
    rows = load_rows([f"{runs}/results.jsonl"])
    section2(rows)
    section3(rows)
    section3_bullets(rows)
    section4(f"{runs}/results.jsonl")
    sections56(npz)
    section7(runs)
    print(f"\n{len(FAILS)} mismatches: {FAILS}")


if __name__ == "__main__":
    main()
