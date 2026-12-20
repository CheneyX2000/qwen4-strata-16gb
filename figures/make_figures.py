#!/usr/bin/env python3
"""Draw figures 1 and 2 of the write-up as SVG, each in a light and a dark version,
and write the numbers behind them (and behind the speed tables of section 3) as CSV.

Stdlib only. Run:  python3 make_figures.py      (everything is written next to this file)

Figure 1 and the speed tables come from the raw benchmark lines in ../data/bench/
(hammer_bench.py's standard output: one JSON object per request). Figure 2 uses the
sizes and counts set out below; each constant names its source.
"""
import csv
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, "..", "data", "bench"))
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"

THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "text2": "#666666", "grid": "#e7e7e7", "base": "#c2c2c2",
              "series": {"orange": "#f47230", "blue": "#257de0", "aqua": "#00b894", "yellow": "#f2a600"},
              "on": {"orange": "#ffffff", "blue": "#ffffff", "aqua": "#ffffff", "yellow": "#0b0b0b"}},
    "dark": {"surface": "#191919", "text": "#efefef", "text2": "#9c9c9c", "grid": "#303030", "base": "#474747",
             "series": {"orange": "#e76624", "blue": "#338ced", "aqua": "#00a888", "yellow": "#d28e05"},
             "on": {"orange": "#ffffff", "blue": "#ffffff", "aqua": "#ffffff", "yellow": "#ffffff"}},
}

KINDS = [("prose", "Prose"), ("code_new", "New code"), ("code_edit", "Code edit"), ("json", "JSON"),
         ("think", "Thinking")]
# bench file, build, colour, date it ran (engine 0.1.83, default mode, same launcher config, fresh start each)
BUILDS = [("a_u83.bench", "Ultra", "orange", "2026-12-16"),
          ("p1sN.bench", "Hybrid", "blue", "2026-12-17"),
          ("p1sB.bench", "Balanced-v3", "aqua", "2026-12-17"),
          ("p1sC.bench", "Compact-v3", "yellow", "2026-12-17")]
EXTRA = [("a_n83.bench", "Hybrid", "2026-12-16")]  # the hybrid's run beside Ultra's (first table of section 3)

# Figure 2. MB = 10**6 bytes, GiB = 2**30 bytes.
GIB = 2 ** 30
ULTRA_EXPERTS_GIB = 23.27        # Ultra's routed experts in all (its pack), over:
N_EXPERTS = 10240                # 40 layers x 256 experts
NVFP4_EXPERT_BYTES = 1769488     # one repacked NVFP4 expert (section 2)
ULTRA_CACHE = (2483, 7.13)       # a_u83 start log: "expert cache 2483 slots, 7.13 GiB of VRAM"
HYBRID_CACHE = (4306, 7.10)      # a_n83 start log: "expert cache 4306 slots, 7.10 GiB of VRAM"


def bench_rows(name):
    with open(os.path.join(BENCH, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.startswith("{")]


def decode_runs(rows):
    runs = {k: [] for k, _ in KINDS}
    for r in rows:
        if r.get("suite") == "decode" and r.get("decode_tps") is not None:
            runs[r["case"]].append(r["decode_tps"])
    return runs


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


# ---------------------------------------------------------------- SVG helpers
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size, fill, anchor="start", weight=400, num=False):
    extra = ' style="font-variant-numeric: tabular-nums"' if num else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{extra}>{esc(s)}</text>')


def hbar(x, y, w, h, r=4.0):
    """A horizontal bar: square at the baseline (left), 4px rounded at the data end (right)."""
    r = min(r, w / 2, h / 2)
    return (f'M{x:.2f},{y:.2f}H{x + w - r:.2f}A{r},{r} 0 0 1 {x + w:.2f},{y + r:.2f}'
            f'V{y + h - r:.2f}A{r},{r} 0 0 1 {x + w - r:.2f},{y + h:.2f}H{x:.2f}Z')


def vline(x, y1, y2, colour):
    x = round(x) + 0.5
    return f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" stroke="{colour}" stroke-width="1"/>'


def textw(s, size):
    """Rough rendered width of system-ui text, for layout checks only."""
    return sum(0.33 if c in "il.,:;'| " else 0.62 if c.isupper() or c in "mw" else 0.55 for c in s) * size


def svg(w, h, t, title, desc, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-labelledby="t d" font-family="{FONT}">\n<title id="t">{esc(title)}</title>\n'
            f'<desc id="d">{esc(desc)}</desc>\n<rect width="{w}" height="{h}" fill="{t["surface"]}"/>\n'
            + "\n".join(body) + "\n</svg>\n")


def legend(t, items, y):
    out, x = [], 16
    for name, colour in items:
        out.append(f'<rect x="{x}" y="{y - 9}" width="10" height="10" rx="2" fill="{t["series"][colour]}"/>')
        out.append(text(x + 15, y, name, 12.5, t["text"]))
        x += 15 + textw(name, 12.5) + 22
    return out


# ---------------------------------------------------------------- figure 1
def fig1(theme, med):
    t = THEMES[theme]
    W, x0, pw, vmax = 720, 104, 576, 300
    sx = lambda v: x0 + v / vmax * pw
    bar_h, gap, ggap, top = 16, 2, 22, 104
    gh = 4 * bar_h + 3 * gap
    plot_top, plot_bot = top - 8, top + 5 * gh + 4 * ggap + 8
    H = plot_bot + 96
    b = [text(16, 28, "Decode speed by kind, RTX 5060 Ti 16 GB", 16, t["text"], weight=600),
         text(16, 48, "Median of six runs per kind; engine 0.1.83, default mode, tuned MTP", 12.5, t["text2"])]
    b += legend(t, [(n, c) for _, n, c, _ in BUILDS], 75)
    for v in range(50, vmax + 1, 50):
        b.append(vline(sx(v), plot_top, plot_bot, t["grid"]))
    for v in range(0, vmax + 1, 50):
        b.append(text(sx(v), plot_bot + 18, f"{v}", 12, t["text2"], anchor="middle", num=True))
    b.append(text(x0 + pw / 2, plot_bot + 40, "Tokens per second", 12.5, t["text2"], anchor="middle"))
    for gi, (kind, label) in enumerate(KINDS):
        gy = top + gi * (gh + ggap)
        b.append(text(x0 - 12, gy + gh / 2 + 4.5, label, 13, t["text"], anchor="end"))
        for bi, (_, name, colour, _) in enumerate(BUILDS):
            y, v = gy + bi * (bar_h + gap), med[name][kind]
            b.append(f'<path d="{hbar(x0, y, sx(v) - x0, bar_h)}" fill="{t["series"][colour]}"/>')
            if gi == 0:  # direct labels: the build names inside the first group's bars
                assert textw(name, 11.5) + 14 < sx(v) - x0, name
                b.append(text(x0 + 7, y + bar_h / 2 + 4, name, 11.5, t["on"][colour], weight=600))
            if name == "Hybrid":  # values only on the build the figure is about; the table has the rest
                b.append(text(sx(v) + 6, y + bar_h / 2 + 4, f"{v:.0f}", 11.5, t["text"], weight=600, num=True))
    b.append(vline(x0 - 1, plot_top, plot_bot, t["base"]))
    b.append(text(16, plot_bot + 66, "Ultra ran on December 16, the other three on December 17, each from a fresh engine "
                  "start with the same launcher config.", 11.5, t["text2"]))
    b.append(text(16, plot_bot + 82, "Hybrid: Ultra with RadixArk's NVFP4 experts. Balanced-v3 and Compact-v3: "
                  "Strata's own QAT tiers.", 11.5, t["text2"]))
    title = "Decode speed by kind, RTX 5060 Ti 16 GB"
    desc = ("Horizontal grouped bars, tokens per second, median of six runs. The hybrid is fastest in every kind. " +
            "; ".join(f"{label}: " + ", ".join(f"{n} {med[n][k]:.1f}" for _, n, _, _ in BUILDS) for k, label in KINDS)
            + ".")
    return svg(W, H, t, title, desc, b)


# ---------------------------------------------------------------- figure 2
def fig2(theme, f2):
    t = THEMES[theme]
    W, x0, pw = 760, 236, 300
    b = [text(16, 28, "Why the same cache holds 1.73 times as many experts", 16, t["text"], weight=600),
         text(16, 48, "Engine 0.1.83, about 7.1 GiB of expert cache on a 16 GB card", 12.5, t["text2"])]
    b += legend(t, [("Ultra", "orange"), ("Hybrid", "blue")], 75)
    bx = x0 + pw + 24  # brackets

    def panel(y0, header, rows, vmax, ticks, fmt, brackets):
        out = [text(16, y0, header, 13, t["text"], weight=600)]
        top, bar_h, pitch = y0 + 12, 20, 34
        sx = lambda v: x0 + v / vmax * pw
        bot = top + (len(rows) - 1) * pitch + bar_h + 8
        for v in ticks[1:]:
            out.append(vline(sx(v), top - 8, bot, t["grid"]))
        for v in ticks:
            out.append(text(sx(v), bot + 16, fmt(v), 12, t["text2"], anchor="middle", num=True))
        mids = []
        for i, (label, colour, v, vtxt) in enumerate(rows):
            y = top + i * pitch
            mids.append(y + bar_h / 2)
            out.append(text(x0 - 12, y + bar_h / 2 + 4.5, label, 13, t["text"], anchor="end"))
            out.append(f'<path d="{hbar(x0, y, sx(v) - x0, bar_h)}" fill="{t["series"][colour]}"/>')
            out.append(text(sx(v) + 6, y + bar_h / 2 + 4.5, vtxt, 12.5, t["text"], weight=600, num=True))
        out.append(vline(x0 - 1, top - 8, bot, t["base"]))
        for i, j, big, small in brackets:
            ya, yb = mids[i] + (3 if i else 0), mids[j] - (3 if j < len(rows) - 1 else 0)
            out.append(f'<path d="M{bx - 6},{ya:.1f}H{bx}V{yb:.1f}H{bx - 6}" fill="none" '
                       f'stroke="{t["text2"]}" stroke-width="1.5"/>')
            ym = (ya + yb) / 2
            out.append(text(bx + 10, ym - 2, big, 13, t["text"], weight=600))
            out.append(text(bx + 10, ym + 13, small, 11.5, t["text2"]))
            assert bx + 10 + textw(small, 11.5) < W - 8, small
        return out, bot + 16

    rows_a = [("Ultra, its 2,483 cached experts", "orange", f2["ultra_cached_mb"], f"{f2['ultra_cached_mb']:.2f}"),
              ("Ultra, all 10,240 experts", "orange", f2["ultra_all_mb"], f"{f2['ultra_all_mb']:.2f}"),
              ("Hybrid, every expert", "blue", f2["nvfp4_mb"], f"{f2['nvfp4_mb']:.2f}")]
    pa, end_a = panel(106, "A. Mean size of one expert (MB)", rows_a, 3.5, [0, 1, 2, 3], lambda v: f"{v}",
                      [(0, 1, f"{f2['r_hot']:.2f}×", "hottest experts are 8-bit"),
                       (1, 2, f"{f2['r_bits']:.2f}×", "6.21 → 4.5 bits per weight")])
    b += pa
    rows_b = [("Ultra, in 7.13 GiB", "orange", ULTRA_CACHE[0], f"{ULTRA_CACHE[0]:,}"),
              ("Hybrid, in 7.10 GiB", "blue", HYBRID_CACHE[0], f"{HYBRID_CACHE[0]:,}")]
    pb, end_b = panel(end_a + 40, "B. Experts held in the cache", rows_b, 5000, list(range(0, 5001, 1000)),
                      lambda v: f"{v:,}", [(0, 1, f"{f2['r_count']:.2f}×",
                                            f"predicted {f2['r_hot']:.2f} × {f2['r_bits']:.2f} = "
                                            f"{f2['r_pred']:.2f}")])
    b += pb
    notes = ["Sizes: Ultra's 10,240 experts take 23.27 GiB; a repacked NVFP4 expert is 1,769,488 bytes "
             "(1 MB = 10⁶ bytes).",
             "Ultra's cache takes the profile's top 2,483 experts, 2,026 of them 8-bit and 457 6-bit: 7.13 GiB, "
             "3.08 MB each.",
             "Counts from the start logs. Per GiB of cache the hybrid holds 1.74 times as many experts."]
    for i, n in enumerate(notes):
        assert 16 + textw(n, 11.5) < W - 8, n
        b.append(text(16, end_b + 30 + 16 * i, n, 11.5, t["text2"]))
    H = end_b + 30 + 16 * (len(notes) - 1) + 16
    title = "Why the same cache holds 1.73 times as many experts"
    desc = (f"Two panels of horizontal bars. A: mean size of one expert, Ultra cached {f2['ultra_cached_mb']:.2f} MB, "
            f"Ultra all {f2['ultra_all_mb']:.2f} MB, hybrid {f2['nvfp4_mb']:.2f} MB; ratios {f2['r_hot']:.2f} and "
            f"{f2['r_bits']:.2f}. B: experts in the cache, Ultra {ULTRA_CACHE[0]:,} in 7.13 GiB, hybrid "
            f"{HYBRID_CACHE[0]:,} in 7.10 GiB, {f2['r_count']:.2f} times as many; the sizes predict {f2['r_pred']:.2f}.")
    return svg(W, H, t, title, desc, b)


# ---------------------------------------------------------------- main
def main():
    med, rows_csv, tables = {}, [], []
    for fname, name, _, day in BUILDS + [(f, n, None, d) for f, n, d in EXTRA]:
        rows = bench_rows(fname)
        runs = decode_runs(rows)
        assert all(len(v) == 6 for v in runs.values()), (fname, {k: len(v) for k, v in runs.items()})
        m = {k: statistics.median(v) for k, v in runs.items()}
        if fname in [b[0] for b in BUILDS]:
            med[name] = m
        for k, label in KINDS:
            rows_csv.append([fname, name, day, label, len(runs[k]), round(m[k], 3), min(runs[k]), max(runs[k]),
                             " ".join(f"{x:g}" for x in runs[k])])
        rows_csv.append([fname, name, day, "geometric mean of the five medians", "", round(gmean(m.values()), 2),
                         "", "", ""])
        pre = [r for r in rows if r.get("suite") == "prefill"]
        ag = {r["case"]: r["wall"] for r in rows if r.get("suite") == "agents"}
        tables.append([fname, name, day,
                       " / ".join(f"{r['prompt_tokens']:,}" for r in pre),
                       " / ".join(f"{r['prompt_tokens'] / r['ttft']:,.0f}" for r in pre),
                       " / ".join(f"{ag[k]:.1f}" for k in ("k1", "k2", "k4", "k6"))])
    with open(os.path.join(HERE, "fig1-data.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["bench file", "build", "date", "kind", "runs", "median tok/s", "min", "max", "all runs"])
        w.writerows(rows_csv)
    with open(os.path.join(HERE, "speed-tables.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["bench file", "build", "date", "prefill prompt tokens", "prefill tok/s (prompt tokens / ttft)",
                    "1 / 2 / 4 / 6 agents, wall seconds"])
        w.writerows(tables)

    f2 = {"ultra_all_mb": ULTRA_EXPERTS_GIB * GIB / N_EXPERTS / 1e6,
          "nvfp4_mb": NVFP4_EXPERT_BYTES / 1e6,
          "ultra_cached_mb": ULTRA_CACHE[1] * GIB / ULTRA_CACHE[0] / 1e6}
    f2["r_hot"] = f2["ultra_cached_mb"] / f2["ultra_all_mb"]
    f2["r_bits"] = f2["ultra_all_mb"] / f2["nvfp4_mb"]
    f2["r_pred"] = f2["r_hot"] * f2["r_bits"]
    f2["r_count"] = HYBRID_CACHE[0] / ULTRA_CACHE[0]
    f2["r_per_gib"] = (HYBRID_CACHE[0] / HYBRID_CACHE[1]) / (ULTRA_CACHE[0] / ULTRA_CACHE[1])
    with open(os.path.join(HERE, "fig2-data.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["quantity", "value", "how"])
        w.writerow(["Ultra, mean of all experts (MB)", round(f2["ultra_all_mb"], 4), "23.27 GiB / 10,240"])
        w.writerow(["Hybrid, one NVFP4 expert (MB)", round(f2["nvfp4_mb"], 4), "1,769,488 bytes"])
        w.writerow(["Ultra, mean of its cached experts (MB)", round(f2["ultra_cached_mb"], 4), "7.13 GiB / 2,483 slots"])
        w.writerow(["Ultra cached / all", round(f2["r_hot"], 4), ""])
        w.writerow(["Ultra all / NVFP4", round(f2["r_bits"], 4), ""])
        w.writerow(["predicted count ratio", round(f2["r_pred"], 4), "product of the two"])
        w.writerow(["measured count ratio", round(f2["r_count"], 4), "4,306 / 2,483"])
        w.writerow(["measured ratio per GiB", round(f2["r_per_gib"], 4), "(4,306 / 7.10) / (2,483 / 7.13)"])

    for theme in THEMES:
        sfx = "" if theme == "light" else "-dark"
        for stem, body in (("fig1-decode-by-kind", fig1(theme, med)), ("fig2-expert-cache", fig2(theme, f2))):
            with open(os.path.join(HERE, f"{stem}{sfx}.svg"), "w", encoding="utf-8") as f:
                f.write(body)
    for k, label in KINDS:
        print(f"{label:10s}", "  ".join(f"{n} {med[n][k]:6.1f}" for _, n, _, _ in BUILDS))
    print("gmean     ", "  ".join(f"{n} {gmean(med[n].values()):6.1f}" for _, n, _, _ in BUILDS))
    print({k: round(v, 4) for k, v in f2.items()})


if __name__ == "__main__":
    main()
