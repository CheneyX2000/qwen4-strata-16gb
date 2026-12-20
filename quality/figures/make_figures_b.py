#!/usr/bin/env python3
"""Draw figures 1-3 of the quality post (../../quality.md) as SVG, light and dark, and the CSVs behind them.

    python3 -I make_figures_b.py [--runs DIR] [--npz FILE] [--png]

The numbers come from ../runs and ../kl2_positions.npz through the functions of ../check_claims_b.py (same rules,
same bootstrap), so a figure cannot drift from the text.  --png also renders each SVG at twice its size with headless
Chrome (temporary profile).  Standard library only; the style (palette, marks, type) follows ../../figures/make_figures.py.
"""
import argparse, csv, importlib.util, os, shutil, struct, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("cc", os.path.join(HERE, "..", "check_claims_b.py"))
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "text2": "#666666", "grid": "#e7e7e7", "base": "#c2c2c2",
              "blue": "#257de0", "neutral": "#a3a3a3"},
    "dark": {"surface": "#191919", "text": "#efefef", "text2": "#9c9c9c", "grid": "#303030", "base": "#474747",
             "blue": "#338ced", "neutral": "#7a7a7a"},
}
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def num(x, signed=True, digits=1):
    v = cc.r1(x) if digits else cc.r0(x)
    if v == 0:
        return "0.0" if digits else "0"
    s = (f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}")
    return s.replace("-", "−")


def text(x, y, s, size, fill, anchor="start", weight=400, tab=False):
    extra = ' style="font-variant-numeric: tabular-nums"' if tab else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{extra}>{esc(s)}</text>')


def textw(s, size):
    """Rough rendered width of system-ui text, for layout checks only."""
    return sum(0.33 if c in "il.,:;'| " else 0.62 if c.isupper() or c in "mw" else 0.55 for c in s) * size


def vline(x, y1, y2, colour, w=1):
    x = round(x) + 0.5
    return f'<line x1="{x}" y1="{y1:.1f}" x2="{x}" y2="{y2:.1f}" stroke="{colour}" stroke-width="{w}"/>'


def hbar(x, y, w, h, r=4.0):
    r = min(r, w / 2, h / 2)
    return (f'M{x:.2f},{y:.2f}H{x + w - r:.2f}A{r},{r} 0 0 1 {x + w:.2f},{y + r:.2f}'
            f'V{y + h - r:.2f}A{r},{r} 0 0 1 {x + w - r:.2f},{y + h:.2f}H{x:.2f}Z')


def svg(w, h, t, title, desc, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-labelledby="t d" font-family="{FONT}">\n<title id="t">{esc(title)}</title>\n'
            f'<desc id="d">{esc(desc)}</desc>\n<rect width="{w}" height="{h}" fill="{t["surface"]}"/>\n'
            + "\n".join(body) + "\n</svg>\n")


def notes(b, t, lines, y, W):
    for i, n in enumerate(lines):
        assert 16 + textw(n, 11.5) < W - 8, n
        b.append(text(16, y + 16 * i, n, 11.5, t["text2"]))
    return y + 16 * (len(lines) - 1) + 16


# ---------------------------------------------------------------- figure 1: forest plot
LABELS = {"mmlupro": "MMLU-Pro, English", "ceval": "C-Eval, Chinese", "mgsm_zh": "MGSM, Chinese",
          "mgsm_en": "MGSM, English", "lcb": "LiveCodeBench", "bfcl": "BFCL v3", "lcb_agent": "LCB agent, ≤ 8 turns",
          "ruler": "RULER-style retrieval", "longbench2": "LongBench v2"}


def fig1(theme, rows):
    t = THEMES[theme]
    W, x0, pw, vmax = 760, 230, 360, 20
    sx = lambda v: x0 + (v + vmax) / (2 * vmax) * pw
    top, pitch = 100, 27
    ys = [top + i * pitch for i in range(9)] + [top + 9 * pitch + 14]
    plot_top, plot_bot = top - 16, ys[-1] + 16
    title = "Hybrid minus Ultra, benchmark by benchmark"
    b = [text(16, 28, title, 16, t["text"], weight=600),
         text(16, 48, "Points, with paired-bootstrap 95% intervals; engine 0.1.79, deterministic mode", 12.5, t["text2"])]
    cx = x0 + pw + 22
    b.append(text(cx, 76, "Difference [95% CI]", 12, t["text2"]))
    b.append(text(x0 - 12, 76, "Benchmark (items)", 12, t["text2"], anchor="end"))
    for v in range(-vmax, vmax + 1, 5):
        if v:
            b.append(vline(sx(v), plot_top, plot_bot, t["grid"]))
        b.append(text(sx(v), plot_bot + 18, num(v, digits=0), 12, t["text2"], anchor="middle", tab=True))
    b.append(vline(sx(0), plot_top, plot_bot, t["base"], 1.5))
    b.append(f'<line x1="{x0 - 200}" y1="{ys[-1] - 20:.1f}" x2="{W - 16}" y2="{ys[-1] - 20:.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
    for (key, s), y in zip(rows, ys):
        pooled = key == "pooled"
        lab = "All nine" if pooled else LABELS[key]
        b.append(text(x0 - 12, y + 4.5, f"{lab} ({s['n']:,})", 13, t["text"], anchor="end", weight=600 if pooled else 400))
        tip = f"{lab}: {num(s['d'])} points [{num(s['lo'])}, {num(s['hi'])}], n = {s['n']:,}"
        b.append(f'<g><title>{esc(tip)}</title>')
        b.append(f'<line x1="{sx(s["lo"]):.1f}" y1="{y}" x2="{sx(s["hi"]):.1f}" y2="{y}" stroke="{t["blue"]}" '
                 f'stroke-width="2" stroke-linecap="round"/>')
        if pooled:
            r = 7
            b.append(f'<path d="M{sx(s["d"]):.1f},{y - r}L{sx(s["d"]) + r},{y}L{sx(s["d"]):.1f},{y + r}L{sx(s["d"]) - r},{y}Z" '
                     f'fill="{t["blue"]}" stroke="{t["surface"]}" stroke-width="2"/>')
        else:
            b.append(f'<circle cx="{sx(s["d"]):.1f}" cy="{y}" r="5" fill="{t["blue"]}" stroke="{t["surface"]}" stroke-width="2"/>')
        b.append("</g>")
        b.append(text(cx, y + 4.5, f"{num(s['d'])} [{num(s['lo'])}, {num(s['hi'])}]", 12.5, t["text"],
                      weight=600 if pooled else 400, tab=True))
    b.append(text(x0, plot_bot + 40, "← Ultra better", 12, t["text2"]))
    b.append(text(x0 + pw, plot_bot + 40, "Hybrid better →", 12, t["text2"], anchor="end"))
    H = notes(b, t, ["Each benchmark: the same items with the same seeds on both builds; the interval resamples items "
                     "(4,000 resamples).",
                     "All nine: the 2,869 items pooled, each counting once. Hybrid: Ultra with RadixArk's NVFP4 "
                     "experts."], plot_bot + 70, W)
    desc = ("Forest plot of hybrid minus Ultra in points with 95% intervals. " +
            "; ".join(f"{'All nine' if k == 'pooled' else LABELS[k]} {num(s['d'])} [{num(s['lo'])}, {num(s['hi'])}]"
                      for k, s in rows) + ". Every interval includes zero.")
    return svg(W, H, t, title, desc, b)


# ---------------------------------------------------------------- figure 2: what changes outcomes
def fig2(theme, res):
    t = THEMES[theme]
    W, x0, pw, vmax = 720, 300, 330, 14
    sx = lambda v: x0 + v / vmax * pw
    title = "A restart changes as many outcomes as swapping the experts"
    b = [text(16, 28, title, 16, t["text"], weight=600),
         text(16, 48, "Share of 370 items (C-Eval 150, BFCL 200, LiveCodeBench 20) whose outcome differs between "
                      "two runs", 12.5, t["text2"])]
    rows = [("Ultra restarted, default mode", "neutral", res["rerun U def"][0]),
            ("Hybrid restarted, default mode", "neutral", res["rerun N def"][0]),
            ("Ultra, default vs deterministic", "neutral", res["def vs det U"][0]),
            ("Hybrid, default vs deterministic", "neutral", res["def vs det N"][0]),
            ("Default mode, first runs", "blue", res["N vs U def"][0]),
            ("Default mode, restarted runs", "blue", res["N vs U def reruns"][0]),
            ("Deterministic mode", "blue", res["N vs U det"][0])]
    top, bar_h, pitch = 96, 18, 26
    ys = [top + i * pitch + (34 if i >= 4 else 0) for i in range(len(rows))]
    plot_top, plot_bot = top - 26, ys[-1] + bar_h + 8
    for name, col, y in (("Same build, run twice", "neutral", ys[0] - 12), ("Hybrid against Ultra", "blue", ys[4] - 12)):
        b.append(f'<rect x="16" y="{y - 9.5}" width="10" height="10" rx="2" fill="{t[col]}"/>')
        b.append(text(31, y, name, 13, t["text"], weight=600))
    for v in range(2, vmax + 1, 2):
        b.append(vline(sx(v), plot_top, plot_bot, t["grid"]))
    for v in range(0, vmax + 1, 2):
        b.append(text(sx(v), plot_bot + 18, f"{v}%", 12, t["text2"], anchor="middle", tab=True))
    for (lab, col, pct), y in zip(rows, ys):
        v = float(pct.rstrip("%"))
        b.append(text(x0 - 12, y + bar_h / 2 + 4.5, lab, 13, t["text"], anchor="end"))
        b.append(f'<path d="{hbar(x0, y, sx(v) - x0, bar_h)}" fill="{t[col]}"><title>{esc(lab)}: {pct}</title></path>')
        b.append(text(sx(v) + 6, y + bar_h / 2 + 4.5, pct, 12.5, t["text"], weight=600, tab=True))
    b.append(vline(x0 - 1, plot_top, plot_bot, t["base"]))
    H = notes(b, t, ["An item's outcome is right or wrong (C-Eval, BFCL) or pass or fail (LiveCodeBench). Engine 0.1.79; "
                     "default mode is",
                     "how most people run the server, deterministic mode repeats the hybrid's answers after a restart."],
              plot_bot + 46, W)
    desc = "Horizontal bars, share of 370 items whose outcome differs. " + "; ".join(f"{l} {p}" for l, _, p in rows) + "."
    return svg(W, H, t, title, desc, b)


# ---------------------------------------------------------------- figure 3: agreement by confidence
BINS = (("under 0.5", 0, 0.5), ("0.5 to 0.9", 0.5, 0.9), ("0.9 or more", 0.9, 1.01))
TEXTS = (("en", "English"), ("zh", "Chinese"), ("code", "Code"))


def fig3_data(z):
    P, out = "n_det_vs_u_det", []
    for tk, tl in TEXTS:
        for bl, a, b_ in BINS:
            row = {"text": tl, "bin": bl}
            for ctx in ("short", "long"):
                pm = list(z[f"{tk}__{ctx}__{P}__pmax_r"])[:1200]
                ag = list(z[f"{tk}__{ctx}__{P}__agree"])[:1200]
                ix = [i for i in range(1200) if a <= pm[i] < b_]
                row[ctx] = (100 * sum(ag[i] for i in ix) / len(ix), len(ix))
            out.append(row)
    return out


def fig3(theme, rows):
    t = THEMES[theme]
    W, x0, pw, vlo, vhi = 740, 170, 330, 70, 100
    sx = lambda v: x0 + (v - vlo) / (vhi - vlo) * pw
    title = "At equal confidence, agreement does not fall at 120K"
    b = [text(16, 28, title, 16, t["text"], weight=600),
         text(16, 48, "Top-1 agreement of the hybrid with Ultra on new text, by the probability Ultra gives its top "
                      "token", 12.5, t["text2"])]
    b.append(f'<circle cx="21" cy="71" r="4.5" fill="{t["surface"]}" stroke="{t["text2"]}" stroke-width="2"/>')
    b.append(text(32, 75, "1K context", 12.5, t["text"]))
    lx = 32 + textw("1K context", 12.5) + 22
    b.append(f'<circle cx="{lx + 5}" cy="71" r="5" fill="{t["blue"]}"/>')
    b.append(text(lx + 16, 75, "120K context", 12.5, t["text"]))
    cx = x0 + pw + 22
    b.append(text(cx, 98, "1K → 120K", 12, t["text2"]))
    b.append(text(W - 16, 98, "positions", 12, t["text2"], anchor="end"))
    top, pitch, ggap = 122, 22, 30
    ys, y = [], top
    for i in range(len(rows)):
        if i and i % 3 == 0:
            y += ggap
        ys.append(y)
        y += pitch
    plot_top, plot_bot = top - 30, ys[-1] + 14
    for v in range(vlo, vhi + 1, 5):
        if v > vlo:
            b.append(vline(sx(v), plot_top, plot_bot, t["grid"]))
        b.append(text(sx(v), plot_bot + 18, f"{v}%", 12, t["text2"], anchor="middle", tab=True))
    b.append(vline(x0 - 1, plot_top, plot_bot, t["base"]))
    for i, (r, y) in enumerate(zip(rows, ys)):
        if i % 3 == 0:
            b.append(text(16, y - 18, r["text"], 13, t["text"], weight=600))
        b.append(text(x0 - 12, y + 4.5, r["bin"], 13, t["text"], anchor="end"))
        (a1, n1), (a2, n2) = r["short"], r["long"]
        tip = f"{r['text']}, Ultra {r['bin']}: {num(a1, False)}% at 1K ({n1} positions), {num(a2, False)}% at 120K ({n2})"
        b.append(f'<g><title>{esc(tip)}</title>')
        if abs(sx(a2) - sx(a1)) > 2:
            b.append(f'<line x1="{sx(a1):.1f}" y1="{y}" x2="{sx(a2):.1f}" y2="{y}" stroke="{t["base"]}" stroke-width="2"/>')
        b.append(f'<circle cx="{sx(a1):.1f}" cy="{y}" r="4.5" fill="{t["surface"]}" stroke="{t["text2"]}" stroke-width="2"/>')
        b.append(f'<circle cx="{sx(a2):.1f}" cy="{y}" r="5" fill="{t["blue"]}" stroke="{t["surface"]}" stroke-width="2"/>')
        b.append("</g>")
        b.append(text(cx, y + 4.5, f"{num(a1, False)} → {num(a2, False)}", 12.5, t["text"], tab=True))
        b.append(text(W - 16, y + 4.5, f"{n1:,} / {n2:,}", 12, t["text2"], anchor="end", tab=True))
    H = notes(b, t, ["New text: the first 1,200 of 2,000 teacher-forced positions in each of three fixed texts. The last 800",
                     "repeat a passage that sits in the 120K context only, so both builds copy it there; they are left out.",
                     "Engine 0.1.83, deterministic mode. Positions: how many fall in the bin at 1K / at 120K."],
              plot_bot + 46, W)
    desc = ("Dot plot, agreement at 1K and 120K context per text and confidence bin. " +
            "; ".join(f"{r['text']} {r['bin']}: {num(r['short'][0], False)}% to {num(r['long'][0], False)}%" for r in rows) + ".")
    return svg(W, H, t, title, desc, b)


# ---------------------------------------------------------------- main
def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR"
    return struct.unpack(">II", head[16:24])


def render_png(svg_path, png_path):
    body = open(svg_path, encoding="utf-8").read()
    w = int(body.split('width="', 1)[1].split('"', 1)[0]); h = int(body.split('height="', 1)[1].split('"', 1)[0])
    profile = tempfile.mkdtemp(prefix="figb-chrome-")
    html = os.path.join(profile, "fig.html")
    with open(html, "w", encoding="utf-8") as f:
        f.write(f'<!doctype html><html><head><meta charset="utf-8"><style>html,body{{margin:0;padding:0}}'
                f'svg{{display:block}}</style></head><body>{body}</body></html>')
    try:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                        "--no-default-browser-check", "--disable-extensions", f"--user-data-dir={profile}",
                        "--force-device-scale-factor=2", f"--window-size={w},{h}", f"--screenshot={png_path}",
                        "file://" + html], check=True, capture_output=True, timeout=60)
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    assert png_size(png_path) == (2 * w, 2 * h), (png_path, png_size(png_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=cc.HERE_RUNS)
    ap.add_argument("--npz", default=cc.HERE_NPZ)
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args()
    runs, npz = os.path.expanduser(args.runs), os.path.expanduser(args.npz)
    rows = cc.load_rows([f"{runs}/results.jsonl"])
    f1, allp = [], []
    for k in cc.TASKS9:
        p = cc.pairs_of(rows, k, "n_det", "u_det")
        allp += p
        f1.append((k, cc.summary(p)))
    f1.append(("pooled", cc.summary(allp)))
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        res = cc.section4(f"{runs}/results.jsonl")
    f3 = fig3_data(cc.load_npz(npz))
    with open(os.path.join(HERE, "b-fig1-data.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["benchmark", "items", "hybrid %", "ultra %", "hybrid - ultra (points)", "ci low", "ci high",
                    "only hybrid right", "only ultra right"])
        for k, s in f1:
            w.writerow([k, s["n"], round(s["a"], 2), round(s["b"], 2), round(s["d"], 3), round(s["lo"], 3),
                        round(s["hi"], 3), s["only_a"], s["only_b"]])
    with open(os.path.join(HERE, "b-fig2-data.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pair", "items whose outcome differs", "C-Eval answers changed", "BFCL calls changed"])
        for k, v in res.items():
            w.writerow([k, *v])
    with open(os.path.join(HERE, "b-fig3-data.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["text", "ultra top-token probability", "agreement 1K %", "positions 1K", "agreement 120K %",
                    "positions 120K"])
        for r in f3:
            w.writerow([r["text"], r["bin"], round(r["short"][0], 3), r["short"][1], round(r["long"][0], 3), r["long"][1]])
    for theme in THEMES:
        sfx = "" if theme == "light" else "-dark"
        for stem, body in (("b-fig1-forest", fig1(theme, f1)), ("b-fig2-flips", fig2(theme, res)),
                           ("b-fig3-confidence", fig3(theme, f3))):
            path = os.path.join(HERE, f"{stem}{sfx}.svg")
            with open(path, "w", encoding="utf-8") as f:
                f.write(body)
            if args.png:
                render_png(path, path[:-4] + ".png")
    for k, s in f1:
        print(f"{k:11s} {num(s['d'])} [{num(s['lo'])}, {num(s['hi'])}] n={s['n']}")
    print(res)
    for r in f3:
        print(r)


if __name__ == "__main__":
    main()
