#!/usr/bin/env python3
"""ceval20.py - the 20 C-Eval questions of the determinism runs, sent the way our eval runner sent them.

Stdlib only. Subcommands:

  python3 ceval20.py select --val val.jsonl
      Print the 20 questions (subject/id) and the hash of each request. Compare the hashes with the
      request_sha16 column of reply-hashes.csv: equal hashes mean byte-identical prompts.

  python3 ceval20.py ask --val val.jsonl --label NAME --out replies.jsonl [--base URL] [--reverse]
      Send the 20 questions one at a time (non-streaming, temperature 0, thinking off, max 1,024 tokens)
      and append one JSON line per reply. The API key comes from the STRATA_API_KEY environment variable.
      --reverse sends them in reverse order (the order tests); --n 40 sends the first 40 of the same shuffle
      (the 40-question runs). select takes both.

  python3 ceval20.py compare A.jsonl B.jsonl [...]
      Byte-for-byte comparison per question: identical, or the first differing character.

  python3 ceval20.py hashes replies.jsonl
      The sha256 (first 16 hex digits) of each reply, as in the reply_sha256_16 column of reply-hashes.csv.

val.jsonl holds one JSON object per row of the "val" split of every subject of the ceval/ceval-exam dataset
(1,346 rows), each with the subject's name added as "_config". Our runner picked the questions as a prefix
of one fixed shuffle: all items sorted by "subject/id", shuffled with random.Random(7), the first 20 (or 40).
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.request

PROMPT = "以下是中国考试的单项选择题。请先逐步分析，最后以“答案：X”的格式给出正确选项（X 为 A、B、C、D 之一）。\n\n{q}\n{opts}"


def items(val_path, reverse=False, n=20):
    rows = [json.loads(line) for line in open(val_path, encoding="utf-8") if line.strip()]
    out = [{"id": f"{r['_config']}/{r['id']}", "q": r["question"], "opts": [r["A"], r["B"], r["C"], r["D"]],
            "ans": r["answer"]} for r in rows]
    order = sorted(out, key=lambda x: str(x["id"]))
    random.Random(7).shuffle(order)
    return order[:n][::-1] if reverse else order[:n]


def messages(it):
    opts = "\n".join(f"{'ABCD'[i]}. {o}" for i, o in enumerate(it["opts"]))
    return [{"role": "user", "content": PROMPT.format(q=it["q"], opts=opts)}]


def request_hash(msgs):
    return hashlib.sha256(json.dumps([msgs, None], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def post(base, key, path, body=None, timeout=7200):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def cmd_select(a):
    for it in items(a.val, a.reverse, a.n):
        print(f"{it['id']:45s} {request_hash(messages(it))}  gold {it['ans']}")


def cmd_ask(a):
    key = os.environ.get("STRATA_API_KEY")
    if not key:
        sys.exit("set STRATA_API_KEY")
    base = a.base.rstrip("/")
    model = post(base, key, "/models")["data"][0]["id"]
    with open(a.out, "a", encoding="utf-8") as out:
        for it in items(a.val, a.reverse, a.n):
            msgs = messages(it)
            body = {"model": model, "messages": msgs, "max_tokens": 1024, "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.0}
            t0 = time.time()
            r = post(base, key, "/chat/completions", body)
            ch = (r.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            rec = {"label": a.label, "id": it["id"], "request_sha16": request_hash(msgs),
                   "content": msg.get("content") or "", "finish": ch.get("finish_reason"),
                   "usage": r.get("usage") or {}, "timings": r.get("timings"), "elapsed": round(time.time() - t0, 2)}
            out.write(json.dumps(rec, ensure_ascii=True) + "\n")
            out.flush()
            tps = (rec["timings"] or {}).get("predicted_per_second")
            print(f"{it['id']:45s} {rec['usage'].get('completion_tokens')} tokens, {tps} tok/s", flush=True)


def load(path):
    return {r["id"]: r["content"] for r in map(json.loads, open(path, encoding="utf-8")) if "content" in r}


def cmd_compare(a):
    runs = [load(p) for p in a.files]
    ids = [i for i in runs[0] if all(i in r for r in runs)]
    same = 0
    for i in ids:
        first = runs[0][i]
        diffs = []
        for r in runs[1:]:
            t = r[i]
            k = next((n for n, (x, y) in enumerate(zip(first, t)) if x != y), None)
            if k is None and len(first) != len(t):
                k = min(len(first), len(t))
            diffs.append(k)
        if all(k is None for k in diffs):
            same += 1
            print(f"{i:45s} identical ({len(first)} characters)")
        else:
            print(f"{i:45s} first difference at character {', '.join('-' if k is None else str(k) for k in diffs)}")
    print(f"{same} of {len(ids)} identical across {len(runs)} runs")


def cmd_hashes(a):
    for i, c in load(a.file).items():
        print(f"{i:45s} {hashlib.sha256(c.encode('utf-8')).hexdigest()[:16]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--val", required=True)
    s.add_argument("--reverse", action="store_true")
    s.add_argument("--n", type=int, default=20)
    s = sub.add_parser("ask")
    s.add_argument("--val", required=True)
    s.add_argument("--label", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--base", default="http://127.0.0.1:8080/v1")
    s.add_argument("--reverse", action="store_true")
    s.add_argument("--n", type=int, default=20)
    s = sub.add_parser("compare")
    s.add_argument("files", nargs="+")
    s = sub.add_parser("hashes")
    s.add_argument("file")
    a = ap.parse_args()
    {"select": cmd_select, "ask": cmd_ask, "compare": cmd_compare, "hashes": cmd_hashes}[a.cmd](a)


if __name__ == "__main__":
    main()
