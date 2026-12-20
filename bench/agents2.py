#!/usr/bin/env python3
"""agents2.py - the agent test of section 3, corrected (December 19).

hammer_bench.py's agent suite runs K = 1, 2, 4, 6 concurrent agents in one server process with fixed seeds, so every K
run repeats the earlier runs' agents prompt for prompt until a reply differs. A build whose greedy replies repeat within
one server process then continues those conversations and re-reads almost nothing. This script runs the same suite in
one of two modes and logs every reply:
  --mode O   the original suite: the same seeds, prompts, max_tokens, sleeps and side requests as suite_agents
  --mode F   new conversations: seeds unique to every agent, K and pass (--seed-base N, N >= 1, a new N for each pass)
Per K it writes one JSON line like hammer_bench.py's (label, suite "agents", case kK, wall, turns, reread_tokens,
ttft_main_avg, ttft_main_max, steps) plus mode, pass and seed_base, and each step carries the reply text and finish.

Stdlib only. Server from STRATA_BASE, key from HAMMER_KEY (both required; nothing is read from config files):
  STRATA_BASE=http://127.0.0.1:8080/v1 HAMMER_KEY=<your API key> python3 agents2.py --label mine --pass F1 --mode F \
      --seed-base 1 --out ./agents.jsonl
"""
import argparse, json, os, random, string, sys, threading, time, urllib.request

BASE = os.environ["STRATA_BASE"].rstrip("/")
ROOT = BASE[:-3] if BASE.endswith("/v1") else BASE
HDR = {"Authorization": "Bearer " + os.environ["HAMMER_KEY"], "Content-Type": "application/json"}
LOCK = threading.Lock()
OUT = LABEL = MODEL = None


def get_json(path, timeout=10):
    return json.load(urllib.request.urlopen(urllib.request.Request(ROOT + path, headers=HDR), timeout=timeout))


def stream_chat(messages, max_tokens=400, think=False, timeout=1800):
    """hammer_bench.py's stream_chat (same request body), plus the reply text whatever its length."""
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": bool(think)}}
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(), headers=HDR)
    t0 = time.time()
    first = None
    content, reasoning, usage, finish = [], [], None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except Exception:
                continue
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                finish = ch.get("finish_reason") or finish
                rc = d.get("reasoning_content") or d.get("reasoning")
                if rc or d.get("content"):
                    if first is None:
                        first = time.time()
                    (reasoning if rc else content).append(rc or d["content"])
    t1 = time.time()
    u = usage or {}
    return {"ttft": round(first - t0, 3) if first else None, "total": round(t1 - t0, 3),
            "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": u.get("completion_tokens") or 0, "finish": finish, "text": "".join(content),
            "reasoning_chars": len("".join(reasoning))}


def words(n, seed):  # hammer_bench.py's, unchanged
    rnd = random.Random(seed)
    vocab = ["".join(rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(3, 9))) for _ in range(3000)]
    return " ".join(rnd.choice(vocab) for _ in range(n))


SHARED = words(6000, seed=7)  # hammer_bench.py's shared system prompt (about 18K tokens of random words)
STEP_KEYS = ("ttft", "total", "prompt_tokens", "cached_tokens", "completion_tokens", "finish", "text")


def seeds(mode, base, k, i, t):
    """(role seed, tool seed) for agent i at turn t of the K = k run."""
    if mode == "O":
        return 100 + i, 1000 * i + t                       # hammer_bench.py suite_agents
    return (10_000_000 + base * 100_000 + k * 1_000 + i,    # fresh: unique per pass, K, agent (and turn)
            20_000_000 + base * 100_000 + k * 1_000 + 10 * i + t)


def run_k(k, mode, base, turns, tool_s):
    stats = []

    def agent(i):
        hist = [{"role": "system", "content": SHARED + "\n\nAgent role: " + words(1500, seed=seeds(mode, base, k, i, 0)[0])}]
        for t in range(turns):
            hist.append({"role": "user", "content": f"Tool output (agent {i}, step {t}):\n"
                         + words(1100, seed=seeds(mode, base, k, i, t)[1])
                         + "\n\nIn at most 80 words, say what you will do next."})
            r = stream_chat(hist, max_tokens=120)
            hist.append({"role": "assistant", "content": r["text"] or "ok"})
            stats.append({"agent": i, "turn": t, "kind": "main", **{x: r[x] for x in STEP_KEYS}})
            if t % 2 == 1:
                s = stream_chat([{"role": "user", "content": "Give a 5-word title for: " + hist[-2]["content"][:1500]}],
                                max_tokens=20)
                stats.append({"agent": i, "turn": t, "kind": "side", **{x: s[x] for x in STEP_KEYS}})
            time.sleep(tool_s)

    t0 = time.time()
    th = [threading.Thread(target=agent, args=(i,)) for i in range(k)]
    [x.start() for x in th]
    [x.join() for x in th]
    wall = time.time() - t0
    main = [s for s in stats if s["kind"] == "main"]
    reread = sum((s["prompt_tokens"] or 0) - (s["cached_tokens"] or 0) for s in main)
    rec = {"label": LABEL, "t": round(time.time(), 1), "suite": "agents", "case": f"k{k}", "mode": mode,
           "pass": PASS, "seed_base": base, "wall": round(wall, 2), "turns": len(main), "reread_tokens": reread,
           "ttft_main_avg": round(sum(s["ttft"] or 0 for s in main) / len(main), 2),
           "ttft_main_max": max(s["ttft"] or 0 for s in main), "steps": stats}
    with LOCK:
        OUT.write(json.dumps(rec, ensure_ascii=False) + "\n")
        OUT.flush()
    comp = sum(s["completion_tokens"] for s in main)
    capped = sum(1 for s in main if s["completion_tokens"] >= 120)
    print(f"k{k} {mode}/{PASS}: wall {wall:.1f} s, re-read {reread}, completion {comp} ({capped} capped)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=("O", "F"), required=True)
    ap.add_argument("--pass", dest="pass_", required=True, help="pass name for the log, e.g. O, F1, F2")
    ap.add_argument("--seed-base", type=int, default=0, help="F only: a pass number >= 1, unique per pass")
    ap.add_argument("--ks", default="1,2,4,6")
    ap.add_argument("--out", required=True)
    ap.add_argument("--turns", type=int, default=4, help="dry runs only; the suite uses 4")
    ap.add_argument("--tool-s", type=float, default=3.0, help="dry runs only; the suite uses 3.0")
    a = ap.parse_args()
    if a.mode == "F" and a.seed_base < 1:
        sys.exit("--mode F needs --seed-base >= 1")
    LABEL, PASS = a.label, a.pass_
    OUT = open(a.out, "a")
    MODEL = os.environ.get("HAMMER_MODEL") or get_json("/v1/models")["data"][0]["id"]
    stream_chat([{"role": "user", "content": "Say hi."}], max_tokens=8)  # as hammer_bench.py: warm-up, not logged
    for k in (int(x) for x in a.ks.split(",")):
        run_k(k, a.mode, a.seed_base if a.mode == "F" else None, a.turns, a.tool_s)
