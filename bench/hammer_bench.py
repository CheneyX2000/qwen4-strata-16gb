#!/usr/bin/env python3
"""A/B benchmark for the Strata server: run the same suites against each server configuration.

Usage:
  hammer_bench.py --label mtp-default --suites decode,prefill,conc,agents [--out results.jsonl]

Suites (all greedy, so outputs can also be compared across configurations):
  decode   five kinds of output (prose, new code, code edit, JSON, thinking), 2 runs each
  prefill  fresh prompts of 4K / 16K / 48K tokens (a unique tag defeats every cache)
  conc     N requests at the same moment, N = 1, 2, 3, 4
  agents   simulated agents taking turns (growing histories, side requests, tool time), K = 1, 2, 4, 6
  metrics  one /metrics snapshot

Every request is one JSON line in --out with the label, so configurations can be compared later.
Stdlib only. Reads the server address from opencode.jsonc and the key from secrets/strata.key.
"""
import argparse, json, os, random, re, string, sys, threading, time, urllib.request

CFG = os.path.expanduser("~/.config/opencode/opencode.jsonc")
KEY = os.environ.get("HAMMER_KEY") or open(os.path.expanduser("~/.config/opencode/secrets/strata.key")).read().strip()
BASE = os.environ.get("STRATA_BASE") or re.search(r'"baseURL":\s*"([^"]+)"', open(CFG).read()).group(1).rstrip("/")
ROOT = BASE[:-3] if BASE.endswith("/v1") else BASE
HDR = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
OUT = None
LABEL = None
LOCK = threading.Lock()


def get_json(path, timeout=10):
    return json.load(urllib.request.urlopen(urllib.request.Request(ROOT + path, headers=HDR), timeout=timeout))


def model_id():
    return os.environ.get("HAMMER_MODEL") or get_json("/v1/models")["data"][0]["id"]


def stream_chat(messages, max_tokens=400, think=False, extra=None, timeout=1800):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": bool(think)}}
    if extra:
        body.update(extra)
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(), headers=HDR)
    t0 = time.time()
    first = None
    content, reasoning, usage, timings, finish = [], [], None, None, None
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
            timings = ev.get("timings") or timings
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
    ct = u.get("completion_tokens") or 0
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    return {"ttft": round(first - t0, 3) if first else None, "total": round(t1 - t0, 3),
            "prompt_tokens": u.get("prompt_tokens"), "cached_tokens": cached, "completion_tokens": ct,
            "decode_tps": round(ct / (t1 - first), 2) if (first and ct and t1 > first) else None,
            "finish": finish, "timings": timings, "text": "".join(content), "reasoning_chars": len("".join(reasoning))}


def log(rec):
    rec = {"label": LABEL, "t": round(time.time(), 1), **rec}
    with LOCK:
        OUT.write(json.dumps(rec, ensure_ascii=False) + "\n")
        OUT.flush()
    keep = {k: rec.get(k) for k in ("suite", "case", "rep", "ttft", "decode_tps", "prompt_tokens", "cached_tokens",
                                    "completion_tokens", "total", "agg_tps", "wall", "drafts_offered", "drafts_accepted") if rec.get(k) is not None}
    print(json.dumps(keep), flush=True)


def words(n, seed):
    rnd = random.Random(seed)
    vocab = ["".join(rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(3, 9))) for _ in range(3000)]
    return " ".join(rnd.choice(vocab) for _ in range(n))


CODE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "strata_bench.py")).read()[:6000]
DECODE_CASES = {
    "prose": ("Write a 350-word essay on how the printing press changed science. Plain prose, no headings.", False),
    "code_new": ("Write a complete Python module implementing an LRU cache with TTL expiry, thread safety, "
                 "type hints and docstrings. Output only the code.", False),
    "code_edit": ("Return the full file below with every function's docstring rewritten to start with 'Bench:' and "
                  "nothing else changed. Output only the code.\n\n```python\n" + CODE + "\n```", False),
    "json": ("Return a JSON array of 12 fictional employees with fields id, name, title, team, start_date, "
             "skills (3 strings), manager_id. Output only JSON.", False),
    "think": ("A train leaves at 9:40 and travels 214 km at 83 km/h, then waits 17 minutes, then travels 96 km at "
              "64 km/h. When does it arrive? Answer with the time only.", True),
}


def draft_totals():
    """The server's running draft counters (offered, accepted), or (None, None) when it does not report them."""
    try:
        t = get_json("/metrics").get("totals") or {}
        return t.get("drafts_offered"), t.get("drafts_accepted")
    except Exception:
        return None, None


def suite_decode(reps=2):
    for case, (prompt, think) in DECODE_CASES.items():
        for rep in range(reps):
            o0, a0 = draft_totals()
            r = stream_chat([{"role": "user", "content": prompt}], max_tokens=1200 if think else 400, think=think)
            o1, a1 = draft_totals()
            drafts = {"drafts_offered": o1 - o0, "drafts_accepted": a1 - a0} if None not in (o0, a0, o1, a1) else {}
            log({"suite": "decode", "case": case, "rep": rep, **r, **drafts, "text": r["text"][:4000]})


def warmup():
    """One unlogged pass over the decode cases, the same for every configuration: the engine adapts which experts it
    keeps on the card to the recent work, so without this the first measured pass is slower for reasons that are not
    the configuration's."""
    for case, (prompt, think) in DECODE_CASES.items():
        stream_chat([{"role": "user", "content": prompt}], max_tokens=1200 if think else 400, think=think)


def suite_prefill(sizes=(4000, 16000, 48000)):
    for n in sizes:
        tag = f"{time.time_ns()}"
        # NOTE: these random words cost ~3.4 tokens each, so the 4k/16k/48k cases are really ~10K/41K/121K tokens;
        # kept as is so results stay comparable across configurations (prompt_tokens records the true size).
        text = words(int(n * 0.75), seed=n + int(tag[-6:]))
        r = stream_chat([{"role": "user", "content": f"[{tag}] Here is a list of words:\n{text}\n\nHow many words "
                          "start with the letter q? Guess, answer with one number."}], max_tokens=16)
        log({"suite": "prefill", "case": f"{n//1000}k", **r, "text": r["text"][:200],
             "prefill_tps": round(r["prompt_tokens"] / r["ttft"], 1) if r["ttft"] and r["prompt_tokens"] else None})


def suite_conc(levels=(1, 2, 3, 4), max_tokens=300):
    for n in levels:
        res = [None] * n
        def worker(i):
            p = f"[{time.time_ns()}-{i}] Write a detailed 300-word story about a lighthouse keeper number {i}."
            res[i] = stream_chat([{"role": "user", "content": p}], max_tokens=max_tokens)
        t0 = time.time()
        th = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        [x.start() for x in th]
        [x.join() for x in th]
        wall = time.time() - t0
        toks = sum(r["completion_tokens"] for r in res)
        log({"suite": "conc", "case": f"c{n}", "wall": round(wall, 2), "agg_tps": round(toks / wall, 2),
             "per_request": [{k: r[k] for k in ("ttft", "total", "decode_tps", "completion_tokens")} for r in res]})


SHARED = words(6000, seed=7)  # ~8K tokens, like an agent harness's system prompt and tool definitions


def suite_agents(levels=(1, 2, 4, 6), turns=4, tool_s=3.0):
    """K agents run at once. Each turn: send history, get ~120 tokens, 'run a tool' (sleep), append ~1.5K tokens.
    Every second turn the client also sends a short side request (a title), as agent harnesses do."""
    for k in levels:
        stats = []
        def agent(i):
            hist = [{"role": "system", "content": SHARED + "\n\nAgent role: " + words(1500, seed=100 + i)}]
            for t in range(turns):
                hist.append({"role": "user", "content": f"Tool output (agent {i}, step {t}):\n" + words(1100, seed=1000 * i + t)
                             + "\n\nIn at most 80 words, say what you will do next."})
                r = stream_chat(hist, max_tokens=120)
                hist.append({"role": "assistant", "content": r["text"] or "ok"})
                stats.append({"agent": i, "turn": t, "kind": "main", **{x: r[x] for x in ("ttft", "total", "prompt_tokens", "cached_tokens", "completion_tokens")}})
                if t % 2 == 1:
                    s = stream_chat([{"role": "user", "content": "Give a 5-word title for: " + hist[-2]["content"][:1500]}], max_tokens=20)
                    stats.append({"agent": i, "turn": t, "kind": "side", **{x: s[x] for x in ("ttft", "total", "prompt_tokens", "cached_tokens", "completion_tokens")}})
                time.sleep(tool_s)
        t0 = time.time()
        th = [threading.Thread(target=agent, args=(i,)) for i in range(k)]
        [x.start() for x in th]
        [x.join() for x in th]
        wall = time.time() - t0
        main = [s for s in stats if s["kind"] == "main"]
        reread = sum((s["prompt_tokens"] or 0) - (s["cached_tokens"] or 0) for s in main)
        log({"suite": "agents", "case": f"k{k}", "wall": round(wall, 2), "turns": len(main),
             "reread_tokens": reread, "ttft_main_avg": round(sum(s["ttft"] or 0 for s in main) / len(main), 2),
             "ttft_main_max": max(s["ttft"] or 0 for s in main), "steps": stats})


def suite_long(n=100000):
    """Decode speed deep in a long conversation: the K/V of a 100K prompt takes VRAM from the expert cache.
    First request reads the whole prompt; the second continues it (prompt reused), so its decode is the steady state."""
    tag = f"{time.time_ns()}"
    text = words(int(n / 3.4), seed=int(tag[-6:]))  # these random words cost ~3.4 tokens each (measured)
    msgs = [{"role": "user", "content": f"[{tag}] Background notes:\n{text}\n\nIgnore the notes above. "
             "Write a 300-word story about a lighthouse keeper."}]
    r = stream_chat(msgs, max_tokens=400)
    log({"suite": "long", "case": f"{n//1000}k-first", **r, "text": r["text"][:300],
         "prefill_tps": round(r["prompt_tokens"] / r["ttft"], 1) if r["ttft"] and r["prompt_tokens"] else None})
    msgs += [{"role": "assistant", "content": r["text"] or "ok"},
             {"role": "user", "content": "Continue the story for another 300 words."}]
    r2 = stream_chat(msgs, max_tokens=400)
    log({"suite": "long", "case": f"{n//1000}k-second", **r2, "text": r2["text"][:300]})


def suite_metrics():
    try:
        m = get_json("/metrics")
    except Exception as e:
        m = {"error": str(e)}
    log({"suite": "metrics", "metrics": m})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--suites", default="metrics,decode,prefill,conc,agents,metrics")
    ap.add_argument("--out", default=os.path.expanduser("~/.config/opencode/lab/results/hammer.jsonl"))
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--warmup", action="store_true", help="one unlogged pass over the decode cases first")
    a = ap.parse_args()
    LABEL = a.label
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    OUT = open(a.out, "a")
    MODEL = model_id()
    stream_chat([{"role": "user", "content": "Say hi."}], max_tokens=8)  # warm-up, not logged
    if a.warmup:
        warmup()
    for s in a.suites.split(","):
        {"decode": lambda: suite_decode(a.reps), "prefill": suite_prefill, "conc": suite_conc,
         "agents": suite_agents, "long": suite_long, "metrics": suite_metrics}[s.strip()]()
