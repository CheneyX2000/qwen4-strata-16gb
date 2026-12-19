#!/usr/bin/env python3
"""Benchmark the strata OpenAI-compatible endpoint (stdlib only).

Usage: python3 strata_bench.py <test> [args]
Tests: decode, prefill N, concurrency K, tools, vision PATH, effort, metrics
"""
import json, os, re, sys, time, base64, threading, urllib.request, random, string

CFG = os.path.expanduser("~/.config/opencode/opencode.jsonc")
_s = open(CFG).read()
KEY = open(os.path.expanduser("~/.config/opencode/secrets/strata.key")).read().strip()
BASE = re.search(r'"baseURL":\s*"([^"]+)"', _s).group(1).rstrip("/")
MODEL = json.load(urllib.request.urlopen(urllib.request.Request(
    BASE + "/models", headers={"Authorization": "Bearer " + KEY}), timeout=10))["data"][0]["id"]  # whatever is served now


def stream_chat(messages, max_tokens=512, extra=None, tools=None, timeout=900):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}}
    if tools:
        body["tools"] = tools
    if extra:
        body.update(extra)
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + KEY,
                                          "Content-Type": "application/json"})
    t0 = time.time()
    first = None
    first_content = None
    content, reasoning = [], []
    tool_calls = {}
    usage = None
    finish = None
    n_chunks = 0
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
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                rc = d.get("reasoning_content") or d.get("reasoning")
                if rc:
                    if first is None:
                        first = time.time()
                    reasoning.append(rc)
                    n_chunks += 1
                if d.get("content"):
                    if first is None:
                        first = time.time()
                    if first_content is None:
                        first_content = time.time()
                    content.append(d["content"])
                    n_chunks += 1
                for tc in d.get("tool_calls") or []:
                    if first is None:
                        first = time.time()
                    i = tc.get("index", 0)
                    slot = tool_calls.setdefault(i, {"name": "", "arguments": "", "id": tc.get("id")})
                    fn = tc.get("function", {})
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
    t1 = time.time()
    return {"t_total": t1 - t0, "ttft": (first - t0) if first else None,
            "content": "".join(content), "reasoning": "".join(reasoning),
            "tool_calls": [tool_calls[k] for k in sorted(tool_calls)], "usage": usage,
            "finish": finish, "chunks": n_chunks,
            "decode_s": (t1 - first) if first else None}


def report(tag, r):
    u = r["usage"] or {}
    ct = u.get("completion_tokens")
    pt = u.get("prompt_tokens")
    dec = (ct / r["decode_s"]) if (ct and r["decode_s"]) else None
    print(f"[{tag}] prompt={pt} completion={ct} ttft={r['ttft']:.2f}s total={r['t_total']:.2f}s "
          f"decode~{dec:.1f} tok/s finish={r['finish']} reasoning_chars={len(r['reasoning'])} "
          f"content_chars={len(r['content'])}" if dec else
          f"[{tag}] prompt={pt} completion={ct} ttft={r['ttft']} total={r['t_total']:.2f}s finish={r['finish']}")
    return dec


def rand_text(n_words, seed):
    rnd = random.Random(seed)
    words = ["".join(rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(3, 9))) for _ in range(2000)]
    return " ".join(rnd.choice(words) for _ in range(n_words))


def t_decode():
    msgs = [{"role": "user", "content": "Write a detailed, well-structured essay (about 700 words) on the history of the printing press. Nonce:" + str(time.time())}]
    r = stream_chat(msgs, max_tokens=1200, extra={"reasoning_effort": "none"})
    report("decode/no-think", r)
    print(r["content"][:300].replace("\n", " "))


def t_prefill(n_words):
    # unique random text so the conversation cache cannot reuse it
    txt = rand_text(n_words, seed=time.time())
    msgs = [{"role": "user", "content": txt + "\n\nIgnore the text above. Reply with exactly the word: OK"}]
    r = stream_chat(msgs, max_tokens=8, extra={"reasoning_effort": "none"})
    pt = (r["usage"] or {}).get("prompt_tokens")
    print(f"[prefill] prompt_tokens={pt} ttft={r['ttft']:.2f}s => ~{pt / r['ttft']:.0f} tok/s; reply={r['content']!r}")
    # second call reusing the same prefix + a long answer to measure decode at long context
    msgs2 = [{"role": "user", "content": txt + "\n\nIgnore the text above. Now write a 400-word story about a lighthouse keeper."}]
    r2 = stream_chat(msgs2, max_tokens=700, extra={"reasoning_effort": "none"})
    report(f"decode@{pt}ctx (prefix reuse)", r2)


def t_concurrency(k):
    results = [None] * k

    def worker(i):
        msgs = [{"role": "user", "content": f"Count from 1 to 60 in words, comma separated. Run {i} {time.time()}"}]
        results[i] = stream_chat(msgs, max_tokens=400, extra={"reasoning_effort": "none"})
    t0 = time.time()
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(k)]
    for t in ths:
        t.start()
        time.sleep(0.05)
    for t in ths:
        t.join()
    wall = time.time() - t0
    for i, r in enumerate(results):
        report(f"conc#{i}", r)
    total_tokens = sum((r["usage"] or {}).get("completion_tokens", 0) for r in results)
    print(f"[concurrency k={k}] wall={wall:.1f}s aggregate={total_tokens / wall:.1f} tok/s")


TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from disk",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
]


def t_tools():
    msgs = [{"role": "user", "content": "What's the weather in Boston and in Shanghai (celsius)? Also read the file ./notes.txt. Do all three at once."}]
    r = stream_chat(msgs, max_tokens=1500, tools=TOOLS, extra={"reasoning_effort": "low"})
    report("tools", r)
    for tc in r["tool_calls"]:
        print("  tool_call:", tc["name"], tc["arguments"])
    print("  content:", r["content"][:200])


def t_vision(path):
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    mime = "image/png" if path.endswith(".png") else "image/jpeg"
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image precisely. Transcribe all text you can read, and give the numbers shown in any chart."},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]}]
    r = stream_chat(msgs, max_tokens=1500, extra={"reasoning_effort": "none"})
    report("vision", r)
    print(r["content"])


def t_effort():
    q = "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. A second bat costs twice the first. How much do the second bat and ball cost together? Answer with just the number."
    for eff in ["none", "low", "high"]:
        r = stream_chat([{"role": "user", "content": q + f" ({eff})"}], max_tokens=6000, extra={"reasoning_effort": eff})
        u = r["usage"] or {}
        print(f"[effort={eff}] completion={u.get('completion_tokens')} reasoning_chars={len(r['reasoning'])} t={r['t_total']:.1f}s answer={r['content'].strip()[:60]!r}")


def t_metrics():
    req = urllib.request.Request(BASE.replace("/v1", "") + "/metrics", headers={"Authorization": "Bearer " + KEY})
    d = json.load(urllib.request.urlopen(req, timeout=10))
    for q in d["requests"][:8]:
        print({k: q.get(k) for k in ("prompt_tokens", "reused", "output_tokens", "prompt_ms", "decode_tok_s", "drafts_offered", "drafts_accepted", "duration_s")})
    print("cache:", {k: d["conversation_cache"].get(k) for k in ("slots", "parked", "evictions", "restores", "requests_reused")})
    print("live:", d["live"])


if __name__ == "__main__":
    t = sys.argv[1]
    if t == "decode":
        t_decode()
    elif t == "prefill":
        t_prefill(int(sys.argv[2]))
    elif t == "concurrency":
        t_concurrency(int(sys.argv[2]))
    elif t == "tools":
        t_tools()
    elif t == "vision":
        t_vision(sys.argv[2])
    elif t == "effort":
        t_effort()
    elif t == "metrics":
        t_metrics()
