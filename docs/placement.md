---
layout: plain
title: "Same prompt, different answer: how expert placement changes a MoE's output on a 16 GB card, and the benchmark it broke"
description: "Where Strata computes Qwen4-35B-A3B's experts on a 16 GB card can change its answers: the NVFP4 hybrid repeated itself only with its missed experts on the GPU, which cost 28% of decode speed, and a benchmark that replays conversations ranked our builds wrongly."
image:
  path: /assets/social-card-placement.png
  width: 1280
  height: 640
  alt: "Same prompt, different answer: how expert placement changes a MoE's output on a 16 GB card, and the benchmark it broke. 12 of 12 repeated agent turns identical with the hybrid's missed experts on the GPU, 0 of 12 with them on the CPU; running those misses on the GPU costs 28% of decode speed, about as much as deterministic mode (27%); at 6 agents the hybrid took 66 s and Compact-v3 84 s with new conversations, and 47 s each when the same ones were replayed."
---

# Same prompt, different answer: how expert placement changes a MoE's output on a 16 GB card, and the benchmark it broke

*December 2026. One machine with an RTX 5060 Ti 16 GB; Strata 0.2.33 (engine 0.1.83) for the agent runs of sections 1 and 4, engine 0.1.84 for the request sequence of section 5. Every number from those runs is re-derived by `check_claims_c.py` from the data of section 8. The other numbers come from the [main post](./), with its data.*

On a 16 GB card, Strata keeps most of Qwen4-35B-A3B's routed experts in system RAM. Each time a token is routed to an expert, the engine computes that expert in one of three places: on the GPU from its expert cache, on the GPU after reading the expert over PCIe, or on the CPU. Which place it picks depends on what the cache holds at that moment, on a few settings, and on the other tokens in the batch. Where two places do different arithmetic, the same prompt can get a different answer, depending on what the server did before. The [main post](./) gives, build by build, the settings that make answers repeat across restarts. This post is about the cause they have in common, and about one of our benchmarks that it skewed.

## TL;DR

- **Where an expert runs can change the arithmetic, in three ways on this setup.** On Strata's .strata tiers, which experts are cached decides which kernel the prompt path uses. The prompt's CPU share computes some prompt rows on the CPU. And the hybrid build's NVFP4 experts, by what our runs show, come out differently on the GPU and on the CPU.
- **For the hybrid, the missed experts have to run on the GPU for it to repeat itself, and even that did not cover every request.** Replaying the same agent conversations in one server process, 12 of 12 repeated turns were identical with the misses on the GPU, and 0 of 12 with them on the CPU or with the default split. In another request sequence, one answer still changed within one process, the same way in two starts. Running the misses on the GPU costs 28% of decode speed, about as much as deterministic mode (27%).
- **Ultra repeated every answer within one process with the main post's settings**, in the request sequence of a user report: after a reused prefix, other prompts and a long document, with drafting on, MTP only or off. Without `STRATA_PREFILL_GROUP_GATHER=0`, one answer changed after the long document.
- **A benchmark that replays the same conversations in one process rewards the builds that repeat themselves.** Our agent suite put the hybrid and Compact-v3 level at 6 agents (47 s each). With new conversations, the hybrid took 66 s and Compact-v3 84 s.
- **So repeatable answers take a set of settings per format, and a benchmark should use new prompts or report how often its replies repeat.**

## 1. The symptom: a benchmark that ranked our builds wrongly

Our benchmark script's agent suite runs 1, 2, 4 and 6 concurrent coding agents for four turns each, one count after the other, in one server process. Agent *i* gets the same system prompt and the same tool outputs at every count. So at 2 agents, agent 0 replays its conversation from the 1-agent run, and at 6 agents, agents 0–3 replay theirs from the 4-agent run.

On December 19 (engine 0.1.83) we ran each build twice with new conversations in every run (`agents2.py --mode F`), and once more with the old suite, in the same server process:

| Total seconds for 1 / 2 / 4 / 6 agents | Ultra | Hybrid | Compact-v3 |
|---|---|---|---|
| New conversations (mean of two runs) | 32 / 35 / 66 / 100 | 24 / 26 / 43 / 66 | 28 / 31 / 56 / 84 |
| The same conversations replayed | 30 / 29 / 48 / 57 | 23 / 22 / 35 / 47 | 24 / 27 / 40 / 47 |

At 6 agents, replaying took 43 s off Ultra's time and 37 s off Compact-v3's, but 20 s off the hybrid's. The replies explain it. Ultra and Compact-v3 gave the same greedy reply again in all 28 repeated turns, so the server continued each replayed conversation from where it had parked it: at 6 agents, four agents re-read almost nothing, and the run re-read 44,165 prompt tokens instead of about 132,800. The hybrid's reply differed in 25 of the 28 repeated turns, so it re-read each conversation from the first reply that differed, 78,111 tokens in all. Its first reply differed for 6 of the 7 repeated agents, although the prompt was byte for byte the same.

At 4–6 agents this test mostly measures prompt processing under load (main post, section 3), so what a build can skip decides most of its time. Our main post first ranked Compact-v3 the fastest at 4–6 agents, from the replayed suite. It now uses new conversations, and the hybrid is the fastest at every count.

## 2. Where an expert runs

Strata gives the card's free memory to an expert cache: here 3,924–3,948 slots for the hybrid's 10,240 routed experts, from `--expert-cache auto`. For each token, a routed expert is computed

- on the GPU, if it is in the cache;
- on the GPU after a read over PCIe, for a share of the misses (`--pcie-frac`; by default an automatic share, which for the hybrid starts at 0.15 on this machine and takes each layer's most-routed misses);
- on the CPU otherwise.

The cache changes what it holds as requests come in (`--adapt-every`), so whether an expert is a hit or a miss depends on the requests before. The prompt path has one more split: `STRATA_PREFILL_CPU_SHARE` sends a share of the prompt's rows to the CPU, and Strata's own Qwen4 config sets it to `auto`.

None of this matters where every place computes an expert the same way. The next section lists where they don't.

## 3. Three ways placement changes the arithmetic

**Q4S prompt groups (Ultra, Balanced, Compact).** The prompt path computes experts in groups. A group under 32 rows runs a bit-exact scalar tile; a group of 32 rows or more runs a tensor-core tile that rounds slightly differently. A group closes at its 16th expert that is not cached, so when the cache changes, the group boundaries move, and an expert can move from one tile to the other. The main post traces one such change to a single expert of layer 12 (section 5). `STRATA_PREFILL_GROUP_GATHER=0` computes each expert on its own and removes the effect, at no measurable cost on short prompts and 4–6% more prompt time on a 6,000-token prompt. Decode is not affected: its Q4S kernel is bit-exact on the GPU and on the CPU alike.

**The prompt's CPU share.** With `auto`, how many prompt rows the CPU computes can differ from run to run, and the rows the CPU computes do not come out like the GPU's. With `auto` kept, two fresh starts in deterministic mode gave 0 of 40 identical answers, on Ultra and on the hybrid; with a share of 0, 40 of 40 (main post, section 5). Deterministic mode sets the share to 0 only if the config leaves it unset, and Strata's Qwen4 config sets `auto`.

**NVFP4 experts in decode (the hybrid).** The hybrid keeps Ultra's trunk and takes its routed experts from RadixArk's NVFP4 checkpoint. Deterministic mode puts every missed expert on the GPU, because, as Strata's notes on it say, the CPU and the card may not give the same last digits. For Q4S experts they do. If they did not for NVFP4 experts, an expert would give one result when the GPU computes it and another when the CPU does, and the hybrid's answer would depend on which experts happen to be cached, and on the split. The next section tests that.

## 4. The test: where the hybrid's missed experts run

We replayed the agent suite at 1, 2 and 4 agents on the hybrid in default mode, which gives 12 repeated turns, with a fresh start for each setting and a prompt CPU share of 0 throughout. The default, the drafters off and deterministic mode with the drafters off ran in one window, the other four settings in a second. Before each window we wrote down our predictions, and for the second also the thresholds: 11 or 12 identical turns counts as repeating, 3 or fewer as not.

| Hybrid, CPU share 0 | Routed experts over the run: in the cache / read over PCIe / missed, not read over PCIe | Repeated turns identical |
|---|---|---|
| Default | 89.2% / 0.6% / 10.2% | 0 of 12 |
| Suffix and lookup drafters off | 89.5% / 0.5% / 10.0% | 0 of 12 |
| `--adapt-every 0` (the cache stops changing) | 58.0% / 2.4% / 39.5% | 4 of 12 |
| `--pcie-frac 0` | 88.8% / 0 / 11.2% | 0 of 12 |
| `--pcie-frac 1` | 90.5% / 9.3% / 0.2% | 12 of 12 |
| `--deterministic`, drafters off | 90.7% / 9.3% / under 0.01% | 12 of 12 |
| `--deterministic`, drafters on | 90.5% / 9.3% / 0.2% | 12 of 12 |

The middle column adds up the engine's own line for each request of the run (section 8). In default mode, a missed expert that is not read over PCIe runs on the CPU.

- With the misses on the GPU, the replies repeated however the cache changed. With them on the CPU, they did not. Yet a run on its own repeats: in the CLI, where every run sees the same requests in the same order, a CPU share of 0 makes the hybrid's output bit-identical from run to run (main post, section 5). What breaks the replay is that an expert moves from one place to the other between requests.
- Freezing the cache was not enough: two of the three repeated agents differed from their first reply on. So the automatic split moves experts between the two places as well, either through the batch (at each agent count, other agents run alongside) or through timing; we did not separate the two.
- Deterministic mode repeats for the same reason: its start line says that it puts every missed expert on the GPU. With the drafters on, it repeated too, though not in every request sequence (section 5).
- Of the five predictions for the second window, four held, among them the speed of `--pcie-frac 1` below. The one that failed was that freezing the cache would be enough.

**What it costs.** Decode speed, as the geometric mean of the benchmark's five kinds, one run each:

| Hybrid, CPU share 0 | Decode tok/s | Change |
|---|---|---|
| Default | 183.8 | |
| `--pcie-frac 1` | 131.6 | −28% against the default |
| Suffix and lookup drafters off | 174.7 | |
| `--deterministic`, drafters off | 127.1 | −27% against drafters off |

On this card a read over PCIe is slower than computing the expert on the CPU, so a hybrid that repeats itself gives up over a quarter of its decode speed. Ultra does not have to: its Q4S decode is bit-exact on both sides, so its misses can stay on the CPU (`--pcie-frac 0`) and its answers still repeat, at a median of 1.5 times the speed it gets with deterministic mode's forced PCIe share (main post, section 6). The hybrid cannot do the same: with its misses on the CPU it did not repeat.

## 5. What one server process carries from request to request

Across restarts, answers repeat under the settings of section 6: in the main post's replays of recorded agent turns, every restart gave 15 of 15 identical turns. Within one process, four things carry over from one request to the next:

- **The expert cache.** It adapts to recent requests. That decides the Q4S tiles on the prompt path and, for NVFP4, which experts the CPU computes.
- **The PCIe split**, which follows the batch.
- **The drafters' state.** The same request can be drafted differently a second time: below, Ultra's thinking prompt got 579 draft tokens offered the first time and 575 the next two times, with the same answer each time.
- **Parked conversations.** The server keeps conversations in RAM and continues one when a new request starts with the same text. That is what made the replayed suite cheap for the builds that repeat.

To see which of these changes an answer, we sent one process the request sequence of a user report ([#9547](https://github.com/Niko1221/Strata/issues/9547)), with a fresh start for each setting: each of two coding prompts twice, a short different prompt, the coding prompt a third time; then a thinking prompt twice, a 3,732-token document, and one more round of all three prompts. A letter stands for one answer to that prompt, and the same letter means byte-identical:

| One process, the same 14 requests | Coding prompt 1 ×4 | Coding prompt 2 ×4 | Thinking prompt ×3 |
|---|---|---|---|
| Ultra, default | AAAA | AAAA | BBC |
| Ultra, `--deterministic --pcie-frac 0`, CPU share 0 | AAAA | AAAA | DDE |
| The same plus `STRATA_PREFILL_GROUP_GATHER=0` (two starts) | AAAA | AAAA | AAA |
| The same, MTP drafting only | AAAA | AAAA | AAA |
| The same, no drafting | AAAA | AAAA | AAA |
| Hybrid, `--deterministic`, CPU share 0 | BBCD | BBBB | FFF |
| The same, suffix and lookup drafters off | BBCD | BBBB | FFF |

- **With section 6's settings, Ultra gave every answer again**, whatever came in between: a reused prefix (the second request reused 38 of its 43 prompt tokens), another prompt, the long document, and drafting on, MTP only or off. Without `GROUP_GATHER=0`, the thinking prompt changed after the long document: section 3's Q4S prompt groups, within one process.
- **The hybrid changed one answer twice in four requests**, in deterministic mode, which puts the missed experts on the GPU, with the suffix and lookup drafters on or off alike. Its two starts gave the same sequence of answers, so the change follows the requests before it, not chance. We have not found the path. Two candidates remain: the expert cache, and drafting, which changes how many tokens each decode step checks at once.
- **No single drafter explains the main post's replays either.** There, on the hybrid in deterministic mode, 10 of 15 recorded agent turns were identical in one process with MTP and suffix drafts, 14 of 15 with MTP only and 19 of 19 with no drafting (section 5). Fewer turns matched with drafting (10 against 19 of 19, Fisher p ≈ 0.01), but the counts do not single out a drafter (10 against 14 of 15: p ≈ 0.17), and above, the hybrid changed with MTP drafting alone.

## 6. What repeatable answers cost

| Build | Settings that repeated in our tests | Decode cost | Tested |
|---|---|---|---|
| Hybrid (NVFP4 experts) | `--deterministic`, `STRATA_PREFILL_CPU_SHARE=0` | 27% | across restarts (main post); within one process the agent turns repeated, but one answer of section 5's sequence did not |
| Hybrid, the alternative | `--pcie-frac 1`, `STRATA_PREFILL_CPU_SHARE=0` | 28% | agent turns within one process only |
| Ultra, Compact (.strata tiers) | `--deterministic --pcie-frac 0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_PREFILL_GROUP_GATHER=0` | the misses stay on the CPU (forcing them over PCIe costs 37%); prompt time +4–6% at 6,000 tokens | across restarts, slot counts and request orders (orders on Ultra only), and within one process (Ultra, section 5) |

## 7. For anyone benchmarking offloaded MoE models

- Use new prompts in every run, or measure how often the replies repeat before you compare builds. A suite that replays the same prompts in one process measures how much each build can skip.
- If answers must repeat within one long-running server, test that with your own request sequence. On the hybrid, settings that repeated our agent turns did not repeat every answer of another sequence.
- Restart the server between arms, and compare builds measured on the same day: the automatic slot count moves with whatever else holds VRAM.
- Report the slot count, the start line and the environment, above all the prompt CPU share.
- Report speed and repeatability together. On this card the hybrid's settings for repeatable answers cost 27–28% of decode speed; Ultra repeats without the PCIe path.
- Treat a few points between two single runs as noise. In default mode, restarting the same build changed the outcome of about 10% of benchmark items ([quality post](quality.html), section 4).

## 8. Data

Everything is in the [GitHub repository]({{site.github.repository_url}}), and [placement/README.md]({{site.github.repository_url}}/blob/main/placement/README.md) describes the files (scripts under Apache-2.0; data and this text under CC BY 4.0):

- `logs/agents-1219/results.jsonl`: the agent runs of section 1 and of the first three settings of section 4, every request with its reply and timings (the same file is behind the main post's agent table).
- `placement/agents-ag4.jsonl`: the other four settings.
- `placement/decode-arms.jsonl`: the decode runs behind section 4's cost table.
- `placement/d9547-replays.jsonl`: the request sequence of section 5, every request with its answer's hash, token counts and drafts (without the prompts' and answers' text).
- `placement/engine-lines.txt`: for every run, the engine's start line and its line for each request, with cache hits, PCIe reads and misses.
- `placement/check_claims_c.py`, which re-derives every number from these runs in this post (standard library only).

## 9. Limits

- One machine, one card, one model, and one engine version (0.1.83) for the agent runs.
- Each setting in section 4 is one start with 12 repeated turns, and the decode costs are one run per kind. The partial result with a frozen cache (4 of 12) was not repeated.
- We did not test whether `--pcie-frac 1` without deterministic mode repeats across restarts, or how the hybrid behaves with `--deterministic --pcie-frac 0`.
- That the GPU and the CPU compute an NVFP4 expert differently is what these runs imply; we did not compare the two on a single expert. With `--pcie-frac 1`, and in deterministic mode with the drafters on, 0.2% of the routed experts (up to 2% in one request) still missed without a PCIe read, and we did not find out where those ran.
- The request sequence of section 5 ran one start per setting (two for Ultra with section 6's settings), on engine 0.1.84, and the hybrid's change within it is unexplained.
- The Q4S mechanism comes from the engine source, checked with the CLI and an offline replay (main post, section 5).
- The suite's agents work on random words with tool calls. Real agent work continues the server's own replies, so the replay artifact is specific to benchmarks that resend the same conversations.

## License

The scripts are under the Apache License 2.0 ([LICENSE]({{site.github.repository_url}}/blob/main/LICENSE)). This text and the data are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [placement/README.md]({{site.github.repository_url}}/blob/main/placement/README.md#not-included) lists what is not included.
