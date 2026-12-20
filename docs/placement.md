---
layout: plain
title: "Same prompt, different answer: how expert placement changes a MoE's output on a 16 GB card, and the benchmark it broke"
description: "Where Strata computes Qwen4-35B-A3B's experts on a 16 GB card can change its answers: the NVFP4 hybrid repeats itself only while none of them runs on the CPU, speculative decoding can send some there even in deterministic mode, and benchmarks that replay conversations reward the builds that repeat themselves."
image:
  path: /assets/social-card-placement.png
  width: 1280
  height: 640
  alt: "Same prompt, different answer: how expert placement changes a MoE's output on a 16 GB card, and the benchmark it broke. 12 of 12 repeated agent turns identical with the hybrid's missed experts on the GPU, 0 of 12 with them on the CPU; running those misses on the GPU costs 28% of decode speed, about as much as deterministic mode (27%); at 6 agents the hybrid took 66 s and Compact-v3 84 s with new conversations, and 47 s each when the same ones were replayed."
---

# Same prompt, different answer: how expert placement changes a MoE's output on a 16 GB card, and the benchmark it broke

*December 2026. One machine with an RTX 5060 Ti 16 GB; Strata 0.2.33 (engine 0.1.83) for the agent and decode runs of sections 3 and 5, engine 0.1.84 for the request sequences of section 4. Every number from those runs is re-derived by `check_claims_c.py` from the data of section 9. The other numbers come from the [main post](./), with its data.*

Send a model the same prompt twice at temperature 0 and you expect the same answer: there is no sampling, so the model takes its top-scoring token every time. On a 16 GB card running Qwen4-35B-A3B, you don't always get it, and the model is not the reason. The reason is where the model's experts are computed: on the GPU or on the CPU, decided by a cache that changes with every request.

This post explains how that works, measures when it changes answers, and shows what it costs to prevent. Along the way it turns up two things that apply well beyond this card: a speed-up, speculative decoding, that quietly undoes a determinism setting, and a benchmark design that measures how often a build repeats itself as much as how fast it is. The [main post](./) gives, build by build, the settings that make answers repeat; this one is about the cause they share.

## TL;DR

- **Where an expert runs is part of the computation.** The CPU and the GPU, or two GPU kernels, can round the same expert's arithmetic slightly differently. At temperature 0 that is enough to change a word wherever two candidates score almost the same, and with it every word after. On this setup it happens three ways: on Strata's .strata tiers the cache decides which prompt kernel runs, a share of the prompt can run on the CPU, and the hybrid build's NVFP4 experts come out differently on the CPU and on the GPU.
- **For the hybrid, repeatable means no expert on the CPU.** Replaying agent conversations in one server process, 12 of 12 repeated turns were identical with every missed expert on the GPU, and 0 of 12 with them on the CPU. In a second request sequence, every answer that changed came from a request in which some experts ran on the CPU: 21 of the 54 such requests changed, and none of the 58 without.
- **Speculative decoding can quietly break deterministic mode.** Deterministic mode copies missed experts over PCIe into 16 GPU slots per layer. Drafting checks several tokens in one step, so a step can need more slots than that, and the overflow runs on the CPU. With steps of at most 2 tokens (as we predicted before the runs), or with no drafting, the hybrid repeated every answer.
- **What repeatability costs depends on the format.** On this card, copying an expert over PCIe is slower than computing it on the CPU. The hybrid gives up 27–28% of its decode speed to keep its misses on the GPU, and another 15–16% for drafting steps short enough to fit the slots. Ultra's experts give the same last digits on both sides in decode, so Ultra repeats with its misses on the CPU and drafting on.
- **A benchmark that replays conversations measures repeatability too.** A server that repeats an answer can continue a conversation it has kept; one that doesn't must read it again. Replayed, the hybrid and Compact-v3 tied at 6 agents (47 s each); with new conversations, the hybrid took 66 s and Compact-v3 84 s.

## 1. Why the same prompt can get a different answer

**A model too big for the card.** Qwen4-35B-A3B is a mixture-of-experts (MoE) model. Each of its 40 layers holds 256 small feed-forward networks, the experts, and a router sends each token to 8 of them. So the model has 35 billion parameters but uses about 3 billion per token. The experts together don't fit in 16 GB, so Strata keeps them in system RAM and gives the card's free memory to an expert cache: here 3,924–3,948 slots for the hybrid's 10,240 routed experts (`--expert-cache auto`).

**Three places to compute an expert.** When a token is routed to an expert, Strata computes it

- on the GPU, if the expert is in the cache (a hit);
- on the GPU after copying it from RAM over PCIe, for a share of the misses (`--pcie-frac`; by default an automatic share, which for the hybrid starts at 0.15 on this machine and takes each layer's most-routed misses);
- on the CPU, for the other misses.

The cache adapts to recent requests (`--adapt-every`), so whether an expert is a hit depends on what the server did before. The prompt has one more split: `STRATA_PREFILL_CPU_SHARE` sends a share of the prompt's rows to the CPU, and Strata's own Qwen4 config sets it to `auto`.

**Why the place can matter.** Floating-point arithmetic rounds at every step, so a result depends on the order and the number formats of its operations, and a CPU kernel and a GPU kernel rarely do them the same way. The difference sits in the last digits. At temperature 0 the model takes the top-scoring token, so a tiny difference only matters where two tokens score almost the same; over hundreds of tokens such near-ties come up, and once one token flips, the rest of the answer takes another path. Strata's [notes on deterministic mode](https://github.com/Niko1221/Strata/blob/v0.2.35/docs/DETERMINISTIC.md) make the same point. On ordinary GPU servers the usual cause is the batch: kernels that round differently depending on how many requests run together ([Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), from Thinking Machines, explains it well). An offloaded MoE adds a cause of its own: placement.

## 2. Three ways placement changes the arithmetic here

None of this matters where every place computes an expert the same way. On this setup, three don't.

**The cache picks the prompt kernel (Ultra, Balanced, Compact).** On the prompt path, Strata computes experts in groups, and a group closes at its 16th expert that has to be fetched. It then picks a kernel by the group's size: under 32 rows, a scalar tile that is bit-exact; from 32 rows on, a tensor-core tile that rounds a little differently. Which experts are cached decides where the groups close, so a change in the cache can move an expert from one tile to the other. The main post traces one such change to a single expert in layer 12 (section 5). `STRATA_PREFILL_GROUP_GATHER=0` computes each expert on its own and removes the effect, at no measurable cost on short prompts and 4–6% more prompt time on a 6,000-token prompt. Decode is not affected: the Q4S decode kernel gives the same bits on the GPU and on the CPU.

**Part of the prompt runs on the CPU.** With `STRATA_PREFILL_CPU_SHARE=auto`, how many prompt rows the CPU computes can differ from run to run, and the CPU's rows don't come out like the GPU's. With `auto`, two fresh starts in deterministic mode gave 0 of 40 identical answers, on Ultra and on the hybrid; with a share of 0, 40 of 40 (main post, section 5). Deterministic mode sets the share to 0 only if the config leaves it unset, and Strata's Qwen4 config sets `auto`.

**The hybrid's NVFP4 experts differ between the CPU and the GPU.** The hybrid keeps Ultra's trunk and takes its routed experts from RadixArk's NVFP4 checkpoint. Strata computes an NVFP4 expert with different kernels on the two sides, which even round an intermediate result to different 8-bit block formats (Q8_0 on the CPU, q8_1 on the GPU, as Strata's [NVFP4 notes](https://github.com/Niko1221/Strata/blob/v0.2.35/docs/NVFP4.md) describe). So the hybrid's answer can depend on which experts happen to be cached. Deterministic mode guards against this by computing every missed expert on the GPU. The next two sections test that guard.

## 3. Test 1: move the hybrid's missed experts

The test replays agent conversations on the hybrid in one server process and moves the missed experts between the GPU and the CPU. We ran our benchmark's agent suite at 1, 2 and 4 agents. Agent *i* gets the same prompts at every count, so 12 turns repeat earlier ones exactly, and at temperature 0 each should get its earlier reply again. Each setting had a fresh start, with a prompt CPU share of 0 throughout. The settings ran in two batches; before each we wrote down our predictions, and for the second also the thresholds: 11 or 12 identical turns counts as repeating, 3 or fewer as not.

| Hybrid, CPU share 0 | Routed experts over the run: in the cache / read over PCIe / missed, not read over PCIe | Repeated turns identical |
|---|---|---|
| Default | 89.2% / 0.6% / 10.2% | 0 of 12 |
| Suffix and lookup drafters off | 89.5% / 0.5% / 10.0% | 0 of 12 |
| `--adapt-every 0` (the cache stops changing) | 58.0% / 2.4% / 39.5% | 4 of 12 |
| `--pcie-frac 0` | 88.8% / 0 / 11.2% | 0 of 12 |
| `--pcie-frac 1` | 90.5% / 9.3% / 0.2% | 12 of 12 |
| `--deterministic`, drafters off | 90.7% / 9.3% / under 0.01% | 12 of 12 |
| `--deterministic`, drafters on | 90.5% / 9.3% / 0.2% | 12 of 12 |

The middle column adds up the engine's own line for each request of the run (section 9). A missed expert that is not read over PCIe runs on the CPU.

- **Placement decides, not the cache.** With the misses on the GPU (`--pcie-frac 1`, or deterministic mode), every repeated turn was identical, although the cache kept changing what it held. With them on the CPU, none was. A single run is repeatable on its own: with the same requests in the same order, as in the CLI, a CPU share of 0 makes the hybrid's output bit-identical from run to run (main post, section 5). What breaks a replay is an expert that runs on the GPU one time and on the CPU the next.
- **Freezing the cache is not enough.** With `--adapt-every 0`, more experts missed and ran on the CPU (39.5%), and two of the three repeated agents differed from their first reply on. The automatic split moves experts between the two places as well, through the batch (other agents run alongside) or through timing; we did not separate the two.
- **"Every miss on the GPU" still left a little on the CPU.** With `--pcie-frac 1`, and in deterministic mode with the drafters on, 0.2% of the routed experts (up to 2% in one request) missed without a PCIe read. Here that changed no turn. Section 4 shows where these come from, and when they do change answers.
- Of the five predictions for the second batch, four held, among them the speed of `--pcie-frac 1` below; the one that failed was that freezing the cache would be enough.

**What it costs.** Decode speed, as the geometric mean of the benchmark's five kinds (prose, new code, code edits, JSON and thinking), one run each:

| Hybrid, CPU share 0 | Decode tok/s | Change |
|---|---|---|
| Default | 183.8 | |
| `--pcie-frac 1` | 131.6 | −28% against the default |
| Suffix and lookup drafters off | 174.7 | |
| `--deterministic`, drafters off | 127.1 | −27% against drafters off |

On this card a copy over PCIe is slower than computing the expert on the CPU, so a hybrid that repeats itself gives up over a quarter of its decode speed. Ultra doesn't have to: its decode gives the same bits on both sides, so its misses can stay on the CPU (`--pcie-frac 0`) and its answers still repeat, at a median of 1.5 times the speed it gets with deterministic mode's forced PCIe share (main post, section 6).

## 4. Test 2: drafting can send experts to the CPU, even in deterministic mode

**Drafting in one paragraph.** Decoding one token per step leaves a GPU mostly waiting on memory, so Strata uses speculative decoding: a cheap drafter guesses the next few tokens, and the model checks them all in one step, keeping each guess only if it is the token the model would have picked anyway. Here Qwen4's own multi-token-prediction head (MTP) drafts, and so do two drafters that copy continuations from text seen earlier (suffix and lookup). The tokens checked in one step are the verify window: up to 4 with MTP alone at `--spec 4`, up to 12 with the suffix and lookup drafters on. In exact arithmetic, drafting cannot change an answer, only how fast it comes.

**But it changes the shape of each step.** Each token in the window goes to 8 experts in every layer, so a 12-token step can need up to 96 experts of one layer at once, and some of them miss the cache. In deterministic mode, Strata copies missed experts over PCIe into a fixed set of GPU slots, 16 per layer (`kStagingBlobs` in the engine's [verify.hpp](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/include/strata/core/verify.hpp)), and a miss that finds no free slot runs on the CPU. A 1-token step needs at most 8 slots and a 2-token step at most 16, so they never overflow. Longer windows can. A community pull request on batched decoding ([#10198](https://github.com/Niko1221/Strata/pull/10198)) describes the same limit of 16 misses per layer: there, an expert that moved from the 17th miss to the 13th ran on the GPU instead of the CPU, and the two devices can round differently.

**The test.** We sent one process the request sequence of a user report ([#9547](https://github.com/Niko1221/Strata/issues/9547)), with a fresh start for each setting: each of two coding prompts twice, a short different prompt, the coding prompt a third time; then a thinking prompt twice, a 3,732-token document, and one more round of all three prompts, 14 requests in all. A letter stands for one answer to that prompt, and the same letter means byte-identical. Ultra first:

| Ultra, one process, the same 14 requests | Coding prompt 1 ×4 | Coding prompt 2 ×4 | Thinking prompt ×3 |
|---|---|---|---|
| Default | AAAA | AAAA | BBC |
| `--deterministic --pcie-frac 0`, CPU share 0 | AAAA | AAAA | DDE |
| The same plus `STRATA_PREFILL_GROUP_GATHER=0` (two starts) | AAAA | AAAA | AAA |
| The same, MTP drafting only | AAAA | AAAA | AAA |
| The same, no drafting | AAAA | AAAA | AAA |

With section 6's settings, Ultra gave every answer again, whatever came in between: a reused prefix (the second request reused 38 of its 43 prompt tokens), another prompt, the long document, and drafting on, MTP only or off. Its misses run on the CPU by design, and in decode that gives the same bits. Without `GROUP_GATHER=0`, the thinking prompt changed after the long document: section 2's prompt kernels, within one process. Drafting itself varied from request to request, without changing the answer: the thinking prompt got 579 draft tokens offered the first time and 575 the next two times.

Then the hybrid, in deterministic mode with a CPU share of 0 throughout. The last column counts, from the engine's line for each request, the missed experts that ran on the CPU:

| Hybrid, `--deterministic`, CPU share 0 | Coding prompt 1 ×4 | Coding prompt 2 ×4 | Thinking prompt ×3 | Misses run on the CPU, per request |
|---|---|---|---|---|
| Drafting on: MTP (`--spec 4`), suffix and lookup (two starts) | BBCD | BBBB | FFF | 0–12 |
| MTP only (`--spec 4`) | BBCD | BBBB | FFF | 0–12 |
| Drafting on, cache frozen (`--adapt-every 0`) | EFFF | CCCD | GGG | 12–1,732 |
| MTP at `--spec 2`, suffix and lookup on | BBBB | BBBB | FFF | 0 |
| The same, cache frozen | BBBB | BBBB | HIH | 0–644 |
| MTP only at `--spec 2` | BBBB | BBBB | FFF | 0 |
| MTP only at `--spec 2`, cache frozen | BBBB | BBBB | FFF | 0 |
| No drafting | BBBB | BBBB | FFF | 0 |
| No drafting, cache frozen | BBBB | BBBB | FFF | 0 |

- **Every changed answer came from a request with experts on the CPU.** Over the eight starts with drafting, 21 of the 54 requests in which some missed experts ran on the CPU gave a different answer than without drafting, and none of the 58 requests without. Deterministic mode's start line says that every missed expert is computed on the GPU; with drafting, that holds only while the window fits the slots.
- **Without drafting, every answer repeated**, with the cache adapting or frozen, and they are the first row's first answers. So a changing cache alone doesn't change the hybrid's answers, as long as every miss stays on the GPU. The first two rows, three separate starts, gave the same 14 answers in the same order: the changes follow the requests before them, not chance.
- **Windows of at most 2 tokens never overflowed.** With MTP alone at `--spec 2`, drafting stayed on (in each start, 2,801 draft tokens offered and 2,656 accepted), no expert ran on the CPU, with the cache adapting or frozen, and every answer equalled the one without drafting. We wrote both predictions down before the runs. `--spec 2` alone is not enough: it shortens only MTP's drafts, and with the suffix and lookup drafters on, the window could still reach 12 tokens.
- **With drafting on, freezing the cache made it worse**: more misses per step meant more overflow, up to 1,732 experts on the CPU in one request, and all 11 answers in that row changed.
- **The main post's replays fit this.** There, on the hybrid in deterministic mode, 10 of 15 recorded agent turns were identical in one process with MTP and suffix drafts, 14 of 15 with MTP only and 19 of 19 with no drafting (section 5). Fewer turns matched with drafting (10 against 19 of 19, Fisher p ≈ 0.01); the gap between the two drafting settings is within chance (10 against 14 of 15, p ≈ 0.17).

## 5. A benchmark trap: replays reward the builds that repeat themselves

Strata keeps finished conversations in RAM and continues one when a new request starts with the same text, so an agent that resends its whole conversation every turn pays only for the new part. That is a large speed-up for agent work. It also means that a benchmark which sends the same conversation twice measures how often a build repeats itself.

Our benchmark's agent suite runs 1, 2, 4 and 6 concurrent coding agents for four turns each, one count after the other, in one server process. Agent *i* gets the same system prompt and the same tool outputs at every count, so at 2 agents, agent 0 replays its conversation from the 1-agent run, and at 6 agents, agents 0–3 replay theirs from the 4-agent run. We ran each build twice with new conversations in every run (`agents2.py --mode F`), and once with the replaying suite, in the same server process (engine 0.1.83):

| Total seconds for 1 / 2 / 4 / 6 agents | Ultra | Hybrid | Compact-v3 |
|---|---|---|---|
| New conversations (mean of two runs) | 32 / 35 / 66 / 100 | 24 / 26 / 43 / 66 | 28 / 31 / 56 / 84 |
| The same conversations replayed | 30 / 29 / 48 / 57 | 23 / 22 / 35 / 47 | 24 / 27 / 40 / 47 |

At 6 agents, replaying took 43 s off Ultra's time and 37 s off Compact-v3's, but only 20 s off the hybrid's. Ultra and Compact-v3 gave the same reply again in all 28 repeated turns, so the server continued each replayed conversation from where it had kept it: at 6 agents, four agents read almost nothing again, and Ultra's run read 44,165 prompt tokens instead of about 132,800. The hybrid's reply differed in 25 of the 28 repeated turns, so it read each conversation again from the first reply that differed, 78,111 tokens in all at 6 agents. Its first reply differed for 6 of the 7 repeated agents, although the prompt was byte for byte the same.

At 4–6 agents this test mostly measures prompt processing under load (main post, section 3), so what a build can skip decides most of its time. Replayed, the hybrid looked no faster than Compact-v3 at 6 agents; with new conversations it is the fastest build at every count. In real agent work each turn continues the server's own last reply, so a kept conversation is reused the same way on every build: the trap is specific to benchmarks that resend recorded conversations.

## 6. What repeatable answers cost

| Build | Settings that repeated in our tests | Decode cost | Tested |
|---|---|---|---|
| Hybrid (NVFP4 experts) | `--deterministic`, `STRATA_PREFILL_CPU_SHARE=0` | 27% | across restarts (main post) and section 3's agent turns; within one process, drafting changed answers of section 4's sequence |
| Hybrid, within one process | the same, with MTP alone at `--spec 2` (`--spec 2 --suffix-draft 0 --lookup-max-t 0`) | a further 15–16% on section 4's requests (38–39% with no drafting) | section 4's sequence, with the cache adapting or frozen |
| Hybrid, the alternative | `--pcie-frac 1`, `STRATA_PREFILL_CPU_SHARE=0` | 28% | section 3's agent turns, within one process only |
| Ultra, Compact (.strata tiers) | `--deterministic --pcie-frac 0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_PREFILL_GROUP_GATHER=0` | the misses stay on the CPU (forcing them over PCIe costs 37%); prompt time +4–6% at 6,000 tokens | across restarts, slot counts and request orders (orders on Ultra only), and within one process with drafting on (Ultra, section 4) |

Within one process, Ultra is the faster way to repeatable answers: 113–115 decode tok/s with drafting on, against the hybrid's 108 with MTP alone at `--spec 2` and 78 without drafting (geometric means over section 4's requests). With all three drafters on, the hybrid reached 127–128, but then some of its answers changed. The cost of `--spec 2` comes from MTP's shorter guesses, not from switching off the other two drafters: MTP alone at `--spec 4` was as fast as all three (127).

## 7. Lessons for running and benchmarking offloaded MoE models

- **Temperature 0 fixes the sampling, not the arithmetic.** Any choice an engine makes per request (CPU or GPU, which kernel, how work is grouped or batched) can move the last digits, and a near-tie turns that into a different answer. When answers must repeat, find out where each part of the computation runs.
- **Check whether your format computes the same on the CPU and the GPU.** If it does (Q4S here), misses can stay on the CPU, and you get speed and repeatable answers together. If it doesn't (NVFP4 here), repeatable answers mean paying for PCIe copies.
- **A determinism switch has preconditions; test it with your own traffic.** Deterministic mode here assumes that every miss finds a GPU slot, and drafting broke that without a warning. Send your own request sequence twice in one process and again after a restart, and compare the answers byte for byte.
- **Speculative decoding is exact in theory, not always in practice.** It keeps only the tokens the model would have picked, but it changes the shape of each step: more tokens, and so more experts, at once. Anything sized for one token can overflow.
- **Benchmark with new prompts, or report how often the replies repeat.** A kept conversation makes a repeated prompt cheap only for a build that repeats itself.
- **Report the placement with the speed:** the cache's slot count, the engine's start line, the PCIe share and the prompt CPU share. Restart the server between arms, and compare builds measured on the same day: the automatic slot count moves with whatever else holds VRAM.
- **Treat a few points between two single runs as noise.** In default mode, restarting the same build changed the outcome of about 10% of benchmark items ([quality post](quality.html), section 4).

## 8. What could change in Strata

- **Make deterministic mode hold with drafting.** It could give the verify window as many PCIe slots as its tokens can miss (8 per token in each layer), compute the misses that find no slot on the GPU in a second pass, or cap the window at 2 tokens. Until then, `--spec 2 --suffix-draft 0 --lookup-max-t 0` keeps the hybrid's windows within the slots, at a cost of 15–16% of its decode speed. We posted the measurements and the source lines in the [#9547 thread](https://github.com/Niko1221/Strata/issues/9547#issuecomment-7882269194).
- **Say when a miss runs on the CPU.** The engine's line for each request counts cache hits and PCIe copies; the experts that ran on the CPU are what is left, and deterministic mode doesn't warn about them. A count of its own, or a warning in deterministic mode, would show this kind of drift at once.
- **Make `STRATA_PREFILL_GROUP_GATHER=0` part of deterministic mode on the .strata tiers.** It removes the prompt-kernel effect at no measurable cost on short prompts, and for 4–6% more prompt time at 6,000 tokens.

## 9. Data

Everything is in the [GitHub repository]({{site.github.repository_url}}), and [placement/README.md]({{site.github.repository_url}}/blob/main/placement/README.md) describes the files (scripts under Apache-2.0; data and this text under CC BY 4.0):

- `logs/agents-1219/results.jsonl`: the agent runs of section 5 and of the first three settings of section 3, every request with its reply and timings (the same file is behind the main post's agent table).
- `placement/agents-ag4.jsonl`: the other four settings of section 3.
- `placement/decode-arms.jsonl`: the decode runs behind section 3's cost table.
- `placement/engine-lines.txt`: for every agent run, the engine's start line and its line for each request, with cache hits, PCIe reads and misses.
- `placement/d9547-replays.jsonl`: the request sequences of section 4, every request with its answer's hash, token counts, drafts and decode time (without the prompts' and answers' text).
- `placement/d9547-engine-lines.txt`: for every start of section 4, the engine's start line, its deterministic-mode line, its verify window and its line for each request.
- `placement/check_claims_c.py`, which re-derives every number from these runs in this post (standard library only).

## 10. Limits

- One machine, one card and one model; engine 0.1.83 for the agent runs and 0.1.84 for the request sequences.
- Each setting in section 3 is one start with 12 repeated turns, and the decode costs are one run per kind. The partial result with a frozen cache (4 of 12) was not repeated.
- Section 4 ran one start per setting (two for Ultra with section 6's settings and for the hybrid with all drafters on). Its 14 requests follow one another, so they are not independent samples: 21 of 54 against 0 of 58 is a strong pattern within these sequences, not a rate.
- That the GPU and the CPU compute an NVFP4 expert differently is what these runs imply and what Strata's notes describe; we did not compare the two on a single expert.
- The 16-slot limit comes from the source of Strata 0.2.35, one release after the engine we ran; the runs behave as it predicts, including the two whose outcomes we wrote down beforehand.
- We did not test whether `--pcie-frac 1` without deterministic mode repeats across restarts, or how the hybrid behaves with `--deterministic --pcie-frac 0`.
- The prompt-kernel mechanism comes from the engine source, checked with the CLI and an offline replay (main post, section 5).
- The suite's agents work on random words with tool calls.

## License

The scripts are under the Apache License 2.0 ([LICENSE]({{site.github.repository_url}}/blob/main/LICENSE)). This text and the data are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [placement/README.md]({{site.github.repository_url}}/blob/main/placement/README.md#not-included) lists what is not included.
