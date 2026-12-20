**Three write-ups from one 16 GB card**

1. **[Speed, residency and determinism](README.md)**: what limits Qwen4-35B-A3B on a 16 GB card, why the NVFP4 hybrid is faster, and how to make answers repeat
2. **Quality: does NVFP4 make it dumber?** (you are reading it): 2,869 paired questions from nine benchmarks, scored against a 6-bit reference
3. **[Placement: same prompt, different answer](placement.md)**: where an expert runs can change the answer, and what that means for determinism, drafting and benchmarks

# Does NVFP4 make Qwen4-35B-A3B dumber? 2,869 paired questions against a 6-bit reference on a 16 GB RTX 5060 Ti

*December 2026. One machine with an RTX 5060 Ti 16 GB; Strata 0.2.31 (engine 0.1.79) for the task scores, engine 0.1.83 for the replication and the per-token measurements. Every number from our runs in sections 2–7 is re-derived by `check_claims_b.py` from the data of section 12.*

Quantization stores a model's weights in fewer bits, so that it fits in less memory and runs faster, at some cost in accuracy. How much it costs is the hard part to measure: two runs of the same model can disagree on a surprising share of answers, so a small benchmark can show a difference that isn't there, or miss one that is.

This post measures it for one concrete choice. On a 16 GB card, Qwen4-35B-A3B runs with most of its routed experts in system RAM. If you use [Strata](https://github.com/Niko1221/Strata), the realistic choice is between its Ultra tier (about 6.2 bits per weight) and a hybrid that keeps Ultra's trunk byte for byte and swaps in [RadixArk's NVFP4 experts](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (4.5 bits per weight). The hybrid decodes 1.42–1.74 times as fast; the [companion post](README.md) explains why and how to make it repeatable. This post asks the other question: what does the hybrid give up? Along the way it shows how large the noise is in such comparisons, and how to see past it (section 9).

## TL;DR

- **No measurable difference.** On 2,869 paired items from nine benchmarks (knowledge and maths in Chinese and English, coding, tool calls, an 8-turn coding agent, long-context retrieval), the hybrid scores **+0.9 points** against Ultra [−0.2, +2.1]. No benchmark differs on its own.
- **Swapping the experts changes about 10% of answers, and so does a rerun.** In default mode, restarting the same configuration flips 10.0–10.3% of items; swapping Ultra's experts for NVFP4 flips 9.7–12.2%. The flips go both ways (163 items only the hybrid got right, 136 only Ultra). A few points between two single runs is noise here.
- **Per token, the two differ where Ultra itself is unsure.** KL to Ultra is 0.056 nats at 1K context. At all 1,749 positions where Ultra gives its top token 0.9 or more, the hybrid picks the same token.
- **No long-context loss.** At 120K the two agree more often than at 1K (94.5% against 89.3%), mostly because both copy passages whose source is in the context. At equal confidence, agreement does not fall with length.
- **Chinese open-ended answers: a significant gap that did not replicate.** AlignBench's first round favoured Ultra by 14 points; five more rounds did not repeat it, and six pool to −3.8 [−9.6, +2.1]. That rules out a lean of more than about 10 points, not one of a few.

## 1. The question public numbers do not answer

Published NVFP4 results for this model compare against BF16 on cards that hold the whole model, mostly in English. [Red Hat's model card](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-NVFP4) scores the RadixArk checkpoint we use against BF16, one run each: GPQA-Diamond 82.83 against 83.84, MMLU 90.14 against 90.47, SWE-bench Verified 75.20 against 74.80, DeepSWE 56.64 against 53.98. On 198 GPQA items, one run cannot separate a point. [An NVIDIA forum thread](https://forums.developer.nvidia.com/t/lets-optimize-qwen4-35b-a3b-on-a-single-dgx-spark/391253) reports GSM8K 97.12 against 97.19, and Strata issue [#8939](https://github.com/Niko1221/Strata/issues/8939) KL and top-1 agreement against Q8_0 on an RTX 5090. None compares against the 6-bit tier that a 16 GB user actually weighs it against, and none covers Chinese or long-context agent work.

The literature also says where 4-bit formats tend to hurt: long contexts ([Mekala et al., EMNLP 2025](https://arxiv.org/abs/2505.20276): up to −23% on average at 128K for 4-bit integer formats) and languages other than English ([Marchisio et al., Findings of EMNLP 2024](https://arxiv.org/abs/2407.03211): group-wise 4-bit GPTQ cost their 35B model 17.3% (relative) on Chinese MGSM, their 103B model 1.9%). Both studies quantize whole models to integer formats, so they are only hints of where to look. We looked there on purpose.

## 2. What we compared

- **One difference.** Both builds load the same trunk file: attention, the shared expert, embeddings and the n-gram embeddings are Ultra's, byte for byte. Only the 10,240 routed experts differ: Ultra's (Strata's Q4S format, about 6.2 bits per weight, its hottest experts at 8 bits) against RadixArk's NVFP4 (4.5 bits per weight). The companion post describes the build.
- **Four configurations.** Each build in default and in deterministic mode, with the same tuned launcher configuration (MTP drafting, window 4). The main comparison uses deterministic mode, so that a rerun repeats the hybrid's answers; a default-mode subset checks that the conclusion does not depend on it (section 3).
- **Paired items.** Both builds answer the same items with the same seeds, so each item is a small experiment of its own, and only the items that one build gets right and the other wrong carry information about a difference. Differences are hybrid minus Ultra in points, with 95% intervals from a paired bootstrap over items: resampling the items many times shows how far the difference could move by chance alone.
- **Open-ended answers.** GPT-6.2 Sol judged each pair blind, twice with the positions swapped; opposite verdicts count as a tie. Net win = hybrid's wins minus Ultra's, as a share of items.

| Ability | Benchmark | Items | Decoding | Scored by |
|---|---|---:|---|---|
| Knowledge, Chinese and English | MMLU-Pro (14 subjects), C-Eval (52 subjects) | 560 + 560 | greedy | option |
| Maths, Chinese and English | MGSM, the same 250 problems in both languages | 250 + 250 | greedy | number |
| Open-ended | AlignBench (Chinese, 8 categories), MT-Bench (English, two turns) | 200 + 80 | sampled | judge |
| Coding | LiveCodeBench (20 easy, 50 medium, 30 hard) | 100 | thinking, 8K budget | hidden tests in an offline sandbox |
| Tool calls and agents | BFCL v3 (11 categories); an LCB agent that writes code, runs tests and fixes, up to 8 turns | 837 + 32 | greedy / thinking | call match / hidden tests |
| Long context | RULER-style retrieval (32K and 128K, Chinese and English); LongBench v2 (English); teacher-forced 120K | 120 + 160 + 3 texts | greedy | exact match / option / per position |

The task-level runs took about 20 GPU hours and 2,320 judge calls ($14); three more AlignBench rounds came later (section 7).

## 3. Results: nothing that separates the two

| Benchmark | Hybrid | Ultra | Hybrid − Ultra [95% CI] | Only hybrid / only Ultra right |
|---|---:|---:|---|---|
| MMLU-Pro (English, 560) | 79.6 | 80.0 | −0.4 [−3.0, +2.3] | 29 / 31 |
| C-Eval (Chinese, 560) | 89.6 | 88.9 | +0.7 [−1.4, +2.9] | 21 / 17 |
| MGSM Chinese (250) | 91.2 | 92.0 | −0.8 [−3.6, +2.0] | 6 / 8 |
| MGSM English (250) | 96.8 | 96.8 | 0.0 [−2.4, +2.4] | 5 / 5 |
| LiveCodeBench (100) | 60.0 | 54.0 | +6.0 [−2.0, +14.0] | 11 / 5 |
| BFCL v3 (837) | 78.9 | 76.9 | +1.9 [−0.7, +4.4] | 68 / 52 |
| LCB agent, up to 8 turns (32) | 46.9 | 46.9 | 0.0 [−18.8, +18.8] | 4 / 4 |
| RULER-style retrieval (120) | 96.7 | 99.2 | −2.5 [−6.7, +0.8] | 1 / 4 |
| LongBench v2 (160) | 54.4 | 49.4 | +5.0 [−1.3, +11.3] | 18 / 10 |
| **All nine, 2,869 items** | | | **+0.9 [−0.2, +2.1]** | **163 / 136** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="quality/figures/b-fig1-forest-dark.png">
  <img alt="Figure 1: hybrid minus Ultra per benchmark with 95% intervals" src="quality/figures/b-fig1-forest.png" width="760">
</picture>

*Figure 1. Hybrid minus Ultra in points, with paired-bootstrap 95% intervals. Every interval includes zero; the pooled one is the narrowest.*

- **Chinese did not lose more than English.** C-Eval and MMLU-Pro tie, and so does MGSM in both languages on the same problems.
- **Coding and agents lean, if anything, towards the hybrid**, but nothing is significant. Agent behaviour matched too: 16 against 18 submissions, 5.9 against 5.6 turns on average, no malformed tool call on either side. BFCL's error types were the same (wrong number of calls 69 against 81, wrong arguments or function 64 against 64).
- **Long context.** RULER is near the ceiling, and its five discordant items are all variable tracking or multi-value retrieval. LongBench v2's +5 comes from truncation: our 128-token answer limit cut the hybrid 31 times and Ultra 45 times. On the 107 items where neither was cut, the difference is −0.9 [−7.5, +4.7].
- **Default mode agrees.** On subsets in default mode: C-Eval +1.3 [−1.7, +4.3] (300 items), BFCL +2.3 [−2.0, +6.5] (399), RULER +5.0 [0, +12.5] (40), LiveCodeBench −7.5 [−20.0, +5.0] (40). Deterministic mode itself moved no score: all eight same-build comparisons of the two modes include zero.

Pooled over the nine benchmarks, a lead for Ultra of more than about 0.2 points is unlikely on this mix of items. Smaller differences, or differences on one kind of task, cannot be ruled out with a few hundred items per benchmark.

## 4. Why small comparisons cannot see it: the noise floor

On the same 370 items (C-Eval 150, BFCL 200, LiveCodeBench 20), we counted the items whose outcome differs between two runs:

| Two runs | Items whose outcome differs | C-Eval answers changed | BFCL calls changed |
|---|---:|---:|---:|
| Same configuration, restarted: Ultra, default mode | 10.3% | 10/150 | 42/200 |
| Same configuration, restarted: hybrid, default mode | 10.0% | 13/149 | 36/200 |
| Hybrid against Ultra, default mode (two pairs) | 9.7–12.2% | 10/150, 12/149 | 43–54/200 |
| Hybrid against Ultra, deterministic mode | 10.0% | 12/150 | 51/200 |
| Same build, default against deterministic (two builds) | 8.9–10.0% | 10/150, 11/149 | 37–41/200 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="quality/figures/b-fig2-flips-dark.png">
  <img alt="Figure 2: share of items whose outcome changes, rerun against swap" src="quality/figures/b-fig2-flips.png" width="720">
</picture>

*Figure 2. Share of the 370 items whose outcome differs between two runs: one build run twice (grey) against the two builds (blue).*

- **In default mode, which is how most people run, a restart changes as many outcomes as swapping the experts.** With a single run per build and a few hundred items per benchmark, intervals are ±2–4 points, wider than any real difference here. Pooling nearly 3,000 items narrows the interval to about ±1.2 points.
- **In deterministic mode the hybrid repeats itself; Ultra, in this setup, did not quite.** After a restart the hybrid wrote the same text for 40 of 40 C-Eval items (same request order). Ultra wrote different text for all 40, though only 1–2 answers changed: with the launcher's automatic CPU share, Ultra's deterministic mode does not repeat across restarts (the companion post, section 5). With the share at 0, Ultra too repeated 40 of 40. So the 10% that differ between the builds in deterministic mode are mostly differences between the builds, with a little of Ultra's own variation mixed in. They cancel: 163 items go to the hybrid, 136 to Ultra.
- **This method is not new.** Counting flips comes from [Dutta et al. (NeurIPS 2024)](https://arxiv.org/abs/2407.09141). [A recent study](https://arxiv.org/abs/2611.15671) measured the flips caused by restarts, engines, batch sizes and kernels (0–0.92%) and reported quantization effects beyond them (NVFP4 5.7–5.8%). What we add is the number on an offloading engine with thinking on, where a default-mode restart alone flips about 10%. One guess, not verified: thinking chains amplify early rounding differences ([2506.09501](https://arxiv.org/abs/2506.09501) saw up to 9% accuracy swings from batch size and GPU count).
- **Where the run-to-run differences come from.** Part of it is the launcher's `STRATA_PREFILL_CPU_SHARE=auto`, which splits prompt work between CPU and GPU differently from run to run (the companion post, section 5). With the share at 0, the hybrid repeats byte for byte across restarts in deterministic mode; in default mode the server still diverges.

**If you compare quantizations yourself:** pair the items, pool benchmarks, and report a rerun of one configuration next to the difference. Without the rerun, a 3-point gap on one benchmark tells you nothing.

## 5. Per token: the differences sit where Ultra is unsure

We fed both builds three fixed texts (English, Chinese, code) and read the full next-token distribution at 2,000 positions each, with 1K or 120K tokens of context in front (Strata's `STRATA_LOGITS_DUMP`; method note at the end of the section). Two measures compare the distributions: the KL divergence, how far the hybrid's next-token probabilities are from Ultra's (in nats; 0 means identical), and top-1 agreement, how often both put the same token first.

| At 1K context | English | Chinese | Code | Mean |
|---|---:|---:|---:|---:|
| KL(Ultra ‖ hybrid), nats | 0.065 | 0.073 | 0.031 | 0.056 |
| Top-1 agreement | | | | 89.3% |

- **Against what floor.** Each build against itself, default against deterministic mode, gives KL 0.015 (Ultra) and 0.018 (hybrid), with 94.4% and 94.1% agreement; the two builds are 3.2–3.8 times as far apart as that. That floor was measured with the launcher's `auto` CPU share, so read it as the run-to-run variation of the recommended configuration, not as the engine's own floor. Perplexity ratio 1.005; next-token accuracy within 0.6 points.
- **Where they differ.** At all 1,749 positions where Ultra gives its top token 0.9 or more, the hybrid picks the same token, and KL there averages 0.003–0.008 nats per text. Where Ultra gives it less than 0.5 (2,601 positions), agreement is 76–78% and KL 0.084–0.110.
- **Which way.** Ultra predicted the text's actual next token where the hybrid did not at 104 positions, the reverse at 123; next-token accuracy is 55.6% against 55.9% (mean of the three texts). Neither direction dominates.
- **For scale.** #8939 reports NVFP4 against Q8_0 at KL 0.0858 and 91.05% top-1 agreement. The reference and the texts differ, so compare only the order of magnitude. A distance like this need not show up in task scores: across 28 quantizations of a sibling model, [2606.19558](https://arxiv.org/abs/2606.19558) found KL and task scores correlated overall (ρ = −0.72) but unrelated close to the original (ρ = 0.00).

*Method note.* `STRATA_LOGITS_DUMP` writes, for each verify window of speculative decoding, a 24-byte header and one float32 row per position. With drafting on, rows after a rejected draft token are conditioned on that token and must be dropped; if they are kept, they sit about 10 nats from the matching row of the other build, enough to swamp the real difference.

## 6. Long context: more agreement at 120K, and why

| | 1K context | 120K context |
|---|---:|---:|
| Top-1 agreement, all 6,000 positions | 89.3% | 94.5% |
| Mean KL, nats | 0.056 | 0.030 |
| Agreement on new text (first 1,200 positions per text) | 87.3 / 86.0 / 95.1% | 88.3 / 88.3 / 97.1% |
| Agreement on copied text (last 800, whose source sits in the 120K context only) | 84.6–94.6% | 98.9–99.8% |
| Next-token accuracy, Ultra / hybrid (English, Chinese, code) | 42.30 / 42.40, 47.55 / 48.10, 76.95 / 77.25 | 67.35 / 67.40, 69.75 / 69.70, 89.10 / 89.15 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="quality/figures/b-fig3-confidence-dark.png">
  <img alt="Figure 3: agreement by Ultra's confidence at 1K and 120K" src="quality/figures/b-fig3-confidence.png" width="740">
</picture>

*Figure 3. Top-1 agreement on new text by the probability Ultra gives its top token, at 1K and 120K context.*

- **Most of the gain is copying.** In the last 800 positions of each text, the source passage sits in the 120K context and not in the 1K one; with it in context, both builds copy it, and they agree at 98.9–99.8% of those positions.
- **On new text the gain is small:** 0.9–2.3 points of agreement and 10–23% lower KL. Positions where Ultra is very sure (0.9 or more) become only slightly more common there (English 146 to 175 of 1,200).
- **At equal confidence, agreement does not fall with length.** On new text, English: under 0.5, 79.2% at 1K and 80.1% at 120K; 0.5 to 0.9, 98.0% and 97.8%; 0.9 or more, 100% at both. Chinese and code show the same, with the low-confidence bin higher at 120K (74.3% to 78.5%, 73.5% to 83.5%).

So there is no long-context loss here, unlike what [Mekala et al.](https://arxiv.org/abs/2505.20276) found for 4-bit integer formats. "More agreement at 120K" does not mean the hybrid gets closer to Ultra in long contexts; it means both copy what the context holds, and elsewhere they agree as often as at 1K. We have not found other long-context data for an NVFP4 MoE.

## 7. The one significant result, and how it went away

Chinese open-ended questions (AlignBench, 200 items, 8 categories) were the only place where a round came out significant:

| AlignBench, hybrid against Ultra | Hybrid wins | Ties | Ultra wins | Net [95% CI] |
|---|---:|---:|---:|---|
| Round 1 | 69 | 34 | 97 | −14.0 [−26.5, −2.0] |
| Rounds 2 and 3 (new seeds) | | | | −1.0, −3.5 |
| Rounds 1–3 pooled | | | | −6.2 [−14.2, +1.8] |
| Rounds 4–6 (analysis fixed in advance, engine 0.1.83) | | | | +8.5, −10.0, −2.5; pooled −1.3 [−8.8, +6.5] |
| **All six rounds** | **452** | **251** | **497** | **−3.8 [−9.6, +2.1]** |

- **One round is mostly sampling and judging.** The same model against itself with a new seed moves 3–6 points, and an item's outcome in one round barely predicts the next (correlations −0.06 to +0.21).
- **A subgroup found after the fact shrank on new data.** Rounds 1–3 pointed at knowledge-heavy categories (role play, professional knowledge, general QA, Chinese understanding: −12.7 [−24.3, −0.7]). We fixed that grouping before reading rounds 4–6, where it came to −3.3 [−14.7, +7.7].
- **What it rules out.** A net lean of more than about 10 points either way. Not a lean of a few points: five of six rounds were negative, and with an average between-round correlation of 0.08, more rounds of the same 200 items would not bring the interval below about ±3.4. Settling a few points would take a larger question set.
- Format was not the cause: both wrote answers of the same length (991 and 998 characters on average in rounds 1–3, 999 and 1,008 in rounds 4–6), with the same rate of English mixed into Chinese, no repetition and no garbled text.

## 8. Two notes for running Qwen4 on a local server

- **Claude Code does not send a thinking budget.** In our captures, every main-loop request from Claude Code 2.1.332 carried adaptive thinking with an effort level and no token budget, and neither `MAX_THINKING_TOKENS=4096` nor `CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING=1` changed that (Claude Code's documentation limits the fixed-budget fallback to two of Anthropic's own models). The changelog through 2.1.353 lists no change here. So the server gets no budget from the client, and Qwen4's thinking has a long tail: in one 26-step coding session the median step thought 791 tokens, and two steps thought 24,912 and 19,029. In Strata, set `reasoning_budget_tokens` in the run configuration; it applies when a request carries no budget.
- **Effort levels.** Qwen4 has four (off, low, high, xhigh); Strata maps medium to high.

## 9. Lessons for comparing quantized models

- **Compare against the choice your readers actually make.** On a 16 GB card that is Ultra at about 6.2 bits per weight, not BF16 on a card that holds the whole model.
- **Measure the noise first.** Rerun one configuration and count the items whose outcome changes. Here a default-mode restart flips about 10% of items, as many as swapping the experts; report a rerun like that next to any difference.
- **Pair the items and pool benchmarks.** A single benchmark of a few hundred items gives intervals of ±2–4 points; pooling 2,869 paired items brings that to about ±1.2.
- **Compare in deterministic mode, and check default mode too.** Deterministic mode makes a rerun repeat, so the difference left is the builds'; a default-mode subset showed that the conclusion does not depend on it.
- **Look per token where the reference is sure.** At all 1,749 positions where Ultra gives its top token 0.9 or more, the hybrid picked the same token. The differences sit where Ultra itself is unsure, which fits task scores that barely moved.
- **At long context, separate copying from new text.** Agreement rose at 120K because both builds copy passages that the context holds; at equal confidence it did not change.
- **Check what a difference is made of.** LongBench v2's +5 came from truncated answers; on the items neither build hit the limit on, it was −0.9.
- **Treat one significant round as a hypothesis.** AlignBench's −14 did not replicate. Fixing the analysis before new data, as for rounds 4–6, keeps a subgroup found after the fact from looking stronger than it is.
- **With speculative decoding, drop the per-token rows after a rejected draft token** before comparing distributions (section 5).

## 10. What this means for Strata, and for quantization reports

- **For Strata:** the quality data supports offering the hybrid on RTX 50 cards that cannot hold Ultra ([#10381](https://github.com/Niko1221/Strata/issues/10381)). It scored like Ultra here, while Compact-v3, Strata's choice for these cards, scored 3.2 points below Ultra on 500 C-Eval and MMLU-Pro items (the companion post, section 3).
- **For Strata:** with its own Qwen4 config, deterministic mode keeps the `auto` prompt CPU share, so Ultra's answers do not repeat across restarts and every rerun adds noise to a comparison ([#5626](https://github.com/Niko1221/Strata/issues/5626)). With the share at 0, both builds repeat 40 of 40.
- **For quantization reports and model cards:** compare against the tiers users actually choose between, pair and pool the items, and report a rerun next to every difference. One run on 198 GPQA items cannot separate a point.
- **For Qwen4 in Chinese:** open-ended Chinese answers are where a lean of a few points cannot be ruled out yet; settling it needs a larger question set than AlignBench's 200 items.

## 11. Limits

- One machine and one card. The task-level scores come from engine 0.1.79 (December 15); only AlignBench was re-run on engine 0.1.83. The per-token measurements are from engine 0.1.83.
- The reference is Ultra, not BF16. KL to Ultra is a distance from Ultra, not a loss.
- Single benchmarks have intervals of ±2–4 points (LiveCodeBench ±8, the agent set ±19). The pooled result rules out large differences, not small ones on one kind of task.
- "Agents" means up to 8 turns. Long-horizon agent tasks with dozens of steps were not tested.
- Open-ended scores depend on one judge model; swapping positions removes position bias, not the judge's taste.
- LongBench v2 is English only, and our 128-token limit truncated many answers; RULER is near the ceiling.

## 12. Data

Everything is in this repository's [`quality/`](quality/) folder, and [its README](quality/README.md) describes the files (scripts under Apache-2.0; data, figures and this text under CC BY 4.0):

- Per-item results of every run behind sections 2–7: 11,196 rows with the task, item, build and run, the score, token counts and timings. They hold no question, answer key or reply text, because C-Eval (CC BY-NC-SA), MGSM (CC BY-SA), LiveCodeBench's problems and the LongBench v2 documents come with their own terms. Where the analysis compares replies or extracted answers, a keyed hash stands for each: equal replies get equal hashes, and a hash reveals nothing about the answer.
- The judge's verdicts on AlignBench and MT-Bench in both orders (3,521 rows), without its explanations.
- The per-position table behind sections 5 and 6: the KL, top-token agreement, Ultra's top-token probability and next-token accuracy at each position.
- `check_claims_b.py`, which re-derives every number from our runs in sections 2–7 from these files (81 checks; its output is in `check_claims_b.out`), and the script that draws the three figures.

It does not include the model files, the harness that ran the benchmarks, or the judge's prompt.

## License

The scripts are under the Apache License 2.0 ([LICENSE](LICENSE)). This text, the data and the figures are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [quality/README.md](quality/README.md#not-included) lists what is not included.

---

**Read next**

- **[Speed, residency and determinism](README.md)**: what limits Qwen4-35B-A3B on a 16 GB card, why the NVFP4 hybrid is faster, and how to make answers repeat
- **[Placement: same prompt, different answer](placement.md)**: where an expert runs can change the answer, and what that means for determinism, drafting and benchmarks
