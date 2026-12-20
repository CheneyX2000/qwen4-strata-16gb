**Three write-ups from one 16 GB card**

1. **Speed, residency and determinism** (you are reading it): what limits Qwen4-35B-A3B on a 16 GB card, why the NVFP4 hybrid is faster, and how to make answers repeat
2. **[Quality: does NVFP4 make it dumber?](quality.md)**: 2,869 paired questions from nine benchmarks, scored against a 6-bit reference
3. **[Placement: same prompt, different answer](placement.md)**: where an expert runs can change the answer, and what that means for determinism, drafting and benchmarks

# What limits Qwen4-35B-A3B on a 16 GB Blackwell card in Strata: residency, bit width, and three settings for determinism

*December 2026. One machine with an RTX 5060 Ti 16 GB; Strata 0.2.31 and 0.2.33, and the engine of 0.2.34 (engines 0.1.79, 0.1.83 and 0.1.84).*

*The scripts, raw data and logs behind every number are in this repository: see [REPRODUCE.md](REPRODUCE.md).*

Qwen4-35B-A3B does not fit in 16 GB of VRAM, so [Strata](https://github.com/Niko1221/Strata) keeps the hottest routed experts on the card and handles the rest from RAM. We replaced the routed experts of Strata's [Ultra](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) tier with [RadixArk's NVFP4 experts](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), kept everything else byte-identical, and measured what changes: speed, the reasons for it, quality, and what it takes to get the same answer twice. The hybrid itself is not new; section 2 lists the earlier work. What we add is a controlled comparison against Ultra on a card that cannot hold the model, and three conditions for deterministic mode that we did not find reported.

## TL;DR

- **Speed.** Swapping only the routed experts (4.5 bits per weight against Ultra's 6.21) makes decode 1.42–1.74 times and prefill about 1.6 times as fast on engine 0.1.83. Against Compact-v3, the tier Strata picks for 12–16 GB cards, the hybrid decodes 1.24 times as fast and stays much closer to Ultra (KL 0.056 against 0.192 nats).
- **Quality.** On 2,869 paired items, the hybrid scores +0.9 points against Ultra [−0.2, +2.1]: no measurable difference. The same method finds Compact-v3 3.2 points below Ultra.
- **Why it is faster.** The same 7 GiB cache holds 1.74 times as many experts. A factor of 1.38 comes from the bit width, and 1.26 from Ultra giving its 8-bit precision to its hottest experts, so its cache holds its largest experts. Without drafting, the GPU waits on the CPU about 4% of the time instead of about 19%.
- **Determinism.** On Strata's own .strata tiers (Ultra; Compact behaves the same), byte-identical answers across restarts need three settings:
  - `STRATA_PREFILL_CPU_SHARE=0`: setup writes `auto`, and `--deterministic` keeps it.
  - `STRATA_PREFILL_GROUP_GATHER=0`: the prompt kernel depends on which experts are resident.
  - `--pcie-frac 0`: since 0.1.83, `--deterministic` forces a PCIe share of 1, which costs Ultra 37% of its decode here and changes no answer.

  The hybrid needs only the first. We reported all three upstream (#5626, #9547, #10276).
- **MTP.** Drafting Auto keeps MTP off for Ultra on cards that cannot hold it. On this card, with the Control's start and MTP flags (but without its draft-vocabulary subset), MTP made Ultra decode 13–35% faster at every point measured, in three of three rounds, before and after long prompts, and under the repeatable recipe the answers did not change. Tuned, it gave +39% (engine 0.1.83). The rule rests on a measurement from before 0.2.32 and on a usage profile the main engine does not keep; we reported this in #10340 (section 7).

## 1. Setup and method

- **Machine.** RTX 5060 Ti 16 GB (Blackwell, sm_120, 448 GB/s, PCIe Gen5 x8), Core i7-14700KF (8P + 12E), 64 GB DDR5-5200, Ubuntu 26.04 with a desktop session.
- **Software.** Strata 0.2.31 with engine 0.1.79 (December 14–15), then 0.2.33 with engine 0.1.83 (December 16–17) and engine 0.1.84, the engine of 0.2.34 (December 18). The engine is the `strata` program of the q4-lite component, built for CUDA 13. Each section names the engine it ran on.
- **Builds.** Ultra (experts 23.27 GiB, 6.21 bits per weight on average); the hybrid (experts 16.9 GiB, section 2); Compact-v3 and Balanced-v3 (the QAT files of December 10 that Control 0.1.83 pins).
- **Launch.** One launcher config for every build: the Ultra 256K preset with tuned MTP (`--spec 4 --spec-min-p 0.7`, the 4-bit draft head, a draft vocabulary subset). The hybrid changes only `--pack`, `--native` and `--native-dense-gguf` (its own pack and GGUF). Default (non-deterministic) mode unless a section says otherwise.
- **Speed.** Our benchmark script (section 10): decode in five kinds (prose, new code, code edit, JSON, thinking); after an unlogged warm-up pass, three runs of each kind before the prefill and agent tests and three after, median of the six (on engine 0.1.79, only the three before). Prefill once each on fresh prompts of about 10K, 41K and 121K tokens. Agents: 1, 2, 4 and 6 at once, total wall time. Section 3's agent table gives every run new conversations (two runs per build); the comparisons within one build in sections 4, 7 and 8 use the script's own agent suite, which replays the same conversations (section 8 says why that matters). Every configuration starts the engine fresh.
- **Quality.** Nine objective benchmarks with 2,869 items and paired bootstrap 95% intervals; AlignBench and MT-Bench judged blind by GPT-6.2 in both orders. Per-token comparisons use the full logits from `STRATA_LOGITS_DUMP` on a forced continuation (3 texts × 2,000 positions).
- **Determinism.** Temperature 0, thinking off, one request at a time, answers compared byte for byte. CLI runs compare per-window hashes (`--window-hashes`) of a forced continuation.
- **Power.** nvidia-smi and the CPU package's RAPL counter, once a second.

## 2. The hybrid pack, and who did it first

All of this prior work came before ours:

- [PR #7840](https://github.com/Niko1221/Strata/pull/7840) (December 4) overlaid RadixArk's NVFP4 experts on an Unsloth trunk for 16 GB cards with 64 GB of RAM, and ran one expert-only A/B against Q4_K_M on an RTX 5080: decode 68.6 → 124.1 tok/s, prompts about twice as fast. It was closed in the 0.1.76 cleanup with an invitation to reopen. It came first; we found it only after building ours.
- [#8939](https://github.com/Niko1221/Strata/issues/8939) measured RadixArk's NVFP4 against Q8_0 with the whole model in VRAM on an RTX 5090 (top-1 91.05%, KL 0.0858).
- [kennuardo's pack](https://huggingface.co/kennuardo/Qwen4-35B-A3B-Uncensored-NVFP4-Strata-GGUF) (uncensored NVFP4 experts with Q8_0 dense weights) reports 137/133 tok/s with MTP on a 5060 Ti.
- Basalt, a Blackwell fork of Strata, ships packs of NVFP4 experts with int8 dense weights; [133–190 tok/s are reported on a 5060 Ti](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/discussions/9).

Our build:

1. The routed experts of all 40 layers come from RadixArk/Qwen4-35B-A3B-NVFP4 (ModelOpt NVFP4, Apache 2.0).
2. We repack them into Strata's native expert format: 10,240 experts of 1,769,488 bytes each (4-bit weights plus one FP8 scale per 16 weights, so 4.5 bits per weight), 16.88 GiB in all.
3. Everything else is Ultra's: 901 of 901 dense tensors are byte-identical, and the routers match in 40 of 40 layers (same base model). Besides the expert format, the pack adds 120 small per-tensor scale tensors.
4. Checks: no bad block-scale bytes in any layer, and the repack is bit-exact against ModelOpt's own dequantization on 480 sampled experts.
5. The launcher config stays the same except for `--pack`, `--native` and `--native-dense-gguf`.

We share the recipe and the script, not the weights (section 10).

**What our first build left out.** RadixArk's checkpoint also carries static `input_scale` values for W4A4 prompt processing: one per projection and layer, 120 tensors. We left them out at first, to keep activations at 8 bits, and the engine says so at every start:

```
strata: STRATA_PREFILL_NVFP4=w4a4 requested, but model lacks <stem>.input_scale; degrading to lossless W4A8 prefill.
```

So on RTX 50 cards W4A4 is already the engine's default (`nv_defaults.cpp`), although `docs/NVFP4.md` still says `w4a8`. With the 120 tensors added (engine 0.1.84):

- Prompt processing is 9–10% faster at 10K, 41K and 122K tokens (at 122K the first token comes after 30.8 s instead of 33.7 s). Decode does not change.
- The KL to Ultra does not change at 1K, nor on English and code at 120K. On Chinese at 120K it rises: +23% on our first text, +11% [+2%, +21%] pooled over three more, from −1.5% to +21% depending on the text. Perplexity moves by 0.4% at most on the new texts.
- `STRATA_PREFILL_NVFP4=w4a8` turns it off. Other values, such as `0`, select the FP16 reference path, not W4A8.

## 3. Speed

Engine 0.1.83, default mode, December 16; decode is the median of six runs per kind:

| | Ultra | Hybrid | Hybrid ÷ Ultra |
|---|---|---|---|
| Decode tok/s: prose / new code / code edit / JSON / thinking | 76.5 / 109.8 / 153.8 / 125.6 / 140.1 | 126.1 / 174.2 / 268.2 / 209.1 / 199.5 | 1.42–1.74 |
| Prefill tok/s: 10K / 41K / 121K tokens | 2,232 / 2,431 / 2,294 | 3,591 / 3,837 / 3,630 | 1.58–1.61 |
| Expert slots | 2,483 | 4,306 | 1.73 |

On engine 0.1.79 the gap was larger (decode 1.5–1.8 times, prefill about twice as fast); 0.1.83 made Ultra's prefill faster (section 4).

**Agents** (engine 0.1.83, December 19): total seconds for 1, 2, 4 and 6 concurrent agents with new conversations in every run, the mean of two runs per build in one server process (`bench/agents2.py`):

| Total seconds | 1 agent | 2 agents | 4 agents | 6 agents |
|---|---|---|---|---|
| Ultra | 32 | 35 | 66 | 100 |
| Hybrid | 24 | 26 | 43 | 66 |
| Compact-v3 | 28 | 31 | 56 | 84 |

The hybrid is the fastest at every count. At 4–6 agents the wait for the first token is over nine tenths of the time the turns take, so this test mostly measures prefill under load, and the ratios follow the prefill ratios: Ultra takes 1.50–1.52 times as long as the hybrid (prefill 1.6 times) and Compact-v3 1.27–1.31 times (prefill 1.26 times). The first run's 1-agent case also reads the shared system prompt, so the 1-agent times vary. These runs started with fewer expert slots than the runs above (Ultra 2,243, hybrid 3,924, Compact-v3 8,305) because about 0.6 GiB less VRAM was free that evening, so compare the builds within this table. Every run gets new conversations because replaying the same ones favours builds that repeat their replies (section 8).

**Against Strata's own tiers** (engine 0.1.83, December 17; Ultra's speed is from the table above):

| | Ultra | Hybrid | Balanced-v3 | Compact-v3 |
|---|---|---|---|---|
| Expert slots | 2,483 | 4,283 | 4,868 | 8,865 |
| Decode by kind: prose / new code / code edit / JSON / thinking (tok/s) | 76.5 / 109.8 / 153.8 / 125.6 / 140.1 | 124.1 / 177.3 / 266.1 / 208.9 / 203.6 | 82.4 / 125.7 / 195.8 / 139.2 / 134.6 | 103.0 / 153.3 / 200.0 / 165.0 / 163.2 |
| Decode, geometric mean of the five kinds (tok/s) | 117.8 | 190.2 | 130.6 | 153.4 |
| Prefill 10K / 41K / 121K tokens (tok/s) | 2,232 / 2,431 / 2,294 | 3,647 / 3,893 / 3,660 | 2,304 / 2,650 / 2,573 | 2,877 / 3,070 / 2,920 |
| KL to Ultra at 1K, mean of en / zh / code (nats) | | 0.056 | 0.043 | 0.192 |
| Perplexity against Ultra's | 1 | +0.3% to +0.7% | −1.4% to −2.2% | +1.2% to +4.6% |
| C-Eval 300 + MMLU-Pro 200, points against Ultra | | +0.0 [−2.2, +2.4] | +0.6 [−1.6, +2.8] | −3.2 [−6.0, −0.4] |

- Against Compact, the tier Strata recommends for this card, the hybrid is faster (decode 1.24 times, prefill 1.26 times; with 4–6 agents Compact-v3 takes 1.27–1.31 times as long) and much closer to Ultra.
- Against Balanced, the hybrid trades a little fidelity for 46% more decode speed. The task scores do not separate the two.
- Ultra is not a quality ceiling here. The v3 tiers are QAT and Ultra is not, so Balanced-v3's perplexity is below Ultra's: KL to Ultra measures the distance from Ultra, not a loss. The v3 tiers also have a smaller trunk (3.59 GB against 5.24 GB), so they differ in more than the experts.
- The task rows pair the v3 answers (engine 0.1.83) with Ultra's and the hybrid's from engine 0.1.79, at the same settings.
- So the hybrid is a speed tier for Blackwell cards, with fidelity between Balanced and Compact. It is not a better Ultra.

**Power** (engine 0.1.83, December 17). The same suite took the hybrid 226 s and Ultra 346 s (its agent part is the replayed suite, which favours Ultra; section 8). The GPU and CPU package used 44.7 kJ against 73.1 kJ (−39%), and 1.52 J against 2.72 J per decoded token (−44%). The load moves from the CPU to the GPU: the GPU drew 141 W against 119 W while busy (peak 173 W, under its 180 W limit), the CPU package 69 W against 99 W. We measured only the GPU and the CPU package.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig1-decode-by-kind-dark.png">
  <img alt="Figure 1: decode speed by kind for Ultra, the hybrid, Balanced-v3 and Compact-v3" src="figures/fig1-decode-by-kind.png" width="720">
</picture>

*Figure 1. Decode speed by kind on engine 0.1.83: the median of six runs per kind, one fresh start per build (Ultra on December 16, the others on December 17). The hybrid is the fastest on every kind, and Compact-v3 the second. The numbers are in the table above and in `figures/fig1-data.csv` of the reproduction material.*

## 4. Why the hybrid is faster

**Smaller experts.** An Ultra expert takes 2.44 MB on average (23.27 GiB over 10,240 experts, 6.21 bits per weight); an NVFP4 expert takes 1.77 MB (4.5 bits). The ratio is 0.725.

**Ultra's cache holds its largest experts.** The engine fills the cache in the order of its expert profile (`profile.bin`, a ranking of all 10,240 experts written at install), each slot at its expert's real size, until the budget is spent. Ultra stores its hottest experts at 8 bits: the profile's top 1,000 are all 8-bit, and of the 2,483 experts cached on 0.1.83, 2,026 are 8-bit and 457 are 6-bit, while only 23% of all experts are 8-bit. So a cached Ultra expert averages 3.08 MB, 1.26 times the mean of all its experts. On 0.1.83, the hybrid's cache held 4,306 experts in 7.10 GiB and Ultra's 2,483 in 7.13 GiB: 1.73 times as many, or 1.74 per GiB, which is what the sizes predict: 1.38 from the bit width times 1.26 from where Ultra spends its bits. (On 0.1.79: 4,158 against 2,385, also 1.74.)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig2-expert-cache-dark.png">
  <img alt="Figure 2: the mean size of Ultra's cached experts, of all Ultra's experts and of an NVFP4 expert, and the experts each cache holds" src="figures/fig2-expert-cache.png" width="760">
</picture>

*Figure 2. Engine 0.1.83. Left: the mean size of one expert. Ultra's cached experts average 3.08 MB, 1.26 times the 2.44 MB of all its experts, which is 1.38 times an NVFP4 expert's 1.77 MB. Right: the experts each cache holds, 2,483 for Ultra in 7.13 GiB and 4,306 for the hybrid in 7.10 GiB. The product of the two ratios, 1.74, predicts the 1.73 measured. MB = 10⁶ bytes.*

**Not allocator waste.** The start log has two lines that are easy to misread:

```
strata generate: expert cache auto: 8.29 GiB free, 700 MiB reserved (+228 MiB for the draft head, +256 MiB for what is allocated after the cache) -> 3137 slots
strata generate: expert cache 2483 slots, 7.13 GiB of VRAM; ...
```

The first line counts slots at the model's average expert size; the second is what fits at the real sizes of the experts that are cached. The 21% between them is not padding. The real loss is smaller and comes at run time: slot sizes are fixed at load, so swapping experts in and out leaves gaps. A simulation of the engine's swap rule on three routing traces leaves 12–21% of the cache in gaps. A perfect byte allocator would be worth about 1–2.5% of decode at the measured slope (about 0.5% per 100 slots near the automatic size). `--expert-cache-per-layer` is slightly worse (2,370 → 2,240 slots, decode ×0.988).

**Less waiting on the CPU.** Without drafting (engine 0.1.79), Ultra's GPU was busy for 81% of each 14.3 ms token, and most of the rest, about 19%, was spent waiting for experts computed on the CPU. The hybrid's GPU was busy 96% of the time, at 10.9 ms per token. With MTP, the draft window touches more experts and the hybrid's GPU falls back to 81% busy, so the gain depends on the load: +44–70% per decode kind with MTP window 3, +31–54% without drafting (0.1.79).

**Different prompt kernels.** Ultra's log:

```
strata: prompt kernels: every chunk runs 40 of 40 layers on the FP16 path.
```

The hybrid's (W4A8, see section 2):

```
strata: prompt kernels: chunks of 3072 tokens or more run 40 of 40 layers on the fused kernels; shorter chunks run 40 on the staged fused entry.
```

**0.1.83's page-locked tier.** Engine 0.1.83 gave Ultra a page-locked tier: about 19 GiB of RAM that holds the experts without a slot and some of the coldest cached ones, and that the prompt path reads by DMA. In a same-slot A/B (`STRATA_Q4S_PCIE_TIER=0` turns it off), the tier made Ultra's prefill 22–30% faster (with it off, prefill was within 3% of 0.1.79) and runs of the replayed agent suite (section 8) 5–14% shorter. The decode geometric mean did not change (116.9 against 117.2 tok/s), but single kinds moved by up to 11% either way, and the share of experts found in VRAM fell from 82% to 68% in default mode; we did not find out why. This is why the hybrid's prefill lead shrank from about 2 times on 0.1.79 to about 1.6 times.

## 5. Deterministic mode, part 1: two hidden conditions

Under identical conditions both builds repeat byte for byte across restarts. Two things change the conditions without telling you.

**Setup's prompt CPU share.** `--deterministic` sets `STRATA_PREFILL_CPU_SHARE=0` only if the variable is unset. Strata's setup writes `auto` into the Qwen4 run config (`MAIN_ENV` in `terminal/strata_control/qwen4_family.py`, unchanged in 0.2.34 and on main), so deterministic mode keeps it. The start line does name the value it keeps ("STRATA_PREFILL_CPU_SHARE=auto is kept, so the prompt may not repeat exactly"), but it gives the same warning when the value is 0, which does repeat, and in both cases it ends with "the same answer on every run". So the line does not tell you which of the two breaks repeatability. With `auto` kept, two fresh starts gave 0 of 40 identical answers, on Ultra and on the hybrid, with automatic and with fixed slot counts. With 0, they gave 40 of 40.

That `auto` does not repeat was known ([#4059](https://github.com/Niko1221/Strata/issues/4059), [#4673](https://github.com/Niko1221/Strata/issues/4673), [#5626](https://github.com/Niko1221/Strata/issues/5626)), and the "Reproducible output" recipe in DETAILS.md sets the share to 0. We had not seen it reported that Strata's own Qwen4 config defeats `--deterministic`. We reported it in #5626 on December 17, and MarrasFederico confirmed it at the environment level the same day. Until that changes: `strata launch --deterministic --set STRATA_PREFILL_CPU_SHARE=0`, or set the share in the run config's env.

**The cache layout at prompt time (.strata tiers).** With only the slot count changed (CLI, a 999-token prompt and 600 forced tokens, deterministic, share 0), Ultra's output was bit-identical from 2,276 to 2,284 slots and different from 2,285 slots on, from the first window. Decode is not the cause. A frozen cache and an adaptive one (537 swaps landed) gave the same bits, and so did a missed expert computed on the CPU or on the GPU. The prompt is the cause.

Why, from the engine source at v0.2.33, then checked with the CLI and an offline replay:

- Ultra's experts are in Q4S format. On the prompt path, `q4s_prefill_grouped` computes a group of experts at once. A group under 32 rows runs a bit-exact scalar tile; from 32 rows it runs an FP16 tensor-core tile, for which the project's own parity test allows a relative error of 5e-4. Decode uses another kernel, which is bit-exact however the experts are grouped.
- A group closes at the 16th staged expert (one that is not resident), at the 64th expert, or at the layer's end. Resident experts do not count. So when one expert becomes resident, the later group boundaries in its layer move, and now and then an expert moves from a small group to a large one, and so from one tile to the other.
- At 2,285 slots, expert 207 of layer 12 (68 rows) becomes resident. Expert 252 (3 rows), which sat alone in a scalar group at 2,284 slots, joins a 1,702-row tensor-core group.
- Replaying the grouping on dumped routing predicts which slot counts change the output. It matched every hash we measured.

In the server, the first request depends on the layout at startup, and every later request also on what the requests before it swapped in. So answers change with the slot count and with the requests that came before. The automatic slot count moves by a few slots between starts, because desktop programs hold 300–450 MiB of VRAM. This is the symptom reported in [#9547](https://github.com/Niko1221/Strata/issues/9547).

`STRATA_PREFILL_GROUP_GATHER=0` removes it: it launches each expert on its own, so the tile depends only on that expert's rows. (`STRATA_Q4S_EXACT=1`, scalar only, also works, but made a 999-token prompt 35% slower.) In the server (Ultra, deterministic, share 0, 20 C-Eval questions, a fresh start each):

| Between the two starts | Default | `GROUP_GATHER=0` |
|---|---|---|
| 2,276 slots against about 2,480 (automatic) | 1/20 identical | 20/20 |
| The same 2,276 slots, questions in reverse order | 0/20 | 20/20 |

With the switch, 35 requests (the 20 questions, six prompts of 5,330–10,630 tokens and three three-turn chats that reuse the cache) gave byte-identical answers across six fresh starts on engine 0.1.83 and four on 0.1.84, with automatic or pinned slots, in either order. The cost: no measurable change on a 999-token prompt or on the server's short C-Eval prompts, 4–6% more prompt time on a 6,000-token prompt, and none on decode. Drafting changes the layout too, most likely through what earlier requests leave in the cache: in deterministic mode with share 0 and `--pcie-frac 0` but without the switch, a start with MTP and one without gave the same answer to the first question only, and two later answers differed from the first character. With the switch they gave the same 20 (December 19, engine 0.1.84).

**Compact too.** We first predicted that Compact would be immune, because we thought most of its experts used a code that always runs on the scalar tile. They don't: Compact has no code-2 matrices, and its 2-bit matrices (code 7, E8P) take the tensor-core tile from 32 rows. Measured on December 18 (CLI, engine 0.1.83; 0.1.84 gave the same bits where checked):

| Prompt | Near the default slot count (8,866; automatic 8,869) | Small cache (3,100 slots) |
|---|---|---|
| 999 tokens | identical up to 9,318 slots | differs from +1 slot |
| 6,000 tokens | identical at +1, +2, +5 and automatic; differs at +20, +100 and 9,348 slots | differs from +1 slot |

At the default slot count, 91% of the experts the short prompt uses are resident, so its groups close at 64 experts or at the layer's end, and they cannot move. Chunks of 1,024 tokens or more take a streamed walk instead, which puts every non-resident expert through the staging ring, picked or not, and each unpicked entry flushes the open group. That leaves groups under 32 rows, and they move with residency. `GROUP_GATHER=0` makes 3,100 and 8,866 slots identical on both prompts. We posted this to #9547 as a follow-up on December 19. By the source, Balanced should behave the same; we did not run it.

**The hybrid is not affected.** Its NVFP4 experts do not use the Q4S kernel: with slot counts 250 apart it still gave 40 of 40 identical answers. Two notes for it:

- In default mode, a share of 0 alone makes the CLI bit-identical, but in the server 13 of 20 answers still differed between two starts. Keep `--deterministic`.
- Replaying recorded agent turns in the same process diverged: 10 of 15 turns were identical with MTP and suffix drafts, 14 of 15 with MTP only, and 19 of 19 with no drafting; after a restart, 15 of 15 in every case. Fewer turns matched with drafting (10 against 19 of 19; Fisher p ≈ 0.01). The [placement post](placement.md) shows why (section 4): a verify step that checks more than 2 tokens can need more than deterministic mode's 16 PCIe slots per layer, and the missed experts that find no slot run on the CPU, where the hybrid's NVFP4 experts round differently. Replay in a fresh process, or keep the window at 2 tokens.

**How we got there, wrong turns included.** We first blamed the launcher's adaptation cadence, because two starts with the old cadence repeated; they had simply landed on the same slot count. Next we suspected that the CPU and the GPU round differently, but a missed expert gave the same bits on both. The slot bisection then pointed at the prompt. We first suspected llama.cpp's MMQ kernels, which this engine build does not include, and the source then gave the 32-row switch. The two switches and the offline replay confirmed it, and the server runs confirmed the fix.

## 6. Deterministic mode, part 2: the forced PCIe share

On engine 0.1.79, Ultra's Q4S experts had no page-locked copy, so a missed expert could only run on the CPU, and `--pcie-frac` did nothing: a sweep from 0 to 1 was flat at 79 tok/s. Engine 0.1.83 added the page-locked tier, and with it a PCIe path for missed Q4S experts, at a starting share of 1.0 unless `--pcie-frac` is given (commit 4d093c919). The same day, upstream measured that a forced 1 is slower on 16 GB PCs and made the default share automatic (f8ae451f2, 843c1dbe6). Deterministic mode still forces 1, in 0.2.34 too.

On this card that costs a third of Ultra's deterministic decode. The same 20 questions, 2,276 slots, share 0, a fresh start per run:

| Engine and switches | Decode tok/s (median) | Routed experts: VRAM / PCIe / CPU |
|---|---|---|
| 0.1.79, `--deterministic` | 109.3 | 83.6 / 0 / 16.4% |
| 0.1.83 and 0.1.84, `--deterministic` | 73.9; 74.1, 73.7 | 78.8 / 12.5 / 8.6% |
| 0.1.83 and 0.1.84, `--deterministic --pcie-frac 0` | 117.7; 116.7, 117.2 | 78.8 / 0 / 21.2% |
| 0.1.84, `STRATA_REPEATABLE=1` | 115.7, 116.6 | 78.8 / 0 / 21.2% |

- Every 0.1.83 and 0.1.84 run in this table gave the same 20 answers, byte for byte. (0.1.79's answers differ; 0.1.83 with the tier turned off reproduces them byte for byte.) Without the link, every answer was faster, by a median of 1.5 times.
- A second set of starts on 0.1.84, with `GROUP_GATHER=0` (automatic or pinned slots, reverse order, long prompts, three-turn chats), gave the same 35 answers with and without `--pcie-frac 0`, about 1.4 times as fast per answer. Prompt speed did not change.
- Deterministic mode forces 1 because the CPU and the card may not give the same last digits (DETERMINISTIC.md, measured on an IQ3_S pack). On this pack they do: Q4S decode does the same bit-exact arithmetic on both. Moving the misses between the link and the CPU changed no answer, and the warning that an explicit `--pcie-frac 0` prints ("the answers may not repeat exactly") did not come true.
- This corrects one of our own numbers. Pinning the slot count had cost about 6% of decode in deterministic mode. Most of that was the forced share: with `--pcie-frac 0` it was about 2%, the size of run-to-run noise.

**`STRATA_REPEATABLE` in 0.2.34.** 0.2.34 added an opt-in `STRATA_REPEATABLE=1`. It runs the misses on the CPU (`--pcie-frac 0` unless you give one) and, where they are unset, sets a prompt CPU share of 0, a fixed draft-window table and no adaptive overlap. With the share at 0 it equals `--deterministic --pcie-frac 0` here: three starts, the same 20 answers as `--deterministic`, at full speed. But it follows the same rule for the share, so with setup's `auto` in the config it keeps `auto`. Two such starts gave 0 of 20 identical answers (first difference at character 0 to 231, of about 450), and the start line was byte-identical to the one with 0. We reported this in #5626 on December 19. Sixteen minutes later MarrasFederico opened a draft PR, [#10277](https://github.com/Niko1221/Strata/pull/10277), that makes the start line say `auto` was kept. The forced share itself is [#10276](https://github.com/Niko1221/Strata/issues/10276).

### What to set (as of 0.2.34)

| Build | For byte-identical answers across restarts |
|---|---|
| Hybrid (NVFP4 experts) | `--deterministic` and `STRATA_PREFILL_CPU_SHARE=0` |
| Ultra, Compact (.strata) | `--deterministic --pcie-frac 0`, `STRATA_PREFILL_CPU_SHARE=0` and `STRATA_PREFILL_GROUP_GATHER=0`; any slot count, any request order (order tested on Ultra only) |

- On 0.2.34, `STRATA_REPEATABLE=1` can stand in for `--deterministic --pcie-frac 0`, but set the share to 0 by hand anyway. We tested it at a fixed slot count without `GROUP_GATHER=0`; the combination with `GROUP_GATHER=0` is untested.
- Drafting does not change the answers under this recipe: Ultra gave the same 20 answers with no drafting, with the Control's MTP flags and with our tuned ones (section 7).
- Within one server process, the hybrid also needs its verify window at 2 tokens or less: add `--spec 2 --suffix-draft 0 --lookup-max-t 0`, or turn drafting off. Longer windows can send missed experts to the CPU, where the hybrid's answers change ([placement post](placement.md), section 4).
- All of this is for one request at a time. Parallel chats can still differ, as `STRATA_REPEATABLE`'s own start line says.
- Different recipes give different answers, each of them repeatable: with and without `GROUP_GATHER=0`, 0 of 20 answers matched. Compare runs only within one recipe.
- Tested on this machine only. Not on AMD, where the HIP tile uses the same 32-row test.

## 7. MTP for Ultra on a 16 GB card

Drafting Auto starts Ultra without the draft layer on CUDA cards that cannot hold it. On this card that is the slower start. The Control's start (engine 0.1.84, December 19): the launcher's Ultra run config with every user setting removed (128K context, int8 K/V, setup's share `auto`), plain `--spec 2` against the Control's MTP flags (`--spec 3 --spec-long-ctx 3072`). Three rounds with a fresh start per arm, the first arm alternating. Each start got the same 13 greedy requests, one at a time: the prose request once cold, then five decode kinds (prose, new code, a code edit, JSON, a thinking question), summaries of a 3,732-token and an 18,324-token document, and the five kinds again. Medians of the three starts:

| | Plain | MTP | MTP / plain, per round |
|---|---|---|---|
| Decode, first request | 67.1 | 77.6 | 1.17, 1.14, 1.13 |
| Decode, five kinds (geometric mean) | 81.5 | 103.3 | 1.28, 1.26, 1.25 |
| Decode after a 3,732-token prompt | 62.0 | 77.0 | 1.26, 1.24, 1.24 |
| Decode after an 18,324-token prompt | 64.1 | 85.5 | 1.33, 1.33, 1.35 |
| Decode, the five kinds again after those | 75.7 | 95.5 | 1.28, 1.28, 1.21 |
| Prompt read, 3,732 / 18,324 tokens | 2,089 / 2,512 | 2,066 / 2,495 | 0.98–1.00 |
| Expert slots | 2,770 | 2,597 | |

- **One difference from a start from the Control.** Our MTP folder lacked the draft-vocabulary subset (`draft_vocab.bin`) that the Control copies into its MTP folder when it starts a model, so this arm drafted over the full vocabulary: the engine reserved 7 MiB for the draft head, against 228 MiB with the subset and the 4-bit head in our tuned start. In our tuning the subset made decode 3–7% faster (engine 0.1.79), so a start from the Control would likely decode a little faster than this arm and hold fewer slots. We did not rerun it.
- MTP was faster at every decode point in all three rounds; prompt reads were 0–2% slower. The long prompts slowed the five short kinds by 7–8% in both arms, so the ratio stayed about where it was. The draft layer takes 403 MiB of VRAM, which costs 173 slots.
- Under the repeatable recipe (section 6; 2,276 slots, 20 C-Eval questions), plain and MTP gave the same 20 answers, byte for byte, at 72.0 against 105.7 tok/s; our tuned settings gave the same 20 in runs the day before.

With our own launcher config (section 1; engine 0.1.83, December 17; default mode, the decode suite, three-run medians after a warm-up, one fresh start per row):

| Drafting | prose / new code / code edit / JSON / thinking (tok/s) | Geometric mean | Expert slots |
|---|---|---|---|
| Off (`--spec 2`, what Auto gives Ultra here) | 63.9 / 69.1 / 152.1 / 83.6 / 82.1 | 85.7 | 2,735 |
| The Control's MTP flags (`--spec 3 --spec-long-ctx 3072`), no vocabulary subset | 69.3 / 108.0 / 153.3 / 112.8 / 122.0 | 109.6 (+28%) | 2,555 |
| Tuned (`--spec 4 --spec-min-p 0.7`, 4-bit head, vocabulary subset) | 76.8 / 110.0 / 161.0 / 124.2 / 141.3 | 119.0 (+39%) | 2,468 |

- The gain is in new code, JSON and thinking (+49–72% tuned) and prose (+20%). Code edits barely move (+6%), because lookup drafts already give 152 tok/s there. The MTP head costs 180–270 slots.
- Window 4 needs the threshold: without it, prose lost 9% and code edits 20% (0.1.79). Window 5 kept single-stream decode level, but made 2, 4 and 6 concurrent agents take 11–19% longer in the replayed agent suite (section 8), and slowed decode at 100K context by 23%.
- Why Auto turns it off: the rule (`MTP_AUTO_OFF_BUILDS` in `qwen4_fit.py`, unchanged through 0.2.35) rests on a December 5 measurement on engine 0.1.75.1. Its reason: the per-user expert usage profile, read at every start and written at every exit, gets trained by long prompts, and the draft layer's decode then falls behind (on an RTX 4060 Ti 16 GB, 17 tok/s against 22). That measurement predates 0.2.32, which moved every Qwen4 build on NVIDIA to the main `strata` engine. For a similar AMD rule, the 0.2.34 code notes that it "was measured on strata-q4-lite"; 0.2.34 measured it again on the main engine per card class and now starts MTP for .strata tiers that spill on RX 6000 and RX 7000 cards. The CUDA rule for Ultra kept its December 5 basis.
- The main engine keeps no such profile between starts. The 0.1.83 and 0.1.84 binaries take `--expert-profile` to read a profile and `--expert-profile-save` to write one; our Ultra starts pass only the first, and Ultra's `profile.bin` is dated December 14, when we installed Ultra, unchanged through every run in this post. Within one run, the long prompts above slowed both arms alike. We reported all this in [#10340](https://github.com/Niko1221/Strata/issues/10340) (December 19). Related reports: [#9803](https://github.com/Niko1221/Strata/issues/9803) (RX 6950 XT, +25–30% with MTP turned on by hand) and [#8059](https://github.com/Niko1221/Strata/issues/8059) (a 16 GB laptop, best at window 3 with a 0.50–0.55 threshold). The cards differ too: the 5060 Ti is sm_120 with 448 GB/s, the 4060 Ti sm_89 with 288 GB/s.

## 8. Smaller findings

- **`--vision cpu` is ignored** ([#9816](https://github.com/Niko1221/Strata/issues/9816)). Moving the picture reader to the CPU through the install config frees 200–470 expert slots for Ultra on this card.
- **Replaying the same agent conversations favours builds that repeat themselves.** Our benchmark script's agent suite sends the same conversations at every agent count, in one server process. Ultra and Compact-v3 gave the same greedy replies again (in 28 of 28 repeated turns), so they continued the conversations parked at the earlier counts and re-read almost nothing; the hybrid's replies mostly differed (3 of 28), so it re-read each conversation from the first reply that differed. In the same server processes as section 3's agent table, this suite took Ultra 57 s, the hybrid 47 s and Compact-v3 47 s at 6 agents, against 100, 66 and 84 s with new conversations. With `--deterministic` the hybrid repeated these turns too (12 of 12, with the CPU share at 0 and the suffix and lookup drafters off; the same settings without `--deterministic` gave 0 of 12), though in another request sequence the same settings still changed answers within one process. The agent comparisons in sections 4 and 7 and in the next item use this suite. The [placement post](placement.md) traces why the hybrid's replies differ: it repeats them only while none of its missed experts runs on the CPU, and drafting can send some there even in deterministic mode.
- **`--prefill auto` is slower under agent load.** Fresh prompts were 23–38% faster, but six agents that share an 18K-token system prompt took 17–22% longer in the replayed agent suite (0.1.79): larger chunks moved the checkpoints past the shared prefix. The root cause is [#7919](https://github.com/Niko1221/Strata/issues/7919): Qwen4's short effort system turn keeps the root checkpoint from being taken. [PR #9729](https://github.com/Niko1221/Strata/pull/9729) should fix it. Check micro-benchmark wins under agent load.
- **Shared system prompts are not reused across conversations** (#7919). System prompts of 3.5K and 9K tokens were "0 reused" every time on 0.1.83. Pinning one with `strata_prefix` brings the first token down to 0.12 s at 3.5K tokens, and to 0.26–0.30 s at 149K.
- **Conversations parked in RAM do not survive a restart.** This is documented, and proposals exist ([#6936](https://github.com/Niko1221/Strata/issues/6936) with [PR #6937](https://github.com/Niko1221/Strata/pull/6937), [PR #9992](https://github.com/Niko1221/Strata/pull/9992)). After a restart, a 149K-token chat is read again in 42 s, a 223K-token one in 67 s.
- **`--aux-cpus auto`** was 5–17% slower on the 14700KF. The pool on the P-cores with hyper-threads (14 threads) was 1–3% faster and drew 11–13 W less.
- **System knobs are noise.** The CPU governor, EPP, deep C-states, PCIe ASPM, transparent huge pages, a locked GPU clock and a power limit raised from 180 to 198 W all stayed within 1.5%.
- **Claude Code sends no thinking budget.** Claude Code 2.1 sends adaptive thinking without `budget_tokens`, so on Strata the only limit per step is the answer room (32,768 − 8,192 = 24,576 tokens); in one coding task a planning step thought for about six minutes. Set `reasoning_budget_tokens` in the run config.

## 9. Quality, in one paragraph

On 2,869 paired items from nine benchmarks (MMLU-Pro, C-Eval, MGSM in Chinese and English, LiveCodeBench and its agent set, BFCL, RULER, LongBench v2; engine 0.1.79), the hybrid scores +0.9 points against Ultra [−0.2, +2.1]: 163 items only the hybrid got right, 136 only Ultra. That rules out an overall difference of more than about 2 points. On AlignBench, six rounds (three on engine 0.1.79, three on 0.1.83) pool to −3.8 [−9.6, +2.1]: that rules out a net lean of more than about 10 points, but not one of a few points, and the first round's −14 did not replicate. Per token, the KL to Ultra is 0.056 nats at 1K context, and the differences sit where Ultra itself is unsure: where Ultra gives its top token a probability of 0.9 or more, the two agree 99.9–100% of the time. At 120K the two agree more often than at 1K (94.5% against 89.3%), mostly because of copied passages and more confident positions; at equal confidence, agreement does not fall with length. The details are in [a companion post](quality.md).

## 10. Reproduction material

Everything is in this repository, and [REPRODUCE.md](REPRODUCE.md) says how to use it (scripts under Apache-2.0; data, logs, figures and this text under CC BY 4.0). It holds:

- The pack script with its three checks, a test on a tiny synthetic model, both build logs and the RadixArk files we used, with their sha256 (section 2).
- The launcher run config, redacted; the benchmark script; the raw output of the five speed runs behind section 3; and the script that draws both figures from them.
- For sections 5–7: the hashes of 1,510 replies from 52 server starts (prompts and answers by sha256, not the text), a script that recomputes every determinism count, median and speed ratio in this post from them, and a C-Eval client to repeat the test on your own machine.
- The start line and environment of every run, every engine line quoted here with its source, and section 7's request lines with a script that recomputes its first table.
- For the agent runs of sections 3 and 8: the script, every request with its reply and timings, and a script that recomputes their numbers.
- For section 9: the per-item results, judge verdicts and per-token table behind the [companion post](quality.md), and a script that recomputes its numbers, in `quality/`.
- For the [placement post](placement.md): its agent runs, decode runs and request sequences, the engine's line for every request of them, and a script that recomputes its numbers, in `placement/`.

It does not include weights, Strata's own tools, C-Eval's questions or answers, or the scripts that drove our runs.

## 11. Limits

- One machine, one card. The speed comparisons use one fresh start per configuration, with decode medians of six runs per kind (three on engine 0.1.79 and in section 7's second table) and one run per prefill size and agent count (two per agent count in section 3's agent table); the first table in section 7 uses three starts per arm. The determinism results count identical answers over 20–40 questions per pair of starts, and over 35 requests in the extended set.
- The task-level quality data comes from engine 0.1.79, except three AlignBench rounds on 0.1.83. Speed and determinism were re-run on 0.1.83 and 0.1.84.
- KL is measured against Ultra, not against BF16, which does not fit on this machine.
- Section 3's agent table has two runs per build and agent count, each with new conversations; at 2–6 agents a build's two runs differ by up to 7 seconds. The builds write replies of different lengths (63–104 tokens per turn at 6 agents), but at 4–6 agents decoding is under a tenth of the time.
- The agent comparisons within one build (sections 4, 7 and 8) use the replayed suite. That suite rewards builds that repeat their replies, and we did not check that both settings of a build repeated alike.
- Determinism: one request at a time, answers up to about 600 tokens, Ultra and Compact (Balanced only from the source), no AMD.
- MTP: one card and prompts up to 18K tokens; the rule's RTX 4060 Ti and 4090 cases were not rerun on the main engine; the arms with the Control's MTP flags lacked its draft-vocabulary subset (section 7).

## Upstream threads (as of December 19)

- [#5626](https://github.com/Niko1221/Strata/issues/5626): setup's `auto` defeats `--deterministic` (December 17); `STRATA_REPEATABLE` keeps it too (December 19), answered by draft [PR #10277](https://github.com/Niko1221/Strata/pull/10277).
- [#9547](https://github.com/Niko1221/Strata/issues/9547): the prompt-path layout dependence of .strata tiers and `STRATA_PREFILL_GROUP_GATHER=0` (December 17); the Compact follow-up (December 19).
- [#10276](https://github.com/Niko1221/Strata/issues/10276): `--deterministic` forces `--pcie-frac 1` on .strata packs (December 19).
- [#10340](https://github.com/Niko1221/Strata/issues/10340): Drafting Auto starts Ultra plain on 16 GB CUDA cards, while MTP decodes 13–35% faster here (December 19; a correction the same day: our MTP arm lacked the Control's draft-vocabulary subset).
- [PR #7840](https://github.com/Niko1221/Strata/pull/7840): the earlier hybrid, which came before ours.

## License

The scripts (`*.py`, `*.sh`) are under the Apache License 2.0 ([LICENSE](LICENSE)). This text and everything else here, the data, logs and figures, are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [REPRODUCE.md](REPRODUCE.md#license) lists what is not included and under whose terms.

---

**Read next**

- **[Quality: does NVFP4 make it dumber?](quality.md)**: 2,869 paired questions from nine benchmarks, scored against a 6-bit reference
- **[Placement: same prompt, different answer](placement.md)**: where an expert runs can change the answer, and what that means for determinism, drafting and benchmarks
