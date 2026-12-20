# Data for the quality post

The files behind [quality.md](../quality.md), *Does NVFP4 make Qwen4-35B-A3B dumber? 2,869 paired questions against a
6-bit reference on a 16 GB RTX 5060 Ti* (December 2026). They hold scores, counts, timings and keys, but no question,
answer key or reply text.

| File | What is in it | Sections |
|---|---|---|
| `runs/results.jsonl` | 9,996 rows, one per item and run: the nine benchmarks, the reruns, and AlignBench rounds 1–3 and MT-Bench (Strata 0.2.31, engine 0.1.79, December 15) | 2–7 |
| `runs/h2_results_1217.jsonl` | 1,200 rows: AlignBench rounds 4–6 (engine 0.1.83, December 17) | 7 |
| `runs/judge_all.jsonl` | 2,320 judge verdicts: AlignBench rounds 1–3, both MT-Bench rounds, and AlignBench's two same-build comparisons, each item in both orders | 3, 7 |
| `runs/judge_s345.jsonl` | 1,201 judge verdicts: AlignBench rounds 4–6 | 7 |
| `kl2_positions.npz` | The per-position table of the logits comparison (engine 0.1.83, December 16) | 5, 6 |
| `check_claims_b.py` | Re-derives every number from our runs in sections 2–7 from these files; `check_claims_b.out` is its output | 2–7 |
| `figures/` | Figures 1–3 (SVG and PNG, light and dark), the CSVs behind them, and `make_figures_b.py` | 3, 4, 6 |

## Run it

```bash
python3 -I check_claims_b.py
```

It needs Python 3 and nothing else; it reads the npz file without NumPy. Each check prints the value the data give and
the value the post states, and the last line lists the mismatches (none on these files, 81 checks). On our files with
the texts, it gives the same output. `python3 -I figures/make_figures_b.py` redraws the figures and rewrites the CSVs
from the same functions; with `--png` it also renders the PNGs with headless Chrome (set its path at the top of the
script).

## Run labels

`label` names the build and the run:

- `u_` is Ultra; `n_` is the hybrid, Ultra with RadixArk's NVFP4 routed experts.
- `det` is deterministic mode; `def` is default mode.
- `_r2` and `_r3` are the same configuration after a restart, on a subset of items (section 4).
- `_s1` to `_s5` are further rounds with other sampling seeds: AlignBench rounds 2–6 and, for `_s1`, MT-Bench's second
  round (section 7).
- `u_det_a0_h1` and `u_det_a0_h2` are two starts of Ultra in deterministic mode with the CPU share at 0 (section 4).

`variant` repeats the settings: `nvfp4` (the hybrid), `det`, `mtp` and `spec4` (MTP drafts with a window of 4), and
`spill`, the name of the run. The driver of AlignBench rounds 4–6 wrote `nvfp4: false` for both builds; this copy sets
it to `true` for the hybrid's 600 rows (`n_det_s3` to `n_det_s5`), whose start lines and decode speed show the hybrid.

## Fields of the results files

- `task`, and `id`, the item's id in its benchmark; `area` (`lang`, `code`, `agent` or `long`).
- `sample`, the round (0 for the first round and for the reruns, *k* for `_s`*k*), and `seed`, which is derived from
  the task, item and round and sent with the request (MT-Bench's second turn uses `seed` + 1).
- `preset` (`greedy`, `instruct` or `think`), `max_tokens`, and `phash`: the first 16 hex digits of the SHA-256 of the
  request's messages and tools as JSON with sorted keys, so equal prompts have equal hashes.
- `finish`, `usage` and `timings` as the server returned them; `elapsed`, seconds on the client; `t`, Unix time.
- `score`, the item's score. AlignBench and MT-Bench rows have `score: null`: the judge files score them.
- `g_*`, the grader's details: `g_cat` (the category), `g_status`, `g_passed` and `g_total` (LiveCodeBench's tests),
  `g_difficulty` (LiveCodeBench and LongBench v2), `g_n_calls` and `g_why` (BFCL's call count and error type),
  `g_kind`, `g_length` and `g_recall` (RULER), `g_tokens` (LongBench v2), `g_lang` (both), and `g_chars` (the reply's
  length in AlignBench and MT-Bench).
- The agent rows (`lcb_agent`) add `turns`, `tool_calls_n`, `bad_calls`, `submitted`, `completion_tokens` and
  `reasoning_chars`. MT-Bench rows add the second turn's `usage2`, `finish2`, `elapsed2` and `content2_chars`.

## What was taken out, and the keys

This copy drops every text field of our files: the replies, the reasoning, the tool calls and final code, the answer
the grader extracted, the gold answer and the judge's explanation. Where `check_claims_b.py` compares texts, it
compares keys that stand for them:

- `reply_key`: the reply, with its tool calls and final code;
- `pred_key`: the answer the grader extracted from it, for that item (null where there was none);
- `bfcl_key`: BFCL's parsed calls, for that item;
- `content_chars` and `content2_chars`: the reply's length in characters.

A key is the first 16 hex digits of an HMAC-SHA256 under a random secret that was discarded once these files were
written. Equal inputs have equal keys within this copy, and no one, us included, can test a guessed answer against a key.

## Judge files

One row per call: `task`, `id`, `a` and `b` (the two labels compared), `order`, `model` (the judge, GPT-6.2 Sol through
OpenRouter), `verdict` and `usage` (tokens and cost as OpenRouter reported them). In order `ab` the reply of `a` was
shown first, as assistant A; in order `ba` the reply of `b` was. `verdict` is the judge's pick by position: `A`, `B`,
or `C` for a tie. `check_claims_b.py` scores an item +1 for `a` when the judge picks `a`'s reply in more of the two
orders than `b`'s, −1 in the reverse case and 0 otherwise, so opposite verdicts make a tie. One call in
`judge_s345.jsonl` failed (`verdict: null`) and was repeated; the script skips null verdicts.

## The per-position table

`kl2_positions.npz` has one array per text, context, pair and column, named `<text>__<context>__<run>_vs_<reference>__<column>`:

- text: `en`, `zh` or `code`; context: `short` (1K tokens before the scored tail) or `long` (120K);
- pairs: at 1K, `n_det_vs_u_det`, `u_def_vs_u_det`, `n_def_vs_n_det` and `n_def_vs_u_det`; at 120K, `n_det_vs_u_det`;
- 2,000 positions each, the forced 2,000-token tail: positions 0–1,199 are new text, 1,200–1,999 an exact copy of
  earlier context.

Columns: `idx` (the position), `kl` (KL(reference ‖ run) in nats), `agree` (the same top token), `nll_r` and `nll_s`
(the real next token's negative log-likelihood under the reference and the run), `acc_r` and `acc_s` (the top token is
the real next token), `pmax_r` (the reference's top-token probability), and `chk_r` and `chk_s` (the dumped logits'
top token is the one the engine logged; true at every position). The logits dumps themselves were not kept.

## Not included

- The questions, answer keys and replies. C-Eval is under CC BY-NC-SA 4.0 and MGSM under CC BY-SA 4.0;
  LiveCodeBench, BFCL, RULER, LongBench v2, AlignBench and MT-Bench come with their own terms. `task` and `id` name
  each item in its benchmark.
- The harness that ran and graded the benchmarks, the judge's prompt, and our analysis scripts (`analyze.py`,
  `noise_table.py`, `judge_pool.py`, `pool_cats.py`), which read the texts; `check_claims_b.py` follows their rules.

## License

As for the rest of the repository: the scripts are under the Apache License 2.0 ([LICENSE](../LICENSE)), and the data
and figures under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
