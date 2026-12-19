# Determinism runs

Every determinism count and speed in sections 5–7 of the post, from the replies themselves.

| File | What it is |
|---|---|
| `reply-hashes.csv` | One row per reply: 1,510 replies from 52 server starts, December 16–19. The hash of the request and of the reply, not the text. |
| `check_claims.py` | Recomputes from `reply-hashes.csv` every count, median and ratio the post gives, next to what the post says. |
| `ceval20.py` | Sends the same C-Eval requests to your own server, then compares or hashes the replies. |

Both scripts are standard-library Python 3. `python3 check_claims.py` runs offline in a second; its output matches the post
on all 23 comparisons, 11 medians and 2 speed ratios.

## What to set (as of Strata 0.2.34)

| Build | For byte-identical answers across restarts |
|---|---|
| Hybrid (NVFP4 experts) | `--deterministic` and `STRATA_PREFILL_CPU_SHARE=0` |
| Ultra, Compact (.strata) | `--deterministic --pcie-frac 0`, `STRATA_PREFILL_CPU_SHARE=0` and `STRATA_PREFILL_GROUP_GATHER=0` |

With the launcher: `strata launch --deterministic --set STRATA_PREFILL_CPU_SHARE=0` (and, for .strata tiers, the other
two), or put the variables in the run config's `env`. One request at a time; parallel chats can still differ.

## How the runs were made

- **Machine.** RTX 5060 Ti 16 GB, i7-14700KF, 64 GB DDR5, Linux. Strata 0.2.33 (Control and engine 0.1.83), the engine
  0.1.84 that the updater installed on December 18, and for two runs engine 0.1.79 with Control 0.1.80.
- **Launch.** The launcher's Ultra run config (256K context, int8 K/V) with our tuned MTP:
  `--mtp <ultra>/mtp/rt-dv --mtp-q4 head --spec 4 --spec-min-p 0.7`, where `rt-dv` is the MTP folder made by Strata's
  `tools/qwen4_mtp_strata_rt.py` plus Strata's own `data/draft_vocab.bin`. The hybrid's config is
  `../launch/nvfp4-256k.redacted.json`. Each run changes only what the table below says. Every start had a fresh
  conversation-spill folder, so no request reused another's cache except turns 2 and 3 of a three-turn chat.
- **Requests.** One at a time, non-streaming, temperature 0, thinking off. C-Eval: up to 1,024 tokens. Long prompts and
  chats: up to 200 tokens.
- **C-Eval.** 20 or 40 questions of the val split, picked by the rule in `ceval20.py` (the 20 are the first half of the
  40). "Reverse" is the same 20 in reverse order.
- **Long prompts and chats (windows s1 and dv).** 6 single-turn prompts of 5,330–10,630 tokens and 3 three-turn chats
  about a document, cut from LongBench v2 documents (English) and from our own unpublished notes (Chinese). Only their
  hashes are here.
- **Logs.** `../logs/start-lines.txt` has each run's full start line, its environment and the log lines that show its
  mode and slots. Run `e4/b_ua` there is `u_det_e4_b_ua` in the CSV: the label ends with the run's name.

## Runs

A window is one batch of starts, made while the machine's own server was paused. Times are the machine's local time. Slots are the expert-cache slots the engine reported. "share" is
`STRATA_PREFILL_CPU_SHARE`; "GG=0" is `STRATA_PREFILL_GROUP_GATHER=0`.

| Window, date | Run | Engine | Build | Settings (besides the run config) | Slots | Requests |
|---|---|---|---|---|---|---|
| m, Dec 16 | `rec_a` | 0.1.83 | Ultra | `--deterministic`, share 0 | 2,482 | C-Eval 20 |
| m2, Dec 16 | `r79_a`, `r79_b` | 0.1.79 | Ultra | `--deterministic`, share 0, `--expert-cache 2200` | 2,276 | C-Eval 20 |
| e4, Dec 16 | `b_ua`, `b_ub` | 0.1.83 | Ultra | `--deterministic`, share `auto` (setup's) | 2,476 | C-Eval 40 |
| | `b_fa`, `b_fb` | 0.1.83 | Ultra | the same, `--expert-cache 2200` | 2,276 | C-Eval 40 |
| | `b_na`, `b_nb` | 0.1.83 | hybrid | `--deterministic`, share `auto` | 4,295 | C-Eval 40 |
| | `b_np`, `b_nq` | 0.1.83 | hybrid | the same, `--expert-cache 4000` / `4001` | 4,000 / 4,001 | C-Eval 40 |
| x2, Dec 16 | `p_fa`, `p_fb` | 0.1.83 | Ultra | `--deterministic`, share 0, `--expert-cache 2200` | 2,276 | C-Eval 40 |
| | `p_na`, `p_nb` | 0.1.83 | hybrid | `--deterministic`, share 0 | 4,250 / 4,249 | C-Eval 40 |
| | `p_np`, `p_nq` | 0.1.83 | hybrid | the same, `--expert-cache 4000` / `4001` | 4,000 / 4,001 | C-Eval 40 |
| | `p_za`, `p_zb` | 0.1.83 | Ultra | as `p_fa`, plus `--adapt-every 0` (frozen cache; not used in the post) | 2,276 | C-Eval 40 |
| f7, Dec 16 | `f_a` | 0.1.83 | Ultra | `--deterministic`, share 0, GG=0, `--expert-cache 2200` | 2,276 | C-Eval 20 |
| | `f_b` | 0.1.83 | Ultra | the same with automatic slots | 2,479 | C-Eval 20 |
| | `f_c` | 0.1.83 | Ultra | as `f_a` | 2,276 | C-Eval 20, reverse |
| | `f_d` | 0.1.83 | Ultra | as `f_a` without GG=0 | 2,276 | C-Eval 20, reverse |
| p3, Dec 17 | `p3a`, `p3b` | 0.1.83 | hybrid | default mode (no `--deterministic`), share 0 | 4,293 | C-Eval 20 |
| s1, Dec 17 | `A1`, `A3` | 0.1.83 | Ultra | `--deterministic`, share 0, GG=0 | 2,467 / 2,468 | 35 |
| | `A2` | 0.1.83 | Ultra | the same | 2,468 | 35, reverse |
| | `B1`, `B3` | 0.1.83 | Ultra | the same, `--expert-cache 2200` | 2,276 | 35 |
| | `B2` | 0.1.83 | Ultra | the same, `--expert-cache 2200` | 2,276 | 35, reverse |
| dt, Dec 18 | `e83`, `e84` | 0.1.83, 0.1.84 | Ultra | `--deterministic`, share 0, `--expert-cache 2200` | 2,276 | C-Eval 20 |
| | `e83p0`, `e84p0`, `e84p0b` | 0.1.83, 0.1.84 ×2 | Ultra | the same, plus `--pcie-frac 0` | 2,276 | C-Eval 20 |
| | `e83t0` | 0.1.83 | Ultra | as `e83`, plus `STRATA_Q4S_PCIE_TIER=0` (no page-locked tier) | 2,276 | C-Eval 20 |
| dv, Dec 18 | `vA` | 0.1.84 | Ultra | `--deterministic --pcie-frac 0`, share 0, GG=0 | 2,458 | 35 |
| | `vR` | 0.1.84 | Ultra | the same | 2,458 | 35, reverse |
| | `vB` | 0.1.84 | Ultra | the same, `--expert-cache 2200` | 2,276 | 35 |
| | `vF` | 0.1.84 | Ultra | as `vA` without `--pcie-frac 0` | 2,459 | 35 |
| rp, Dec 18 | `rp_rep`, `rp_rep2` | 0.1.84 | Ultra | `STRATA_REPEATABLE=1`, share `auto` (setup's), `--expert-cache 2200` | 2,276 | C-Eval 20 |
| | `rp_repdet` | 0.1.84 | Ultra | the same, plus `--deterministic` | 2,276 | C-Eval 20 |
| | `rp_det` | 0.1.84 | Ultra | `--deterministic`, share 0, `--expert-cache 2200` | 2,276 | C-Eval 20 |
| | `rp_rep0`, `rp_rep0b` | 0.1.84 | Ultra | `STRATA_REPEATABLE=1`, share 0, `--expert-cache 2200` | 2,276 | C-Eval 20 |
| | `rp_repdet0` | 0.1.84 | Ultra | the same, plus `--deterministic` | 2,276 | C-Eval 20 |
| s4c, Dec 19 | `s4c_plain` | 0.1.84 | Ultra | `--deterministic --pcie-frac 0`, share 0, `--expert-cache 2200`; no MTP, `--spec 2` | 2,276 | C-Eval 20 |
| | `s4c_ctl` | 0.1.84 | Ultra | the same with `--mtp <ultra>/mtp/rt --spec 3 --spec-long-ctx 3072` | 2,276 | C-Eval 20 |
| s4d, Dec 19 | `s4d_plain`, `s4d_ctl` | 0.1.84 | Ultra | as `s4c_plain` and `s4c_ctl`, plus GG=0 | 2,276 | C-Eval 20 |

In `s4c_ctl` and `s4d_ctl`, `rt` is the same MTP folder as `rt-dv` without `draft_vocab.bin`, so those arms draft over
the full vocabulary. The Control copies that file into its MTP folder when it starts a model, so a start from the Control
would have it.

## Columns of `reply-hashes.csv`

| Column | Meaning |
|---|---|
| `window`, `label` | The window and the run (see above) |
| `set`, `item` | `ceval` with `subject/id`; `long` with a prompt name; `multi` with `chat/turn` (`c1/t0` is chat 1, turn 1) |
| `k` | Position in that run's order, where the runner recorded it. Match rows on `set` and `item`, not on `k`. |
| `request_sha16` | First 16 hex digits of sha256 over the request's messages (see `request_hash` in `ceval20.py`) |
| `reply_sha256_16` | First 16 hex digits of sha256 over the reply text (UTF-8) |
| `reply_chars`, `completion_tokens` | Length of the reply |
| `decode_tok_s` | The engine's decode speed for that reply (`timings.predicted_per_second`), rounded to 0.1 |
| `decode_ms` | The engine's decode time for that reply (`timings.predicted_ms`). `check_claims.py` takes the speed as `completion_tokens / decode_ms`: a median of 20 speeds rounded to 0.1 can fall exactly between two tenths. |
| `finish`, `pred` | Finish reason; for C-Eval the answer letter parsed from the reply (C-Eval's answer key is not included) |

## Checking it on your machine

1. Get the C-Eval val split: every subject config of `ceval/ceval-exam` on Hugging Face (52 subjects, 1,346 rows), one
   JSON object per line, each with the subject's name added as `_config`. One way, with the `datasets` package
   (we fetched ours through the Hugging Face rows API, so this snippet is untested):

   ```python
   import json
   from datasets import get_dataset_config_names, load_dataset
   with open("val.jsonl", "w", encoding="utf-8") as f:
       for c in get_dataset_config_names("ceval/ceval-exam"):
           for r in load_dataset("ceval/ceval-exam", c, split="val"):
               f.write(json.dumps({**r, "_config": c}, ensure_ascii=False) + "\n")
   ```

2. `python3 ceval20.py select --val val.jsonl` prints the 20 questions and their request hashes. They should equal the
   `request_sha16` column of any 20-question C-Eval run (`--n 40` for the 40-question runs, `--reverse` for the reverse
   order). Equal hashes mean byte-identical prompts.
3. Start your server with the recipe, then `STRATA_API_KEY=... python3 ceval20.py ask --val val.jsonl --label run1
   --out run1.jsonl`. Restart the server and do the same with `run2`.
4. `python3 ceval20.py compare run1.jsonl run2.jsonl` reports, per question, identical or the first differing character.
   `python3 ceval20.py hashes run1.jsonl` gives hashes in the CSV's format.

Compare your runs with each other. Your replies need not match ours: another card, driver or build can change the last
digits of the arithmetic, and so the text, while still repeating exactly on your machine.

## Not included

- The reply texts, and C-Eval's questions and answer key (C-Eval is CC BY-NC-SA 4.0; fetch it from its source).
- The long prompts and chats (see above), and the scripts that drove the windows, which pause and restore the
  machine's own server and depend on local tooling.
- The CLI runs behind section 5's slot bisection and the Compact table, and the hybrid's agent replays.
