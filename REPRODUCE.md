# Reproduction material

For the write-up in [README.md](README.md), *What limits Qwen4-35B-A3B on a 16 GB Blackwell card in Strata:
residency, bit width, and three settings for determinism* (December 2026). Everything here was measured on one machine: RTX 5060 Ti 16 GB,
i7-14700KF, 64 GB DDR5, Linux, Strata 0.2.31 and 0.2.33 and the engine of 0.2.34 (engines 0.1.79, 0.1.83 and
0.1.84).

| Folder | What is in it | Sections |
|---|---|---|
| `pack/` | `nvfp4_hybrid.py`, the repack with its three checks; `nvfp4_synth_test.py`, an end-to-end test on a tiny synthetic model; `nvfp4_add_is.py`, which adds RadixArk's 120 `input_scale` tensors; `nvfp4_build.sh` and `h6_build.sh`, the commands as we ran them; `pack_cmp.py`, which compares two packs; `BUILD-LOG.txt`, the output of both builds; `source-files.txt`, the RadixArk files used, with sha256 | 2 |
| `launch/` | The hybrid's launcher run config, with the API key and home folder taken out | 1, 2 |
| `bench/` | `hammer_bench.py`, the speed suites; `strata_bench.py`, whose first 6,000 characters are the code-edit prompt, so keep it unchanged; `agents2.py`, the agent test of sections 3 and 8, with new conversations in every run or the same ones replayed | 1, 3, 8 |
| `data/bench/` | The five speed runs behind section 3 and Figure 1, one JSON line per request | 3 |
| `figures/` | Figures 1 and 2 (SVG and PNG, light and dark), the CSVs behind them and behind section 3's tables, and `make_figures.py` | 3, 4 |
| `determinism/` | Reply hashes of 52 server starts, `check_claims.py`, which recomputes every determinism number of the post, and `ceval20.py`, a C-Eval client for your own runs. Its README lists the runs. | 5–7 |
| `logs/` | `start-lines.txt`, the start line and environment of every run; `EXCERPTS.md`, every engine line the post quotes, with its source; section 7's request lines and `s4b_table.py`, which recomputes its first table; `agents-1219/`, every request, reply and timing of the agent runs of sections 3 and 8, and `agents_table.py`, which recomputes their numbers | 2–8 |
| `quality/` | The data behind the companion post on quality, [quality.md](quality.md): per-item results, judge verdicts, the per-token table, `check_claims_b.py`, which recomputes that post's numbers, and its three figures. [Its README](quality/README.md) describes the files. | 9 |
| `placement/` | The data behind the post on expert placement, [placement.md](placement.md): the hybrid's agent runs with its missed experts in each place, the decode runs behind their cost, a request sequence in one process by answer hash, the engine's line for every request of the agent runs, and `check_claims_c.py`, which recomputes that post's numbers. [Its README](placement/README.md) describes the files. | 5, 8 |

The scripts need Python 3. Everything except the pack scripts uses only the standard library; those need numpy and an
installed Strata Control (its bundled gguf-py and `tools/iq_pack.py`).

## Build the hybrid

You need:

- Strata with the Qwen4-35B-A3B Ultra tier installed. The hybrid takes Ultra's trunk view (`Ultra.gguf`), and the run
  config keeps Ultra's expert profile, PLE table and MTP folder.
- From Hugging Face, RadixArk/Qwen4-35B-A3B-NVFP4 (Apache 2.0): the files in `pack/source-files.txt`, that is the
  config and index files, the tokenizer files and shards 6–11, which hold the routed experts. The large files have
  their sha256 there.
- Disk space for a GGUF and a pack of about 22 GiB each.

Steps:

1. Repack the experts into one GGUF and check them:

   ```bash
   python3 -I pack/nvfp4_hybrid.py --ultra <Ultra.gguf> --src <RadixArk folder> --out hybrid.gguf --verify 4
   ```

   It runs three checks before writing anything: no E4M3 block scale has a sign bit or is NaN; on 4 sampled experts
   per layer and projection (480 in all), the repacked bytes dequantize bit for bit like ModelOpt's own
   dequantization; the routers equal Ultra's in every layer, and the shared experts are within 2% of Ultra's.
   `--check-only` runs the checks alone. It imports `gguf`
   from the active Strata Control (`third_party/strata-gguf-py`). Our output is in `pack/BUILD-LOG.txt`.

2. Pack it for the engine, from the Control's folder (we used Control 0.1.80's tools):

   ```bash
   python3 -I tools/iq_pack.py --gguf hybrid.gguf --out pack --compat-bf16 --experts-bin
   ```

   Expect `experts.bin: 40 layers, 16.88 GiB`, every layer NVFP4 with 1,769,488-byte experts.

3. Optional, for the engine's W4A4 prompt path (section 2): add the `input_scale` tensors, check the new file, and pack
   it as in step 2.

   ```bash
   python3 -I pack/nvfp4_add_is.py --hybrid hybrid.gguf --src <RadixArk folder> --out hybrid-is.gguf
   python3 -I pack/nvfp4_add_is.py --hybrid hybrid.gguf --src <RadixArk folder> --verify hybrid-is.gguf
   ```

   Our two builds gave byte-identical `experts.bin` files.

`pack/nvfp4_synth_test.py --ultra <Ultra.gguf> --hybrid pack/nvfp4_hybrid.py --work <new empty folder>` tests the write
path end to end on a tiny synthetic model. `pack/pack_cmp.py OLD NEW` compares two packs tensor by tensor.
`nvfp4_build.sh` and `h6_build.sh` show the commands with our paths; their `taskset` and `nice` only kept the build
away from a running server.

## Run it

Copy the launcher's Ultra 256K run config and point `--pack`, `--native` and `--native-dense-gguf` at the new pack and
GGUF, as in `launch/nvfp4-256k.redacted.json`, which also has our MTP settings. Then start it with the launcher. For
section 3's other builds we changed the same three flags, and for Balanced-v3 and Compact-v3 also `--expert-profile`,
to that build's files. `logs/start-lines.txt` has the full start line of every run. For repeatable answers, see
`determinism/README.md`.

## Measure speed

```bash
STRATA_BASE=http://127.0.0.1:8080/v1 HAMMER_KEY=<your API key> python3 bench/hammer_bench.py --label mine --suites metrics,decode,prefill,agents,decode,metrics --reps 3 --warmup --out ./mine.jsonl
```

This is the command behind section 3, with a fresh engine start per configuration. It sends one unlogged short request
and one unlogged pass over the decode cases, then three runs of each decode kind, the prefill cases once, the agent
cases once, and three more decode runs. The post's decode figure for a kind is the median of its six runs. The prefill
cases are called 4K, 16K and 48K in the script, but its random words cost about 3.4 tokens each, so they are about
10K, 41K and 121K tokens; prefill speed is prompt tokens divided by the time to the first token. Without `STRATA_BASE`
and `HAMMER_KEY` the script reads our own client config. Give `--out` with a folder, as above.

Section 3's agent numbers come from `bench/agents2.py` instead (December 19). The agent suite above replays
the same conversations in every run, so a build whose greedy replies repeat within one server process continues them
and re-reads almost nothing (section 8 of the post). `agents2.py` runs the same suite with new conversations (`--mode F`) or as before
(`--mode O`), and logs every reply; it needs `STRATA_BASE` and `HAMMER_KEY`. After one warm-up
(`hammer_bench.py --suites metrics --warmup`), we ran three passes in one server process:

```bash
STRATA_BASE=http://127.0.0.1:8080/v1 HAMMER_KEY=<your API key> python3 bench/agents2.py --label mine --pass F1 --mode F --seed-base 1 --out ./agents.jsonl
STRATA_BASE=http://127.0.0.1:8080/v1 HAMMER_KEY=<your API key> python3 bench/agents2.py --label mine --pass O --mode O --out ./agents.jsonl
STRATA_BASE=http://127.0.0.1:8080/v1 HAMMER_KEY=<your API key> python3 bench/agents2.py --label mine --pass F2 --mode F --seed-base 2 --out ./agents.jsonl
```

Section 3's table is the mean of passes F1 and F2, and section 8 compares it with pass O.
`logs/agents-1219/agents_table.py` recomputes these numbers from our `results.jsonl`.

## Figures

`python3 figures/make_figures.py` rewrites the CSVs and the SVGs from `data/bench/` and from the sizes and counts named
in the script. To plot runs of your own, put their `--out` files in `data/bench/` and list them in `BUILDS` at the top
of the script; it reads the `suite`, `case`, `decode_tps`, `ttft`, `prompt_tokens` and `wall` fields of each line. The PNGs are the SVGs rendered at twice their size in a browser. The agent column of `figures/speed-tables.csv` comes from the replayed agent suite above (section 8), not from section 3's agent table.

## Not included

- Model weights. Build them as above.
- Strata itself, and its tools.
- For the companion post: the benchmarks' questions and answer keys, our replies (only keys that stand for them),
  the harness that ran and graded the benchmarks, and the judge's prompt (see `quality/README.md`).
- Section 5's CLI runs (slot bisection, the Compact table) and the hybrid's replays of recorded agent turns; section 8's
  measurements other than the shared system prompts; the power readings.
- For the post on placement: the text of its request sequence's prompts, document and answers (only hashes; see
  `placement/README.md`).
- The scripts that drove our runs, which pause and restore the machine's own server and depend on local tooling.
- C-Eval and the long prompts (see `determinism/README.md`).

## License

The scripts (`*.py`, `*.sh`) are under the Apache License 2.0 (`LICENSE`). Everything else here, the three write-ups, data,
logs, figures and notes, is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Not included, and under their
own terms: RadixArk's checkpoint (Apache 2.0), Strata and its tools, and the benchmarks' questions, answers and
documents, of which only item ids and hashes are here: C-Eval (CC BY-NC-SA 4.0), MGSM (CC BY-SA 4.0), LongBench v2
and the other benchmarks of the companion post.
