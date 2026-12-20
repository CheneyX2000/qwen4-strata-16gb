# Data for the placement post

The files behind [placement.md](../placement.md), *Same prompt, different answer: how expert placement changes a MoE's
output on a 16 GB card, and the benchmark it broke* (December 2026). The agent runs used Strata 0.2.33 (engine 0.1.83,
December 19), the request sequence of section 5 engine 0.1.84 (December 20).

| File | What is in it | Sections |
|---|---|---|
| `../logs/agents-1219/results.jsonl` | In the main post's folder: the agent runs of section 1 (`agU`, `agN`, `agC`, passes F1, O and F2) and of the first three settings of section 4 (`agM1` to `agM3`, pass O), every request with its reply and timings | 1, 4 |
| `agents-ag4.jsonl` | 12 runs: the other four settings of section 4 (`agM4` to `agM7`), pass O at 1, 2 and 4 agents, in the same format | 4 |
| `decode-arms.jsonl` | 20 rows: the decode runs behind section 4's cost table, one per kind for `agM1`, `agM2`, `agM3` and `agM6` | 4 |
| `d9547-replays.jsonl` | 112 rows: the request sequence of section 5, 14 requests per start, eight starts | 5 |
| `engine-lines.txt` | For every agent run: the engine's start line, its lines on deterministic mode, the PCIe share and the expert cache, and its line for each request, with cache hits, PCIe reads and misses | 2, 4 |
| `check_claims_c.py` | Re-derives every number from these runs in the post; `check_claims_c.out` is its output | 1, 2, 4, 5 |

## Run it

```bash
python3 -I check_claims_c.py
```

It needs Python 3 and nothing else. Each check prints the value the data give and the value the post states, with
DIFF where they differ, and the last line says whether all agree (48 checks, all agreeing on these files).

## Labels

Agent runs (`label`): `agU` is Ultra, `agN` the hybrid (Ultra with RadixArk's NVFP4 routed experts) and `agC`
Compact-v3, in default mode with the launcher's Ultra 256K config otherwise, as in the main post's section 3.
`agM1` to `agM7` are the hybrid with `STRATA_PREFILL_CPU_SHARE=0`, one fresh start each:

- `agM1`: nothing else;
- `agM2`: also the suffix and lookup drafters off (`--suffix-draft 0 --lookup-max-t 0`);
- `agM3`: `agM2` with `--deterministic`;
- `agM4`: `--adapt-every 0`, so the expert cache stops changing;
- `agM5`: `--deterministic` with the drafters on;
- `agM6`: `--pcie-frac 1`;
- `agM7`: `--pcie-frac 0`.

`pass` F1 and F2 use new conversations (seed bases 1 and 2); pass O replays the same conversations in every run, as
the benchmark script's agent suite does. `case` is `k` and the number of agents. The format is that of
`bench/agents2.py`; `../logs/agents-1219/agents_table.py` describes it. In `decode-arms.jsonl`, `label` is the agent
run's label with `-dec`, `case` the kind, and the fields are those of `bench/hammer_bench.py`'s decode suite, without
the reply text.

Request sequence (`setting`), each a fresh start:

- `ultra-default`: the launcher's Ultra config (CPU share `auto`, no `--deterministic`);
- `ultra-det`: `--deterministic --pcie-frac 0` with a CPU share of 0;
- `ultra-recipe`: `ultra-det` with `STRATA_PREFILL_GROUP_GATHER=0`, two starts (`start` 1 and 2);
- `ultra-recipe-mtp-only`: `ultra-recipe` with `--suffix-draft 0 --lookup-max-t 0`;
- `ultra-recipe-no-drafting`: also without `--mtp`;
- `hybrid-det`: the hybrid with `--deterministic` and a CPU share of 0;
- `hybrid-det-mtp-only`: `hybrid-det` with `--suffix-draft 0 --lookup-max-t 0`.

Each start got the same 14 requests in one process, one at a time, at temperature 0. `i` is a request's place in the
sequence (0 to 13) and `case` its prompt: `P1` and `P2` the two coding prompts, `Q` the short different prompt, `T`
the thinking prompt and `L` the 3,732-token document. The other fields are the server's token counts (`prompt_tokens`,
`cached_tokens`, `completion_tokens`), `finish`, the draft tokens offered and accepted, and
`answer_sha1_16` and `reasoning_sha1_16`: the first 16 hex digits of the SHA-1 of the answer and of the reasoning, as
the run recorded them (null where there was no reasoning).

## Not included

- The text of section 5's prompts, document and answers: only the hashes are here.
- The engine logs of section 5's runs, and the engine lines of section 4's runs other than those in
  `engine-lines.txt`.
- The scripts that drove our runs, which pause and restore the machine's own server and depend on local tooling.
- Model weights, and Strata itself (see [REPRODUCE.md](../REPRODUCE.md)).

## License

As for the rest of the repository: the scripts are under the Apache License 2.0 ([LICENSE](../LICENSE)), and the data
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
