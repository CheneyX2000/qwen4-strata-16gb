# Log excerpts

Every engine line the post quotes, with the log it comes from and its line number. The logs are the engine's own
output for one start each (`<run>.englog`: from the start line to the stop). Home directories are shown as `~`;
nothing else is changed. `start-lines.txt` has the full start line of every run named here and in
`../determinism/README.md`.

| Run | Engine | Build | Date | What it was |
|---|---|---|---|---|
| `e4/a_u83` | 0.1.83 | Ultra | Dec 16 | speed suite, section 3 |
| `e4/a_n83` | 0.1.83 | hybrid | Dec 16 | speed suite, section 3 |
| `e4/b_fa` | 0.1.83 | Ultra | Dec 16 | `--deterministic` with setup's share `auto` |
| `e4/c_s11` | 0.1.83 | hybrid | Dec 16 | shared system prompts, section 8 |
| `g/p1sN`, `g/p1sB`, `g/p1sC` | 0.1.83 | hybrid, Balanced-v3, Compact-v3 | Dec 17 | speed suite against the tiers, section 3 |
| `g/e83`, `g/e83p0` | 0.1.83 | Ultra | Dec 18 | `--deterministic`, share 0; the second adds `--pcie-frac 0` |
| `g/rp_rep`, `g/rp_rep0` | 0.1.84 | Ultra | Dec 18 | `STRATA_REPEATABLE=1`; share `auto` from setup's config, then 0 |
| `g/s4b_p1`, `g/s4b_m1` | 0.1.84 | Ultra | Dec 19 | the Control's own start, plain and MTP, section 7 |

## Section 2: the hybrid without `input_scale`

`e4/a_n83.englog`, line 325:

```
strata: STRATA_PREFILL_NVFP4=w4a4 requested, but model lacks <stem>.input_scale; degrading to lossless W4A8 prefill.
```

## Section 3: expert slots

`e4/a_u83.englog`, line 284 (Ultra) and `e4/a_n83.englog`, line 286 (hybrid):

```
strata generate: expert cache 2483 slots, 7.13 GiB of VRAM; policy is
strata generate: expert cache 4306 slots, 7.10 GiB of VRAM; policy is
```

`g/p1sN.englog` line 285, `g/p1sB.englog` line 35, `g/p1sC.englog` line 35 (hybrid, Balanced-v3, Compact-v3):

```
strata generate: expert cache 4283 slots, 7.06 GiB of VRAM; policy is
strata generate: expert cache 4868 slots, 9.97 GiB of VRAM; policy is
strata generate: expert cache 8865 slots, 9.98 GiB of VRAM; policy is
```

The v3 tiers get about 10 GiB of cache because their trunk is smaller (3.59 GB against 5.24 GB).

## Section 4: the two cache lines, the prompt kernels and the page-locked tier

`e4/a_u83.englog`, lines 283-284:

```
strata generate: expert cache auto: 8.29 GiB free, 700 MiB reserved (+228 MiB for the draft head, +256 MiB for what is allocated after the cache) -> 3137 slots
strata generate: expert cache 2483 slots, 7.13 GiB of VRAM; policy is
```

`e4/a_u83.englog`, line 300 (Ultra) and `e4/a_n83.englog`, line 296 (hybrid):

```
strata: prompt kernels: every chunk runs 40 of 40 layers on the FP16 path.
strata: prompt kernels: chunks of 3072 tokens or more run 40 of 40 layers on the fused kernels; shorter chunks run 40 on the staged fused entry.
```

`e4/a_u83.englog`, lines 291-294 (the tier's "about 19 GiB of RAM"):

```
strata generate: Q4S page-locked tier: 7.13 GiB of VRAM-held experts handed back before it is sized
strata generate: Q4S page-locked tier: 35.07 GiB of RAM left beside it, 4.50 GiB of experts outside it
strata generate: Q4S page-locked tier: 8737 experts (7757 without a slot, then the coldest the prompt path borrows; 8737 asked), 18.77 GiB of RAM, 5.7 s; the decode window reads the misses over PCIe and the prompt path DMAs them (STRATA_Q4S_PCIE_TIER=0 turns it off)
strata generate: Q4S page-locked tier: the PCIe share stays automatic (STRATA_Q4S_TIER_PCIE=1 reads every tier-held miss over PCIe)
```

## Section 5: the deterministic-mode start line

`e4/b_fa.englog`, line 3 (share `auto` from setup's config), cut after the part the post quotes:

```
strata: deterministic mode ON (--deterministic / STRATA_DETERMINISTIC=1): every missed expert is computed on the GPU (--pcie-frac 1 unless you give one) and STRATA_PREFILL_CPU_SHARE=auto is kept, so the prompt may not repeat exactly and the window sizes follow a fixed cost table, not the round times (STRATA_SPEC_FIXED=1), so the same prompt and settings give the same answer on every run. ...
```

`g/e83.englog`, line 3 (share 0): the same line with `0`:

```
strata: deterministic mode ON (--deterministic / STRATA_DETERMINISTIC=1): every missed expert is computed on the GPU (--pcie-frac 1 unless you give one) and STRATA_PREFILL_CPU_SHARE=0 is kept, so the prompt may not repeat exactly and the window sizes follow a fixed cost table, not the round times (STRATA_SPEC_FIXED=1), so the same prompt and settings give the same answer on every run. ...
```

## Section 6: the warning for `--pcie-frac 0`, and `STRATA_REPEATABLE`'s start line

`g/e83p0.englog`, line 6:

```
strata: deterministic mode: --pcie-frac 0.00 is kept, so a missed expert may still run on the CPU and the answers may not repeat exactly
```

`g/rp_rep.englog`, line 3 (share `auto` kept from setup's config) and `g/rp_rep0.englog`, line 3 (share 0) are byte-identical:

```
strata: repeatable mode ON (STRATA_REPEATABLE=1): every expert that is not in the GPU cache runs on the CPU (--pcie-frac 0 unless you give one); set STRATA_SPEC_FIXED=1, STRATA_ADAPT_OVERLAP=0: the same answer for a single chat on the same card, whatever the RAM state; parallel chats can still differ, because batched arithmetic depends on how the chats overlap
```

## Section 7: the draft layer's memory and the slots

`g/s4b_m1.englog`, line 265 (the Control's MTP start):

```
strata mtp: draft layer loaded (Q4S .strata), 403 MiB of VRAM (experts 308, dense 65), files read in 0.24 s (1550 MiB/s)
```

`g/s4b_p1.englog` line 277 (plain) and `g/s4b_m1.englog` line 278 (MTP):

```
strata generate: expert cache 2770 slots, 7.84 GiB of VRAM; policy is
strata generate: expert cache 2597 slots, 7.41 GiB of VRAM; policy is
```

The draft head: `g/s4b_m1.englog` line 277 (the Control's MTP flags on an MTP folder without `draft_vocab.bin`, so
the head drafts over the full vocabulary) and `e4/a_u83.englog` line 283 (our tuned start, with the subset and
`--mtp-q4 head`):

```
strata generate: expert cache auto: 8.35 GiB free, 700 MiB reserved (+7 MiB for the draft head, +256 MiB for what is allocated after the cache) -> 3260 slots
strata generate: expert cache auto: 8.29 GiB free, 700 MiB reserved (+228 MiB for the draft head, +256 MiB for what is allocated after the cache) -> 3137 slots
```

Every decode and prompt number in the section's first table comes from the `strata serve: prompt ...` lines of the six
s4b logs (13 per start). All 78 are in `s4b-serve-lines.txt`, and `python3 s4b_table.py` recomputes the table from
them. For example `g/s4b_m1.englog`, lines 347 and 353:

```
strata serve: prompt 3732 tokens = 0 reused + 3732 read in 1805 ms (2067.5 tok/s), 392 generated in 4966 ms (78.9 tok/s), drafts accepted 188 of 239, 1 checkpoints
strata serve: prompt 18324 tokens = 0 reused + 18324 read in 7331 ms (2499.6 tok/s), 345 generated in 3984 ms (86.6 tok/s), drafts accepted 158 of 200, 1 checkpoints
```

## Section 8: shared system prompts

`e4/c_s11.englog`, lines 328-366: a 3.5K-token system prompt with three questions, a 9.8K one with three, then
the 3.5K one pinned with `strata_prefix` (the first request stores it, the next two reuse it), then a follow-up in
the same conversation:

```
strata serve: prompt 3541 tokens = 0 reused + 3541 read in 940 ms (3766.6 tok/s), 15 generated in 104 ms (143.8 tok/s), drafts accepted 10 of 12, 1 checkpoints
strata serve: prompt 3541 tokens = 0 reused + 3541 read in 954 ms (3710.5 tok/s), 4 generated in 35 ms (113.1 tok/s), drafts accepted 2 of 3, 1 checkpoints
strata serve: prompt 3542 tokens = 0 reused + 3542 read in 953 ms (3714.9 tok/s), 17 generated in 92 ms (185.4 tok/s), drafts accepted 12 of 12, 1 checkpoints
strata serve: prompt 9798 tokens = 0 reused + 9798 read in 2492 ms (3932.5 tok/s), 5 generated in 30 ms (167.8 tok/s), drafts accepted 3 of 3, 1 checkpoints
strata serve: prompt 9798 tokens = 0 reused + 9798 read in 2504 ms (3913.6 tok/s), 5 generated in 29 ms (172.4 tok/s), drafts accepted 3 of 3, 1 checkpoints
strata serve: prompt 9796 tokens = 0 reused + 9796 read in 2497 ms (3922.9 tok/s), 5 generated in 29 ms (174.4 tok/s), drafts accepted 3 of 3, 1 checkpoints
strata serve: prompt 3539 tokens = 0 reused + 3539 read in 1029 ms (3437.7 tok/s), 20 generated in 149 ms (133.9 tok/s), drafts accepted 11 of 18, 2 checkpoints
strata serve: prompt 3540 tokens = 3511 reused + 29 read in 96 ms (303.2 tok/s), 20 generated in 138 ms (144.5 tok/s), drafts accepted 13 of 24, 2 checkpoints
strata serve: prompt 3539 tokens = 3511 reused + 28 read in 93 ms (301.5 tok/s), 20 generated in 143 ms (140.3 tok/s), drafts accepted 10 of 10, 2 checkpoints
strata serve: prompt 3678 tokens = 3655 reused + 23 read in 87 ms (263.8 tok/s), 5 generated in 28 ms (177.1 tok/s), drafts accepted 3 of 3, 2 checkpoints
```

(Lines 332-362 also hold other log lines; only the request lines are shown.)
