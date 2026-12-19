#!/usr/bin/env bash
# h6_build.sh - H6 (12-18): the NVFP4 hybrid with RadixArk's static input_scale, built beside production (nothing of
# production is written): GGUF copy + 120 .input_scale tensors (nvfp4_add_is.py, verified tensor by tensor), then
# Strata's tools/iq_pack.py with the same Control 0.1.80 tools and flags as the 12-14 build (~/strata-lab/nvfp4_build.sh).
# Low priority on the aux cores (22-27), idle IO class; output in /var/tmp/strata-nvfp4/is.
set -uo pipefail
H=~/strata-models/qwen4-35b-a3b-nvfp4-hybrid
SRC=/var/tmp/strata-nvfp4/src
IS=/var/tmp/strata-nvfp4/is
C0=~/.local/share/strata/components/control/0.1.80
PY3=~/.local/share/strata/components/control/0.1.83/python/bin/python3
BIN=~/strata-findings/bin
run() { taskset -c 22-27 ionice -c3 nice -n 10 "$@"; }
say() { echo "$(date '+%F %T') $*"; }
mkdir -p "$IS"
[ -e "$IS/q4-ultra-trunk-nvfp4.gguf" ] && { say "output exists, not overwriting"; exit 1; }
say "gguf start"
run "$PY3" -I "$BIN/nvfp4_add_is.py" --hybrid "$H/q4-ultra-trunk-nvfp4.gguf" --src "$SRC" --out "$IS/q4-ultra-trunk-nvfp4.gguf" || { say "gguf FAILED"; exit 1; }
say "verify start"
run "$PY3" -I "$BIN/nvfp4_add_is.py" --hybrid "$H/q4-ultra-trunk-nvfp4.gguf" --src "$SRC" --verify "$IS/q4-ultra-trunk-nvfp4.gguf" || { say "verify FAILED"; exit 1; }
say "pack start"
( cd "$C0" && run "$C0/python/bin/python3" -I tools/iq_pack.py --gguf "$IS/q4-ultra-trunk-nvfp4.gguf" --out "$IS/pack" --compat-bf16 --experts-bin ) || { say "pack FAILED"; exit 1; }
say "experts.bin sha256"
a=$(run sha256sum "$H/pack/experts.bin" | cut -c1-64); b=$(run sha256sum "$IS/pack/experts.bin" | cut -c1-64)
say "experts.bin production $a"; say "experts.bin new        $b"; [ "$a" = "$b" ] && say "experts.bin identical" || say "experts.bin DIFFERS"
for f in tokenizer compat-bf16.json conversions.json; do diff -rq "$H/pack/$f" "$IS/pack/$f" >/dev/null && say "$f identical" || say "$f differs"; done
say "build done"; ls -la "$IS" "$IS/pack"
