#!/usr/bin/env bash
# Build the NVFP4 hybrid: Ultra's trunk + RadixArk's NVFP4 experts -> one GGUF (nvfp4_hybrid.py) -> Strata's engine
# pack (tools/iq_pack.py --experts-bin, which carries the per-expert NVFP4 scales). CPU work stays on the aux cores
# (22-27), away from a running engine's pool workers; every file is on the system SSD, away from the PLE table.
set -euo pipefail
C=$HOME/.local/share/strata/components/control/0.1.80
PY=$C/python/bin/python3
U=$HOME/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/ultra/Ultra.gguf
W=/var/tmp/strata-nvfp4
grep -q "^download done" ~/strata-lab/nvfp4_dl.log || { echo "download not finished"; exit 1; }
if grep -q "^BAD\|^FAILED" ~/strata-lab/nvfp4_dl.log; then echo "download has a bad file"; exit 1; fi
echo "convert start $(date +%T)"
cd ~/strata-lab
taskset -c 22-27 nice -n 10 "$PY" -I nvfp4_hybrid.py --ultra "$U" --src $W/src --out $W/q4-ultra-trunk-nvfp4.gguf --verify 4
echo "pack start $(date +%T)"
cd "$C"
taskset -c 22-27 nice -n 10 "$PY" -I tools/iq_pack.py --gguf $W/q4-ultra-trunk-nvfp4.gguf --out $W/pack --compat-bf16 --experts-bin
echo "build done $(date +%T)"
ls -la $W $W/pack
