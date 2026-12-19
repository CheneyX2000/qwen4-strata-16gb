#!/usr/bin/env python3
"""nvfp4_add_is.py -- H6 (12-18): the NVFP4 hybrid GGUF plus RadixArk's static activation scales, for the engine's
opt-in W4A4 prompt path (STRATA_PREFILL_NVFP4=w4a4, which needs <stem>.input_scale and otherwise "degrades to lossless
W4A8 prefill").

    python3 -I nvfp4_add_is.py --hybrid <q4-ultra-trunk-nvfp4.gguf> --src <RadixArk checkpoint dir> --out <new.gguf>
    python3 -I nvfp4_add_is.py --hybrid <same> --src <same> --verify <new.gguf>        (checks only)

Every key and tensor of the hybrid is copied unchanged.  After each blk.L.ffn_{gate,up,down}_exps.scale it adds
blk.L.ffn_{gate,up,down}_exps.input_scale: F32, one value per expert, from
model.language_model.layers.L.mlp.experts.E.{gate,up,down}_proj.input_scale -- the layout Strata's own
tools/nvfp4_local_pack.py writes ("input_scale -> .input_scale, as the converter writes them").
--verify re-reads both files: same keys, every original tensor byte-identical, the new tensors equal to the checkpoint.
numpy + Strata's bundled gguf-py only; the checkpoint is memory-mapped and only its tiny input_scale tensors are read.
"""
import argparse
import json
import pathlib
import re
import struct
import sys
import time

import numpy as np


def control_dir() -> pathlib.Path:
    base = pathlib.Path.home() / ".local/share/strata/components/control"
    return base / json.load(open(base / "active.json"))["folder"]


sys.path.insert(0, str(control_dir() / "third_party/strata-gguf-py"))
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402

ROLES = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
SCALE = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.scale")


def input_scales(src: pathlib.Path, n_layer: int, n_exp: int) -> dict:
    """{(layer, role): float32[n_exp]} from the checkpoint's shard headers."""
    wm = json.load(open(src / "model.safetensors.index.json"))["weight_map"]
    want = {}
    for L in range(n_layer):
        for r, proj in ROLES.items():
            for E in range(n_exp):
                want[f"model.language_model.layers.{L}.mlp.experts.{E}.{proj}.input_scale"] = (L, r, E)
    out = {(L, r): np.full(n_exp, np.nan, dtype=np.float32) for L in range(n_layer) for r in ROLES}
    by_file = {}
    for k in want:
        by_file.setdefault(wm[k], []).append(k)
    for fname, keys in by_file.items():
        p = src / fname
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        mm = np.memmap(p, dtype=np.uint8, mode="r")
        for k in keys:
            v = hdr[k]
            assert v["dtype"] == "F32" and tuple(v["shape"]) in ((), (1,)), (k, v["dtype"], v["shape"])
            a, b = v["data_offsets"]
            L, r, E = want[k]
            out[(L, r)][E] = np.frombuffer(np.asarray(mm[8 + n + a: 8 + n + b]).tobytes(), dtype=np.float32)[0]
    for key, arr in out.items():
        if not (np.isfinite(arr).all() and (arr > 0).all()):
            raise SystemExit(f"bad input_scale values for layer {key[0]} {key[1]}")
    return out


def same_bytes(a: np.ndarray, b: np.ndarray, chunk: int = 1 << 28) -> bool:
    a = a.reshape(-1).view(np.uint8)
    b = b.reshape(-1).view(np.uint8)
    if a.size != b.size:
        return False
    for i in range(0, a.size, chunk):
        if not np.array_equal(a[i:i + chunk], b[i:i + chunk]):
            return False
    return True


def verify(hybrid: str, new: str, scales: dict) -> int:
    t0 = time.time()
    ra, rb = GGUFReader(hybrid), GGUFReader(new)
    fa = {k: f for k, f in ra.fields.items() if not k.startswith("GGUF.")}
    fb = {k: f for k, f in rb.fields.items() if not k.startswith("GGUF.")}
    bad_keys = sorted(set(fa) ^ set(fb)) + [k for k in fa if k in fb and str(fa[k].contents()) != str(fb[k].contents())]
    ta = {t.name: t for t in ra.tensors}
    tb = {t.name: t for t in rb.tensors}
    extra = sorted(set(tb) - set(ta))
    missing = sorted(set(ta) - set(tb))
    diff = []
    for name, t in ta.items():
        u = tb.get(name)
        if u is None:
            continue
        if t.tensor_type != u.tensor_type or tuple(t.shape) != tuple(u.shape) or not same_bytes(np.asarray(t.data), np.asarray(u.data)):
            diff.append(name)
    is_bad = []
    for name in extra:
        m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.input_scale", name)
        if not m:
            is_bad.append(name)
            continue
        got = np.asarray(tb[name].data, dtype=np.float32).reshape(-1)
        if tb[name].tensor_type != gguf.GGMLQuantizationType.F32 or not np.array_equal(got, scales[(int(m.group(1)), m.group(2))]):
            is_bad.append(name)
    print(f"verify: keys differing {len(bad_keys)} {bad_keys[:4]}; tensors {len(ta)} -> {len(tb)} "
          f"(missing {len(missing)}, extra {len(extra)}, extra not a correct input_scale {len(is_bad)}); "
          f"original tensors not byte-identical {len(diff)} {diff[:4]}; {time.time() - t0:.0f} s")
    ok = not bad_keys and not missing and not diff and not is_bad and len(extra) == len(scales)
    print("verify", "passed" if ok else "FAILED")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out")
    ap.add_argument("--verify")
    a = ap.parse_args()
    t0 = time.time()
    rd = GGUFReader(a.hybrid)
    arch = rd.fields["general.architecture"].contents()
    n_layer = int(rd.fields[f"{arch}.block_count"].contents())
    n_exp = int(rd.fields[f"{arch}.expert_count"].contents())
    scales = input_scales(pathlib.Path(a.src), n_layer, n_exp)
    allv = np.concatenate(list(scales.values()))
    print(f"hybrid: {len(rd.tensors)} tensors, {n_layer} layers x {n_exp} experts; input_scale {allv.size} values, "
          f"min {allv.min():.4g} max {allv.max():.4g}")
    if a.verify:
        return verify(a.hybrid, a.verify, scales)
    if not a.out:
        ap.error("--out or --verify")
    if pathlib.Path(a.out).resolve() == pathlib.Path(a.hybrid).resolve():
        ap.error("--out must not be the hybrid itself")
    w = GGUFWriter(a.out, arch=arch)
    for field in rd.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        w.add_key_value(field.name, field.contents(), vt, sub_type=field.types[-1] if vt == GGUFValueType.ARRAY else None)
    if "general.alignment" in rd.fields:
        w.data_alignment = int(rd.fields["general.alignment"].contents())
    plan = []
    for t in rd.tensors:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        plan.append(("copy", t))
        m = SCALE.fullmatch(t.name)
        if m:
            arr = scales[(int(m.group(1)), m.group(2))]
            name = t.name.replace(".scale", ".input_scale")
            w.add_tensor_info(name, arr.shape, arr.dtype, arr.nbytes)
            plan.append(("new", arr))
    n_new = sum(1 for k, _ in plan if k == "new")
    if n_new != 3 * n_layer:
        raise SystemExit(f"found {n_new} .scale tensors, expected {3 * n_layer}")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for kind, item in plan:
        if kind == "copy":
            w.write_tensor_data(item.data, tensor_endianess=rd.endianess)
        else:
            w.write_tensor_data(item)
    w.close()
    print(f"wrote {a.out}: {len(rd.tensors)} + {n_new} tensors in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
