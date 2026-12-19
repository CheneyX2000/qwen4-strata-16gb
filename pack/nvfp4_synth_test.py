#!/usr/bin/env python3
"""nvfp4_synth_test.py - end-to-end test of nvfp4_hybrid.py's write path on a tiny synthetic model.

Builds tiny.gguf: every metadata key of the real Ultra.gguf with its type (block and expert counts set to 2 and 4),
Q4_K placeholder expert tensors like Ultra's, a BF16 shared expert, an F32 router, BF16 and Q8_0 tensors around them;
and a synthetic ModelOpt NVFP4 checkpoint in safetensors under RadixArk's tensor names. Runs nvfp4_hybrid.py on the
pair, then reads its output back and checks every key and value, the tensor order, names, types, shapes and data
offsets, the copied bytes, and each NVFP4 expert (ggml dequantization x .scale against a direct ModelOpt
dequantization of the synthetic source).

    python3 -I nvfp4_synth_test.py --ultra <Ultra.gguf> --hybrid <nvfp4_hybrid.py> --work <new empty dir>
"""
import argparse
import importlib.util
import json
import pathlib
import struct
import subprocess
import sys

import numpy as np

N_LAYER, N_EXP, HID, INTER = 2, 4, 128, 64


def load_hybrid(path: str):
    spec = importlib.util.spec_from_file_location("nvfp4_hybrid", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # puts Strata's gguf-py on sys.path, as the real run does
    return mod


def write_safetensors(path: pathlib.Path, tensors: dict) -> None:
    hdr, blobs, off = {}, [], 0
    for name, (dt, shape, b) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def to_bf16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ultra", required=True)
    ap.add_argument("--hybrid", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    H = load_hybrid(a.hybrid)
    gguf, T = H.gguf, H.T
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=False)
    srcdir = work / "src"
    srcdir.mkdir()
    tiny, out = work / "tiny.gguf", work / "hybrid.gguf"
    rng = np.random.default_rng(1)

    real = H.GGUFReader(a.ultra)
    arch = real.fields["general.architecture"].contents()
    w = H.GGUFWriter(str(tiny), arch=arch)
    for f in real.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        vt, val = f.types[0], f.contents()
        val = {f"{arch}.block_count": N_LAYER, f"{arch}.expert_count": N_EXP}.get(f.name, val)
        w.add_key_value(f.name, val, vt, sub_type=f.types[-1] if vt == H.GGUFValueType.ARRAY else None)
    if "general.alignment" in real.fields:
        w.data_alignment = int(real.fields["general.alignment"].contents())
    print(f"tiny: {len(real.fields)} keys copied from {a.ultra}, alignment {w.data_alignment}")

    src, ref = {}, {}
    w.add_tensor("token_embd.weight", to_bf16(rng.standard_normal((16, HID)) * 0.02), raw_dtype=T.BF16)
    for L in range(N_LAYER):
        for r in H.ROLES:
            w.add_tensor(f"blk.{L}.ffn_{r}_exps.weight", rng.integers(0, 256, (N_EXP, 1, 144), dtype=np.uint8), raw_dtype=T.Q4_K)
        sh = to_bf16(rng.standard_normal((INTER, HID)) * 0.02)
        ro16 = to_bf16(rng.standard_normal((N_EXP, HID)) * 0.02)
        w.add_tensor(f"blk.{L}.ffn_gate_shexp.weight", sh, raw_dtype=T.BF16)
        w.add_tensor(f"blk.{L}.ffn_gate_inp.weight", (ro16.astype(np.uint32) << 16).view(np.float32))
        src[f"model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight"] = ("BF16", sh.shape, sh.tobytes())
        src[f"model.language_model.layers.{L}.mlp.gate.weight"] = ("BF16", ro16.shape, ro16.tobytes())
        for E in range(N_EXP):
            for r in H.ROLES:
                out_f, in_f = (HID, INTER) if r == "down" else (INTER, HID)
                wq = rng.integers(0, 256, (out_f, in_f // 2), dtype=np.uint8)
                sc = rng.integers(0x08, 0x7F, (out_f, in_f // 16), dtype=np.uint8)   # finite, non-negative E4M3
                s2 = np.float32(rng.uniform(1e-4, 1e-2))
                pre = H.expert_name(L, E, r)
                src[pre + ".weight"] = ("U8", wq.shape, wq.tobytes())
                src[pre + ".weight_scale"] = ("F8_E4M3", sc.shape, sc.tobytes())
                src[pre + ".weight_scale_2"] = ("F32", (), np.array(s2, dtype=np.float32).tobytes())
                ref[(L, r, E)] = (H.modelopt_dequant(wq, sc, float(s2), out_f, in_f), s2)
    w.add_tensor("output.weight", rng.integers(0, 256, (8, 136), dtype=np.uint8), raw_dtype=T.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    shard = "model-00001-of-00001.safetensors"
    write_safetensors(srcdir / shard, src)
    json.dump({"metadata": {}, "weight_map": {k: shard for k in src}}, open(srcdir / "model.safetensors.index.json", "w"))

    run = subprocess.run([sys.executable, "-I", a.hybrid, "--ultra", str(tiny), "--src", str(srcdir), "--out", str(out),
                          "--verify", "2"], capture_output=True, text=True)
    print(run.stdout.rstrip())
    if run.returncode != 0:
        print(run.stderr.rstrip())
        print(f"FAIL: nvfp4_hybrid.py exited {run.returncode}")
        return 1

    t, h = H.GGUFReader(str(tiny)), H.GGUFReader(str(out))
    fails = []
    keys = lambda r: {f.name: (list(f.types), f.contents()) for f in r.fields.values() if not f.name.startswith("GGUF.")}
    kt, kh = keys(t), keys(h)
    if kt != kh:
        fails.append(f"keys differ: only in tiny {sorted(set(kt) - set(kh))[:5]}, only in hybrid {sorted(set(kh) - set(kt))[:5]}, "
                     f"changed {[k for k in kt if k in kh and kt[k] != kh[k]][:5]}")
    want = []
    for x in t.tensors:
        want.append(x.name)
        if x.name.endswith("_exps.weight"):
            want.append(x.name.replace(".weight", ".scale"))
    if [y.name for y in h.tensors] != want:
        fails.append("tensor order or names differ")
    align = int(h.fields["general.alignment"].contents()) if "general.alignment" in h.fields else 32
    misaligned = [y.name for y in h.tensors if y.data_offset % align]
    if misaligned:
        fails.append(f"tensor data not aligned to {align}: {misaligned[:5]}")
    hy = {y.name: y for y in h.tensors}
    n_nv = 0
    for x in t.tensors:
        y = hy.get(x.name)
        if y is None:
            continue
        name = x.name
        if not name.endswith("_exps.weight"):
            if y.tensor_type != x.tensor_type or list(y.shape) != list(x.shape) or bytes(np.asarray(y.data).tobytes()) != bytes(np.asarray(x.data).tobytes()):
                fails.append(f"copied tensor {name} differs")
            continue
        L, r = int(name.split(".")[1]), name.split("_")[1]
        out_f, in_f = (HID, INTER) if r == "down" else (INTER, HID)
        if y.tensor_type != T.NVFP4 or list(y.shape) != [in_f, out_f, N_EXP]:
            fails.append(f"{name}: type {y.tensor_type!r} shape {list(y.shape)}, want NVFP4 {[in_f, out_f, N_EXP]}")
            continue
        sc = np.asarray(hy[name.replace(".weight", ".scale")].data, dtype=np.float32).reshape(-1)
        data = np.asarray(y.data)
        for E in range(N_EXP):
            dq, s2 = ref[(L, r, E)]
            got = H.dequantize(data[E], T.NVFP4).astype(np.float32).reshape(out_f, in_f) * sc[E]
            if sc[E] != s2 or not np.array_equal(got, dq):
                fails.append(f"{name} expert {E}: NVFP4 data or scale differs")
            n_nv += 1
    print(f"read back: {len(kh)} keys, {len(h.tensors)} tensors, {n_nv} NVFP4 experts compared")
    print("PASS" if not fails else "FAIL:\n  " + "\n  ".join(fails))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
