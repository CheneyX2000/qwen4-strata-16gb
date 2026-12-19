#!/usr/bin/env python3
"""nvfp4_hybrid.py - Ultra's trunk with RadixArk's NVFP4 experts, as one GGUF that Strata's tools/iq_pack.py packs.

    python3 -I nvfp4_hybrid.py --ultra <Ultra.gguf> --src <NVFP4 checkpoint dir> --out <hybrid.gguf>
    python3 -I nvfp4_hybrid.py --ultra <Ultra.gguf> --src <dir> --check-only        (the checks, no output)

Ultra.gguf (Strata's 40-block trunk view of the Ultra tier) is copied key for key and tensor for tensor - the BF16
trunk, routers, hyper-connections, PLE projections, tokenizer - except its 120 placeholder expert tensors. Those become
RadixArk's ModelOpt NVFP4 experts (RadixArk/Qwen4-35B-A3B-NVFP4), repacked into ggml's block_nvfp4 exactly as
llama.cpp's converter does it (conversion/base.py _nvfp4_pack, which Strata's tools/nvfp4_convert.py runs): nibbles
into split-half order, each E4M3 block scale into a UE4M3 byte by dropping its sign bit, 4 scales + 32 code bytes per
64 values. Each layer and projection also gets the F32 `.scale` tensor (weight_scale_2 per expert) that iq_pack puts
in the NVFP4 scale tail. So the expert format is the only difference from Ultra.

Checks, before anything is written:
  1. every E4M3 block-scale byte is finite and non-negative (else dropping the sign bit would change a value);
  2. sampled experts: ggml's NVFP4 dequantization of the repacked bytes x weight_scale_2 equals a direct ModelOpt
     dequantization (E2M1 code x E4M3 scale x weight_scale_2) bit for bit in float32;
  3. the two models share one trunk: RadixArk's routers equal Ultra's exactly (BF16 -> F32), and its BF16 shared
     experts are within 2% (relative L2) of Ultra's - Ultra's trunk view is not a raw copy of the release.
numpy only (no torch): the safetensors files are memory-mapped directly.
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
from gguf.quants import dequantize  # noqa: E402

T = gguf.GGMLQuantizationType
ROLES = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


class SafeTensors:
    """The tensors of the downloaded shards, memory-mapped; a shard that is not there simply has no tensors."""

    def __init__(self, src: pathlib.Path):
        wm = json.load(open(src / "model.safetensors.index.json"))["weight_map"]
        self.t = {}
        for fname in sorted(set(wm.values())):
            p = src / fname
            if not p.exists():
                continue
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            for k, v in hdr.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    self.t[k] = (mm, 8 + n + a, 8 + n + b, v["dtype"], tuple(v["shape"]))

    def has(self, name: str) -> bool:
        return name in self.t

    def raw(self, name: str) -> np.ndarray:
        mm, a, b, _, _ = self.t[name]
        return np.asarray(mm[a:b])

    def shape(self, name: str) -> tuple:
        return self.t[name][4]

    def dtype(self, name: str) -> str:
        return self.t[name][3]

    def scalar_f32(self, name: str) -> float:
        assert self.dtype(name) == "F32", (name, self.dtype(name))
        return float(np.frombuffer(self.raw(name).tobytes(), dtype=np.float32).reshape(-1)[0])


def e4m3_to_f32(b: np.ndarray) -> np.ndarray:
    """OCP FP8 E4M3 (bias 7, no infinities, 0x7F / 0xFF = NaN) to float32."""
    b = b.astype(np.int32)
    e = (b >> 3) & 0xF
    m = (b & 7).astype(np.float32)
    v = np.where(e == 0, m * np.float32(2.0 ** -9), (1 + m / 8) * np.exp2(e.astype(np.float32) - 7)).astype(np.float32)
    v = np.where((b & 0x7F) == 0x7F, np.float32(np.nan), v)
    return np.where(b & 0x80, -v, v).astype(np.float32)


def nvfp4_pack(w: np.ndarray, s: np.ndarray, out_f: int, in_f: int) -> np.ndarray:
    """ModelOpt NVFP4 (U8, two E2M1 codes a byte, low nibble first; one E4M3 scale per 16 values) -> block_nvfp4 rows."""
    nb = in_f // 16
    ns = nb // 4
    w = w.reshape(out_f, nb, 8)
    vals = np.stack([w & 0x0F, w >> 4], axis=-1).reshape(out_f, nb, 16)
    qs = (vals[:, :, :8] | (vals[:, :, 8:] << 4)).astype(np.uint8)
    d = (s.reshape(out_f, nb) & 0x7F).astype(np.uint8)
    return np.concatenate([d.reshape(out_f, ns, 4), qs.reshape(out_f, ns, 32)], axis=-1).reshape(out_f, ns * 36)


def modelopt_dequant(w: np.ndarray, s: np.ndarray, s2: float, out_f: int, in_f: int) -> np.ndarray:
    nb = in_f // 16
    w = w.reshape(out_f, nb, 8)
    codes = np.stack([w & 0x0F, w >> 4], axis=-1).reshape(out_f, nb, 16)
    v = E2M1[codes] * e4m3_to_f32(s.reshape(out_f, nb))[:, :, None]
    return (v.astype(np.float32) * np.float32(s2)).reshape(out_f, in_f)


def expert_name(layer: int, expert: int, role: str) -> str:
    return f"model.language_model.layers.{layer}.mlp.experts.{expert}.{ROLES[role]}"


def field_int(reader: GGUFReader, key: str) -> int:
    return int(reader.fields[key].contents())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ultra", required=True, help="Strata's Ultra.gguf (the trunk view)")
    ap.add_argument("--src", required=True, help="the RadixArk NVFP4 checkpoint folder")
    ap.add_argument("--out", help="the hybrid GGUF to write")
    ap.add_argument("--verify", type=int, default=6, help="experts per layer and projection checked bit for bit")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if not a.check_only and not a.out:
        ap.error("--out is needed unless --check-only")
    t0 = time.time()
    ultra = GGUFReader(a.ultra)
    st = SafeTensors(pathlib.Path(a.src))
    n_layer = field_int(ultra, "qwen4exp.block_count")
    n_exp = field_int(ultra, "qwen4exp.expert_count")
    U = {t.name: t for t in ultra.tensors}
    layers = [L for L in range(n_layer) if all(st.has(expert_name(L, E, r) + ".weight") for E in (0, n_exp - 1) for r in ROLES)]
    print(f"ultra: {len(ultra.tensors)} tensors, {n_layer} layers x {n_exp} experts; checkpoint has the experts of {len(layers)} layers")

    # 1. block-scale bytes
    bad = []
    for L in layers:
        for r in ROLES:
            for E in range(n_exp):
                sb = st.raw(expert_name(L, E, r) + ".weight_scale")
                if (sb & 0x80).any() or ((sb & 0x7F) == 0x7F).any():
                    bad.append((L, E, r))
    print(f"check 1: block scales with a sign bit or NaN: {len(bad)} {bad[:5]}")

    # 2. the repack, bit for bit, on sampled experts of every present layer
    rng = np.random.default_rng(0)
    n_checked = 0
    worst = 0.0
    for L in layers:
        for r in ROLES:
            for E in rng.choice(n_exp, min(a.verify, n_exp), replace=False) if a.verify else []:
                pre = expert_name(L, int(E), r)
                out_f, half = st.shape(pre + ".weight")
                in_f = 2 * half
                w, s, s2 = st.raw(pre + ".weight"), st.raw(pre + ".weight_scale"), st.scalar_f32(pre + ".weight_scale_2")
                got = dequantize(nvfp4_pack(w, s, out_f, in_f), T.NVFP4).astype(np.float32).reshape(out_f, in_f) * np.float32(s2)
                ref = modelopt_dequant(w, s, s2, out_f, in_f)
                if not np.array_equal(got, ref):
                    worst = max(worst, float(np.nanmax(np.abs(got - ref))))
                    print(f"check 2: MISMATCH {pre}: max abs diff {worst}")
                n_checked += 1
    print(f"check 2: repack equal bit for bit on {n_checked} experts{'' if worst == 0 else ' - NOT ALL'}")

    # 3. the shared trunk: the routers must be identical (same base model); Ultra's BF16 trunk view is not a raw copy
    #    of the release (shared experts differ at the BF16-rounding level), so those are compared for closeness only
    def bf16(raw: np.ndarray) -> np.ndarray:
        return (np.frombuffer(raw.tobytes(), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    same_router = n3 = 0
    rel_max = 0.0
    for L in layers:
        sh = f"model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight"
        ro = f"model.language_model.layers.{L}.mlp.gate.weight"
        if not (st.has(sh) and st.has(ro)):
            continue
        n3 += 1
        x = bf16(st.raw(sh))
        y = bf16(np.asarray(U[f"blk.{L}.ffn_gate_shexp.weight"].data).view(np.uint8))
        rel_max = max(rel_max, float(np.linalg.norm(x - y) / np.linalg.norm(x)))
        same_router += int(np.array_equal(bf16(st.raw(ro)), np.asarray(U[f"blk.{L}.ffn_gate_inp.weight"].data, dtype=np.float32).reshape(-1)))
    print(f"check 3: of {n3} layers, router identical in {same_router}; shared-expert gate within {100 * rel_max:.2f}% (relative L2)")
    ok = not bad and worst == 0 and n_checked > 0 and n3 > 0 and same_router == n3 and rel_max < 0.02
    print(f"checks {'passed' if ok else 'FAILED'} in {time.time() - t0:.0f} s")
    if a.check_only or not ok:
        return 0 if ok else 1
    if len(layers) != n_layer:
        print(f"not writing: the checkpoint has the experts of {len(layers)} of {n_layer} layers")
        return 1

    # 4. write: Ultra's keys and tensors, each placeholder expert tensor swapped for NVFP4 + its .scale
    w = GGUFWriter(a.out, arch=ultra.fields["general.architecture"].contents())
    for field in ultra.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        w.add_key_value(field.name, field.contents(), vt, sub_type=field.types[-1] if vt == GGUFValueType.ARRAY else None)
    if "general.alignment" in ultra.fields:
        w.data_alignment = field_int(ultra, "general.alignment")   # the copied key and the real offsets must agree
    plan = []
    for t in ultra.tensors:
        m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", t.name)
        if not m:
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
            plan.append(("copy", t))
            continue
        L, r = int(m.group(1)), m.group(2)
        out_f, half = st.shape(expert_name(L, 0, r) + ".weight")
        in_f = 2 * half
        nbytes = n_exp * out_f * (in_f // 64) * 36
        w.add_tensor_info(t.name, (n_exp, out_f, (in_f // 64) * 36), np.dtype(np.uint8), nbytes, T.NVFP4)
        w.add_tensor_info(t.name.replace(".weight", ".scale"), (n_exp,), np.dtype(np.float32), 4 * n_exp)
        plan.append(("nvfp4", (L, r, out_f, in_f)))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    done = 0
    for kind, item in plan:
        if kind == "copy":
            w.write_tensor_data(item.data, tensor_endianess=ultra.endianess)
            continue
        L, r, out_f, in_f = item
        buf = np.empty((n_exp, out_f, (in_f // 64) * 36), dtype=np.uint8)
        s2 = np.empty(n_exp, dtype=np.float32)
        for E in range(n_exp):
            pre = expert_name(L, E, r)
            buf[E] = nvfp4_pack(st.raw(pre + ".weight"), st.raw(pre + ".weight_scale"), out_f, in_f)
            s2[E] = st.scalar_f32(pre + ".weight_scale_2")
        if not (np.isfinite(s2).all() and (s2 > 0).all()):
            print(f"layer {L} {r}: a non-finite or non-positive weight_scale_2")
            return 1
        w.write_tensor_data(buf)
        w.write_tensor_data(s2)
        done += 1
        if done % 12 == 0:
            print(f"  {done}/{3 * n_layer} expert tensors written, {time.time() - t0:.0f} s", flush=True)
    w.close()
    print(f"wrote {a.out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
