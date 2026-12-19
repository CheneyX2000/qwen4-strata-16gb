"""pack_cmp.py OLD_PACK NEW_PACK -- compare two iq_pack outputs tensor by tensor (index v3 + dense.bin)."""
import json, sys

import numpy as np


def index(p):
    out, hdr = {}, []
    for line in open(p + "/index.txt"):
        if line.startswith("#"):
            hdr.append(line.strip())
            continue
        f = line.split()
        if len(f) >= 5:
            out[f[0]] = f[1:]
    return hdr, out


a, b = sys.argv[1], sys.argv[2]
ha, ia = index(a)
hb, ib = index(b)
print("headers old:", ha[1:], "\n        new:", hb[1:])
extra = sorted(set(ib) - set(ia))
missing = sorted(set(ia) - set(ib))
print(f"tensors old {len(ia)} new {len(ib)}; extra {len(extra)} (all input_scale: "
      f"{all(n.endswith('_exps.input_scale') for n in extra)}), missing {len(missing)}")
da = np.memmap(a + "/dense.bin", dtype=np.uint8, mode="r")
db = np.memmap(b + "/dense.bin", dtype=np.uint8, mode="r")
same = diff = meta_diff = 0
for n, fa in ia.items():
    fb = ib.get(n)
    if fb is None:
        continue
    # fields after the name: shard, kind/type, offset, nbytes, ... (offsets differ once tensors are added)
    oa, sa, ob, sb = int(fa[2]), int(fa[3]), int(fb[2]), int(fb[3])
    if fa[:2] != fb[:2] or sa != sb or fa[4:] != fb[4:] and [x for i, x in enumerate(fa[4:]) if i not in (0,)] != [x for i, x in enumerate(fb[4:]) if i not in (0,)]:
        meta_diff += 1
    if sa == sb and np.array_equal(da[oa:oa + sa], db[ob:ob + sb]):
        same += 1
    else:
        diff += 1
        if diff <= 5:
            print("  differs:", n, fa[:6], fb[:6])
print(f"common tensors with identical bytes in dense.bin: {same}; differing: {diff}; index fields differing besides offsets: {meta_diff}")
ex = extra[0] if extra else None
if ex:
    f = ib[ex]
    o, s = int(f[2]), int(f[3])
    print("example new tensor:", ex, f[:8], np.frombuffer(np.asarray(db[o:o + s]).tobytes(), dtype=np.float32)[:4])
for fn in ("compat-bf16.json", "conversions.json"):
    ja, jb = json.load(open(a + "/" + fn)), json.load(open(b + "/" + fn))
    if ja == jb:
        print(fn, "equal as JSON")
    else:
        if isinstance(ja, dict):
            keys = sorted(k for k in set(ja) | set(jb) if ja.get(k) != jb.get(k))
            print(fn, "differs in keys:", keys[:8], [(str(ja.get(k))[:90], str(jb.get(k))[:90]) for k in keys[:3]])
        else:
            print(fn, "differs (non-dict)")
