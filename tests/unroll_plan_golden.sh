#!/bin/sh
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 - "$work" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

work = Path(sys.argv[1])
yy, xx = np.indices((128, 128))
r = np.hypot(yy - 64, xx - 64)
ct = np.zeros((4, 128, 128), np.uint8)
ct[:3, r <= 40.5] = 180
ct[:3, 2:5, 118:122] = 180
ct[3, 60:64, 60:64] = 180
m7_base = np.zeros((4, 128, 128), bool)
for radius in range(10, 41, 3):
    m7_base[:3] |= np.abs(r - radius) < 0.6
m7_base[:3, 2:5, 118:122] = True
m7_base[3, 60:64, 60:64] = True
ring = (r >= 46.0) & (r <= 56.0)
m7_closed = m7_base.copy()
m7_closed[:3] |= ring
m7_gapped = m7_base.copy()
m7_gapped[:3] |= ring & ~((yy > 64) & (np.abs(xx - 64) < 6))
for name in ("ct0", "ct5"):
    (work / name).mkdir()
    np.save(work / name / "ct_L4.npy", ct)
for name, arr in (("m7_closed_d13", m7_closed), ("m7_closed_d5", m7_closed), ("m7_gapped_d5", m7_gapped)):
    (work / name).mkdir()
    np.save(work / name / "m7_L4.npy", arr.astype(np.uint8) * 255)
(work / "vol" / "0").mkdir(parents=True)
(work / "vol" / "0" / ".zarray").write_text(json.dumps({"shape": [64, 2048, 2048]}))
PY
python3 -I unroll/plan.py --ct-url "file://$work/vol/0" --out "$work/ct0" >/dev/null
python3 -I unroll/plan.py --ct-url "file://$work/vol/0" --out "$work/ct5" --depth 5 >/dev/null
python3 -I unroll/plan.py --m7-url "file://$work/vol/0" --out "$work/m7_closed_d13" >/dev/null
python3 -I unroll/plan.py --m7-url "file://$work/vol/0" --out "$work/m7_closed_d5" --depth 5 >/dev/null
python3 -I unroll/plan.py --m7-url "file://$work/vol/0" --out "$work/m7_gapped_d5" --depth 5 >/dev/null
python3 - "$work" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

work = Path(sys.argv[1])
yy, xx = np.indices((128, 128))
r = np.hypot(yy - 64, xx - 64)
wraps = np.zeros((3, 128, 128), bool)
for radius in range(10, 41, 3):
    wraps |= np.abs(r - radius) < 0.6
ring = (r >= 46.0) & (r <= 56.0)
masks = {}
for name in ("ct0", "ct5", "m7_closed_d13", "m7_closed_d5", "m7_gapped_d5"):
    mask = np.load(work / name / "papyrus_mask_L4.npy")
    packed = np.load(work / name / "papyrus_mask_L4.npz")
    np.testing.assert_array_equal(np.unpackbits(packed["mask"], axis=-1, count=int(packed["shape"][2])).astype(bool), mask)
    raw = np.fromfile(work / name / "papyrus_mask_L4.u8", np.uint8).reshape(mask.shape)
    np.testing.assert_array_equal(raw.astype(bool), mask)
    assert not mask[:, 2:5, 118:122].any() and not mask[3].any(), name
    masks[name] = mask
assert masks["ct0"][:3][wraps].all()
assert not masks["ct0"][:3][:, ring].any()
assert masks["ct5"][:3][wraps & (r < 40.5 - 6)].all()
assert not masks["ct5"][:3][wraps & (np.abs(r - 40) < 0.6)].any()
assert not masks["m7_closed_d13"][:3][:, ring].any()
assert masks["m7_closed_d5"][:3][:, ring].any()
assert masks["m7_gapped_d5"][:3][wraps & (r < 40.5 - 6)].all()
assert not masks["m7_gapped_d5"][:3][wraps & (np.abs(r - 40) < 0.6)].any()
units = json.loads((work / "ct0" / "units_plan.json").read_text())
assert [u["name"] for u in units] == ["unit_z00000_00064"], units
u = units[0]
assert u["y0"] <= (64 - 40) * 16 and u["y1"] >= (64 + 40) * 16 and u["x0"] <= (64 - 40) * 16 and u["x1"] >= (64 + 40) * 16, u
PY
