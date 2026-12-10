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
yy, xx = np.indices((96, 96))
r = np.hypot(yy - 48, xx - 48)
m7 = np.zeros((4, 96, 96), bool)
for radius in range(10, 41, 3):
    m7[:3] |= np.abs(r - radius) < 0.6
m7[:3, 2:5, 88:92] = True
m7[3, 40:44, 40:44] = True
for d in (5, 13):
    (work / f"d{d}").mkdir()
    np.save(work / f"d{d}" / "m7_L4.npy", m7.astype(np.uint8))
(work / "m7" / "0").mkdir(parents=True)
(work / "m7" / "0" / ".zarray").write_text(json.dumps({"shape": [64, 1536, 1536]}))
PY
python3 -I unroll/plan.py --m7-url "file://$work/m7/0" --out "$work/d5" >/dev/null
python3 -I unroll/plan.py --m7-url "file://$work/m7/0" --out "$work/d13" --depth 13 >/dev/null
python3 - "$work" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

work = Path(sys.argv[1])
m7 = np.load(work / "d5" / "m7_L4.npy") > 0
yy, xx = np.indices(m7.shape[1:])
r = np.hypot(yy - 48, xx - 48)
masks = {}
for d in (5, 13):
    mask = np.load(work / f"d{d}" / "papyrus_mask_L4.npy")
    packed = np.load(work / f"d{d}" / "papyrus_mask_L4.npz")
    np.testing.assert_array_equal(np.unpackbits(packed["mask"], axis=-1, count=int(packed["shape"][2])).astype(bool), mask)
    raw = np.fromfile(work / f"d{d}" / "papyrus_mask_L4.u8", np.uint8).reshape(mask.shape)
    np.testing.assert_array_equal(raw.astype(bool), mask)
    assert not mask[:, 2:5, 88:92].any() and not mask[3].any(), d
    masks[d] = mask
deep = m7[:3] & (r < 40.5 - 6)
assert masks[5][:3][deep].all()
assert not masks[13][:3][m7[:3] & (np.abs(r - 34) < 0.6)].any()
assert not masks[5][:3][m7[:3] & (np.abs(r - 40) < 0.6)].any()
assert masks[5].sum() > masks[13].sum()
units = json.loads((work / "d5" / "units_plan.json").read_text())
assert [u["name"] for u in units] == ["unit_z00000_00064"], units
u = units[0]
assert u["y0"] <= (48 - 34) * 16 and u["y1"] >= (48 + 34) * 16 and u["x0"] <= (48 - 34) * 16 and u["x1"] >= (48 + 34) * 16, u
PY
