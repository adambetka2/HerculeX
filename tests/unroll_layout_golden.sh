#!/bin/sh
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 - "$work" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

work = Path(sys.argv[1])
pieces = work / "pieces"
rows = []
for i in range(5):
    uuid = f"piece-{i:04}"
    folder = pieces / uuid
    folder.mkdir(parents=True)
    r, c = np.indices((13, 12))
    x = 100 + 8 * (c + 12 * i)
    phi = (0.004 * x + (6 * np.pi if i == 3 else 0)).astype("float32")
    if i == 4:
        phi[:] = np.nan
    phi[3:5, 6] = np.nan
    for tag, data in (("phi", phi), ("x", x), ("y", np.full_like(x, 65)), ("z", 100 + r * 8)):
        image = data[::-1] if i == 1 else data[:, ::-1] if i == 2 else data
        Image.fromarray(image.astype("float32")).save(folder / (tag + ".tif"))
    rows.append(dict(uuid=uuid, piece=i, area_mm2=100 + i, bbox=[[int(x.min()), 65, 100], [int(x.max()), 65, 196]]))
(pieces / "record.json").write_text(json.dumps(dict(voxel_um=9.362, pieces=rows)))
(work / "axis.json").write_text("[[0,0,0],[300,0,0]]")
PY
for engine in native python; do
    UNROLL_WORK="$work" UNROLL_RUNS="$work" UNROLL_LAYOUT="$engine" ./run.sh unroll test scan layout --joint-overlap 1 --out "$work/$engine"
done
python3 - "$work" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

work = Path(sys.argv[1])
for name in ("layout_stats.json", "scroll_layout.json"):
    a, b = (json.loads((work / folder / name).read_text()) for folder in ("native", "python"))
    assert a == b, (name, a, b)
assert a["record"]["joints"] > 0 and a["record"]["pieces"] == 4
for name in ("overview.png", "multiplicity.png"):
    np.testing.assert_array_equal(*(np.asarray(Image.open(work / folder / name)) for folder in ("native", "python")))
with np.load(work / "python/arc_table.npz") as a, np.load(work / "native/arc_table.npz") as b:
    for key in a:
        np.testing.assert_allclose(a[key], b[key], rtol=1e-10)
PY
for turn in "" --rotate180; do
    python3 -I unroll/root.py --pieces "$work/pieces" --layout "$work/python/scroll_layout.json" --scroll test \
        --scan scan --axis "$work/axis.json" --curl 1 --shape 200,200,200 --root "$work/root$turn" ${turn:+"$turn"} >/dev/null
done
python3 - "$work" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Each piece must be drawn with the spiral angle growing to the right and z growing upward, whichever of its
# axes the layout found reversed (piece 1: rows, piece 2: columns); --rotate180 turns the whole sheet.
work = Path(sys.argv[1])
for turn, sign in (("", 1), ("--rotate180", -1)):
    placed = work / f"root{turn}/unwrapping/level/test/scan/sheet/layout.json"
    for p in json.loads(placed.read_text())["pieces"]:
        grid = {t: np.asarray(Image.open(work / "pieces" / f"piece-{p['piece']:04}" / f"{t}.tif")) for t in ("phi", "z")}
        rows, cols = np.indices(grid["z"].shape)
        rows = rows[::-1] if p["flip_rows"] else rows
        cols = cols[:, ::-1] if p["flip_cols"] else cols
        known = np.isfinite(grid["phi"])
        right = np.polyfit(cols[known], grid["phi"][known], 1)[0] * sign
        up = -np.polyfit(rows[known], grid["z"][known], 1)[0] * sign
        assert right > 0 and up > 0, (turn, p["piece"], p["flip_rows"], p["flip_cols"])
PY
