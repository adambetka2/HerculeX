<div align="center">
  <img src="docs/images/herculex-hero.png" width="100%" alt="HerculeX" />
</div>

HerculeX is a modular framework for virtually unwrapping carbonized Herculaneum scrolls from X-ray CT and reading their ink. Trace, HerculeX core, selects the surface with `--mode wsm|m7` (default `wsm`).

- **m7** traces crests in published surface probabilities. Native m7 can also predict the surface from CT.
- **level** detects sheet nodes directly in CT and fits integer winding levels to their graph.

Both produce surface grids for the same normal-aligned sampler, ink readers and tiled viewer.

## Overview

Carbonized by the eruption of Mount Vesuvius in 79 AD, the Herculaneum scrolls cannot be unrolled. . The [Vesuvius Challenge](https://scrollprize.org) publishes their X-ray CT scans and awards prizes for reading them. HerculeX takes a scroll's open-data OME-Zarr scan through five stages:

| Stage              | Module                            | What it does                                                                                                       |
| ------------------ | --------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| 1. CT scan         | [`scans/`](scans/README.md)       | Choose the scan and fetch OME-Zarr CT bricks on demand by byte range.                                              |
| 2. Surface fit     | [Trace](unroll/README.md)         | `m7` traces overlapping slabs and stitches them into one strip. `level` fits winding levels to CT sheet nodes.     |
| 3. Surface volumes | [`sampling/`](sampling/README.md) | Sample 31 normal-offset layers along each `tifxyz` piece and select the recto (written face) from fiber direction. |
| 4. Ink maps        | [`ink/`](ink/README.md)           | Run Reader v3, Reader-PU, Studio, Jeff's Studio post-train, or a local checkpoint.                                 |
| 5. Scroll page     | [`viewer/`](viewer/README.md)     | Compose a lossless tile pyramid, open the WebGL2 viewer, and add the build to the start page.                      |

## Slab tracing and stitching

<p><img src="docs/images/unroll/hero.png" width="100%" alt="Trace on PHerc1545, from surfels and winding solves through stitching, layout, and a Reader-PU ink passage."></p>

Trace solves integer windings on overlapping slabs, reconciles them across seams and flattens the stitched pieces into `tifxyz` grids. The native layout aligns touching pieces on one strip. On PHerc1545 (`9.36 µm`), the published m7 run laid out **9,659 cm²** as a **7.75 m** strip (`40.0 cm²` largest piece, **5,681 cm²** largest joined area, `7,978 cm²` in joined groups ≥ 4 cm²), compared with **8,836 cm²** (`2.64 cm²` largest piece, **373 cm²** largest mosaic) from the earlier level implementation. See the [unroll guide](unroll/README.md) for every stage, CLI flag, and setting.

### 1. Trace each slab

<p><img src="docs/images/unroll/trace.png" width="100%" alt="Slabs of 768 z-slices overlap by 192; surfels sit on the crest of the surface prediction with normals turned away from the umbilicus; linked surfels form patches, cut at forks and bridged across small gaps; rays along the normals give +1 between windings and links give 0 within one; an exact min-cut runs in eight reweighted draws and patches merge when six agree. Right: one PHerc1545 slab at z 4720 coloured by its own windings, and its surfels and normals."></p>

1. **Slabs:** Divides the volume into independent slabs of 768 z-slices advancing by 576 z-slices (192-slice overlap), so slabs of one scroll can run in parallel across GPUs or machines.
2. **Crests to patches:** Extracts one surfel per 8-voxel cell along the surface-prediction crest with its normal oriented away from the umbilicus, links neighboring surfels into single-sheet patches, cuts links where predictions fork, and bridges small gaps.
3. **Winding solve:** Normal rays vote `+1` to the next winding outward while in-sheet links vote `0`. An exact parametric min-cut solves every patch's integer winding across **8 reweighted draws**, merging two patches only when **≥ 6 of 8 draws agree**, followed by two same-winding consolidation passes at 40 and 84 voxels.

A PHerc1545 slab holds 15–18 million surfels and traces in **64 s** on an RTX 5090 (after a 155 s S3 fetch), or ~15 minutes on an M1 Pro CPU.

### 2. Stitch one scroll

<p><img src="docs/images/unroll/stitch.png" width="100%" alt="A vertical cut through PHerc1545 from the umbilicus out, z 2704 to 6160. Before stitching each slab is one colour, because each numbered its own windings; after stitching the windings rise smoothly outward across the seams. Between them: seam votes, one winding shift per slab component, a global winding with a spiral angle, and 32,737 flattened pieces."></p>

Because each slab numbers its own windings independently (left), stitching reconciles them into a single continuous global winding across seams (right):

1. **Seam votes:** Across every 192-slice overlap, surfels within 4.5 voxels vote on the integer winding offset between adjacent slabs (`97,102` matched pairs on PHerc1545).
2. **Winding shift:** Solves one global integer shift per slab component from the seam votes and refines it by L1 optimization against radial neighbors along the normals.
3. **Global winding:** Assigns every surfel a global winding number and spiral angle (azimuth around the umbilicus plus `2π` per winding).
4. **Pieces (`tifxyz` segments):** Joins surfels within `1 rad` of spiral angle into pieces, cuts at the midpoint of each overlap, and flattens them isometrically. PHerc1545 yields `32,737` pieces; weighted by area, **96.7%** of neighboring grid steps lie within 10% of their true 3D length.

### 3. Lay out one strip

<p><img src="docs/images/unroll/layout.png" width="100%" alt="The surface of the published PHerc1545 page, a 7.75 m strip in four rows, with the four layout steps: arc length, winding consensus, joints and packing."></p>

1. **Arc length:** Maps each piece's spiral angle to physical position along the strip by integrating step lengths in `0.05 rad` bins.
2. **Winding consensus:** Shifts any piece sitting `≥ 2.5` windings away from surrounding papyrus by integer windings (two rounds moved `2,549` and then `526` pieces on PHerc1545).
3. **Joints:** Joins same-winding piece edges that come within 48 voxels at `≥ 10` contacts (`17,548` joints on PHerc1545) and aligns them in one global least-squares solve (`p90` residual **1.05 mm**).
4. **Packing:** Packs joined groups largest-first (allowing up to 60 mm slide) into four rows (`7,978 cm²` in 53 groups ≥ 4 cm²). On PHerc1545, 16.9% of the strip is covered more than once, mostly where folds cross the same spiral angle twice or residual winding errors remain.

The figures are drawn from the PHerc1545 run by [`docs/source/unroll/render.sh`](docs/source/unroll/render.sh).

## Trace level mode

| Step           | Method                                                                                                                                                                                                                                     |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Sheet nodes    | In each 8-voxel cell, the structure tensor gives the sheet's orientation, and each peak of the CT profile along the normal becomes a node.                                                                                                 |
| Sheet graph    | Nodes join along a sheet where their normals agree, and a ray along each normal meets the next winding outward. One minimum cut turns every normal out of the scroll.                                                                      |
| Winding levels | Every patch of nodes gets an integer winding number of the spiral, solved exactly (below) and repeated with reweighted votes; pieces keep only the edges that every solve keeps.                                                           |
| Pieces         | Each piece is laid flat along its own sheet and written as a [tifxyz](https://github.com/ScrollPrize/villa) segment grid whose neighbors lie one grid step apart in 3D.                                                                    |
| Layout         | Pieces join across unit seams, and one more exact solve over the scan places each piece by its winding and its angle along the roll.                                                                                                       |
| Ink            | The fiber direction of the outer layer identifies the recto (written face), and [Reader v3](https://huggingface.co/domenicor046/reader-v3) (default) or Reader-PU reads a 17-layer surface-volume window from it (Studio reads 16 layers). |

The winding levels $f$ minimize a weighted L1 norm over the evidence between patches,

$$
\min_{f \in \mathbb{Z}^{P}} \sum_{(a,b,k)} w_{ab}\,\left|f_b - f_a - k\right|
$$

where $k = 0$ for a sheet edge and $k$ is the number of sheets a ray crosses. The linear program of this objective is the dual of a minimum-cost flow and has integral optima, so a network simplex solver finds the exact optimum and certifies it.

The [atlas](docs/atlas.md) maps the challenge's tools, checkpoints and data releases from CT to readable papyrus, and
what to measure at each step.

## Earlier level-mode results

These level-mode scrolls were unwrapped by HerculeX 1.0 and read end to end, one after another, on one M1 Pro MacBook Pro
(10 cores, 16 GB of memory). None has published meshes. I haven't had a chance to update these numbers with level unrolls for HerculeX 1.6.

| Scroll     | Voxel size (µm) | Laid out (cm²) | In mosaics of 4 cm² or more (cm²) | CT to laid-out sheet (h) | Ink maps (h) |
| ---------- | --------------: | -------------: | --------------------------------: | -----------------------: | -----------: |
| PHerc0125  |            9.36 |          9,801 |                             6,631 |                     1.3¹ |          4.7 |
| PHerc0175B |            8.64 |         10,824 |                             5,359 |                      4.7 |          4.8 |
| PHerc0191  |            9.36 |         11,775 |                             6,450 |                     1.7¹ |          5.0 |
| PHerc0358  |            9.36 |          8,507 |                             4,991 |                      2.0 |          2.6 |
| PHerc0813  |            9.36 |          8,849 |                             4,665 |                      2.4 |          3.3 |
| PHerc0826  |            9.36 |          5,720 |                             3,323 |                      1.7 |          1.6 |
| PHerc0846B |            9.36 |          6,064 |                             3,521 |                      2.0 |          2.4 |
| PHerc1203  |            9.36 |          7,750 |                             4,490 |                      2.1 |          2.5 |
| **Total**  |                 |     **69,290** |                        **39,428** |                          |              |

¹ Sheet detection for these scrolls ran separately and isn't included. Ink map times include downloading the CT.

On scrolls without published meshes, nothing yet measures whether each piece lies on the right wrap, and a large mosaic can join two wraps across a unit seam.

## Get started

Trace selects the hardware lane at build time. Both lanes use the same graph, surface and viewer formats.

| Lane          | Surface processing                                                                           | Requirements                                                                   |
| ------------- | -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| Apple silicon | Metal crests and stitching, MPSGraph m7, Metal level detection, Core ML ink                  | Xcode Command Line Tools, Python with NumPy, SciPy and Pillow.                 |
| NVIDIA CUDA   | Tiled crest and graph extraction, resident winding draws, GPU flattening, cuDNN m7, CUDA ink | GCC, NVIDIA driver, CUDA and cuDNN development files, NumPy, SciPy and Pillow. |

```sh
git clone https://github.com/adambetka2/HerculeX.git
cd HerculeX
./run.sh setup
./run.sh unwrap --queue --curl SIGN SCROLL
./run.sh serve
```

The catalog picks the scan when you pass a scroll name. Pass `SCROLL:SCAN` to choose another scan. Curl is `1` when radius grows with `atan2(y − cy, x − cx)`, or `-1` when it shrinks. Use `--umbilicus SOURCE` to select an installed centerline. Slab planning uses the published m7 mask at scan resolutions of 7.5–10.0 µm (`plan --m7 URL`), or CT directly in `--mode wsm` (`plan --ct-url URL`). Both require an umbilicus. [Curl and centerlines](unroll/winding/README.md#curl-and-umbilicus)

Run `./run.sh setup spots` before using the spot tools that need DuckDB.

Native setup checks the system libraries with `pkg-config` and installs missing
development packages through Homebrew on macOS or APT when run as root on Linux.
On Linux, install the CUDA toolkit and cuDNN before setup. Set `CUDA_HOME` if your
CUDA toolkit is outside `/usr/local/cuda`.

`./run.sh unwrap SCROLL:SCAN` runs the default WSM pipeline on Linux CUDA (`./run.sh weights fetch wsm`). Select `--mode m7` (or `--mode m7 --queue` on the Apple board) for m7 tracing. `--from read` resumes at ink inference. `--rotate180` turns a slab-based layout. A whole read can download several hundred gigabytes of CT. Set `HERCULEX_DATA` to place the data on another drive. [Stages and settings](unroll/README.md)

Start `./run.sh serve` and open <http://localhost:8765/sheets/index.html>.

## Use the viewer

<p><img src="docs/images/viewer/start-page.jpg" width="100%" alt="The updated start page listing scrolls by voxel size and prize eligibility"></p>

The start page lists scrolls by voxel size and prize eligibility (`FPL`, `GP`). Open a scroll, then a build, to view its whole unrolled sheet and zoom to one voxel per pixel.

<p><img src="docs/images/viewer/whole-scroll.jpg" width="100%" alt="PHerc1545 trace 1.5 whole scroll in the updated WebGL2 viewer"></p>

<p><img src="docs/images/viewer/color-picker.jpg" width="100%" alt="Zoomed-in papyrus fibers and ink with a custom ink colour chosen from the toolbar colour picker"></p>

Pick any custom ink colour from the swatch beside the tint button (right-click the swatch to restore the page's default) or switch to **Heat** mode to inspect ink strength across the papyrus.

<p><img src="docs/images/viewer/heat.jpg" width="100%" alt="Ink strength in color on zoomed-in letter forms"></p>

| Mode                                      | Description                                                                                                                                                             | Keys                                             |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| Ink tint (`Yellow` / `Purple` / `Colour`) | Ink above a threshold, over the scan, in the page's purple or yellow or a colour you pick from the swatch beside the button (right-click the swatch for the page's own) | `Y` toggles it; `,` and `.` change the threshold |
| Heat                                      | The strength of the ink in color, from weak (blue) to strong (red)                                                                                                      | `I`                                              |
| Layers                                    | The scan at the surface, the brightest voxels across the sheet, the ink                                                                                                 | `↑` and `↓`                                      |
| Places                                    | The largest continuous areas, largest first                                                                                                                             | `N` and `P`                                      |
| Label                                     | Trace letters, circle an interesting place, erase, undo                                                                                                                 | `G`, `C`, `X`, `Z`                               |
| View                                      | One voxel per pixel, mirror, turn, Greek alphabet reference, full screen (invert is a toolbar button)                                                                   | `0`, `H`, `U`, `K`, `F`                          |

To move, use `W`, `A`, `S` and `D` or drag. To zoom, use `E` and `R` or scroll. Press `?` to list every key.

<p><img src="docs/images/viewer/labeling.jpg" width="100%" alt="Labels drawn in the viewer"></p>

Click **Label** to trace letters (**Letters**, red) or circle an interesting place (**Spot**, green). The viewer saves each mark the moment you draw it, in millimeters on the unrolled sheet, to an append-only log in `data/library/marks/`, so marks stay tied to the same papyrus after you rebuild the layout.

## Work with your agent

A coding agent can run HerculeX while you read. [`AGENTS.md`](AGENTS.md) explains the project and commands.
Ask it to unwrap a scroll, then circle places in the viewer and ask it to rebuild and read them at every depth or manually correct the segmentation & ink.

## Repository layout

```text
scans/            the scan catalog of the open data and byte-range fetches of CT
unroll/           Trace modes, surface predictors, winding fits, stitching, strip layout and CT preview
sampling/         layer stacks along each piece's normals, and the written face
ink/              ink stage, Reader v3 / Reader-PU native readers, Studio PyTorch worker & native CUDA engine, and model registry
viewer/           tile pyramids, the viewer, the start page and the local server
spots/            circled spots to depth sweeps and verdicts
calibrate/        unwrapping scored against published meshes, scroll surveys, and text diagnostics
ml-experimental/  experimental ML models outside the default pipeline (logos/ geometry model)
ports/            native Apple silicon ports of external unwrapping tools (lasagna/, scrollfiesta/, spiral/, surface/)
records/          committed calibration measurements (surface/) and optional local centerlines (umbilici/)
runner/           shared lane support, job board and compiled kernels
storage/          data folders and binary formats
synthetic/        procedural 2D/3D CT scroll generators and fragment injection benchmarks
tests/            native unit, golden, and end-to-end checks (including synthetic scroll suites and fast-path checks)
```

Folders that end in `_apple` or `_cuda` hold the code of one lane. The `cuda` lane grew from the first Linux and CUDA
port of HerculeX, by Maksym Lytvynenko. So thank you Maksym for the idea!

## License

HerculeX is released under the [MIT License](LICENSE). `./run.sh setup` runs `./run.sh weights fetch`, which downloads Reader v3 by Domenico Russo (MIT) at a pinned revision; naming another model (`./run.sh weights fetch MODEL`) downloads on demand Reader-PU by Domenico Russo (MIT), Studio by Priyank Aranke (CC BY-NC 4.0), or `studio-jeff` by Jeff Chen (no weight license stated). `./run.sh setup spots` downloads DuckDB (MIT). External ports under `ports/` retain their upstream terms (see [`ports/scrollfiesta/THIRD_PARTY_LICENSES.md`](ports/scrollfiesta/THIRD_PARTY_LICENSES.md) for vendored research-only/non-commercial dependencies). The scan data belongs to the Vesuvius Challenge and is subject to its terms.

## Citation

```bibtex
@software{herculex2026,
  author = {Betka, Adam},
  title  = {HerculeX: virtual unwrapping of Herculaneum scrolls from X-ray CT},
  year   = {2026},
  url    = {https://github.com/adambetka2/HerculeX}
}
```

## Contact

Email adambetka2@gmail.com, or open a [GitHub issue](https://github.com/adambetka2/HerculeX/issues).
