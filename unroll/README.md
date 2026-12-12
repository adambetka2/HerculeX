# unroll

Trace 1.6 selects the surface with `./run.sh unwrap --mode wsm|m7`. `wsm` is the default.

| Mode | Surface | Layout |
| --- | --- | --- |
| `m7` | Published m7 probabilities or native m7 inference from CT | Stitched slab graphs, one papyrus strip |
| `wsm` | Windings Segmentation Model (dense winding heads + learned 49×49 mesh decoder) on Linux CUDA | Direct UV-stitched 5-voxel `tifxyz` pieces, one papyrus strip |

Both modes share the same Trace stages and output layout. Fetch WSM weights with `./run.sh weights fetch wsm`.

## Prerequisites

Run commands from the repository root after `./run.sh setup`.

| Requirement | Command or setup |
| --- | --- |
| Scan catalog entry | `./run.sh catalog SCROLL` |
| Hand-verified curl (`1` or `-1`) | `./run.sh curl SCROLL SCAN 1` (or `-1`) |
| Umbilicus centerline | Automatic if the open-data catalog includes one (e.g., `PHerc0125`, `PHerc0826`); otherwise place centerlines in `records/umbilici/vesuvius-center-lines/` or provide `sheet/axis.json` (see [winding](winding/README.md#curl-and-umbilicus)) |
| Surface prediction | Published `m7` Zarr for planning. Trace can read its probabilities or infer m7 from CT. |
| Slab scan voxel size | 7.5–10.0 µm (parameters are in voxels, tuned at 9.362 µm) |

Software: Python 3 with `numpy`, `scipy`, and `pillow` (`blosc` is optional when `libblosc` is installed via `./run.sh setup`); `json-c` and `libtiff` via `pkg-config`. On Linux CUDA, `nvcc` 12+ and an NVIDIA GPU of compute capability 7.5+. For remote Colab tracing, the signed-in `colab` CLI.

Typical PHerc1545 (9.362 µm) footprint: ~21 GB unit graphs, ~3 GB stitched pieces, ~19 GB ink faces, ~20 GB viewer tiles; peak RAM ~18 GB (`stitch`, `read`), ~21 GB (`layout`, or ~11 GB with tighter joints), ~3.5 GB (`preview`). On 16 GB Macs, run `stitch`, `layout`, and `read` one at a time via `--queue`.

## Quick start

```sh
./run.sh unwrap --queue --curl SIGN SCROLL
./run.sh serve
```

- Supply the verified curl sign, `1` or `-1`. Add `--umbilicus SOURCE` to select a specific installed centerline. Use `SCROLL:SCAN` to override the catalog scan choice.
- Watch the Apple queue with `./run.sh board status`. The page job prints the finished viewer URL.
- Omit `--queue` to run all stages (`plan → trace → stitch → layout → root → read → page`) in the foreground.
- Use `--from STAGE` (`plan|trace|stitch|layout|root|read|page`) to resume without overwriting earlier stages (for example, `./run.sh unwrap --queue --from read SCROLL:SCAN`).
- Add `--rotate180` to rotate the strip 180° when a scroll reads upside down.
- Run `./run.sh unroll SCROLL SCAN preview [--rotate180]` after `layout` to render the strip from the CT atlas before committing to a full ink read. Fetch atlases first with `./run.sh scans.transfer.fetch_atlas OUT`.
- After `page` finishes, run `./run.sh serve` and open `http://localhost:8765/sheets/index.html`.

## Pipeline stages

```text
m7 surface probabilities
  └─ plan    keep umbilicus, build L4 papyrus mask, plan 768-plane slabs (step 576, 192 overlap)
  └─ trace   extract 8-voxel surfels, cut forks, bridge gaps, solve turns (8 reweighted min-cuts)
  └─ stitch  match 192-slice seams, solve global windings + radial refine, cut & flatten tifxyz pieces
  └─ layout  map spiral angle to arc length, consensus-shift outliers, solve joints, pack strip
  └─ root    link pieces into 2,560-plane band units in a HerculeX outputs root
  └─ read    run ./run.sh ink with UNROLL_INK (fetches CT up to 60 GiB ahead)
  └─ page    keep per-model face links, compose tiles, publish viewer page and start-page card
```

Run a slab stage with `./run.sh unroll --mode m7 SCROLL SCAN STAGE [ARGS]`. The timing column describes the earlier PHerc1545 run on M1 Pro except where another machine is named.

| Stage | Action | Main outputs | Typical time (PHerc1545) |
| --- | --- | --- | --- |
| `plan [--m7 URL] [--ct-url URL]` | Keep umbilicus, build papyrus mask from CT (or m7 when no CT URL is present), write unit plan. | `WORK/{scan,axis,units_plan}.json`, `papyrus_mask_L4.*` | Minutes |
| `trace [UNIT...]` | Stream masked probabilities into Trace on CUDA or prefetch slabs for the file reader. Skips completed units. | `WORK[/sets/SET]/graphs/UNIT/surfels.bin`, `units/UNIT/record.json` | Historical m7 file path took ~15 min/unit on M1 Pro |
| `colab SESSION [UNIT...]` | Pack sources and trace published m7 units on a Colab runtime. | Remote graphs | 15–90 min/unit (Colab CPU High-RAM) |
| `colab-fetch SESSION` | Pull completed graphs from Colab. | `WORK/graphs/`, `units/`, `logs/` | Minutes |
| `stitch [--partial] [OPT...]` | Run `unroll-stitch` across planned units (requires complete set unless `--partial`). | `RUNS/pieces/piece-NNNN/`, `record.json` | 24 min (M1 Pro) |
| `layout [OPT...]` | Run native parallel strip placement. | `RUNS/layout/{scroll_layout,layout_stats}.json` | Full-scan native timing pending |
| `preview [--rotate180]` | Render strip from the CT atlas without running ink. | `RUNS/layout/preview.png`, `preview_overview.jpg` | 2 min |
| `root [--rotate180]` | Materialize HerculeX outputs root. | `RUNS/root/` | 2 min |
| `read [UNITS]` | Run `./run.sh ink` on all or named band units. | `RUNS/root/.../faces/`, `RUNS/bricks/` | 4.1 h (Reader v3) / 7.2 h (Reader-PU) |
| `page` | Compose tiles, publish viewer page, add start-page card. | `RUNS/root/website/`, `RUNS/faces/` | 5 min |
| `all` / `queue` | Run or queue all stages (`--from STAGE`, `--rotate180`). | `WORK` and `RUNS` | — |

`unroll-trace`, `unroll-stitch`, and `unroll-layout` rebuild when their sources change. `unroll-trace --field DIR` accepts external `surface.npy` predictions. GPU flattening, texture interpolation, and changes to inference precision or tile placement have quantitative comparison tests. [Apple and CUDA backends](GPU_PIPELINE.md)

## Settings

| Variable | Default | Effect |
| --- | --- | --- |
| `UNROLL_WORK` | `data/library/cache/unroll/SCROLL-SCAN` | Work directory (plan, masks, unit graphs, logs). |
| `UNROLL_RUNS` | `data/outputs/runs/unroll/SCROLL-SCAN` | Run directory (pieces, layout, HerculeX root, bricks, faces). |
| `UNROLL_INK` | `reader-v3` | Ink model for `read` and `page` (see `./run.sh models`). |
| `HERCULEX_BRICKS` | `RUNS/bricks` | Put temporary level-0 CT stores on a drive with room for the current and next bands. |
| `UNROLL_MODE` | `wsm` | Select `wsm` or `m7`. The command-line selector takes precedence. |
| `UNROLL_M7_SOURCE` | `published` | Select `ct` to run native m7. Its graphs and runs use the `m7-ct` suffix. |
| `UNROLL_TRACE_IO` | `auto` | CUDA accepts `stream` or `file` for published m7. Apple prefetches sparse slabs and reuses the previous slab's overlapping Zarr chunks. |
| `UNROLL_LAYOUT` | `native` | Select `python` for the reference strip layout. |
| `HERCULEX_STACK_SAMPLER` | `texture` on CUDA | Select `cpu` for reference trilinear depth sampling. |
| `UNROLL_PAGE` | Level page name with `-level` → `-trace` | Viewer page name. |
| `UNROLL_SURFACE` | `curl ±1` | Surface label shown on the start-page card (fit is always `trace 1.6`). |
| `UNROLL_SET` | unset | Stores unit graphs and logs under `WORK/sets/NAME` to compare trace sets. |
| `UNROLL_ANCHOR` | `0` | Set to `1` to seed each unit's turns from previously traced neighbors (off by default: increases seam agreement but splits side-by-side pieces). |
| `UNROLL_TRACE_ARGS` | unset | Extra arguments passed to `unroll-trace` (use `WORK/trace_args.txt` for Colab). |
| `UNROLL_PLAN_DEPTH` | `0` (CT) / `13` (m7 fallback) | Width, in level-4 voxels (16 scan voxels), that `plan` trims inside the scroll outline before tracing and stitching. `plan` builds the mask from CT when available (`0` keeps all outer wraps while dropping the outside-CT m7 artifact ring); the m7-only fallback trims `13` to strip closed outside-CT rings. `plan` keeps an existing `WORK/units_plan.json`; delete it to rebuild the mask. |
| `OMP_WAIT_POLICY` | `PASSIVE` | Prevents OpenMP spin-waiting under shared load on Linux. |
| `STITCH_GPU` | `1` | Set to `0` for CPU stitching. `STITCH_CUDA` remains an alias. |
| `STITCH_FLATTEN` | `gpu` on CUDA | Set to `cpu` for reference flattening. |
| `STITCH_TIMES` / `STITCH_CHECK` / `STITCH_DUMP` | off | Per-stage timing, CPU/CUDA parity checksums, or piece/seam diagnostics. |

Common tunable flags: `stitch --bridge N` (default `3` grid cells = 24 voxels), `stitch --neighbours W` (default `4` with `--neighbours-trust`), and `layout --joint-contacts N --joint-radius R` (default `10` contacts within `48` voxels; `20`/`20` lowers p90 joint residual from 1.05 mm to 0.44 mm on PHerc1545 with fewer joined groups).

## Hardware lanes

- **CUDA (Linux)** builds the architectures supported by the installed toolkit, including native 4090 and 5090 targets with CUDA 12.8. Trace uses GPU crests, tiled edges, patches, ray queries and resident winding solves. Each seeded draw reuses the same graph. Stitch flattens on GPU. Use `--require-device` for verification, or select individual CPU reference passes with `--no-cuda-crest`, `--no-cuda-graph`, `--no-cuda-patches` or `--no-cuda-flow`.
- **Apple silicon** uses Metal for tile crests, seam and radial queries, bridges and row emission. The host solves windings and flattens meshes in double precision. Metal stitching on machines with up to 24 GiB defaults to four million surfels per batch. MPSGraph runs native m7.
- **Colab:** `colab/drive.sh up SESSION L4` provisions a GPU runtime instead of the default CPU High-RAM box; run `colab/keepalive.sh SESSION` to prevent idle GPU disconnects.

## Outputs and formats

- `surfels.bin`: two `int64` headers (`surfel_count`, `piece_count`), followed by 60-byte surfel records (`x, y, z, nx, ny, nz, score, cos_w, sin_w, spacing, theta` as `float32`; `cell, count, component, winding` as `int32`), then one `int32` piece index per surfel (`-1` if dropped).
- `pieces/piece-NNNN/`: `x.tif`, `y.tif`, `z.tif` (`float32` scan voxels on an 8-voxel grid, `-1` unknown), `w.tif`, `phi.tif` (`NaN` unknown), `quality.npy`, and `meta.json`.
- `layout/layout_stats.json`: `area_cm2`, `unrolled_once_cm2`, `unrolled_multi_cm2`, `overlap_share`, `strip_length_mm`, `joints`, `joint_resid_mm` (p50/p90), `groups_4cm2`, `area_groups_4cm2`, `largest_group_cm2`.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `is missing its hand-set curl or kept umbilicus` | Run `./run.sh curl SCROLL SCAN 1` (or `-1`) and ensure an umbilicus exists (`./run.sh unroll.winding.umbilicus SCROLL SCAN`). |
| `is not in the scan catalog` | Run `./run.sh catalog SCROLL`. |
| `has no published m7 prediction` | Pass `plan --m7 URL` pointing to a surface Zarr level near 9 µm. |
| `at most 64 units` | `unroll-stitch` uses a 64-bit unit mask (~37,000 planes); stitch the scroll in subsets. |
| `FAIL fetch` in unit log | S3 download failed after retries; rerun `trace` (finished units are skipped). |
| 16-byte unit graph | Papyrus mask excluded the slab; `stitch` skips empty graphs automatically. |
| `pieces still need ink` | Finish `read` before running `page`. |
| Upside-down or mirrored page | Rebuild `root` with or without `--rotate180` and verify orientation on a known passage. |

## Files

| File | Role |
| --- | --- |
| `unwrap.sh` | Top-level `./run.sh unwrap` CLI wrapper. |
| `pipeline.sh` | Orchestrates all `unroll` stages. |
| `trace.c`, `trace_apple/`, `trace_cuda/` | Tiled crest extraction and slab graphs. |
| `stitch.c`, `stitch_apple/`, `stitch_cuda/` | Inter-slab matching, winding reconciliation and surface emission. |
| `m7_apple/`, `m7_cuda/` | Native m7 inference backends. |
| `wsm_weights.py`, `wsm_model.py`, `wsm_mesh.py`, `wsm_cuda/` | WSM checkpoint export, pure-PyTorch model, direct UV mesh stitcher, and CUDA mesh streamer. |
| `winding/` | Shared winding solver, flattening, umbilicus, and scroll axis. |
| `build.sh` | Builds the native executables, CT reader and CUDA streaming library. |
| `config.py`, `plan.py`, `fetch.py`, `units.py` | Scan config, papyrus mask/unit planning, S3 slab fetch, and local trace loop. |
| `layout.c`, `layout.py`, `preview.py`, `root.py` | Native and reference strip layout, CT-atlas preview, and HerculeX outputs-root adapter. |
| `colab/{drive,setup,worker,graphs,keepalive}.sh` | Remote Colab tracing helpers. |
