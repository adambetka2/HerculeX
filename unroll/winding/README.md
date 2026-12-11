# unroll/winding

Shared exact integer winding solver, isometric sheet flattening, scroll axis, and umbilicus management used by Trace 1.6 (`--mode m7|wsm`).

## Commands

```sh
./run.sh curl SCROLL SCAN 1                             # set hand-verified curl (1 or -1) in curl.json
./run.sh curl SCROLL SCAN                               # print stored curl; fails if unset
./run.sh unroll.winding.umbilicus SCROLL SCAN           # print kept umbilicus and all available sources
./run.sh unroll.winding.umbilicus SCROLL SCAN SOURCE    # select another centerline source
./run.sh unroll.winding.umbilicus ready SCROLL SCAN     # verify hand-set curl and keep umbilicus
```

## Curl and umbilicus

- **Curl:** Always set by hand with `./run.sh curl SCROLL SCAN 1` or `-1` before unwrapping. Curl `1` means the spiral radius increases with `atan2(y - cy, x - cx)` around the center; `-1` means it decreases.
- **Umbilicus:** Every surfel's angle, outward normal, seam join, and layout uses the scan's umbilicus at that height `z` cached in `sheet/axis.json` (provenance in `sheet/axis-source.json`).

## Files

| File | Role |
| --- | --- |
| `level_solver.c`, `level_device.h`, `threads_cuda/flow.cu` | Exact integer L1 winding solver (CPU and CUDA). |
| `sheet_flattening.c` | Isometric flattening, hole bridging, and mesh centering. |
| `umbilicus.c`, `scroll_axis.c`, `level.h` | Umbilicus resolution, hand-set curl, and scroll-center evaluation. |
| `threads_apple/parallel_blocks.h`, `threads_cuda/parallel_blocks.h` | Lane-native parallel loops (`dispatch_apply` on Apple, OpenMP on CUDA). |
