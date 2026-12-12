#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
hx=$here
until [ -x "$hx/run.sh" ] && [ -d "$hx/unroll/winding" ]; do
    if [ "$hx" = / ]; then
        echo "$0: not inside a HerculeX checkout" >&2
        exit 1
    fi
    hx=$(dirname "$hx")
done
cd "$hx"
lane=threads_apple
extra=(-fblocks)
host_parallel=-fblocks
libs=(libcurl blosc zlib json-c libtiff-4 libpng libjpeg libzip libcrypto libzstd)
link=()
trace_device=()
stitch_device=()
mkdir -p runtime/bin
outbin=$(mktemp -d runtime/bin/.unroll-build.XXXXXXXX)
trap 'rm -rf "$outbin"' EXIT
if [ "$(uname)" = Darwin ]; then
    link=(-framework Accelerate -framework Metal -framework Foundation)
    extra+=(-ffp-contract=off)
    cat "$here/trace_apple/crest_tile.h" "$here/trace_apple/crest.metal" | xxd -i -n crest_source >"$outbin/crest_source.h"
    xxd -i -n stitch_source "$here/stitch_apple/stitch.metal" >"$outbin/stitch_source.h"
    for kernel in trace_apple/crest stitch_apple/stitch; do
        "${CC:-cc}" -O3 -fobjc-arc -ffp-contract=off -I"$outbin" -c "$here/$kernel.m" -o "$outbin/${kernel##*/}.o"
    done
    trace_device=(-DHX_TRACE_DEVICE "$outbin/crest.o")
    stitch_device=(-DHX_STITCH_DEVICE "$outbin/stitch.o")
else
    lane=threads_cuda
    host_parallel=-fopenmp
    extra=(-fopenmp -Wno-format-truncation)
    if command -v nvcc >/dev/null 2>&1; then
        arch=()
        while IFS= read -r target; do arch+=("$target"); done < <(sh runner/compiler_cuda/targets.sh nvcc)
        nvcc -O3 --fmad=false -Xcompiler -fPIC ${arch[@]+"${arch[@]}"} -c "unroll/winding/$lane/flow.cu" -o "$outbin"/unroll-flow.o
        nvcc -O3 -Xcompiler -fPIC -fmad=false ${arch[@]+"${arch[@]}"} -I"$here" -c "$here/trace_cuda/trace_cuda.cu" -o "$outbin"/unroll-trace.o
        nvcc -O3 -Xcompiler -fPIC -fmad=false ${arch[@]+"${arch[@]}"} -I"$here" -c "$here/stitch_cuda/stitch_cuda.cu" -o "$outbin"/unroll-stitch.o
        nvcc -O3 -Xcompiler -fPIC --fmad=false ${arch[@]+"${arch[@]}"} -I"$here" -c "$here/trace_cuda/edges_cuda.cu" -o "$outbin"/unroll-edges.o
        nvcc -O3 -Xcompiler -fPIC --fmad=false ${arch[@]+"${arch[@]}"} -I"$here" -c "$here/trace_cuda/rays_cuda.cu" -o "$outbin"/unroll-rays.o
        cuda_lib=$(dirname "$(dirname "$(command -v nvcc)")")/lib64
        if [ -f "$cuda_lib/libcudart_static.a" ]; then
            link=(-L"$cuda_lib" -lcudart_static -ldl -lrt -lpthread -lstdc++)
        else
            link=(-L"$cuda_lib" -lcudart -lstdc++)
        fi
        extra+=(-DHX_LEVEL_DEVICE_ENABLED "$outbin"/unroll-flow.o)
        trace_device=(-DHX_TRACE_DEVICE -DHX_TRACE_GRAPH "$outbin"/unroll-trace.o "$outbin"/unroll-edges.o "$outbin"/unroll-rays.o)
        stitch_device=(-DHX_STITCH_DEVICE "$outbin"/unroll-stitch.o)
    fi
fi
read -r -a cflags <<<"$(pkg-config --cflags "${libs[@]}")"
read -r -a ldflags <<<"$(pkg-config --libs "${libs[@]}")"
build() {
    local source=$1 out=$2
    shift 2
    "${CC:-cc}" -std=gnu11 -O3 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function \
        -I"unroll/winding/$lane" "${extra[@]}" "$@" "${cflags[@]}" "$source" \
        "$here/trace_tiles.c" unroll/winding/level_solver.c unroll/winding/sheet_flattening.c unroll/winding/scroll_axis.c \
        "${ldflags[@]}" ${link[@]+"${link[@]}"} -lm -o "$out"
}
build "$here/trace.c" "$outbin"/unroll-trace ${trace_device[@]+"${trace_device[@]}"}
build "$here/stitch.c" "$outbin"/unroll-stitch ${stitch_device[@]+"${stitch_device[@]}"}
"${CC:-cc}" -std=gnu11 -O3 -ffp-contract=off "$host_parallel" -I"unroll/winding/$lane" \
    "${cflags[@]}" "$here/layout.c" unroll/winding/scroll_axis.c "${ldflags[@]}" -lm -o "$outbin"/unroll-layout
build "$here/trace.c" "$outbin"/libunroll-stream.so -shared -fPIC ${trace_device[@]+"${trace_device[@]}"}
read -r -a ct_libs <<<"$(pkg-config --libs libcurl blosc zlib json-c)"
"${CC:-cc}" -std=gnu11 -O3 -shared -fPIC "$host_parallel" -I"unroll/winding/$lane" \
    "${cflags[@]}" "$here/atlas_ct.c" "${ct_libs[@]}" -o "$outbin"/libatlas-ct.so
for target in "$outbin"/unroll-{trace,stitch,layout} "$outbin"/*.so; do
    mv -f "$target" runtime/bin/
done
printf '%s\n' runtime/bin/unroll-{trace,stitch,layout}
