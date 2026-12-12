#!/usr/bin/env bash
set -euo pipefail
export OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-PASSIVE}
here=$(cd "$(dirname "$0")" && pwd)
hx=$here
until [ -x "$hx/run.sh" ] && [ -d "$hx/unroll/winding" ]; do
    if [ "$hx" = / ]; then
        echo "$0: not inside a HerculeX checkout" >&2
        exit 1
    fi
    hx=$(dirname "$hx")
done

usage() {
    cat >&2 <<'EOF'
Usage: ./run.sh unroll [--mode wsm|m7] SCROLL SCAN STAGE [ARGS]
  plan [--m7 URL] [--ct-url URL]  keep the scan's umbilicus, write its settings, papyrus mask and unit plan
  trace [UNIT...]                 trace each unit on this machine, in z order (every unit by default)
  colab SESSION [UNIT...]         trace the units on a Colab box
  colab-fetch SESSION             pull the box's finished unit graphs
  stitch [--partial] [OPTION...]  stitch planned units; --partial permits missing unit graphs
  layout [OPTION...]              lay the pieces out as one strip; native layout by default
  preview [--rotate180]           draw the strip from the CT atlas, without an ink read
  root [--rotate180]              write a HerculeX outputs root with band units and the layout
  read [UNITS]                    read the ink on this machine, every band or the named ones
  page                            compose the page and add its card to the start page
  all [--from STAGE] [--rotate180]  run plan, trace, stitch, layout, root, read and page
  queue [--from STAGE] [--rotate180]  queue those stages on the job board with dependencies
Settings: UNROLL_MODE (wsm or m7), UNROLL_WORK, UNROLL_RUNS, UNROLL_INK, UNROLL_PAGE, UNROLL_SURFACE, UNROLL_SET, UNROLL_ANCHOR,
UNROLL_TRACE_ARGS, UNROLL_PLAN_DEPTH (README.md).
EOF
    exit "${1:-2}"
}

if [ "${1:-}" = --help ] || [ "${1:-}" = -h ]; then
    usage 0
fi
[ $# -ge 3 ] || usage
scroll=$1
scan=$2
stage=$3
shift 3
cd "$hx" || exit 1
library=$(./run.sh paths library)
outputs=$(./run.sh paths outputs)
export UNROLL_WORK=${UNROLL_WORK:-$library/cache/unroll/$scroll-$scan}
work=$UNROLL_WORK
export UNROLL_MODE=${UNROLL_MODE:-wsm}
case "$UNROLL_MODE" in
    m7)
        case "${UNROLL_M7_SOURCE:-published}" in
            ct)
                export UNROLL_SET=${UNROLL_SET:-m7-ct}
                export UNROLL_RUNS=${UNROLL_RUNS:-$outputs/runs/unroll/$scroll-$scan-m7-ct}
                export UNROLL_PAGE=${UNROLL_PAGE:-sheet-$scroll-$scan-trace-m7-ct}
                ;;
            published) ;;
            *)
                echo "Unknown m7 source: $UNROLL_M7_SOURCE" >&2
                exit 2
                ;;
        esac
        ;;
    wsm)
        export UNROLL_SET=${UNROLL_SET:-wsm}
        export UNROLL_RUNS=${UNROLL_RUNS:-$outputs/runs/unroll/$scroll-$scan-wsm}
        export UNROLL_PAGE=${UNROLL_PAGE:-sheet-$scroll-$scan-trace-wsm}
        ;;
    *)
        echo "Unknown Trace mode: $UNROLL_MODE" >&2
        exit 2
        ;;
esac
units_dir=$work${UNROLL_SET:+/sets/$UNROLL_SET}
runs=${UNROLL_RUNS:-$outputs/runs/unroll/$scroll-$scan}
model=${UNROLL_INK:-reader-v3}
suffix=-$model
if [ "$model" = reader-v3 ]; then
    suffix=
fi
level=unwrapping/level/$scroll/$scan
cd "$hx" || exit 1

setting() {
    python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$work/scan.json" "$1"
}

unit_names() {
    python3 -I -c 'import json,sys;print(" ".join(u["name"] for u in json.load(open(sys.argv[1]))))' \
        "$work/units_plan.json"
}

build() {
    local bin newer
    local targets=(runtime/bin/unroll-trace runtime/bin/unroll-stitch runtime/bin/unroll-layout runtime/bin/libatlas-ct.so runtime/bin/libunroll-stream.so)
    for bin in "${targets[@]}"; do
        newer=""
        if [ -x "$bin" ]; then
            newer=$(find "$here" base.h runner/compiler_cuda/targets.sh unroll/winding/level_device.h unroll/winding/level_solver.c unroll/winding/sheet_flattening.c \
                unroll/winding/scroll_axis.c unroll/winding/threads_apple unroll/winding/threads_cuda \
                \( -name '*.c' -o -name '*.h' -o -name '*.cu' -o -name '*.metal' -o -name '*.m' -o -name build.sh -o -name targets.sh \) -newer "$bin" -type f -print -quit)
        fi
        if [ ! -x "$bin" ] || [ -n "$newer" ]; then
            "$here/build.sh"
            return
        fi
    done
}

plan() {
    mkdir -p "$work"
    ./run.sh unroll.winding.umbilicus ready "$scroll" "$scan"
    python3 -I "$here/config.py" "$scroll" "$scan" --out "$work" "$@"
    if [ ! -s "$work/units_plan.json" ]; then
        local ct_src m7_src depth_args=()
        ct_src=$(setting ct_url)
        m7_src=$(setting m7_url)
        if [ -n "${UNROLL_PLAN_DEPTH:-}" ]; then
            depth_args=(--depth "$UNROLL_PLAN_DEPTH")
        fi
        if [ "$UNROLL_MODE" = m7 ] && [ "${UNROLL_M7_SOURCE:-published}" = published ] && [ -z "$m7_src" ]; then
            echo "$scroll $scan has no published m7 prediction: pass --m7 URL" >&2
            return 1
        fi
        if [ -n "$ct_src" ]; then
            python3 -I "$here/plan.py" --ct-url "$ct_src" --out "$work" ${depth_args[@]+"${depth_args[@]}"}
        elif [ -n "$m7_src" ]; then
            python3 -I "$here/plan.py" --m7-url "$m7_src" --out "$work" ${depth_args[@]+"${depth_args[@]}"}
        else
            echo "$scroll $scan has no CT or m7 URL: pass --ct-url or --m7 URL" >&2
            return 1
        fi
    fi
}

trace() {
    local names=("$@")
    if [ ${#names[@]} -eq 0 ]; then
        read -r -a names <<<"$(unit_names)"
    fi
    build
    local predictor=$UNROLL_MODE io=${UNROLL_TRACE_IO:-auto}
    local lane=cuda
    if [ "$(uname)" = Darwin ]; then
        lane=apple
    fi
    if [ "$predictor" = wsm ]; then
        if [ "$lane" != cuda ] || ! command -v nvcc >/dev/null 2>&1; then
            echo "WSM mode requires the Linux CUDA lane." >&2
            return 2
        fi
        python3 "$here/wsm_cuda/stream.py" --work "$work" --set-dir "$units_dir" "${names[@]}"
        return
    fi
    local producer=$here/m7_cuda/stream.py
    case "$io" in auto | file | stream) ;; *)
        echo "Unknown UNROLL_TRACE_IO: $io" >&2
        return 2
        ;;
    esac
    if [ "$io" = auto ] && [ "$predictor" = m7 ] && [ "${UNROLL_M7_SOURCE:-published}" = published ] && [ "$lane" = cuda ] && [ -f "$producer" ] && [ -f runtime/bin/libunroll-stream.so ] && [ "${UNROLL_ANCHOR:-0}" = 0 ]; then
        case " ${UNROLL_TRACE_ARGS:-} " in
            *" --no-device "* | *" --no-cuda "* | *" --no-cuda-graph "* | *" --no-cuda-crest "* | *" --tile-"* | *" --stride "*) io="file" ;;
            *) io=stream ;;
        esac
    fi
    if [ "$lane" = apple ] || { [ "${UNROLL_M7_SOURCE:-}" = ct ] && [ "$predictor" = m7 ]; }; then
        if [ "$io" = stream ]; then
            echo "This predictor uses file input on $lane." >&2
            return 2
        fi
        python3 -I "$here/units.py" "${names[@]}"
    elif [ "$io" = stream ]; then
        if [ ! -f "$producer" ]; then
            echo "Surface streaming is unavailable on the $lane lane." >&2
            return 1
        fi
        python3 "$producer" --work "$work" --set-dir "$units_dir" "${names[@]}"
    else
        python3 -I "$here/units.py" "${names[@]}"
    fi
}

colab() {
    local session=$1
    shift
    local names=("$@")
    if [ ${#names[@]} -eq 0 ]; then
        read -r -a names <<<"$(unit_names)"
    fi
    "$here/colab/drive.sh" up "$session"
    "$here/colab/drive.sh" start "$session" "${names[@]}"
}

stitch() {
    local args=() options=() name z0 z1 graph dims option partial=0 missing=0
    for option in "$@"; do
        if [ "$option" = --partial ]; then
            partial=1
        else
            options+=("$option")
        fi
    done
    if [ "$UNROLL_MODE" = wsm ]; then
        local wsm_opts=()
        if [ "$partial" -eq 1 ]; then
            wsm_opts=(--partial)
        fi
        build
        ./run.sh runner.build_stage "$runs/pieces" python3 -I "$here/wsm_mesh.py" --work "$work" \
            --set-dir "$units_dir" ${wsm_opts[@]+"${wsm_opts[@]}"} ${options[@]+"${options[@]}"} --out
        return
    fi
    while read -r name z0 z1; do
        graph=$units_dir/graphs/$name
        if [ ! -s "$graph/surfels.bin" ] || [ "$(wc -c <"$graph/surfels.bin")" -lt 16 ] ||
            [ ! -s "$units_dir/units/$name/record.json" ]; then
            printf 'Unfinished trace unit: %s\n' "$name" >&2
            missing=$((missing + 1))
            continue
        fi
        if [ "$(wc -c <"$graph/surfels.bin")" -eq 16 ]; then
            continue
        fi
        args+=(--unit "$graph:$z0:$z1")
    done < <(python3 -I -c '
import json, sys
for u in json.load(open(sys.argv[1])):
    print(u["name"], u["z0"], u["z1"])
' "$work/units_plan.json")
    if [ "$missing" -gt 0 ] && [ "$partial" -eq 0 ]; then
        printf '%s unit(s) unfinished; rerun trace, or use stitch --partial for a deliberate subset.\n' "$missing" >&2
        return 1
    fi
    if [ "${#args[@]}" -lt 4 ]; then
        printf '%s\n' 'Stitch needs at least two nonempty unit graphs; existing pieces were kept.' >&2
        return 1
    fi
    dims=$(python3 -I -c 'import numpy, sys; print(",".join(str(int(v)) for v in numpy.load(sys.argv[1])["shape"]))' \
        "$work/papyrus_mask_L4.npz")
    build
    ./run.sh runner.build_stage "$runs/pieces" runtime/bin/unroll-stitch "${args[@]}" --axis "$work/axis.json" --mask "$work/papyrus_mask_L4.u8" \
        --mask-dims "$dims" --sample "$scroll" --scan "$scan" --curl "$(setting curl)" --stride 8 \
        --voxel "$(setting voxel_um)" --min-nodes 400 --neighbours 4 --neighbours-trust \
        ${options[@]+"${options[@]}"} --out
}

layout() {
    local engine=(python3 -I "$here/layout.py")
    if [ "${UNROLL_LAYOUT:-native}" = native ]; then
        build
        engine=(runtime/bin/unroll-layout)
    fi
    "${engine[@]}" --pieces "$runs/pieces" --out "$runs/layout" --axis "$work/axis.json" \
        --consensus-rounds 2 --consensus-min 2.5 --consensus-frac 0 --joint-radius 48 --joint-contacts 10 \
        --pack-mm 60 --pack-tolerance 0.2 "$@"
}

preview() {
    local atlas="" meta
    for meta in "$library/raw/$scroll"/atlas_*/L*/meta.json; do
        if [ -f "$meta" ] && grep -q "$scan" "$meta"; then
            atlas=$(dirname "$meta")
            break
        fi
    done
    if [ -z "$atlas" ]; then
        echo "no CT atlas of $scroll $scan: run ./run.sh scans.transfer.fetch_atlas \"$library/raw/$scroll/atlas_75\"" >&2
        exit 1
    fi
    python3 -I "$here/preview.py" --pieces "$runs/pieces" --layout "$runs/layout/scroll_layout.json" \
        --atlas "$atlas" --out "$runs/layout/preview" "$@"
}

root() {
    local source=()
    if [ -f "$work/axis-source.json" ]; then
        source=(--axis-source "$work/axis-source.json")
    fi
    ./run.sh runner.build_stage "$runs/root" python3 -I "$here/root.py" --pieces "$runs/pieces" --layout "$runs/layout/scroll_layout.json" \
        --scroll "$scroll" --scan "$scan" --axis "$work/axis.json" ${source[@]+"${source[@]}"} \
        --curl "$(setting curl)" --shape "$(setting shape)" "$@" --root
}

read_ink() {
    local bricks=${HERCULEX_BRICKS:-$runs/bricks}
    mkdir -p "$bricks"
    HERCULEX_OUTPUTS=$runs/root HERCULEX_BRICKS=$bricks HERCULEX_INK_MODEL=$model \
        HERCULEX_KEEP_STACKS=0 HERCULEX_FETCH_AHEAD_GIB=${HERCULEX_FETCH_AHEAD_GIB:-60} \
        HERCULEX_UNITS=${1:-} ./run.sh ink "$scroll" "$scan"
}

page() {
    local faces=$runs/root/$level/faces/level-0$suffix folder name
    local site=${HERCULEX_SITE:-http://127.0.0.1:8765}
    ./run.sh runner.keep_faces "$faces" "$runs/faces/level-0$suffix"
    HERCULEX_OUTPUTS=$runs/root HERCULEX_INK_MODEL=$model HERCULEX_SITE=http://127.0.0.1:1 \
        ./run.sh runner.review_page "$scroll" "$scan"
    folder=$(find "$runs/root/website/sheets" -mindepth 1 -maxdepth 1 -name "sheet-*-level$suffix" -print -quit)
    if [ -z "$folder" ] || [ ! -f "$folder/index.html" ]; then
        printf 'No published page found for %s %s (%s).\n' "$scroll" "$scan" "$model" >&2
        return 1
    fi
    name=$(basename "$folder")
    name=${UNROLL_PAGE:-${name/-level/-trace}}
    mkdir -p "$outputs/website/sheets"
    if [ -e "$outputs/website/sheets/$name" ] && [ ! -L "$outputs/website/sheets/$name" ]; then
        printf 'Page path is not a symlink: %s\n' "$outputs/website/sheets/$name" >&2
        return 1
    fi
    ln -sfn "$folder" "$outputs/website/sheets/$name"
    ./run.sh card "$name" "$scroll" --fit "trace 1.6" --surface \
        "${UNROLL_SURFACE:-curl $(printf '%+d' "$(setting curl)")}"
    ./run.sh viewer.sheet_tiles --verify "$outputs/website/sheets/$name" "level/$scroll/$scan" "${site%/}"
    printf 'Viewer: %s/sheets/%s/index.html\n' "${site%/}" "$name"
}

all() {
    local mode=$1 from=plan rotate=0 found=0 step previous="" job prefix memory cores
    local options=() settings=() resources=() after=() key steps=(plan trace stitch layout root read page)
    shift
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --rotate180) rotate=1 ;;
            --from)
                [ "$#" -ge 2 ] || usage
                from=$2
                shift
                ;;
            *) usage ;;
        esac
        shift
    done
    case "$from" in plan | trace | stitch | layout | root | read | page) ;; *) usage ;; esac
    if [ "$rotate" -eq 1 ]; then
        options=(--rotate180)
    fi
    prefix=unroll-$scroll-$scan-$(date +%s)-$$
    while IFS= read -r key; do
        case "$key" in
            HERCULEX_NATIVE_BIN) ;;
            ATLAS_* | PYTHONPATH | HERCULEX_* | UNROLL_* | OMP_* | STITCH_* | PATH)
                settings+=("$key=${!key}")
                ;;
        esac
    done < <(compgen -e)
    settings+=("HERCULEX_LIBRARY=$library" "HERCULEX_OUTPUTS=$outputs" "UNROLL_RUNS=$runs" "UNROLL_INK=$model"
        "UNROLL_SET=${UNROLL_SET:-}" "UNROLL_PAGE=${UNROLL_PAGE:-}" "UNROLL_SURFACE=${UNROLL_SURFACE:-}"
        "UNROLL_ANCHOR=${UNROLL_ANCHOR:-0}" "UNROLL_TRACE_ARGS=${UNROLL_TRACE_ARGS:-}")
    local online_cpus work_cores read_cores
    online_cpus=$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 4)
    work_cores=$((online_cpus > 3 ? online_cpus - 2 : 1))
    read_cores=$((online_cpus > 2 ? online_cpus - 1 : 1))
    for step in "${steps[@]}"; do
        if [ "$step" = "$from" ]; then
            found=1
        fi
        [ "$found" -eq 1 ] || continue
        if [ "$mode" = queue ]; then
            resources=()
            memory=3
            cores=1
            case "$step" in
                plan) resources=(--link) ;;
                trace)
                    memory=6
                    cores=$work_cores
                    resources=(--link --gpu)
                    if [ "${UNROLL_M7_SOURCE:-}" = ct ] || [ "$UNROLL_MODE" = wsm ]; then memory=9; fi
                    ;;
                stitch)
                    memory=10
                    cores=$work_cores
                    resources=(--gpu)
                    ;;
                layout)
                    memory=10
                    cores=$work_cores
                    ;;
                read)
                    memory=6
                    cores=$read_cores
                    resources=(--gpu --engine --link)
                    ;;
                page)
                    memory=7
                    cores=$work_cores
                    ;;
            esac
            after=()
            if [ -n "$previous" ]; then
                after=(--after "$previous")
            fi
            job=$prefix-$step
            local command=(./run.sh unroll "$scroll" "$scan" "$step")
            if [ "$step" = root ]; then
                command+=(${options[@]+"${options[@]}"})
            fi
            ./run.sh board add "$job" --memory "$memory" --cores "$cores" \
                ${resources[@]+"${resources[@]}"} ${after[@]+"${after[@]}"} \
                --setting "${settings[@]}" -- "${command[@]}"
            previous=$job
        else
            case "$step" in
                root) root ${options[@]+"${options[@]}"} ;;
                read) run_stage read ;;
                *) run_stage "$step" ;;
            esac
        fi
    done
    if [ "$mode" = queue ]; then
        printf 'Queued through %s. Follow with: ./run.sh board log %s\n' "$previous" "$previous"
    fi
}

run_stage() {
    local stage=$1
    shift
    if [[ "$stage" == colab* ]] && { [ "$UNROLL_MODE" != m7 ] || [ "${UNROLL_M7_SOURCE:-published}" != published ]; }; then
        echo "The Colab worker reads published m7. Run CT predictors on the native lane." >&2
        return 2
    fi
    case "$stage" in
        build) build ;;
        m7-predict) "$here/predict.sh" m7 "$@" ;;
        plan) plan "$@" ;;
        trace) trace "$@" ;;
        colab) colab "$@" ;;
        colab-fetch) "$here/colab/graphs.sh" "$@" ;;
        stitch) stitch "$@" ;;
        layout) layout "$@" ;;
        preview) preview "$@" ;;
        root) root "$@" ;;
        read) read_ink "${1:-}" ;;
        page) page ;;
        all | queue) all "$stage" "$@" ;;
        *) usage ;;
    esac

}

run_stage "$stage" "$@"
