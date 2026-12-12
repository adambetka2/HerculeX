#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
hx=$(cd "$here/.." && pwd)
usage() {
    printf '%s\n' 'Usage: ./run.sh unwrap [--mode wsm|m7] [--queue] [--curl 1|-1] [--umbilicus SOURCE] [--from STAGE] [--rotate180] SCROLL[:SCAN] ...'
}

select_scan() {
    local spec=$1 scroll=${1%%:*} held scan
    if [ "$scroll" != "$spec" ]; then
        printf '%s\n' "${spec#*:}"
    elif read -r held scan < <(./run.sh scans.catalog.scan_choice chosen "$scroll") &&
        [ "$held" = "$scroll" ] && [ -n "$scan" ]; then
        printf '%s\n' "$scan"
    else
        printf '%s: no scan chosen\n' "$scroll" >&2
        return 1
    fi
}
entry=$1
shift
mode=${UNROLL_MODE:-${UNROLL_PREDICTOR:-wsm}}
if [ "${1:-}" = --mode ]; then
    [ "$#" -ge 2 ] || {
        usage >&2
        exit 2
    }
    mode=$2
    shift 2
fi
case "$mode" in
    wsm | m7) export UNROLL_MODE=$mode ;;
    *)
        echo "Unknown Trace mode: $mode (wsm, m7)" >&2
        exit 2
        ;;
esac
unset UNROLL_PREDICTOR
if [ "$entry" != unwrap ]; then exec "$here/pipeline.sh" "$@"; fi
stage=all
from=plan
curl=
umbilicus=
options=()
specs=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        -h | --help)
            usage
            exit 0
            ;;
        --queue) stage=queue ;;
        --curl)
            case "${2:-}" in
                1 | +1 | -1) curl=$2 ;;
                *)
                    printf '%s\n' '--curl needs 1 or -1' >&2
                    exit 2
                    ;;
            esac
            shift
            ;;
        --umbilicus)
            if [ -z "${2:-}" ] || [[ "$2" = --* ]]; then
                printf '%s\n' '--umbilicus needs a source name' >&2
                exit 2
            fi
            umbilicus=$2
            shift
            ;;
        --rotate180) options+=("$1") ;;
        --from)
            if [ "$#" -lt 2 ]; then
                usage >&2
                exit 2
            fi
            from=$2
            options+=("$1" "$2")
            shift
            ;;
        *)
            if [[ ! "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*(:[A-Za-z0-9][A-Za-z0-9_.-]*)?$ ]]; then
                printf 'Invalid scroll selection: %s\n' "$1" >&2
                usage >&2
                exit 2
            fi
            specs+=("$1")
            ;;
    esac
    shift
done
if [ "${#specs[@]}" -eq 0 ]; then
    usage >&2
    exit 2
fi
if [ "$from" != plan ] && { [ -n "$curl" ] || [ -n "$umbilicus" ]; }; then
    printf '%s\n' 'Set curl or umbilicus when starting from plan.' >&2
    exit 2
fi
cd "$hx"
if [ -n "$curl" ] || [ -n "$umbilicus" ]; then
    selected=()
    for spec in "${specs[@]}"; do
        scroll=${spec%%:*}
        scan=$(select_scan "$spec")
        if [ -n "$umbilicus" ]; then
            ./run.sh unroll.winding.umbilicus "$scroll" "$scan" "$umbilicus"
        fi
        if [ -n "$curl" ]; then
            ./run.sh curl "$scroll" "$scan" "$curl"
        fi
        selected+=("$scroll:$scan")
    done
    specs=("${selected[@]}")
fi
for spec in "${specs[@]}"; do
    scroll=${spec%%:*}
    scan=$(select_scan "$spec")
    "$here/pipeline.sh" "$scroll" "$scan" "$stage" ${options[@]+"${options[@]}"}
done
