#!/bin/sh
# Per-GPU launcher. One runner lease-loop owns this GPU and its work/log paths.
set -eu

if [ "$#" -lt 3 ]; then
    echo "usage: $0 WORK LOG [LEASE_LOOP]" >&2
    exit 2
fi

work=$1
log=$2
lease_loop=${3:-"$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/lease-loop"}
mkdir -p -- "$work" "$(dirname -- "$log")"
if [ -z "${CUDA_VISIBLE_DEVICES+x}" ]; then
    echo "CUDA_VISIBLE_DEVICES must be set to exactly one GPU" >&2
    exit 2
fi
case $CUDA_VISIBLE_DEVICES in
    *[!0-9]*)
        echo "CUDA_VISIBLE_DEVICES must be one numeric GPU index" >&2
        exit 2
        ;;
esac
export CUDA_VISIBLE_DEVICES
exec >>"$log" 2>&1
exec python -m sn120_v2.liquid.worker --root "$work" --poll-s 30
