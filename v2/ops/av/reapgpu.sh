#!/bin/bash
# reapgpu.sh GPU|all : (node side) free physical GPU GPU of ORPHAN compute processes (vLLM EngineCore / train_job left behind by seats that
# were already killed). A compute process is an orphan when it is not a descendant of a live sn120_v2.liquid.runner. Never touches a live
# seat's processes. With a numeric GPU: refuses (exit 1) if a live runner is pinned to that GPU, and exits 2 if memory is not freed.
# Fixed Dec 10 2026 14Z: the file was mode 644, so dispatch.sh's `test -x` never ran it and orphan vLLM held ~136 GB per GPU.
G=${1:?gpu or all}
runners=$(pgrep -f '[s]n120_v2.liquid.runner run' | tr '\n' ' ')
if [ "$G" != all ]; then
  for r in $runners; do
    pg=$(tr '\0' '\n' < /proc/$r/environ 2>/dev/null | sed -n 's/^SN120_PIN_GPU=//p')
    [ "$pg" = "$G" ] && { echo "refused: live runner $r pinned to gpu$G"; exit 1; }
  done
fi
live() { # pid -> 0 if descendant of (or is) a live runner
  local p=$1 i=0
  while [ -n "$p" ] && [ "$p" -gt 1 ] && [ $i -lt 30 ]; do
    case " $runners " in *" $p "*) return 0;; esac
    p=$(awk '{print $4}' /proc/$p/stat 2>/dev/null); i=$((i+1))
  done
  return 1
}
if [ "$G" = all ]; then U=; else U=$(nvidia-smi -i "$G" --query-gpu=uuid --format=csv,noheader); fi
n=0
while IFS=', ' read -r pid uuid; do
  [ -n "$pid" ] || continue
  [ -z "$U" ] || [ "$uuid" = "$U" ] || continue
  live "$pid" && continue
  kill -9 "$pid" 2>/dev/null && { echo "reaped_orphan pid=$pid gpu=$uuid $(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | cut -c1-120)"; n=$((n+1)); }
done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader)
if [ "$G" != all ]; then
  for i in $(seq 1 30); do
    m=$(nvidia-smi -i "$G" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    # a live seat of ours is not on this GPU (refused above), so only the orphans' memory is gone when this is small
    [ "$m" -lt 2000 ] && { echo "gpu$G free (${m} MiB) reaped=$n"; exit 0; }
    sleep 1
  done
  echo "gpu$G still holds ${m} MiB after reap"; exit 2
fi
echo "reaped=$n"
