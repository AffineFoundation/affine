#!/bin/bash
# keep copies of live runner stdout (survives work-dir cleanup); seat logs only, stays on the pod
mkdir -p /root/liq/logs-keep
while true; do
  for p in $(pgrep -f "[s]n120_v2.liquid.runner run"); do
    s=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -o -- "--work [^ ]*" | awk '{print $2}' | xargs -r basename)
    [ -n "$s" ] && cp /proc/$p/fd/1 /root/liq/logs-keep/$s.log.tmp 2>/dev/null && mv /root/liq/logs-keep/$s.log.tmp /root/liq/logs-keep/$s.log
  done
  sleep 3
done
