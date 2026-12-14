#!/bin/bash
# killsseat.sh REASON HOST PORT SEAT...  -- kill seats on purpose: write kill marker killed/<seat> BEFORE killing (so refill never
# treats the exit as a crash), kill the runner process group by its pid file, remove the pod seat dir. Under .dispatch.lock.
set -euo pipefail
cd /home/operator/sn120-liquid
REASON=$1; H=$2; P=$3; shift 3
mkdir -p killed
exec 9>.dispatch.lock; flock 9
for S in "$@"; do
  echo "{\"reason\":\"$REASON\",\"utc\":\"$(date -u +%FT%TZ)\"}" > killed/$S
  ssh -p $P -o BatchMode=yes -o ConnectTimeout=20 -o UserKnownHostsFile=known_hosts_nodes root@$H "/root/liq/killseat.sh $S; rm -rf /root/liq/seats/$S; echo killed $S"
done
flock -u 9
