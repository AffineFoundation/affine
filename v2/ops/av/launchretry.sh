#!/bin/bash
# launchretry.sh GATE(unused) CONF HOST PORT GPU INTERLOPER: places an EXISTING retry confirmation seat CONF (c...-rN, from crash requeue); same as launchconf2 minus seat creation. (Dec 10 14Z: retries sat forever behind 41 undispatched seats)   (AV) -- place confirmation CONF (copy of GATE, tasks 2000:4000, c2000 bank)
# on HOST:PORT gpu GPU, displacing INTERLOPER (INTERLOPER=- means the GPU is idle: no kill) (a seat that just started). Kill marker for INTERLOPER written BEFORE the kill.
# Under .dispatch.lock throughout.
set -euo pipefail
cd /home/operator/sn120-liquid
G=$1; C=$2; H=$3; P=$4; GP=$5; X=$6
O="-o BatchMode=yes -o ConnectTimeout=20 -o UserKnownHostsFile=known_hosts_nodes"
grep -qx "$H:$P" allowed_endpoints.txt || { echo "refused: $H:$P not live"; exit 3; }
exec 9>.dispatch.lock; flock 9
test -d seats/$C || { echo no seat $C; exit 4; }
mkdir -p killed
[ "$X" = "-" ] || echo "{\"reason\":\"displaced to run crown confirmation $C ($H:$P gpu$GP)\",\"utc\":\"$(date -u +%FT%TZ)\"}" > killed/$X
[ "$X" = "-" ] || ssh -p $P $O root@$H "/root/liq/killseat.sh $X; rm -rf /root/liq/seats/$X; echo killed $X"
# Push the confirmation king bank before the seat starts. addnode only copies kingbank/CURRENT,
# so a new runner otherwise waits 3 h and dies as infra.
KB=$(cat kingbank/CURRENT)
scp -q -P $P $O "kingbank/$KB-c2000/bank.json" root@$H:/root/liq/kingbank/$KB-c2000.json.tmp
ssh -p $P $O root@$H "mv /root/liq/kingbank/$KB-c2000.json.tmp /root/liq/kingbank/$KB-c2000.json"
./dispatch.sh $C $H $P $GP 2>&1 | tail -1 || echo "dispatch of $C failed (gpu not free); seat left unstarted for the next cycle"
flock -u 9
[ "$X" = "-" ] || python3 voidrequeue.py "displaced to run crown confirmation $C ($H gpu$GP); not the miner fault" $X
