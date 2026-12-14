#!/bin/bash
# launchconf2.sh GATE CONF HOST PORT GPU INTERLOPER   (AV) -- place confirmation CONF (copy of GATE, tasks 2000:4000, c2000 bank)
# on HOST:PORT gpu GPU, displacing INTERLOPER (INTERLOPER=- means the GPU is idle: no kill) (a seat that just started). Kill marker for INTERLOPER written BEFORE the kill.
# Under .dispatch.lock throughout.
set -euo pipefail
cd /home/operator/sn120-liquid
G=$1; C=$2; H=$3; P=$4; GP=$5; X=$6
O="-o BatchMode=yes -o ConnectTimeout=20 -o UserKnownHostsFile=known_hosts_nodes"
grep -qx "$H:$P" allowed_endpoints.txt || { echo "refused: $H:$P not live"; exit 3; }
exec 9>.dispatch.lock; flock 9
python3 - "$G" "$C" <<'PY'
import json,os,shutil,sys
s,c=sys.argv[1:]; tmp=f"seats/.tmp-{c}"; shutil.rmtree(tmp,ignore_errors=True); os.makedirs(tmp)
shutil.copy(f"seats/{s}/batch.json",f"{tmp}/batch.json")
cur=open("kingbank/CURRENT").read().strip()
t=json.load(open(f"seats/{s}/job.template.json")); assert t["king_bank_path"]==f"/root/liq/kingbank/{cur}.json", t["king_bank_path"]
t["king_bank_path"]=f"/root/liq/kingbank/{cur}-c2000.json"; t["runner_id"]="confirm-"+s; t["task_start"]=2000; t["task_stop"]=4000
json.dump(t,open(f"{tmp}/job.template.json","w"))
d=json.load(open(f"seats/{s}/seat.json")); d["seat"]=c; d["confirmation_of"]=s; d["task_range"]=[2000,4000]; json.dump(d,open(f"{tmp}/seat.json","w"))
if os.path.exists(f"seats/{c}"): shutil.rmtree(f"seats/{c}")
os.rename(tmp,f"seats/{c}"); print("made",c)
PY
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
