#!/bin/bash
# launchconf.sh GATE_SEAT CONF_SEAT HOST PORT GPU INTERLOPER  -- prepare the confirmation job (tasks 2000:4000, c2000 bank),
# displace INTERLOPER on HOST:PORT gpu GPU, dispatch, requeue INTERLOPER (infra). Uses .dispatch.lock. UTC.
set -euo pipefail
G=$1; C=$2; H=$3; P=$4; GP=$5; X=$6
cd /home/operator/sn120-liquid
python3 - "$G" "$C" <<'PY'
import json,os,shutil,sys
s,c=sys.argv[1:]
os.makedirs("seats/"+c,exist_ok=True); shutil.copy(f"seats/{s}/batch.json",f"seats/{c}/batch.json")
t=json.load(open(f"seats/{s}/job.template.json")); assert t["king_bank_path"]=="/root/liq/kingbank/787147e2.json"
t["king_bank_path"]="/root/liq/kingbank/787147e2-c2000.json"; t["runner_id"]="confirm-"+s; t["task_start"]=2000; t["task_stop"]=4000
json.dump(t,open(f"seats/{c}/job.template.json","w"))
d=json.load(open(f"seats/{s}/seat.json")); d["seat"]=c; d["confirmation_of"]=s; d["task_range"]=[2000,4000]; json.dump(d,open(f"seats/{c}/seat.json","w"))
print("made",c)
PY
scp -q -P $P -o BatchMode=yes -o UserKnownHostsFile=known_hosts_nodes kingbank/787147e2-c2000/bank.json root@$H:/root/liq/kingbank/787147e2-c2000.json
exec 9>.dispatch.lock; flock 9
ssh -p $P -o BatchMode=yes -o UserKnownHostsFile=known_hosts_nodes root@$H "W=/root/liq/seats/$X; P=\$(cat \$W/pid 2>/dev/null); [ -n \"\$P\" ] && kill -- -\$P 2>/dev/null; sleep 6; [ -n \"\$P\" ] && kill -9 -- -\$P 2>/dev/null; rm -rf \$W; true"
./dispatch.sh $C $H $P $GP
flock -u 9
python3 voidrequeue.py "displaced to run crown confirmation $C ($H gpu$GP); not the miner fault" $X
ssh -p $P -o BatchMode=yes -o UserKnownHostsFile=known_hosts_nodes root@$H 'echo runners=$(pgrep -fc "[s]n120_v2.liquid.runner run")'
