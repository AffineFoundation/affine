#!/bin/bash
set -u
cd /home/operator/sn120-liquid
H=NODE_IP_REDACTED; P=20300
O="-o BatchMode=yes -o UserKnownHostsFile=known_hosts_nodes"
sudo systemctl stop sn120-liquid-refill
RUN=$(ssh -p $P $O root@$H 'ls /root/liq/seats')
echo "running: $RUN"
ssh -p $P $O root@$H 'pkill -9 -f "[s]n120_v2.liquid.runner"; pkill -9 -f "[V]LLM"; pkill -9 -f "[v]llm"; pkill -9 -f "[m]ultiprocessing.spawn"; pkill -9 -f "[t]rain_job"; sleep 3; cd /root/liq && rm -rf reserve-old && mv reserve-live reserve-old && mv reserve-new reserve-live; rm -rf /root/liq/seats/*; nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr "\n" " "'; echo
./deploycode.sh /home/operator/sn120-liquid/code-19ec-h1 $H $P
python3 - $RUN <<'PY'
import json,sys,time
from pathlib import Path
R=Path("/home/operator/sn120-liquid"); A=R/"assignments.jsonl"
for sid in sys.argv[1:]:
    src=R/"seats"/sid
    if not src.exists(): print("missing",sid); continue
    base=sid.rsplit("-r",1)[0] if "-r" in sid[-4:] else sid
    k=1
    while (R/"seats"/f"{base}-r{k}").exists(): k+=1
    dst=R/"seats"/f"{base}-r{k}"; src.rename(dst)
    with open(A,"a") as f: f.write(json.dumps({"event":"seat_requeued_infra","seat":sid,"new_seat":dst.name,"host":"NODE_IP_REDACTED","reason":"hotfix: liquid evaluator pool must include reserve tasks (ContractError gen:SSH_PORT_REDACTED)","utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())})+"\n")
    print("requeued",sid,"->",dst.name)
PY
for g in 0 1 2 3 4 5 6 7; do
  NXT=$(python3 -c "
import json,os
a={json.loads(l).get('seat') for l in open('assignments.jsonl')}
print(next(s for s in sorted(os.listdir('seats')) if s not in a))")
  ./dispatch.sh $NXT $H $P $g 2>&1 | tail -1
done
sudo systemctl start sn120-liquid-refill
echo done
