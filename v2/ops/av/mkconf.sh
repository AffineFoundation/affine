#!/bin/bash
# mkconf.sh GATE_SEAT CONF_SEAT -- prepare a confirmation job dir (tasks 2000:4000, c2000 bank) atomically, under .dispatch.lock
set -euo pipefail
cd /home/operator/sn120-liquid; G=$1; C=$2
exec 9>.dispatch.lock; flock 9
python3 - "$G" "$C" <<'PY'
import json,os,shutil,sys
s,c=sys.argv[1:]; tmp=f"seats/.tmp-{c}"; shutil.rmtree(tmp,ignore_errors=True); os.makedirs(tmp)
shutil.copy(f"seats/{s}/batch.json",f"{tmp}/batch.json")
t=json.load(open(f"seats/{s}/job.template.json")); assert t["king_bank_path"]=="/root/liq/kingbank/787147e2.json"
t["king_bank_path"]="/root/liq/kingbank/787147e2-c2000.json"; t["runner_id"]="confirm-"+s; t["task_start"]=2000; t["task_stop"]=4000
json.dump(t,open(f"{tmp}/job.template.json","w"))
d=json.load(open(f"seats/{s}/seat.json")); d["seat"]=c; d["confirmation_of"]=s; d["task_range"]=[2000,4000]; json.dump(d,open(f"{tmp}/seat.json","w"))
if os.path.exists(f"seats/{c}"): shutil.rmtree(f"seats/{c}")
os.rename(tmp,f"seats/{c}"); print("made",c)
PY
