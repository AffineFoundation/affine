#!/bin/bash
# repin.sh: install .pth GPU pin on all nodes, kill this run's seats, wipe seat dirs, relaunch dispatch
cd /home/operator/sn120-liquid
NODES=("NODE_IP_REDACTED 20300" "NODE_IP_REDACTED SSH_PORT_REDACTED" "NODE_IP_REDACTED 20010" "NODE_IP_REDACTED 20302" "NODE_IP_REDACTED 20299")
while pgrep -f "[r]unall.sh" >/dev/null; do sleep 2; done
for hp in "${NODES[@]}"; do set -- $hp; (
 scp -q -P $2 -o BatchMode=yes -o UserKnownHostsFile=known_hosts_nodes sn120pin.py sn120pin.pth root@$1:/root/liq/ &&
 ssh -p $2 -o BatchMode=yes -o UserKnownHostsFile=known_hosts_nodes root@$1 'pkill -9 -f "[s]n120_v2.liquid.runner"; pkill -9 -f "[V]LLM"; pkill -9 -f "[v]llm"; pkill -9 -f "[m]ultiprocessing"; sleep 2; rm -rf /root/liq/seats; cd /root/liq; SP=$(venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()[\"purelib\"])"); rm -f $SP/sitecustomize.py; cp sn120pin.py sn120pin.pth $SP/; SN120_PIN_GPU=3 venv/bin/python -c "import os,subprocess;os.environ[\"CUDA_VISIBLE_DEVICES\"]=\"1\";print(subprocess.run([\"sh\",\"-c\",\"echo \$CUDA_VISIBLE_DEVICES\"],env={\"CUDA_VISIBLE_DEVICES\":\"5\",\"PATH\":\"/usr/bin:/bin\"},capture_output=True,text=True).stdout.strip(), os.environ[\"CUDA_VISIBLE_DEVICES\"])"; nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr "\n" " "' | sed "s/^/$1 pin-test /" ) & done; wait
echo "{\"event\":\"relaunch_for_gpu_pin\",\"utc\":\"$(date -u +%FT%TZ)\"}" >> assignments.jsonl
i=0
for s in $(ls seats | head -32); do
 n=$((i/8)); g=$((i%8)); set -- ${NODES[$n]}
 ./dispatch.sh $s $1 $2 $g 2>&1 | tail -1 &
 i=$((i+1)); sleep 0.5
done; wait; echo dispatched $i
