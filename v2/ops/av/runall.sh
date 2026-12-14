#!/bin/bash
# runall.sh: restore reserve + sitecustomize on all nodes, then dispatch seats round-robin onto free GPUs (AV side)
cd /home/operator/sn120-liquid
NODES=("NODE_IP_REDACTED 20300" "NODE_IP_REDACTED SSH_PORT_REDACTED" "NODE_IP_REDACTED 20010" "NODE_IP_REDACTED 20302" "NODE_IP_REDACTED 20299")
tar czf /tmp/reserve-live.tgz reserve-live
for hp in "${NODES[@]}"; do set -- $hp; (
 scp -q -P $2 -o BatchMode=yes -o UserKnownHostsFile=known_hosts_nodes /tmp/reserve-live.tgz sitecustomize.py root@$1:/root/liq/ &&
 ssh -p $2 -o BatchMode=yes -o UserKnownHostsFile=known_hosts_nodes root@$1 'cd /root/liq && rm -rf reserve-live && tar xzf reserve-live.tgz && rm reserve-live.tgz && SP=$(venv/bin/python -c "import site;print(site.getsitepackages()[0])") && cp sitecustomize.py $SP/ && SN120_PIN_GPU=3 venv/bin/python -c "import os,subprocess;os.environ[\"CUDA_VISIBLE_DEVICES\"]=\"1\";print(subprocess.run([\"sh\",\"-c\",\"echo \$CUDA_VISIBLE_DEVICES\"],env={\"CUDA_VISIBLE_DEVICES\":\"5\",\"PATH\":\"/usr/bin:/bin\"},capture_output=True,text=True).stdout.strip(), os.environ[\"CUDA_VISIBLE_DEVICES\"])"' | sed "s/^/$1 pin-test /" ) & done; wait
rm -f /tmp/reserve-live.tgz
i=0
for s in $(ls seats | head -32); do
 n=$((i/8)); g=$((i%8)); set -- ${NODES[$n]}
 ./dispatch.sh $s $1 $2 $g 2>&1 | tail -1 &
 i=$((i+1)); sleep 0.5
done; wait; echo dispatched $i
