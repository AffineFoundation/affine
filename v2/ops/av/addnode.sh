#!/bin/bash
# addnode.sh HOST PORT: install reserve + GPU pin on a booted node, dispatch the next 8 undispatched prepared seats (AV side)
cd /home/operator/sn120-liquid; H=$1; P=$2
# NET-OF-GAMMA SPEND GATE (Jacob 2026-12-12 16:05Z): no gross node/GPU/$ cap for miner-paid eval runners and no queue wait. A NEW endpoint is refused only
# when net spend (gross Lium burn minus all gamma sent to us, rolling 24h; state/spend.json written every 90 s by the box nodeteardown) is >= the net cap.
# (History: gross 5/40 -> 10/72 nodes/GPUs and $300/h -> $400/h, all removed 16:05Z.) An already-listed endpoint may always be re-added.
if ! grep -qx "$H:$P" allowed_endpoints.txt; then
  python3 - <<EOF2 || exit 9
import json, sys
try: s = json.load(open("state/spend.json"))
except Exception: sys.exit(0)
net = s.get("net_spend_usd_h", s.get("lium_burn_usd_h", 0) - s.get("gamma_inflow_usd_h", 0))
if net >= s.get("net_cap_usd_h", 400):
    print("REFUSED: SN120 net-of-gamma spend cap", json.dumps(s)); sys.exit(9)
EOF2
fi
O="-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=known_hosts_nodes"
# Never leave a warming node eligible for dispatch; an ssh failure means the probe is not confirmed.
if { grep -qxF "$H:$P" allowed_endpoints.txt || grep -qxF "$H" allowed_nodes.txt; } && ! ssh -p $P $O root@$H "test -f /root/liq/.grader_probe_ok" 2>/dev/null; then
  exec 8>/home/operator/sn120-liquid/.dispatch.lock; flock 8
  TS=$(date -u +%Y%m%dT%H%M%SZ)-addnode-gate
  cp allowed_endpoints.txt allowed_endpoints.txt.bak-$TS
  cp allowed_nodes.txt allowed_nodes.txt.bak-$TS
  grep -vxF "$H:$P" allowed_endpoints.txt > allowed_endpoints.txt.addnode-gate; mv allowed_endpoints.txt.addnode-gate allowed_endpoints.txt
  grep -vxF "$H" allowed_nodes.txt > allowed_nodes.txt.addnode-gate; mv allowed_nodes.txt.addnode-gate allowed_nodes.txt
  flock -u 8; exec 8>&-
  echo "$H:$P removed from allowed_endpoints.txt and $H from allowed_nodes.txt pending grader probe (backups suffix $TS)"
fi
for i in $(seq 120); do ssh -p $P $O root@$H "grep -q boot_done /root/liq/boot.log" 2>/dev/null && break; sleep 30; done
ssh -p $P $O root@$H "grep -q boot_done /root/liq/boot.log" || { echo "$H boot not done"; exit 1; }
tar czf /tmp/rl-$H.tgz reserve-live
scp -q -P $P $O /tmp/rl-$H.tgz root@$H:/root/liq/reserve-live.tgz && scp -q -P $P $O sn120pin.py sn120pin.pth reapgpu.sh killseat.sh logkeep.sh root@$H:/root/liq/ && rm -f /tmp/rl-$H.tgz
ssh -p $P $O root@$H 'cd /root/liq && rm -rf reserve-live && tar xzf reserve-live.tgz && rm reserve-live.tgz && SP=$(venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()[\"purelib\"])") && cp sn120pin.py sn120pin.pth $SP/ && SN120_PIN_GPU=3 venv/bin/python -c "import os;print(\"pin\",os.environ[\"CUDA_VISIBLE_DEVICES\"])"'
./deploycode.sh $(readlink -f current-code) $H $P || exit 1; ssh -p $P $O root@$H "setsid nohup bash /root/liq/logkeep.sh >/dev/null 2>&1 < /dev/null &"
# WARM (05:10Z Dec 9): cold uv venv has no .pyc; 8 seats importing sympy at once made the grader pool miss its 20s limit -> false invalids. Precompile + probe grader first.
ssh -p $P $O root@$H "cd /root/liq && venv/bin/python -m compileall -q -j 0 venv/lib/python3.12/site-packages code/v2 >/dev/null 2>&1; cd code/v2 && SN120_RESERVE_DIR=/root/liq/reserve-live PYTHONPATH=. ../../venv/bin/python -c \"from sn120_v2.envs import math_grader; import sympy; print('warm_ok')\"" | grep -q warm_ok || { echo "$H warm failed"; exit 1; }
K=$(cat kingbank/CURRENT); ssh -p $P $O root@$H "mkdir -p /root/liq/kingbank"; [ -f kingbank/$K/bank.json ] && scp -q -P $P $O kingbank/$K/bank.json root@$H:/root/liq/kingbank/$K.json  # SN120HOTFIX L king bank
for BD in kingbank/$K-s4000*; do [ -f $BD/PUSHED ] && scp -q -P $P $O $BD/bank.json root@$H:/root/liq/kingbank/$(basename $BD).json; done  # SEQ-Balanced 4000-task banks (K=2 legacy, -k8 default, -k16 deepened; AFF-154)
NG=$(ssh -p $P $O root@$H "nvidia-smi --query-gpu=index --format=csv,noheader,nounits" | awk 'NF{n++} END{print n+0}')
[ "$NG" -ge 1 ] || { echo "$H no GPUs visible"; exit 1; }
# GRADER PROBE: simulate one full concurrent grader seat per GPU; every worker must finish within the official limit.
scp -q -P $P $O grader_probe.py root@$H:/root/liq/grader_probe.py || { echo "$H probe copy failed"; exit 1; }
probe_ok=0
for attempt in $(seq 10); do
  probe_dir=$(mktemp -d /tmp/addnode-probe-$H.XXXXXX) || exit 1
  for j in $(seq "$NG"); do
    ssh -p $P $O root@$H "cd /root/liq/code/v2 && SN120_RESERVE_DIR=/root/liq/reserve-live PYTHONPATH=. ../../venv/bin/python /root/liq/grader_probe.py" >"$probe_dir/$j" 2>&1 &
  done
  wait
  probe_ok=1
  for j in $(seq "$NG"); do grep -qx probe_ok "$probe_dir/$j" || probe_ok=0; done
  rm -rf "$probe_dir"
  [ "$probe_ok" -eq 1 ] && break
  [ "$attempt" -lt 10 ] && sleep 30
done
[ "$probe_ok" -eq 1 ] || { echo "$H grader probe failed"; exit 1; }
ssh -p $P $O root@$H "touch /root/liq/.grader_probe_ok" || { echo "$H grader probe marker failed"; exit 1; }
exec 9>/home/operator/sn120-liquid/.dispatch.lock; flock 9
TS=$(date -u +%Y%m%dT%H%M%SZ)-addnode-gate
if ! grep -qxF "$H:$P" allowed_endpoints.txt; then
  cp allowed_endpoints.txt allowed_endpoints.txt.bak-$TS
  echo "$H:$P" >> allowed_endpoints.txt
  echo "$H:$P added to allowed_endpoints.txt after grader probe"
fi
if ! grep -qxF "$H" allowed_nodes.txt; then
  cp allowed_nodes.txt allowed_nodes.txt.bak-$TS
  echo "$H" >> allowed_nodes.txt
  echo "$H added to allowed_nodes.txt after grader probe"
fi
picks=$(comm -23 <(ls seats | sort) <(python3 -c "
import json
for l in open('assignments.jsonl'):
    d=json.loads(l)
    if 'seat' in d and 'host' in d: print(d['seat'])" | sort -u) | head -$NG)
g=0; for s in $picks; do ./dispatch.sh $s $H $P $g 2>&1 | tail -1 & g=$((g+1)); sleep 15; done
wait; flock -u 9; echo "$H dispatched $g"
