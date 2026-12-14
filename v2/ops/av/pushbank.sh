#!/bin/bash
# pushbank.sh HEAD8: push kingbank/HEAD8/bank.json to every LIVE endpoint (allowed_endpoints.txt, host:port)
cd "${PUSHBANK_ROOT:-/home/operator/sn120-liquid}" || exit 1; K=${1:-$(cat kingbank/CURRENT)}; [ -f kingbank/$K/bank.json ] || { echo "no bank $K"; exit 1; }
case $K in *[!A-Za-z0-9_.-]*|'') echo "invalid bank name"; exit 1;; esac
new_k=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["null_outcomes"]))' "kingbank/$K/bank.json") || exit 1
O="-o BatchMode=yes -o ConnectTimeout=20 -o UserKnownHostsFile=known_hosts_nodes"
rc=0
for hp in $(cat allowed_endpoints.txt); do h=${hp%:*}; P=${hp#*:}
 old_k=$(ssh -p $P $O root@$h "PY=/root/liq/venv/bin/python; [ -x \$PY ] || PY=python3; \$PY -c 'import json,os,sys; p=sys.argv[1]; print(len(json.load(open(p))[\"null_outcomes\"]) if os.path.exists(p) else \"MISSING\")' /root/liq/kingbank/$K.json") || { echo "FAILED $h:$P"; rc=1; continue; }
 if [ "$old_k" != MISSING ] && [[ ! $old_k =~ ^[0-9]+$ ]]; then echo "FAILED $h:$P"; rc=1; continue; fi
 if [ "$old_k" != MISSING ] && [ "$old_k" != "$new_k" ] && [ "$FORCE_INPLACE" != 1 ]; then
  echo "REFUSED $h:$P: $K on node has K=$old_k, new has K=$new_k; push a deeper bank under ${K%%-*}-s4000-k$new_k instead"; rc=1; continue
 fi
 scp -q -P $P $O kingbank/$K/bank.json root@$h:/root/liq/kingbank/$K.json.tmp && ssh -p $P $O root@$h "mv /root/liq/kingbank/$K.json.tmp /root/liq/kingbank/$K.json" && echo "pushed $h:$P" || { echo "FAILED $h:$P"; rc=1; }
done
exit $rc
