#!/bin/bash
# pushhead.sh WINNER   (AV)  Push a crowned head's complete base dir and fp32 master dir (from headapply/folds/WINNER/{base,master})
# into /root/liq/fleet/shared/cache/<hash>/ on EVERY endpoint in allowed_endpoints.txt, in parallel. Idempotent and resumable:
# rsync to a hidden .tmp dir, verify every file name+size against the source, then rename into place (so a final dir == complete).
# dispatch.sh and refill.py refuse a node until both final dirs exist. Public data only; no keys. Log: basepush-<hash8>/.
# Waits for all nodes; run it in the background (golive.sh does). Exit 0 only when every endpoint is complete.
set -uo pipefail
W=$1; R=/home/operator/sn120-liquid; F=$R/headapply/folds/$W
BH=$(python3 -c "import json;print(json.load(open('$F/fold.json'))['base_hash'])")
MH=$(python3 -c "import json;print(json.load(open('$F/fold.json'))['master_digest'])")
L=$R/basepush-${BH:0:8}; mkdir -p $L
D=/root/liq/fleet/shared/cache
one() {  # one HOST PORT
  local H=$1 P=$2 SSHO="ssh -p $2 -o BatchMode=yes -o ConnectTimeout=20 -o UserKnownHostsFile=$R/known_hosts_nodes" rc=1
  for pair in "base:$BH" "master:$MH"; do
    local kind=${pair%%:*} hash=${pair#*:} src=$F/${pair%%:*}
    local want=$(cd $src && stat -c '%n %s' * | sort)
    for try in 1 2 3 4 5 6; do
      have=$($SSHO root@$H "cd $D/$hash 2>/dev/null && stat -c '%n %s' * | sort") 
      if [ "$have" = "$want" ]; then echo "$(date -u +%FT%TZ) $H:$P $kind complete"; rc=0; break; fi
      free=$($SSHO root@$H "df -BG --output=avail $D | tail -1 | tr -dc 0-9"); 
      if [ -n "$free" ] && [ "$free" -lt 45 ]; then echo "$(date -u +%FT%TZ) $H:$P $kind NOT STARTED: only ${free}G free"; rc=2; break; fi
      echo "$(date -u +%FT%TZ) $H:$P $kind copy try $try"
      rsync -a --partial -e "$SSHO" $src/ root@$H:$D/.$hash.tmp/ || { sleep 20; continue; }
      tmpl=$($SSHO root@$H "cd $D/.$hash.tmp && stat -c '%n %s' * | sort")
      if [ "$tmpl" = "$want" ]; then $SSHO root@$H "test -e $D/$hash || mv $D/.$hash.tmp $D/$hash"; else echo "$(date -u +%FT%TZ) $H:$P $kind size mismatch after copy"; fi
    done
    [ "$rc" = 0 ] || { echo "$(date -u +%FT%TZ) $H:$P $kind FAILED"; return 1; }
    rc=1
  done
  echo "$(date -u +%FT%TZ) $H:$P READY"
}
pids=(); for e in $(cat $R/allowed_endpoints.txt); do one ${e%:*} ${e#*:} >> $L/$W-${e%:*}-${e#*:}.log 2>&1 & pids+=($!); done
bad=0; for p in "${pids[@]}"; do wait $p || bad=1; done
echo "$(date -u +%FT%TZ) pushhead $W done bad=$bad" >> $L/summary.log; exit $bad
