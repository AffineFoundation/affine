#!/bin/bash
# (code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13)
# pushhead_fold.sh WINNER OLD_BASE_HASH OLD_MASTER_DIGEST   (AV)  Drop-in alternative to pushhead.sh: instead of rsyncing the new
# head's 54 GB (bf16 base + fp32 master) to every eval node, ship the winner's LoRA (~130 MB) + fold.json + node_fold.py and fold
# the OLD head (already in the node cache) into the new one ON the node (same FIXED_ORDER / REFERENCE / CPU kernel as fold_local.py).
# Per allowed endpoint, in parallel:
#   both final dirs already complete (name+size listing == AV folds/WINNER/{base,master})            -> READY
#   else cache/OLD_MASTER_DIGEST + cache/OLD_BASE_HASH present -> node_fold.py into cache/.fold-<base8>.tmp, verify ids + per-file
#        sha256 (fold.json) + listing, rename into cache/<base_hash> and cache/<master_digest> (only if absent)  -> READY (fold)
#   ANY failure (old dirs missing, mismatch, exception, timeout, ssh)  -> the pushhead.sh rsync copy for that endpoint (one_copy)
# Same contract as pushhead.sh: final dir == complete; log dir basepush-<base8>/; summary.log line "pushhead WINNER done bad=N";
# exit 0 only when every endpoint is complete. Per-endpoint timing is printed at the end (TIMING lines).
# Logs name endpoints by a label (ep<NN>-<sha6 of host:port>), never by address. Public data only; no keys. UTC only.
set -uo pipefail
W=${1:?usage: pushhead_fold.sh WINNER OLD_BASE_HASH OLD_MASTER_DIGEST}; OB=${2:?old base hash}; OM=${3:?old master digest}
[[ $W =~ ^[A-Za-z0-9_-]+$ ]] || { echo "bad winner name"; exit 2; }
[[ $OB =~ ^[0-9a-f]{16,128}$ && $OM =~ ^[0-9a-f]{16,128}$ ]] || { echo "bad old hash/digest"; exit 2; }
R=/home/operator/sn120-liquid; F=$R/headapply/folds/$W; LD=$R/loras/$W
HERE=$(cd "$(dirname "$0")" && pwd); NF=${NODE_FOLD_PY:-$HERE/node_fold.py}
[ -f "$F/fold.json" ] && [ -d "$F/base" ] && [ -d "$F/master" ] || { echo "no complete fold dir for $W"; exit 2; }
BH=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['base_hash'])" "$F/fold.json")
MH=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['master_digest'])" "$F/fold.json")
L=$R/basepush-${BH:0:8}; mkdir -p "$L"
D=/root/liq/fleet/shared/cache; NFD=/root/liq/fold-$W
WANT_B=$(cd "$F/base" && stat -c '%n %s' -- * | sort); WANT_M=$(cd "$F/master" && stat -c '%n %s' -- * | sort)
# stage: adapter files only + fold.json + node_fold.py + the AV listings the node must reproduce
STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
NODE_FOLD=1
if [ -f "$NF" ] && [ -f "$LD/adapter_model.safetensors" ] && [ -f "$LD/adapter_config.json" ]; then
  mkdir -p "$STAGE/lora" && cp "$LD/adapter_model.safetensors" "$LD/adapter_config.json" "$STAGE/lora/" && cp "$F/fold.json" "$NF" "$STAGE/" \
    && printf '%s\n' "$WANT_B" > "$STAGE/want_base.txt" && printf '%s\n' "$WANT_M" > "$STAGE/want_master.txt" || NODE_FOLD=0
  RANK=$(python3 -c "import json,sys;print(int(json.load(open(sys.argv[1]))['r']))" "$LD/adapter_config.json") || NODE_FOLD=0
else
  NODE_FOLD=0
fi
[ "$NODE_FOLD" = 1 ] || echo "$(date -u +%FT%TZ) node fold unavailable (missing LoRA adapter files or node_fold.py); every endpoint uses the rsync copy"
ssho() { echo "ssh -p $1 -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o LogLevel=ERROR -o UserKnownHostsFile=$R/known_hosts_nodes"; }
one_copy() {  # one_copy HOST PORT LABEL -- pushhead.sh one(), unchanged except that lines name the endpoint label
  local H=$1 LB=$3 SSHO rc=1 have free tmpl want kind hash src try
  SSHO=$(ssho "$2")
  for pair in "base:$BH" "master:$MH"; do
    kind=${pair%%:*}; hash=${pair#*:}; src=$F/${pair%%:*}
    if [ "$kind" = base ]; then want=$WANT_B; else want=$WANT_M; fi
    for try in 1 2 3 4 5 6; do
      have=$($SSHO "root@$H" "cd $D/$hash 2>/dev/null && stat -c '%n %s' * | sort")
      if [ "$have" = "$want" ]; then echo "$(date -u +%FT%TZ) $LB $kind complete"; rc=0; break; fi
      free=$($SSHO "root@$H" "df -BG --output=avail $D | tail -1 | tr -dc 0-9")
      if [ -n "$free" ] && [ "$free" -lt 45 ]; then echo "$(date -u +%FT%TZ) $LB $kind NOT STARTED: only ${free}G free"; rc=2; break; fi
      echo "$(date -u +%FT%TZ) $LB $kind copy try $try"
      rsync -a --partial -e "$SSHO" "$src/" "root@$H:$D/.$hash.tmp/" || { sleep 20; continue; }
      tmpl=$($SSHO "root@$H" "cd $D/.$hash.tmp && stat -c '%n %s' * | sort")
      if [ "$tmpl" = "$want" ]; then $SSHO "root@$H" "test -e $D/$hash || mv $D/.$hash.tmp $D/$hash"; else echo "$(date -u +%FT%TZ) $LB $kind size mismatch after copy"; fi
    done
    [ "$rc" = 0 ] || { echo "$(date -u +%FT%TZ) $LB $kind FAILED"; return 1; }
    rc=1
  done
  return 0
}
one_fold() {  # one_fold HOST PORT LABEL -> writes $L/.res-$W-LABEL = "<mode> <rc> <seconds>"
  local H=$1 P=$2 LB=$3 SSHO t0 hb hm mode=copy rc=1 frc
  SSHO=$(ssho "$P"); t0=$(date +%s)
  hb=$($SSHO "root@$H" "cd $D/$BH 2>/dev/null && stat -c '%n %s' * | sort"); hm=$($SSHO "root@$H" "cd $D/$MH 2>/dev/null && stat -c '%n %s' * | sort")
  if [ "$hb" = "$WANT_B" ] && [ "$hm" = "$WANT_M" ]; then
    echo "$(date -u +%FT%TZ) $LB both dirs already complete"; mode=already; rc=0
  elif [ "$NODE_FOLD" = 1 ] && $SSHO "root@$H" "test -d $D/$OM && test -d $D/$OB"; then
    echo "$(date -u +%FT%TZ) $LB old head present: folding the LoRA on the node"
    frc=0
    { tar -C "$STAGE" -cf - . | $SSHO "root@$H" "rm -rf $NFD && mkdir -p $NFD && tar -C $NFD -xf -"; } || frc=90
    [ $frc = 0 ] && { $SSHO "root@$H" "cd $NFD && PYTHONPATH=/root/liq/code/v2 timeout ${NODE_FOLD_TIMEOUT:-1500} /root/liq/venv/bin/python node_fold.py \
        --old-master $D/$OM --old-base $D/$OB --lora $NFD/lora --rank $RANK --fold-json $NFD/fold.json --want-base $NFD/want_base.txt \
        --want-master $NFD/want_master.txt --out-base $D/$BH --out-master $D/$MH --tmp $D/.fold-${BH:0:8}.tmp --lock $D/.fold-${BH:0:8}.lock" || frc=$?; }
    hb=$($SSHO "root@$H" "cd $D/$BH 2>/dev/null && stat -c '%n %s' * | sort"); hm=$($SSHO "root@$H" "cd $D/$MH 2>/dev/null && stat -c '%n %s' * | sort")
    if [ "$frc" = 0 ] && [ "$hb" = "$WANT_B" ] && [ "$hm" = "$WANT_M" ]; then
      echo "$(date -u +%FT%TZ) $LB base complete (fold)"; echo "$(date -u +%FT%TZ) $LB master complete (fold)"; mode=fold; rc=0
      $SSHO "root@$H" "rm -rf $NFD" || true
    else
      echo "$(date -u +%FT%TZ) $LB node fold failed (rc=$frc); falling back to the rsync copy"
    fi
  else
    echo "$(date -u +%FT%TZ) $LB old head dirs absent on the node (or node fold unavailable); rsync copy"
  fi
  if [ $rc != 0 ]; then mode=copy; one_copy "$H" "$P" "$LB" && rc=0; fi
  [ $rc = 0 ] && echo "$(date -u +%FT%TZ) $LB READY" || echo "$(date -u +%FT%TZ) $LB NOT READY"
  echo "$mode $rc $(( $(date +%s) - t0 ))" > "$L/.res-$W-$LB"
  return $rc
}
pids=(); labels=(); i=0
for e in $(cat $R/allowed_endpoints.txt); do
  i=$((i + 1)); LB=ep$(printf %02d $i)-$(printf %s "$e" | sha256sum | cut -c1-6); labels+=("$LB"); rm -f "$L/.res-$W-$LB"
  one_fold "${e%:*}" "${e#*:}" "$LB" >> "$L/$W-$LB.log" 2>&1 & pids+=($!)
done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
nf=0; nc=0; na=0
for LB in "${labels[@]}"; do
  read -r mode rc secs < "$L/.res-$W-$LB" 2>/dev/null || { mode=unknown; rc=1; secs=-1; }
  echo "TIMING $LB $mode rc=$rc ${secs}s"
  case $mode in fold) nf=$((nf + 1));; already) na=$((na + 1));; *) nc=$((nc + 1));; esac
done
echo "$(date -u +%FT%TZ) pushhead $W done bad=$bad" >> "$L/summary.log"
echo "$(date -u +%FT%TZ) pushhead_fold $W endpoints=${#labels[@]} folded=$nf already=$na copied=$nc bad=$bad" | tee -a "$L/summary.log"
exit $bad
