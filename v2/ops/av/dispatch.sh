#!/bin/bash
[ -e /home/operator/sn120-liquid/EPOCH_PAUSED ] && { echo "dispatch held: EPOCH_PAUSED (epoch cutover)" >&2; exit 0; }
# dispatch.sh SEAT_ID HOST PORT GPU  -- push one prepared seat to one GPU of a node and start it (AV side)
# (code-seq-mc-20261214 / crown-atomic, Validator 2026-12-14): DISPATCH_FROZEN refusal (exit 9); SEQ_MC_ENABLED -> per-seat SEQ cutoff env.
set -euo pipefail
SID=$1; H=$2; P=$3; G=$4
R=/home/operator/sn120-liquid; S=$R/seats/$SID; W=/root/liq/seats/$SID
# crown freeze (crownfreeze.py): a SEQ crown was decided on the current head; nothing new starts until golive/swap_seats or unfreeze.
if [ -f $R/DISPATCH_FROZEN ]; then echo "dispatch refused: crown freeze in effect ($(cat $R/DISPATCH_FROZEN))" >&2; exit 9; fi
# endpoint allowlist (stale ports / released nodes): refuse to dispatch to an endpoint not in allowed_endpoints.txt
if [ -f $R/allowed_endpoints.txt ] && ! grep -qx "$H:$P" $R/allowed_endpoints.txt; then echo "dispatch refused: $H:$P not in allowed_endpoints.txt" >&2; exit 3; fi
SSH="ssh -p $P -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$R/known_hosts_nodes root@$H"
sed -e "s#WORK/#$W/#g" -e "s#PODID#$H-$P#g" -e "s#GPUIDX#$G#g" $S/job.template.json > $S/job.json
IRT=$(python3 -c "import json;print(json.load(open('$S/seat.json'))['irt_snapshot_id'])")
# Cache guard (Dec 10 2026 22:25Z): never start a seat on a node whose shared cache lacks the seat head's complete base and fp32 master
# directories (rsync'd to a .tmp name and renamed into place only when complete, so presence == complete). Stops the 0.2 s ConfigError loop.
# Self-lifting: passes as soon as the directories exist on the node. Reversible: restore dispatch.sh.bak-2225z-cacheguard.
CHK=$(python3 -c "
import json
d=json.load(open('$S/job.template.json')); c=d['contract']; h=c['head']['head']; m=c['head']
t=[]
for root,files in (('/root/liq/fleet/shared/cache/'+h['base_hash'],m['base_files']),) + ((('/root/liq/fleet/shared/cache/'+h['base_fp32_master_digest'],m['master_files']),) if c['params'].get('eval_merged') else ()):
    t += ['test -f %s/%s' % (root, n) for n in sorted(files)]
print(' && '.join(t))")
BH=$(python3 -c "import json;print(json.load(open('$S/job.template.json'))['contract']['head']['head']['base_hash'][:8])")
MH=$(python3 -c "import json;print(json.load(open('$S/job.template.json'))['contract']['head']['head']['base_fp32_master_digest'][:8])")
if ! $SSH "$CHK"; then echo "dispatch refused: $H:$P does not yet have the complete base $BH / master $MH in /root/liq/fleet/shared/cache (copy pending); seat $SID left unstarted" >&2; exit 7; fi
# Jacob 2026-12-10 17:20 UTC: any available GPU may run an eval, but refuse a card whose memory cannot hold the training peak.
# Observed training reserved peak is 83212 MiB (uid 271). Require at least 90000 MiB total so an 80 GB card is not used.
MEMTOTAL=$($SSH "nvidia-smi --query-gpu=index,memory.total --format=csv,noheader,nounits" | awk -F, -v g="$G" '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==g) print $2}')
if [ -z "$MEMTOTAL" ]; then echo "dispatch refused: gpu$G on $H:$P has no memory reading" >&2; exit 6; fi
if [ "$MEMTOTAL" -lt 90000 ]; then echo "dispatch refused: gpu$G on $H:$P has ${MEMTOTAL} MiB, below the 90000 MiB needed to avoid an out-of-memory training run" >&2; exit 6; fi
$SSH "chmod +x /root/liq/reapgpu.sh /root/liq/killseat.sh 2>/dev/null; /root/liq/reapgpu.sh $G" || { echo "dispatch aborted: gpu$G on $H:$P is not free (live runner pinned or orphan memory not freed)" >&2; exit 5; }
$SSH "mkdir -p $W && chmod 700 $W"
scp -q -P $P -o BatchMode=yes -o UserKnownHostsFile=$R/known_hosts_nodes $S/job.json $S/batch.json root@$H:$W/
scp -q -P $P -o BatchMode=yes -o UserKnownHostsFile=$R/known_hosts_nodes $R/irt/$IRT.json root@$H:$W/irt.json
# code-seq-mc-20261214: with SEQ_MC_ENABLED, M = non-c seats in seats/ without a seat_finished event (running + waiting, this seat
# included), clamped 1..64; FWER from SEQ_MC_FWER (0.01..0.5, default 0.10); L = max(0.91, round(0.91 + 0.383 ln(0.10 M / FWER), 3)).
# The runner's decide.py reads SN120_SEQ_M / SN120_SEQ_FWER (SN120_SEQ_L is a cross-check). Without the flag nothing is passed (M=1).
MCENV=""; MCJSON=""
# Epoch gate (Jacob 2026-12-14 15:51 UTC): while EPOCH_OPEN exists only cohort seats of the open epoch start; epoch seats run the
# whole draw (SN120_SEQ_NO_EARLY_STOP=1, claim window off) and are marked running in the epoch state after start.
EPENV=""; EPSEAT=0
if [ -f $R/EPOCH_OPEN ]; then
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$S/seat.json')).get('epoch') else 1)" || { echo "dispatch refused: EPOCH_OPEN and $SID is not an epoch cohort seat" >&2; exit 4; }
fi
if python3 -c "import json,sys; sys.exit(0 if json.load(open('$S/seat.json')).get('no_early_stop') else 1)" 2>/dev/null; then EPENV="SN120_SEQ_NO_EARLY_STOP=1 SN120_SEQ_CLAIM_WINDOW=0"; EPSEAT=1; fi
if [ -f $R/SEQ_MC_ENABLED ] && [ $EPSEAT = 0 ]; then
  MC=$(python3 - "$R" <<'PY'
import json, math, os, sys
R = sys.argv[1]; fin = set()
for l in open(R + "/assignments.jsonl"):
    try: d = json.loads(l)
    except ValueError: continue
    if d.get("event") == "seat_finished" and d.get("seat"): fin.add(d["seat"])
m = sum(1 for n in os.listdir(R + "/seats") if not n.startswith(("c", ".")) and os.path.isdir(os.path.join(R, "seats", n)) and n not in fin)
m = min(max(m, 1), 64); f = 0.10
try:
    v = float(open(R + "/SEQ_MC_FWER").read().strip())
    if 0.01 <= v <= 0.5: f = v
except (OSError, ValueError): pass
print(m, repr(f), max(0.91, round(0.91 + 0.383 * math.log(0.10 / (f / m)), 3)))
PY
) || { echo "dispatch refused: SEQ_MC_ENABLED but the seat count / cutoff could not be computed; seat $SID left unstarted" >&2; exit 8; }
  read -r SEQM SEQF SEQL <<< "$MC"
  [[ "$SEQM" =~ ^[0-9]+$ && "$SEQF" =~ ^[0-9.]+$ && "$SEQL" =~ ^[0-9.]+$ ]] || { echo "dispatch refused: bad SEQ MC parameters; seat $SID left unstarted" >&2; exit 8; }
  MCENV="SN120_SEQ_M=$SEQM SN120_SEQ_FWER=$SEQF SN120_SEQ_L=$SEQL"; MCJSON=",\"seq_m\":$SEQM,\"seq_l\":$SEQL,\"seq_fwer\":$SEQF"
fi
$SSH "cd /root/liq/code/v2 && { CUDA_VISIBLE_DEVICES=$G SN120_LIQUID_PHYSICAL_GPU=$G SN120_LIQUID_SHARED=/root/liq/fleet/shared SN120_RESERVE_DIR=/root/liq/reserve-live SN120_LIQUID_ADMITTED_ON_AV=1 SN120_PIN_GPU=$G $MCENV $EPENV PYTHONPATH=. \$(test -f /root/liq/swe/swe_grade_refs_v1.jsonl.gz && echo env SN120_SWE_REFS=/root/liq/swe/swe_grade_refs_v1.jsonl.gz SN120_SWE_RELAY=http://127.0.0.1:18120) setsid nohup /root/liq/venv/bin/python -m sn120_v2.liquid.runner run --job $W/job.json --work $W > $W/runner.log 2>&1 < /dev/null & echo \$! > $W/pid; }; echo started $SID gpu$G"
# SWE (AFF-71 2026-12-11 23:30Z): when the node has the public SWE grade refs, the runner gets SN120_SWE_REFS + SN120_SWE_RELAY (AV relay via the
# sn120-swe-tunnels reverse tunnel); otherwise it starts exactly as before. Reversible: dispatch.sh.bak-20261211T2330Z-pre-sweA.
echo "{\"seat\":\"$SID\",\"host\":\"$H\",\"port\":$P,\"gpu\":$G,\"started_utc\":\"$(date -u +%FT%TZ)\"$MCJSON}" >> $R/assignments.jsonl
if [ $EPSEAT = 1 ]; then /home/operator/sn120-liquid/venv/bin/python $R/epoch/pkg/sn120_epoch/dispatch_gate.py --root $R mark-running --seat $SID || echo "WARN: epoch mark-running failed for $SID" >&2; fi
