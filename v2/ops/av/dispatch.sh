#!/bin/bash
[ -e /home/const/sn120-liquid/EPOCH_PAUSED ] && { echo "dispatch held: EPOCH_PAUSED (epoch cutover)" >&2; exit 0; }
# dispatch.sh SEAT_ID HOST PORT GPU  -- push one prepared seat to one GPU of a node and start it (AV side)  [TRAIN_GPUS]  -- optional comma list (e.g. 0,1,2): the GPUs this seat trains on (data parallel); GPU stays the serving GPU. Without it the script is unchanged.
# (code-seq-mc-20261214 / crown-atomic, Validator 2026-12-14): DISPATCH_FROZEN refusal (exit 9); SEQ_MC_ENABLED -> per-seat SEQ cutoff env.
set -euo pipefail
SID=$1; H=$2; P=$3; G=$4
MULTI=0; TRAIN_GPUS=$G
if [ $# -ge 5 ] && [ -n "$5" ] && [ "$5" != "$G" ]; then
  MULTI=1; TRAIN_GPUS=$5
  [[ "$TRAIN_GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "dispatch refused: TRAIN_GPUS '$TRAIN_GPUS' must be a comma list of GPU indices" >&2; exit 6; }
  IFS=, read -r -a TGL <<< "$TRAIN_GPUS"
  declare -A SEEN=()
  for t in "${TGL[@]}"; do
    [[ "$t" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "dispatch refused: bad GPU index '$t' in TRAIN_GPUS" >&2; exit 6; }
    [ -z "${SEEN[$t]:-}" ] || { echo "dispatch refused: GPU $t listed twice in TRAIN_GPUS" >&2; exit 6; }
    SEEN[$t]=1
  done
  [ -n "${SEEN[$G]:-}" ] || { echo "dispatch refused: serving GPU $G is not in TRAIN_GPUS $TRAIN_GPUS" >&2; exit 6; }
  [ ${#TGL[@]} -ge 2 ] || MULTI=0
fi
R=/home/const/sn120-liquid; S=$R/seats/$SID; W=/root/liq/seats/$SID
# crown freeze (crownfreeze.py): a SEQ crown was decided on the current head; nothing new starts until golive/swap_seats or unfreeze.
if [ -f $R/DISPATCH_FROZEN ]; then echo "dispatch refused: crown freeze in effect ($(cat $R/DISPATCH_FROZEN))" >&2; exit 9; fi
# endpoint allowlist (stale ports / released nodes): refuse to dispatch to an endpoint not in allowed_endpoints.txt
if [ -f $R/allowed_endpoints.txt ] && ! grep -qx "$H:$P" $R/allowed_endpoints.txt; then echo "dispatch refused: $H:$P not in allowed_endpoints.txt" >&2; exit 3; fi
SSH="ssh -p $P -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$R/known_hosts_nodes root@$H"
sed -e "s#WORK/#$W/#g" -e "s#PODID#$H-$P#g" -e "s#GPUIDX#$G#g" $S/job.template.json > $S/job.json
# Draw digest guard (2026-12-22): refuse to dispatch any epoch seat whose job.json draw digest differs from the epoch draw digest.
$R/venv/bin/python $R/epoch/pkg/sn120_epoch/dispatch_gate.py --root $R check-draw --seat $SID --job $S/job.json > /dev/null || exit 10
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
  # multi-GPU seat: node-side GPU claims (/root/liq/gpu-claims/gpuN, atomic mkdir under a flock) stop two seats sharing a GPU.
  # Claims of seats whose runner pid is dead, or whose seat dir is gone, are stale and removed; the same seat re-dispatching re-claims its GPUs.
  # claim script is base64-encoded so its quotes survive the ssh command line
  CLAIM_B64=c2V0IC11ClNJRD0iJDEiOyBMSVNUPSIkMiIKQz0vcm9vdC9saXEvZ3B1LWNsYWltczsgbWtkaXIgLXAgJEMKZXhlYyA5PiRDLy5sb2NrOyBmbG9jayAtdyA2MCA5IHx8IHsgZWNobyAiZ3B1IGNsYWltIGxvY2sgdGltZW91dCI7IGV4aXQgNTsgfQpORz0kKG52aWRpYS1zbWkgLS1xdWVyeS1ncHU9aW5kZXggLS1mb3JtYXQ9Y3N2LG5vaGVhZGVyIHwgd2MgLWwpCklGUz0sIHJlYWQgLXIgLWEgR1MgPDw8ICIkTElTVCIKZm9yIGcgaW4gIiR7R1NbQF19IjsgZG8KICBbICIkZyIgLWx0ICIkTkciIF0gfHwgeyBlY2hvICJncHUgJGcgb3V0IG9mIHJhbmdlIChub2RlIGhhcyAkTkcgR1BVcykiOyBleGl0IDY7IH0KICBtdD0kKG52aWRpYS1zbWkgLWkgIiRnIiAtLXF1ZXJ5LWdwdT1tZW1vcnkudG90YWwgLS1mb3JtYXQ9Y3N2LG5vaGVhZGVyLG5vdW5pdHMgfCB0ciAtZCAnICcpCiAgWyAtbiAiJG10IiBdICYmIFsgIiRtdCIgLWdlIDkwMDAwIF0gfHwgeyBlY2hvICJncHUgJGcgbWVtb3J5ICR7bXQ6LXVua25vd259IE1pQiBiZWxvdyA5MDAwMCI7IGV4aXQgNjsgfQpkb25lCiMgbGl2ZSA9IHJ1bm5lciBwaWQgYWxpdmUuIEEgc2VhdCB0aGF0IHdhcyBjbGFpbWVkIGJ1dCBoYXMgbm90IHdyaXR0ZW4gaXRzIHBpZCB5ZXQgY291bnRzIGFzIGxpdmUgZm9yIFNOMTIwX0NMQUlNX0dSQUNFX1MgKGRlZmF1bHQgOTAwIHMpLAojIHNvIGEgc2Vjb25kIGRpc3BhdGNoIGNhbm5vdCB0YWtlIGl0cyBHUFUgaW4gdGhlIHdpbmRvdyBiZXR3ZWVuIHRoZSBjbGFpbSBhbmQgdGhlIHJ1bm5lciBzdGFydC4gQSBzZWF0IGRpciByZW1vdmVkIGJ5IHJlZmlsbCBjb3VudHMgYXMgZGVhZC4KbGl2ZSgpIHsgbG9jYWwgZD0vcm9vdC9saXEvc2VhdHMvJDEgcCBjIGFnZTsgaWYgWyAhIC1kICIkZCIgXTsgdGhlbiByZXR1cm4gMTsgZmkKICBpZiBbIC1mICRkL3BpZCBdOyB0aGVuIHA9JChjYXQgJGQvcGlkKTsgWyAtbiAiJHAiIF0gfHwgcmV0dXJuIDA7IGtpbGwgLTAgIiRwIiAyPi9kZXYvbnVsbDsgcmV0dXJuOyBmaQogIGZvciBjIGluICRDL2dwdSo7IGRvIFsgIiQoY2F0ICRjL3NlYXQgMj4vZGV2L251bGwpIiA9ICIkMSIgXSB8fCBjb250aW51ZTsgYWdlPSQoKCAkKGRhdGUgKyVzKSAtICQoc3RhdCAtYyAlWSAkYykgKSk7IFsgIiRhZ2UiIC1sdCAiJHtTTjEyMF9DTEFJTV9HUkFDRV9TOi05MDB9IiBdICYmIHJldHVybiAwOyBkb25lOyByZXR1cm4gMTsgfQpmb3IgZyBpbiAiJHtHU1tAXX0iOyBkbwogIGlmIFsgLWQgJEMvZ3B1JGcgXTsgdGhlbgogICAgbz0kKGNhdCAkQy9ncHUkZy9zZWF0IDI+L2Rldi9udWxsIHx8IGVjaG8gIj8iKQogICAgaWYgWyAiJG8iID0gIiRTSUQiIF0gJiYgbGl2ZSAiJG8iOyB0aGVuIGVjaG8gImdwdSAkZyBpcyBjbGFpbWVkIGJ5IHRoaXMgc2VhdCAkU0lELCBzdGlsbCBydW5uaW5nIjsgZXhpdCA1CiAgICBlbGlmIFsgIiRvIiA9ICIkU0lEIiBdOyB0aGVuIHJtIC1yZiAkQy9ncHUkZwogICAgZWxpZiBsaXZlICIkbyI7IHRoZW4gZWNobyAiZ3B1ICRnIGlzIGNsYWltZWQgYnkgbGl2ZSBzZWF0ICRvIjsgZXhpdCA1CiAgICBlbHNlIHJtIC1yZiAkQy9ncHUkZzsgZmkKICBmaQpkb25lCiMgYSBzZWF0IHJlLWRpc3BhdGNoZWQgb250byBvdGhlciBHUFVzOiBkcm9wIGl0cyBvd24gY2xhaW1zIG9uIEdQVXMgaXQgbm8gbG9uZ2VyIHVzZXMgKG9ubHkgcmVhY2hlZCB3aGVuIGl0IGlzIG5vdCBsaXZlKQpmb3IgZCBpbiAkQy9ncHUqOyBkbwogIFsgLWQgIiRkIiBdIHx8IGNvbnRpbnVlCiAgbz0kKGNhdCAkZC9zZWF0IDI+L2Rldi9udWxsIHx8IGVjaG8gIj8iKQogIGlmIFsgIiRvIiA9ICIkU0lEIiBdOyB0aGVuCiAgICBrZWVwPTA7IGZvciBnIGluICIke0dTW0BdfSI7IGRvIFsgIiRkIiA9ICIkQy9ncHUkZyIgXSAmJiBrZWVwPTE7IGRvbmUKICAgIFsgJGtlZXAgPSAxIF0gfHwgcm0gLXJmICIkZCIKICBmaQpkb25lCmNsYWltZWQ9IiIKZm9yIGcgaW4gIiR7R1NbQF19IjsgZG8KICBta2RpciAkQy9ncHUkZyAyPi9kZXYvbnVsbCB8fCB7IGVjaG8gImdwdSAkZyBjbGFpbWVkIGNvbmN1cnJlbnRseSI7IGZvciBjIGluICRjbGFpbWVkOyBkbyBybSAtcmYgJEMvZ3B1JGM7IGRvbmU7IGV4aXQgNTsgfQogIGVjaG8gIiRTSUQiID4gJEMvZ3B1JGcvc2VhdDsgY2xhaW1lZD0iJGNsYWltZWQgZ3B1JGciCmRvbmUKIyB0aGUgc2VhdCBkaXIgbWFya3MgdGhlIGNsYWltIGFzIHN0YXJ0ZWQ7IG9uY2UgcmVmaWxsIHJlbW92ZXMgdGhlIGRpciB0aGUgY2xhaW0gaXMgc3RhbGUKbWtkaXIgLXAgL3Jvb3QvbGlxL3NlYXRzLyRTSUQKZWNobyAiY2xhaW1lZCAkTElTVCBmb3IgJFNJRCI=
if [ $MULTI = 0 ]; then
MEMTOTAL=$($SSH "nvidia-smi --query-gpu=index,memory.total --format=csv,noheader,nounits" | awk -F, -v g="$G" '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==g) print $2}')
if [ -z "$MEMTOTAL" ]; then echo "dispatch refused: gpu$G on $H:$P has no memory reading" >&2; exit 6; fi
if [ "$MEMTOTAL" -lt 90000 ]; then echo "dispatch refused: gpu$G on $H:$P has ${MEMTOTAL} MiB, below the 90000 MiB needed to avoid an out-of-memory training run" >&2; exit 6; fi
  # single-GPU seat: honour node-side claims of multi-GPU seats (a legacy node without /root/liq/gpu-claims behaves as before), then claim GPU $G.
  if ! OUT=$($SSH "echo $CLAIM_B64 | base64 -d | bash -s -- '$SID' '$G'" 2>&1); then
    echo "dispatch refused: $OUT" >&2
    case "$OUT" in *"out of range"*|*"below 90000"*) exit 6;; *) exit 5;; esac
  fi
$SSH "chmod +x /root/liq/reapgpu.sh /root/liq/killseat.sh 2>/dev/null; /root/liq/reapgpu.sh $G" || { $SSH "[ \"\$(cat /root/liq/gpu-claims/gpu$G/seat 2>/dev/null)\" = '$SID' ] && rm -rf /root/liq/gpu-claims/gpu$G" || true; echo "dispatch aborted: gpu$G on $H:$P is not free (live runner pinned or orphan memory not freed)" >&2; exit 5; }
else
  if ! OUT=$($SSH "echo $CLAIM_B64 | base64 -d | bash -s -- '$SID' '$TRAIN_GPUS'" 2>&1); then
    echo "dispatch refused: $OUT" >&2
    case "$OUT" in *"out of range"*|*"below 90000"*) exit 6;; *) exit 5;; esac
  fi
  for t in "${TGL[@]}"; do
    $SSH "chmod +x /root/liq/reapgpu.sh /root/liq/killseat.sh 2>/dev/null; /root/liq/reapgpu.sh $t" || {
      $SSH "for g in \$(echo $TRAIN_GPUS | tr , ' '); do [ \"\$(cat /root/liq/gpu-claims/gpu\$g/seat 2>/dev/null)\" = '$SID' ] && rm -rf /root/liq/gpu-claims/gpu\$g; done" || true
      echo "dispatch aborted: gpu$t on $H:$P is not free (live runner or orphan memory)" >&2; exit 5; }
  done
fi
# Seat-folder safety guard: never start into an existing seat folder or one named by a live process.
$SSH "if [ -n \"\$(ls -A $W 2>/dev/null)\" ] || pgrep -f 'sn120_v2[.]liquid[.]runner.*'$W >/dev/null 2>&1; then echo 'dispatch refused: seat dir $W non-empty or live runner names it' >&2; exit 6; fi; mkdir -p $W && chmod 700 $W"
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
  # Start window (Jacob 2026-12-15 pt1434u): no epoch seat starts after the window; it is carried to the next epoch instead.
  $R/venv/bin/python $R/epoch/start_window.py check --seat $SID || { echo "dispatch refused: start window closed; $SID carried, not started late" >&2; exit 4; }
fi
if python3 -c "import json,sys; sys.exit(0 if json.load(open('$S/seat.json')).get('no_early_stop') else 1)" 2>/dev/null; then EPENV="SN120_SEQ_NO_EARLY_STOP=1 SN120_SEQ_CLAIM_WINDOW=0"; EPSEAT=1; fi
# Concurrent epochs (epoch/CONCURRENT.md): the pod defers the king comparison to the epoch close (no king bank on the pod).
if [ $EPSEAT = 1 ] && python3 -c "import json,sys; sys.exit(0 if json.load(open('$S/seat.json')).get('defer_king') else 1)" 2>/dev/null; then EPENV="$EPENV SN120_EPOCH_DEFER_KING=1"; fi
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
if [ $MULTI = 0 ]; then
$SSH "cd /root/liq/code/v2 && { CUDA_VISIBLE_DEVICES=$G SN120_LIQUID_PHYSICAL_GPU=$G SN120_LIQUID_SHARED=/root/liq/fleet/shared SN120_RESERVE_DIR=/root/liq/reserve-live SN120_LIQUID_ADMITTED_ON_AV=1 SN120_PIN_GPU=$G $MCENV $EPENV PYTHONPATH=. \$(test -f /root/liq/swe/swe_grade_refs_v1.jsonl.gz && echo env SN120_SWE_REFS=/root/liq/swe/swe_grade_refs_v1.jsonl.gz SN120_SWE_RELAY=http://127.0.0.1:18120) setsid nohup /root/liq/venv/bin/python -m sn120_v2.liquid.runner run --job $W/job.json --work $W > $W/runner.log 2>&1 < /dev/null & echo \$! > $W/pid; }; echo started $SID gpu$G"
else
  $SSH "cd /root/liq/code/v2 && { CUDA_VISIBLE_DEVICES=$G SN120_LIQUID_PHYSICAL_GPU=$G SN120_LIQUID_TRAIN_GPUS=$TRAIN_GPUS SN120_LIQUID_SHARED=/root/liq/fleet/shared SN120_RESERVE_DIR=/root/liq/reserve-live SN120_LIQUID_ADMITTED_ON_AV=1 $MCENV $EPENV PYTHONPATH=. \$(test -f /root/liq/swe/swe_grade_refs_v1.jsonl.gz && echo env SN120_SWE_REFS=/root/liq/swe/swe_grade_refs_v1.jsonl.gz SN120_SWE_RELAY=http://127.0.0.1:18120) setsid nohup /root/liq/venv/bin/python -m sn120_v2.liquid.runner run --job $W/job.json --work $W > $W/runner.log 2>&1 < /dev/null & echo \$! > $W/pid; }; echo started $SID gpu$G"
fi
# SWE (AFF-71 2026-12-11 23:30Z): when the node has the public SWE grade refs, the runner gets SN120_SWE_REFS + SN120_SWE_RELAY (AV relay via the
# sn120-swe-tunnels reverse tunnel); otherwise it starts exactly as before. Reversible: dispatch.sh.bak-20261211T2330Z-pre-sweA.
REC_TG=""; [ $MULTI = 1 ] && REC_TG=",\"train_gpus\":\"$TRAIN_GPUS\""
echo "{\"seat\":\"$SID\",\"host\":\"$H\",\"port\":$P,\"gpu\":$G,\"started_utc\":\"$(date -u +%FT%TZ)\"$MCJSON$REC_TG}" >> $R/assignments.jsonl
if [ $EPSEAT = 1 ]; then /home/const/sn120-liquid/venv/bin/python $R/epoch/pkg/sn120_epoch/dispatch_gate.py --root $R mark-running --seat $SID || echo "WARN: epoch mark-running failed for $SID" >&2; fi
