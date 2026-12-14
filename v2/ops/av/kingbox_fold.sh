#!/bin/bash
# (code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13)
# kingbox_fold.sh WINNER [OLD_BASE_HASH OLD_MASTER_DIGEST]   (AV)  Put the new head's bf16 base on the king box by folding the
# winner's LoRA into the king box's own copy of the OLD head (fp32 master /root/dl/master-<digest8> + base /root/dl/base-<base8>),
# instead of fetching 18 GB from public read links.
#   new base /root/dl/base-<base8> (+ master /root/dl/master-<master8>) already complete              -> READY
#   old master + old base present -> node_fold.py (same kernel/verification as pushhead_fold.sh)       -> READY (fold)
#   else / on ANY fold failure -> rsync the new base from AV headapply/folds/WINNER/base (foreground) and the new master
#        in the BACKGROUND (so the NEXT crown can fold locally).                                          -> READY (copy)
# The master is kept for the next crown either way. Old hashes default to AV headapply/heads/<kingbank/CURRENT>/{base,master}/cache/*.
# King box command prefix: env KB_SSH (e.g. "ssh -p N -i KEY root@HOST"), else $R/kb_ssh.env, else built from
# /home/operator/sn120-generator/config.json (the same target scorer-pod-watch.py uses). Exit 0 = new base complete on the king box.
# Final dir == complete (tmp + verify + rename). Never prints addresses or secrets. UTC only.
set -uo pipefail
W=${1:?usage: kingbox_fold.sh WINNER [OLD_BASE_HASH OLD_MASTER_DIGEST]}
[[ $W =~ ^[A-Za-z0-9_-]+$ ]] || { echo "bad winner name"; exit 2; }
R=/home/operator/sn120-liquid; HA=$R/headapply; F=$HA/folds/$W; LD=$R/loras/$W
HERE=$(cd "$(dirname "$0")" && pwd); NF=${NODE_FOLD_PY:-$HERE/node_fold.py}
ts() { date -u +%FT%TZ; }; say() { echo "$(ts) kingbox_fold $*"; }
T0=$(date +%s)
[ -f "$F/fold.json" ] && [ -d "$F/base" ] && [ -d "$F/master" ] || { say "no complete fold dir for $W"; exit 2; }
OLD8=$(cat $R/kingbank/CURRENT 2>/dev/null || true)
OB=${2:-$(ls "$HA/heads/$OLD8/base/cache" 2>/dev/null | head -1)}; OM=${3:-$(ls "$HA/heads/$OLD8/master/cache" 2>/dev/null | head -1)}
BH=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['base_hash'])" "$F/fold.json")
MH=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['master_digest'])" "$F/fold.json")
B8=${BH:0:8}; M8=${MH:0:8}; KBASE=/root/dl/base-$B8; KMASTER=/root/dl/master-$M8
WANT_B=$(cd "$F/base" && stat -c '%n %s' -- * | sort); WANT_M=$(cd "$F/master" && stat -c '%n %s' -- * | sort)
# --- king box ssh prefix (kept in an array; never echoed) ---
if [ -z "${KB_SSH:-}" ] && [ -f $R/kb_ssh.env ]; then . $R/kb_ssh.env; fi
if [ -z "${KB_SSH:-}" ]; then
  KB_SSH=$(python3 - <<'EOF'
import json, shlex
c = json.load(open('/home/operator/sn120-generator/config.json'))['ssh']
print(' '.join(shlex.quote(x) for x in ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=20',
      '-o', 'IdentitiesOnly=yes', '-o', 'ServerAliveInterval=30', '-o', 'LogLevel=ERROR', '-i', c['key_path'], '-p', str(c['port']),
      '%s@%s' % (c.get('user', 'root'), c['host'])]))
EOF
) || { say "cannot build the king box ssh command"; exit 2; }
fi
eval "KBA=($KB_SSH)"
kb() { "${KBA[@]}" "$@"; }
kb_list() { kb "cd $1 2>/dev/null && stat -c '%n %s' * | sort"; }
RSH=$(mktemp "$R/.kb_rsh.XXXXXX"); trap 'rm -f "$RSH"; rm -rf "${STAGE:-}"' EXIT
printf '#!/bin/bash\n# rsync remote shell for the king box: drop rsync'"'"'s host argument, run the rest through KB_SSH\nshift\nexec %s "$@"\n' "$KB_SSH" > "$RSH"; chmod 700 "$RSH"
# kb_rsync SRC_DIR FINAL_DIR WANT -> rsync to FINAL's hidden .tmp, verify listing, rename into place (only if absent)
kb_rsync() {
  local src=$1 dst=$2 want=$3 tmp have try
  tmp=$(dirname "$dst")/.$(basename "$dst").tmp
  for try in 1 2 3 4; do
    [ "$(kb_list "$dst")" = "$want" ] && return 0
    rsync -a --partial -e "$RSH" "$src/" "kb:$tmp/" || { sleep 20; continue; }
    have=$(kb_list "$tmp")
    if [ "$have" = "$want" ]; then kb "test -e $dst || mv $tmp $dst"; else say "listing mismatch after copy to $(basename "$dst") (try $try)"; fi
  done
  [ "$(kb_list "$dst")" = "$want" ]
}
bg_master() {  # copy the new master in the background so the next crown can fold on the king box
  [ "$(kb_list "$KMASTER")" = "$WANT_M" ] && { say "master-$M8 already complete"; return 0; }
  local BRSH; BRSH=$(mktemp "$R/.kb_rsh.XXXXXX"); cp "$RSH" "$BRSH"
  ( RSH=$BRSH; trap 'rm -f "$BRSH"' EXIT
    if kb_rsync "$F/master" "$KMASTER" "$WANT_M"; then say "background master-$M8 copy complete"; else say "background master-$M8 copy FAILED"; fi
  ) >> "$R/kingbox-master-$M8.log" 2>&1 < /dev/null &
  disown || true
  say "new master copy to the king box started in background (log kingbox-master-$M8.log)"
}
if [ "$(kb_list "$KBASE")" = "$WANT_B" ]; then
  say "base-$B8 already complete on the king box"; bg_master; echo "STEP kingbox_fold_ready $(( $(date +%s) - T0 ))s"; exit 0
fi
FOLD=0
if [[ $OB =~ ^[0-9a-f]{16,128}$ && $OM =~ ^[0-9a-f]{16,128}$ ]] && [ -f "$NF" ] && [ -f "$LD/adapter_model.safetensors" ] && [ -f "$LD/adapter_config.json" ] \
   && kb "test -d /root/dl/master-${OM:0:8} && test -d /root/dl/base-${OB:0:8}"; then
  FOLD=1
fi
if [ $FOLD = 1 ]; then
  say "old head present on the king box (base-${OB:0:8}, master-${OM:0:8}): folding $W there"
  STAGE=$(mktemp -d); NFD=/root/dl/fold-$W; frc=0
  mkdir -p "$STAGE/lora" && cp "$LD/adapter_model.safetensors" "$LD/adapter_config.json" "$STAGE/lora/" && cp "$F/fold.json" "$NF" "$STAGE/" \
    && printf '%s\n' "$WANT_B" > "$STAGE/want_base.txt" && printf '%s\n' "$WANT_M" > "$STAGE/want_master.txt" || frc=91
  [ $frc = 0 ] && { tar -C "$STAGE" -cf - . | kb "rm -rf $NFD && mkdir -p $NFD && tar -C $NFD -xf -"; } || { [ $frc = 0 ] && frc=90; }
  [ $frc = 0 ] && { kb "cd $NFD && PYTHONPATH=/root/gen/src timeout ${NODE_FOLD_TIMEOUT:-1500} /root/venv/bin/python node_fold.py \
      --old-master /root/dl/master-${OM:0:8} --old-base /root/dl/base-${OB:0:8} --lora $NFD/lora --fold-json $NFD/fold.json \
      --want-base $NFD/want_base.txt --want-master $NFD/want_master.txt --out-base $KBASE --out-master $KMASTER \
      --tmp /root/dl/.fold-$B8.tmp --lock /root/dl/.fold-$B8.lock" || frc=$?; }
  if [ $frc = 0 ] && [ "$(kb_list "$KBASE")" = "$WANT_B" ] && [ "$(kb_list "$KMASTER")" = "$WANT_M" ]; then
    kb "rm -rf $NFD" || true
    say "READY via fold: base-$B8 + master-$M8"; echo "STEP kingbox_fold_ready $(( $(date +%s) - T0 ))s"; exit 0
  fi
  say "fold on the king box failed (rc=$frc); falling back to copying the base from AV"
else
  say "king box lacks the old head master/base (or fold inputs missing); copying the base from AV"
fi
if kb_rsync "$F/base" "$KBASE" "$WANT_B"; then
  say "READY via copy: base-$B8"; bg_master; echo "STEP kingbox_fold_ready $(( $(date +%s) - T0 ))s"; exit 0
fi
say "FAILED: base-$B8 not complete on the king box"; exit 1
