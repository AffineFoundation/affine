#!/bin/bash
# recsum.sh SEAT: one-line summary of results/SEAT/seat.tgz record.json (read-only)
T=$(mktemp -d); tar xzf /home/operator/sn120-liquid/results/$1/seat.tgz -C $T ./record.json ./record.sha256 2>/dev/null || { echo "$1 NO_RECORD"; rm -rf $T; exit 1; }
python3 - $T $1 <<"PY"
import json,sys,hashlib
d=json.load(open(sys.argv[1]+"/record.json")); h=hashlib.sha256(json.dumps(d,separators=(",",":")).encode()).hexdigest()
ok=h==open(sys.argv[1]+"/record.sha256").read().strip()
print(sys.argv[2], "status=%s n=%s z=%.3f delta=%.4f pass=%.4f king=%.4f look=%s kl=%s sha_ok=%s reason=%s" % (d.get("status"),d.get("n"),d.get("z") or 0,d.get("delta") or 0,d.get("pass_rate") or 0,d.get("king_pass_rate") or 0,d.get("stopped_at_look"),(d.get("kl_gate") or {}).get("enabled"),ok,(d.get("reason") or "")[:120]))
PY
rm -rf $T
