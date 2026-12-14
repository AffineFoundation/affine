#!/bin/bash
# n11out.sh (AV) -- n11 (NODE_IP_REDACTED:SSH_PORT_REDACTED) is dead. Under .dispatch.lock: remove n11 from allowed_endpoints/allowed_nodes,
# write kill markers + voidrequeue every normal seat that was current on n11 (fresh -rN ids, front of queue by sort order).
set -euo pipefail
cd /home/operator/sn120-liquid
exec 9>.dispatch.lock; flock 9
cp allowed_endpoints.txt allowed_endpoints.txt.bak-n11; cp allowed_nodes.txt allowed_nodes.txt.bak-n11
grep -vx "NODE_IP_REDACTED:SSH_PORT_REDACTED" allowed_endpoints.txt.bak-n11 > allowed_endpoints.txt
grep -vx "NODE_IP_REDACTED" allowed_nodes.txt.bak-n11 > allowed_nodes.txt
python3 - <<'PY' > /tmp/n11seats.txt
import json
cur, done = {}, set()
for l in open("assignments.jsonl"):
    d = json.loads(l)
    if d.get("event") == "seat_finished": done.add(d["seat"]); continue
    if "event" in d or not ("host" in d and "port" in d and "gpu" in d): continue
    if d["host"] == "NODE_IP_REDACTED" and d["port"] == SSH_PORT_REDACTED: cur[d["gpu"]] = d["seat"]
for g, s in sorted(cur.items()):
    if s not in done and not s.startswith("c"): print(s)
PY
mkdir -p killed
for s in $(cat /tmp/n11seats.txt); do echo "{\"reason\":\"n11 pod dead, released\",\"utc\":\"$(date -u +%FT%TZ)\"}" > killed/$s; done
flock -u 9
echo "n11 seats:"; cat /tmp/n11seats.txt | tr '\n' ' '; echo
python3 voidrequeue.py "n11 pod unreachable and released; not the miner fault" $(cat /tmp/n11seats.txt)
cat allowed_endpoints.txt | tr '\n' ' '
