#!/bin/bash
# deploycode.sh CODEDIR HOST PORT
# 2026-12-12 00:30Z hourly-repair: old code dirs are kept while any running seat has its cwd in them (rm -rf code-old crashed seats 2/283/393 on eval-16 at merge: os.getcwd FileNotFoundError) : replace /root/liq/code on a node with AV's CODEDIR/v2 (sources only), keep the venv (AV side)
set -e
cd /home/operator/sn120-liquid; C=$1; H=$2; P=$3
O="-o BatchMode=yes -o UserKnownHostsFile=known_hosts_nodes"
tar czf /tmp/code-$H.tgz -C $C --exclude=__pycache__ --exclude=.venv --exclude=tests v2
scp -q -P $P $O /tmp/code-$H.tgz root@$H:/root/liq/code-new.tgz; rm -f /tmp/code-$H.tgz
ssh -p $P $O root@$H 'cd /root/liq && rm -rf code-new && mkdir code-new && tar xzf code-new.tgz -C code-new && rm code-new.tgz && for d in code-old code-old-*; do [ -e "$d" ] || continue; u=0; for q in /proc/[0-9]*; do case "$(readlink $q/cwd 2>/dev/null)" in /root/liq/$d|/root/liq/$d/*) u=1; break;; esac; done; [ $u = 1 ] || rm -rf "$d"; done && { [ ! -d code ] || mv code code-old-$(date -u +%Y%m%dT%H%M%SZ); } && mv code-new code && /root/liq/venv/bin/python -c "import sys;sys.path.insert(0,\"/root/liq/code/v2\");import sn120_v2.liquid.runner as r;print(\"import ok\")"'

# SWE grade refs (public gold patches + test lists; no keys) for swe_patch_v1 tasks. AFF-71 2026-12-11.
ssh -p $P $O root@$H "mkdir -p /root/liq/swe" && scp -q -P $P $O /home/operator/sn120-liquid/swe/pool/swe_grade_refs_v1.jsonl.gz root@$H:/root/liq/swe/swe_grade_refs_v1.jsonl.gz.tmp && ssh -p $P $O root@$H "mv /root/liq/swe/swe_grade_refs_v1.jsonl.gz.tmp /root/liq/swe/swe_grade_refs_v1.jsonl.gz"
