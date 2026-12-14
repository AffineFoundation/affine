#!/bin/bash
# eval-21 boot (mirrors eval-20 boot: venv from eval-16 freeze via uv, base+master caches from affine.io read_links, swe refs)
cd /home/operator/sn120-liquid; H=NODE_IP_REDACTED; P=SSH_PORT_REDACTED
O="-o BatchMode=yes -o UserKnownHostsFile=known_hosts_nodes"
date -u +%FT%TZ
ssh -p $SSH_PORT $O root@NODE_IP_REDACTED "tar cf - -C /root/liq freeze16.txt fetch_models.py swe/swe_grade_refs_v1.jsonl.gz" | ssh -p $P $O root@$H "mkdir -p /root/liq && tar xf - -C /root/liq && ls -la /root/liq /root/liq/swe"
ssh -p $P $O root@$H 'cd /root/liq && cat > boot21.sh <<"EOF"
cd /root/liq
( uv venv -p /usr/bin/python3.12 venv && uv pip install -p venv -r freeze16.txt && uv pip check -p venv; echo VENV_DONE ) > venv-install.log 2>&1 &
python3 fetch_models.py > fetch_models.log 2>&1 &
wait
if grep -q VENV_DONE venv-install.log && grep -q "ALL_DONE bad 0" fetch_models.log && venv/bin/python -c "import torch,sympy;print(torch.__version__)" >> venv-install.log 2>&1; then
  echo "boot_done $(date -u +%FT%TZ) manual (venv rebuilt from eval-16 pip freeze (freeze16.txt) via uv on pod, base + master caches fetched from affine.io read_links; matches eval-19/20)" > boot.log
else echo "boot_failed $(date -u +%FT%TZ)" > boot.log; fi
EOF
setsid nohup bash boot21.sh > boot21.out 2>&1 < /dev/null & echo started'
