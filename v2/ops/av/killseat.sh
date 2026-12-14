#!/bin/bash
# killseat.sh SEAT : (node side) stop everything that belongs to ONE seat and nothing else: its runner (process group), and every
# descendant/cmdline-match process (vLLM api_server + EngineCore, train_job, ...) so no GPU memory is left behind. Does not remove the seat dir.
S=${1:?seat}; W=/root/liq/seats/$S
RP=$(cat $W/pid 2>/dev/null)
collect() { # pid list incl. descendants
  local q="$*" out="" p c
  while [ -n "$q" ]; do set -- $q; p=$1; shift; q="$*"; out="$out $p"; for c in $(pgrep -P $p); do q="$q $c"; done; done
  echo $out
}
roots="$RP $(pgrep -f "/root/liq/seats/$S( |/|\$)" | grep -vx "$$" | tr '\n' ' ')"
pids=$(collect $roots | tr ' ' '\n' | grep -E '^[0-9]+$' | grep -vx "$$" | sort -un | tr '\n' ' ')
[ -n "$RP" ] && kill -- -$RP 2>/dev/null
[ -n "$pids" ] && kill $pids 2>/dev/null
sleep 6
pids2=$(collect $pids | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -un | tr '\n' ' ')
[ -n "$RP" ] && kill -9 -- -$RP 2>/dev/null
[ -n "$pids2" ] && kill -9 $pids2 2>/dev/null
sleep 1
echo "killseat $S pids: $pids"
