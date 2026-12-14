#!/usr/bin/env bash
# King box engines (Jacob 00:14Z Dec 9: "Eval gets priority").
# One vLLM engine per GPU on EVAL-identical args (fp8 KV, max-num-seqs 512) + priority scheduling.
# King/eval clients send priority=-10 (scheduled first); generator scorer sends none (=0, lower).
# Generator floor: the king driver caps its in-flight per engine at KING_MAX_INFLIGHT=320 (fp8 KV at 0.90 holds ~11.8M tokens; 320 x ~30k = ~9.6M),
# so the generator (32 clients/engine, ~1M tokens) always keeps KV room and is never fully preempted.
# Same ports and served name (127.0.0.1:8100-8107, "null"): the generator scorer works unchanged.
# Selected by serve.sh when /root/gen/ENGINE_MODE == kingbox-eval-priority. Self-contained (never calls serve.sh).
set -euo pipefail
MODEL=${MODEL:-/root/dl/base}; VENV=${VENV:-/root/venv}; ROOT=${ROOT:-/root/gen}
ACTION=${1:-start}
mkdir -p "$ROOT/logs" "$ROOT/pids" "$ROOT/vllm-cache"
stop() {
  for g in 0 1 2 3 4 5 6 7; do f=$ROOT/pids/vllm-$g.pid; [[ -f $f ]] || continue; read -r p <"$f" || true
    if [[ $p =~ ^[0-9]+$ ]] && tr '\0' ' ' </proc/$p/cmdline 2>/dev/null | grep -Fq -- "--port $((8100+g))"; then kill "$p" 2>/dev/null || true; fi; done
  for g in 0 1 2 3 4 5 6 7; do f=$ROOT/pids/vllm-$g.pid; [[ -f $f ]] || continue; read -r p <"$f" || true
    if [[ $p =~ ^[0-9]+$ ]]; then for _ in $(seq 60); do kill -0 "$p" 2>/dev/null || break; sleep 1; done; kill -KILL "$p" 2>/dev/null || true; fi
    rm -f "$f"; done
}
case $ACTION in stop) stop; exit 0;; start) stop;; *) echo "usage: start|stop" >&2; exit 2;; esac
for g in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$g VLLM_CACHE_ROOT=$ROOT/vllm-cache setsid nohup "$VENV/bin/python" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --served-model-name null --host 127.0.0.1 --port $((8100+g)) \
    --dtype bfloat16 --kv-cache-dtype fp8 --max-model-len 69632 --enable-prefix-caching \
    --max-num-seqs 512 --limit-mm-per-prompt '{"image":0,"video":0}' --gpu-memory-utilization 0.90 \
    --scheduling-policy priority > "$ROOT/logs/vllm-$g.log" 2>&1 < /dev/null &
  echo $! > "$ROOT/pids/vllm-$g.pid"
  sleep 20  # stagger: concurrent torch.compile on a shared cache raced (InductorError) at 01:39Z
done
for g in 0 1 2 3 4 5 6 7; do ok=0
  for _ in $(seq 180); do
    if curl -sf -m 5 http://127.0.0.1:$((8100+g))/health >/dev/null && curl -sf -m 5 http://127.0.0.1:$((8100+g))/v1/models | grep -q '"null"'; then ok=1; break; fi
    sleep 5; done
  [[ $ok == 1 ]] || { echo "engine gpu$g not healthy" >&2; exit 1; }
done
echo "kingbox-eval-priority: 8 engines healthy"
