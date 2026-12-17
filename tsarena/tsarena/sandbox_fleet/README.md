# `tsarena.sandbox_fleet` — Multi-Host Lium SWE Sandbox Fleet (AFF-221)

Elastic, multi-host sandbox execution pool for SN120 agentic SWE / terminal evaluation and generation.
Eval boxes (`priority="eval"`, high) and the always-on generator (`priority="gen"`, low, preemptible) share one rented Lium DinD (sysbox) pod fleet while reserving B300 hosts exclusively for GPU evals.

---

## Architecture

```text
  +-------------------------+       +-------------------------+
  | 8xB300 Eval Box(es)     |       | Always-on Generator     |
  | (EvalDispatcher)        |       | (low priority,          |
  | priority="eval"         |       |  preemptible)           |
  +-----------+-------------+       +-----------+-------------+
              |                                 |
              +----------------+----------------+
                               |
                               v
  +-----------------------------------------------------------+
  |                   SandboxFleetClient                      |
  |  acquire / exec / release / sandbox() / ensure_capacity   |
  |  apply_manifest / commit_manifest / schedule_warm         |
  +----------------------+--------------------+---------------+
                         |                    |
                         v                    v
  +-----------------------------+   +-------------------------+
  |         FleetRouter         |   |    ManifestController   |
  | - FleetCatalog (/health)    |   | - EpochManifest demand  |
  | - Cache-first routing:      |   | - Minimum-movement      |
  |   warm_ready > exec_headrm  |   |   EpochPlanner          |
  |   > live_headrm > HRW tie   |   |   (pin existing, repo   |
  | - Priority queue (eval>gen) |   |    co-location, hot-img |
  | - Preemption + autoscale    |   |    replication)         |
  | - Health (SUSPECT/EVICTED)  |   | - Delta pre-pull + GC   |
  | - Lease heartbeats          |   | - Lookahead POST /warm  |
  +--------------+--------------+   +------------+------------+
                 |                               |
                 +---------------+---------------+
                                 |  PodTransport (Bearer auth,
                                 |  aiohttp / stdlib / in-mem)
       +-------------------------+-------------------------+
       |                         |                         |
       v                         v                         v
+---------------+         +---------------+         +---------------+
| Lium Pod 1    |         | Lium Pod 2    |         | Lium Pod N    |
| daemon.py     |         | daemon.py     |         | daemon.py     |
| hardened runc |         | hardened runc |         | hardened runc |
| warm pool     |         | warm pool     |         | warm pool     |
| orphan reaper |         | orphan reaper |         | orphan reaper |
+---------------+         +---------------+         +---------------+
       ^
       |  lium ls / up / ps / scp / exec / port-forward / rm
+------+----------------------------------------------------+
|                    FleetProvisioner                       |
| - rank_nodes() (DinD only, no B300, composite $/RAM+CPU)  |
| - Concurrent rental + fall-through + max_pods/hourly cap  |
| - Pipelined bootstrap (READY after 1st shard)             |
| - Atomic JSON state file + reconcile() against lium ps    |
+-----------------------------------------------------------+
```

---

## State Machines

### Provisioner Pod Lifecycle (`PodState`)

```text
  [candidate] --lium up--> RENTING --lium ps running--> BOOTING
                              |                            |
                        (node taken /                (scp + bootstrap
                         up error)                    + tunnel + /health)
                              v                            v
                           FAILED <---(error)---------- WARMING
                                                           |
                                              (first shard cached;
                                               rest warm in bg)
                                                           v
                                                         READY
                                                           |
                                             (scale_down / teardown)
                                                           v
                                                       DRAINING
                                                           |
                                            (POST /drain + lium rm)
                                                           v
                                                        REMOVED
```

### Router Pod Health (`PodHealthStatus`)

```text
  HEALTHY --(k=2 failures)--> SUSPECT --(n=4 failures)--> EVICTED
     ^                           |
     +-----(health ok)-----------+
  HEALTHY / SUSPECT --(mark_draining / daemon draining)--> DRAINING
```

### Per-Pod Image Lifecycle

```text
  [not cached] --POST /images/manifest (delta)--> required_next (pulled)
  required_next --POST /images/commit-----------> required_now
  required_now  --(next manifest drops it &
                   no live/warm containers)-----> evictable
  evictable     --(commit gc=True OR
                   disk_free < threshold)-------> [docker rmi]
```

### Lookahead Warm Containers

- `POST /warm {demand: {image: N}, deadline: S}` pre-creates `N` clean idle containers per image off the critical path.
- Containers handed out from the warm pool are **strictly single-use**: once leased and later deleted, they are destroyed (`docker rm -f`), never recycled.
- Surplus warm containers are removed immediately if demand decreases, or reaped once `deadline` elapses.

---

## Defaults Table (Measured vs. Estimated)

| Parameter | Default | Basis | Notes |
| --- | --- | --- | --- |
| Container runtime | `runc` (pluggable) | **Measured (AFF-220)** | `runsc` (gVisor) fails inside Lium sysbox DinD due to nested procfs/mount restrictions. |
| Security flags | `--network=none --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=256 --memory=2g --cpus=1` | **Measured / Hardened** | Each flag configurable via `ContainerSecurityConfig`; overrides bounded by `max_memory_mb=4096`, `max_cpus=2.0`, `max_pids_limit=512`. |
| Idle RAM per container | `23.0 MB` (`ram_per_container_mb`) | **Measured (AFF-220)** | Measured at 256 live SWE-bench containers: ~5.5 MB cgroup, ~11–23 MB `MemAvailable` delta; 228 GB RAM still free at 256. |
| Image cache size | `20.0 GB` / `2.0 GB` per image | **Measured (AFF-220)** | 8 distinct SWE-bench repo images = `15.89 GB` with shared layers (~2.0 GB avg). |
| Same-repo marginal cost | `0.25x` (`same_repo_marginal_factor`) | **Estimated** | Discounts disk/bandwidth cost when co-locating images sharing a repo prefix (e.g. `django_*`, `sympy_*`). |
| Burst active fraction | `0.15` (15%) | **Measured (AFF-220)** | 256 live containers, 15% (38) concurrently active for 60 s: 3,665 execs, 0 errors; shell p50/p95 `0.30/0.41 s`; pytest p50/p95 `1.84/5.85 s`. |
| Per-pod `max_containers` | `1024` | **Estimated (conservative)** | 4,096-container ramp in progress; revisit once ramp completes. |
| `active_exec_vcpu_ratio` | `0.90` (`0.9 * vCPU`) | **Estimated** | Caps concurrent `docker exec` per pod via semaphore; queue depth reported in `/health`. |
| RAM headroom reserve | `max(16 GB, 10% total RAM)` | **Estimated** | Enforced by both daemon admission (HTTP 429) and router placement. |
| Disk floor / GC threshold | `10 GB` floor / `30 GB` GC trigger | **Estimated** | Daemon refuses creates at 429 below floor; auto-GCs `evictable` images below GC threshold. |
| Container RW overlay est. | `50 MB` (`container_rw_layer_mb`) | **Estimated** | Used in node capacity estimator `disk_cap`. |
| GPU denylist | `("B300",)` | **Policy** | B300s reserved for GPU eval boxes; DinD (`docker_in_docker=True`) required. |
| Rental guardrails | `max_pods=16`, `max_hourly_usd=25.0`, `ttl="3h"` | **Estimated** | Hard caps enforced atomically under concurrent rentals. |
| Health thresholds | `interval=5s`, `k=2` SUSPECT, `n=4` EVICTED | **Estimated** | Configurable in `RouterConfig`. |
| Lease TTL / heartbeat | `lease_ttl_s=300s`, `heartbeat=60s` | **Estimated** | Reaper cleans expired leases and startup leftovers (`sandbox_fleet=1`). |
| Autoscale hysteresis | `queue>=4` or `wait>=5s`, cooldown `60s`; idle `<15%` for `300s` | **Estimated** | Triggers callbacks bounded by provisioner caps. |

---

## How to Run

Secrets are supplied via `SANDBOX_FLEET_TOKEN` or `--token-file` (never committed, never printed or logged).

```bash
export SANDBOX_FLEET_TOKEN="$(openssl rand -hex 32)"

# 1. Rank candidate Lium DinD nodes (read-only, no renting)
python -m tsarena.tsarena.sandbox_fleet rank --top 10

# 2. Dry-run capacity plan (never calls lium up)
python -m tsarena.tsarena.sandbox_fleet up --containers 2300 --images-file images.txt --dry-run

# 3. Rent and bootstrap pods (concurrent, pipelined readiness)
python -m tsarena.tsarena.sandbox_fleet up --pods 4 --images-file images.txt

# 4. Inspect redacted fleet status (pod name/huid only; no IPs, ports, hostnames, or tokens)
python -m tsarena.tsarena.sandbox_fleet status

# 5. Scale up/down or reconcile stray pods
python -m tsarena.tsarena.sandbox_fleet scale --to 6
python -m tsarena.tsarena.sandbox_fleet reconcile --remove-strays --dry-run

# 6. Graceful drain and teardown
python -m tsarena.tsarena.sandbox_fleet down --all
```

Standalone per-pod daemon (copied via `scp` and started by `bootstrap_pod.sh`):

```bash
python3 daemon.py --host 127.0.0.1 --port 8780 --token-file /opt/sandbox_fleet/token
```

---

## Integration with Eval Dispatcher & Generator

### Eval Box (`priority="eval"`)

1. At epoch tail, feed the upcoming `EpochManifest` into `client.apply_manifest(current_images, next_images, player_counts)` to delta-pre-pull only new images and keep existing pins intact.
2. When a task starts rollout for `N` players, call `client.schedule_warm({image: N}, deadline=lead_time_s)` so clean single-use containers are pre-created before grading begins.
3. During grading inside the `EvalDispatcher` worker, wrap execution in `async with client.sandbox(image, task_id, priority="eval") as h:` and catch `SandboxLost` to retry the task cleanly on a healthy replica if a pod dies mid-eval.
4. At epoch boundary, call `client.commit_manifest(gc=True)` to promote `next -> now` and reclaim retired images.

### Generator (`priority="gen"`)

- Acquire with `priority="gen"` and pass an `on_preempt` callback.
- When an eval box needs capacity on a full fleet, `FleetRouter` preempts the newest `gen` lease, invokes `on_preempt(handle)`, destroys the container, and raises `PreemptedError` on subsequent `exec()` calls so the generator checkpoints or backs off cleanly.

---

## Tune After AFF-220 Ramp

Revisit these estimated defaults once the AFF-220 ramp to 4,096 live containers completes:

1. **`max_containers_per_pod` (currently `1024`)**: adjust to the measured knee of cgroup/PID/overlayfs overhead and exec latency p95.
2. **`ram_per_container_mb` (currently `23.0 MB`)** and **`ram_headroom_gb` (`16 GB` / `10%`)**: recalibrate from MemAvailable slope at 1k–4k containers and peak pytest RSS spikes.
3. **`active_exec_vcpu_ratio` (currently `0.90`)** and **`burst_active_frac` (`0.15`)**: retune against real agentic SWE turn cadence and pytest p95 latency under heavy concurrent load.
4. **`same_repo_marginal_factor` (currently `0.25`)** and **`container_rw_layer_mb` (`50 MB`)**: measure actual overlayfs delta across multi-task SWE-bench repos (Django, SymPy, Scikit-learn, etc.).
5. **`image_gc_disk_threshold_gb` (`30 GB`)** and **`first_shard_ready_count` (`1`)**: tune against measured Lium pod download speeds and epoch duration.
6. **`lease_ttl_s` (`300 s`)** and **lookahead `deadline`**: match actual max SWE turn duration and rollout-to-grade lead time.
