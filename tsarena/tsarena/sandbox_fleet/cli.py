"""Operator CLI for the multi-host Lium SWE sandbox fleet (AFF-221).

Invocation:
    python -m tsarena.tsarena.sandbox_fleet rank [--top 10] [--json]
    python -m tsarena.tsarena.sandbox_fleet up --pods N | --containers N [--images-file F] [--dry-run]
    python -m tsarena.tsarena.sandbox_fleet status [--state-file P] [--json]
    python -m tsarena.tsarena.sandbox_fleet scale --to N [--dry-run]
    python -m tsarena.tsarena.sandbox_fleet down [--all | POD_ID ...]
    python -m tsarena.tsarena.sandbox_fleet reconcile [--adopt | --remove-strays] [--dry-run]

Security:
  - Tokens are read from ``SANDBOX_FLEET_TOKEN`` or ``--token-file`` and never printed.
  - Status and logs show pod name/huid only; endpoints, IPs, hostnames, and ports are redacted.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Sequence, TextIO

from .lium import (
    AccessProvider,
    LiumAdapter,
    LiumCLI,
    PortForwardAccessProvider,
    redact_text,
)
from .provisioner import (
    ACTIVE_STATES,
    FleetProvisioner,
    FleetStateStore,
    ProvisionerConfig,
    rank_nodes,
)
from .transport import PodTransport, default_http_transport

DEFAULT_STATE_FILE = ".sandbox_fleet_state.json"


def _load_images_file(path: str | None) -> list[str]:
    if not path:
        return []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def _resolve_token(token_file: str | None, *, required: bool) -> str:
    if token_file:
        val = Path(token_file).read_text(encoding="utf-8").strip()
        if val:
            return val
    env_val = os.environ.get("SANDBOX_FLEET_TOKEN", "").strip()
    if env_val:
        return env_val
    if required:
        raise ValueError("missing auth token: set SANDBOX_FLEET_TOKEN or pass --token-file")
    return ""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tsarena.tsarena.sandbox_fleet",
        description="Multi-host Lium SWE sandbox fleet operator CLI (AFF-221)",
    )
    p.add_argument("--state-file", default=DEFAULT_STATE_FILE, help="Fleet JSON state file path")
    p.add_argument("--token-file", default=None, help="Path to bearer token file")
    p.add_argument("--fleet-name", default="swe", help="Fleet name / pod prefix suffix")
    p.add_argument("--max-pods", type=int, default=16)
    p.add_argument("--max-hourly-usd", type=float, default=25.0)
    p.add_argument("--ttl", default="3h")
    p.add_argument("--budget", type=float, default=None)
    p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    sub = p.add_subparsers(dest="cmd", required=True)

    p_rank = sub.add_parser("rank", help="Rank candidate Lium DinD nodes (read-only, no renting)")
    p_rank.add_argument("--top", type=int, default=15)
    p_rank.add_argument("--min-ram", type=float, default=32.0)
    p_rank.add_argument("--min-cpu", type=int, default=8)
    p_rank.add_argument("--min-disk", type=float, default=100.0)
    p_rank.add_argument("--min-download", type=float, default=100.0)

    p_up = sub.add_parser("up", help="Rent and bootstrap sandbox pods")
    grp = p_up.add_mutually_exclusive_group(required=True)
    grp.add_argument("--pods", type=int, default=None, help="Number of pods to add")
    grp.add_argument("--containers", type=int, default=None, help="Target total container capacity")
    p_up.add_argument("--images-file", default=None, help="File with newline-separated image list")
    p_up.add_argument("--dry-run", action="store_true", help="Plan only; do not call lium up")

    sub.add_parser("status", help="Show redacted fleet status from state file")

    p_scale = sub.add_parser("scale", help="Scale fleet to exact pod count")
    p_scale.add_argument("--to", type=int, required=True, help="Target active pod count")
    p_scale.add_argument("--images-file", default=None)
    p_scale.add_argument("--dry-run", action="store_true")

    p_down = sub.add_parser("down", help="Gracefully drain and remove pods")
    p_down.add_argument("--all", dest="remove_all", action="store_true")
    p_down.add_argument("--drain-deadline", type=float, default=30.0)
    p_down.add_argument("pod_ids", nargs="*")

    p_rec = sub.add_parser("reconcile", help="Reconcile state file against lium ps")
    p_rec.add_argument("--adopt", action="store_true", help="Adopt stray pods matching prefix")
    p_rec.add_argument("--remove-strays", action="store_true", help="Remove stray pods matching prefix")
    p_rec.add_argument("--dry-run", action="store_true")

    return p


def _make_config(args: argparse.Namespace) -> ProvisionerConfig:
    return ProvisionerConfig(
        fleet_name=args.fleet_name,
        name_prefix=f"sbx-{args.fleet_name}",
        max_pods=args.max_pods,
        max_hourly_usd=args.max_hourly_usd,
        pod_ttl=args.ttl,
        pod_budget_usd=args.budget,
        min_ram_gb=getattr(args, "min_ram", 32.0),
        min_cpu_count=getattr(args, "min_cpu", 8),
        min_disk_gb=getattr(args, "min_disk", 100.0),
        min_download_mbps=getattr(args, "min_download", 100.0),
    )


async def run_cli_async(
    argv: Sequence[str] | None = None,
    *,
    lium: LiumAdapter | None = None,
    access: AccessProvider | None = None,
    transport: PodTransport | None = None,
    token: str | None = None,
    stdout: TextIO = sys.stdout,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = _make_config(args)
    lium_cli: LiumAdapter = lium or LiumCLI()

    secrets: list[str] = []
    if token:
        secrets.append(token)
    env_tok = os.environ.get("SANDBOX_FLEET_TOKEN", "").strip()
    if env_tok:
        secrets.append(env_tok)

    def _emit(text: str) -> None:
        stdout.write(redact_text(text, secrets) + "\n")

    def _emit_json(obj: Any) -> None:
        _emit(json.dumps(obj, indent=2, sort_keys=True))

    if args.cmd == "rank":
        nodes = await lium_cli.ls()
        ranked = rank_nodes(nodes, cfg)[: max(1, args.top)]
        rows = [
            {
                "node_id": r.node_id,
                "huid": r.huid,
                "gpu": f"{r.gpu_count}x{r.gpu_type}" if r.gpu_count else r.config,
                "ram_gb": round(r.ram_gb, 1),
                "vcpu": r.cpu_count,
                "disk_gb": round(r.disk_gb, 1),
                "dl_mbps": round(r.download_mbps, 1),
                "price_per_hour": round(r.price_per_hour, 4),
                "est_capacity": r.capacity.capacity,
                "est_usd_per_1k_sbx_h": round(r.capacity.cost_per_1k_sandbox_hours, 4),
                "score": r.score,
            }
            for r in ranked
        ]
        if args.as_json:
            _emit_json({"candidates": rows})
        else:
            _emit(
                f"{'NODE_ID':<14} {'HUID':<18} {'GPU':<14} {'RAM':>6} {'CPU':>4} "
                f"{'$/h':>7} {'EST_CAP':>7} {'$/1k_SBX_H':>10} {'SCORE':>6}"
            )
            for row in rows:
                _emit(
                    f"{row['node_id']:<14} {row['huid']:<18} {row['gpu']:<14} "
                    f"{row['ram_gb']:>6.1f} {row['vcpu']:>4d} "
                    f"{row['price_per_hour']:>7.3f} {row['est_capacity']:>7d} "
                    f"{row['est_usd_per_1k_sbx_h']:>10.4f} {row['score']:>6.3f}"
                )
        return 0

    if args.cmd == "status":
        store = FleetStateStore(args.state_file)
        pods = store.load()
        public_pods = [p.public_dict() for p in sorted(pods.values(), key=lambda x: x.pod_id)]
        active = [p for p in pods.values() if p.state in ACTIVE_STATES]
        summary = {
            "active_pods": len(active),
            "total_pods_recorded": len(pods),
            "hourly_usd": round(sum(p.price_per_hour for p in active), 4),
            "estimated_capacity": sum(p.estimated_capacity for p in active),
            "pods": public_pods,
        }
        if args.as_json:
            _emit_json(summary)
        else:
            _emit(
                f"Fleet status: active={summary['active_pods']} "
                f"est_capacity={summary['estimated_capacity']} "
                f"hourly_usd=${summary['hourly_usd']:.4f}"
            )
            for p in public_pods:
                _emit(
                    f"  {p['name']} (huid={p['huid'] or '-'}) state={p['state']} "
                    f"gpu={p['gpu_count']}x{p['gpu_type']} cap={p['estimated_capacity']} "
                    f"$/h={p['price_per_hour']:.3f} cached={p['cached_images_count']}"
                )
        return 0

    needs_token = not getattr(args, "dry_run", False) and args.cmd in ("up", "scale")
    resolved_token = token if token is not None else _resolve_token(args.token_file, required=needs_token)
    if resolved_token and resolved_token not in secrets:
        secrets.append(resolved_token)

    access_prov: AccessProvider = access or PortForwardAccessProvider(lium_cli)
    trans: PodTransport = transport or default_http_transport(resolved_token)
    prov = FleetProvisioner(
        lium_cli,
        access_prov,
        trans,
        token=resolved_token,
        config=cfg,
        state_path=args.state_file,
    )

    if args.cmd == "up":
        images = _load_images_file(args.images_file)
        res = await prov.scale_up(
            delta_pods=args.pods,
            target_containers=args.containers,
            images=images,
            dry_run=args.dry_run,
        )
        out = {
            "dry_run": res.dry_run,
            "planned_nodes": [
                {
                    "node_id": n.node_id,
                    "huid": n.huid,
                    "gpu_type": n.gpu_type,
                    "price_per_hour": round(n.price_per_hour, 4),
                    "est_capacity": n.capacity.capacity,
                }
                for n in res.planned_nodes
            ],
            "ready_pods": [p.public_dict() for p in res.ready_pods],
            "failed_pods": [p.public_dict() for p in res.failed_pods],
        }
        if args.as_json:
            _emit_json(out)
        else:
            mode = "DRY-RUN" if res.dry_run else "LIVE"
            _emit(
                f"[{mode}] planned={len(res.planned_nodes)} "
                f"ready={len(res.ready_pods)} failed={len(res.failed_pods)}"
            )
            for n in out["planned_nodes"]:
                _emit(
                    f"  plan: {n['node_id']} ({n['huid']}) {n['gpu_type']} "
                    f"${n['price_per_hour']:.3f}/h cap={n['est_capacity']}"
                )
        return 0

    if args.cmd == "scale":
        target = max(0, int(args.to))
        active = prov.active_pods()
        cur = len(active)
        if target > cur:
            images = _load_images_file(args.images_file)
            res = await prov.scale_up(
                delta_pods=target - cur, images=images, dry_run=args.dry_run
            )
            out = {
                "action": "scale_up",
                "from": cur,
                "to": target,
                "dry_run": args.dry_run,
                "planned": len(res.planned_nodes),
                "ready": len(res.ready_pods),
            }
        elif target < cur:
            to_remove = [p.pod_id for p in sorted(active, key=lambda x: x.created_at, reverse=True)][: cur - target]
            if args.dry_run:
                removed = []
            else:
                removed = await prov.scale_down(to_remove)
            out = {
                "action": "scale_down",
                "from": cur,
                "to": target,
                "dry_run": args.dry_run,
                "candidates": to_remove,
                "removed": removed,
            }
        else:
            out = {"action": "noop", "from": cur, "to": target, "dry_run": args.dry_run}

        if args.as_json:
            _emit_json(out)
        else:
            _emit(f"scale {out['action']}: {cur} -> {target} (dry_run={args.dry_run})")
        return 0

    if args.cmd == "down":
        if args.remove_all:
            removed = await prov.teardown_all(drain_deadline_s=args.drain_deadline)
        elif args.pod_ids:
            removed = await prov.scale_down(args.pod_ids, drain_deadline_s=args.drain_deadline)
        else:
            raise ValueError("specify --all or one or more pod_ids")
        if args.as_json:
            _emit_json({"removed": removed})
        else:
            _emit(f"removed {len(removed)} pod(s): {', '.join(removed) if removed else 'none'}")
        return 0

    if args.cmd == "reconcile":
        rep = await prov.reconcile(
            adopt=args.adopt,
            remove_strays=args.remove_strays,
            dry_run=args.dry_run,
        )
        out = {
            "dry_run": args.dry_run,
            "strays_found": rep.strays_found,
            "adopted": rep.adopted,
            "removed_strays": rep.removed_strays,
            "marked_vanished": rep.marked_vanished,
        }
        if args.as_json:
            _emit_json(out)
        else:
            _emit(
                f"reconcile (dry_run={args.dry_run}): strays={len(rep.strays_found)} "
                f"adopted={len(rep.adopted)} removed={len(rep.removed_strays)} "
                f"vanished={len(rep.marked_vanished)}"
            )
        return 0

    return 1


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(run_cli_async(argv))


if __name__ == "__main__":
    raise SystemExit(main())
