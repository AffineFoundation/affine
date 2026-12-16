"""Task pool selection, freshness checks, burn-on-use ledger, and pool-status CLI."""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import sys
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Iterable, Sequence

from sn120_v2.sampling import rollout_seed, train_seed, uniform_draw

DEFAULT_SOURCE = "generator"
GEN_PREFIX = "gen:"
DEFAULT_GEN_ACCEPTED_DIR = Path("/home/const/sn120-liquid/gen/pull/stage")
USED_TASKS_FILENAME = "used_tasks.jsonl"

log = logging.getLogger(__name__)


def _is_generator_task(task_id: str, task: Any) -> bool:
    """Return True iff task belongs to the generator pool (canonical 'gen:' prefix or catalog source)."""
    if str(task_id).startswith(GEN_PREFIX):
        return True
    src = getattr(task, "source", None)
    if isinstance(src, str) and (
        src == "generator" or src.startswith(GEN_PREFIX) or "-sn120-generator-" in src
    ):
        return True
    return False


def _load_catalog(reserve_dir: Path | str | None = None) -> Any:
    old_env = os.environ.get("SN120_RESERVE_DIR")
    changed = False
    if reserve_dir is not None:
        os.environ["SN120_RESERVE_DIR"] = str(reserve_dir)
        changed = True
    try:
        if find_spec("sn120_v2.catalog_view"):
            from sn120_v2.catalog_view import LiveCatalog

            return LiveCatalog(allow_retired=False).catalog()
        from sn120_v2.envs.reserve import load_reserve

        _, catalog = load_reserve(with_catalog=True, allow_retired=False)
        return catalog
    finally:
        if changed:
            if old_env is None:
                os.environ.pop("SN120_RESERVE_DIR", None)
            else:
                os.environ["SN120_RESERVE_DIR"] = old_env


def _eligible_pool(
    source: str = DEFAULT_SOURCE,
    reserve_dir: Path | str | None = None,
) -> tuple[Any, list[str], dict[str, str]]:
    if source not in ("generator", "all"):
        raise ValueError(f"unsupported task source: {source!r} (expected 'generator' or 'all')")
    catalog = _load_catalog(reserve_dir=reserve_dir)
    pool = catalog.active or catalog
    excluded = {"swe_patch_v1": "requires remote sealed rooms"}
    if not find_spec("sn120_v2.envs.mixed_grader"):
        excluded["if_verify_v1"] = "mixed grader absent"

    # Catalog also retains archived v2.0 rows for replay of historical draws.
    from sn120_v2.envs.math_pool import (
        POOL_V2_0_FILE,
        POOL_V2_0_SHA256,
        load_pool,
        pool_for_draw,
    )

    current = pool_for_draw((), "current")
    archive_only = set(load_pool(POOL_V2_0_FILE, POOL_V2_0_SHA256).task_ids) - set(current.task_ids)
    ids: list[str] = []
    for i in pool.task_ids:
        if i in archive_only:
            continue
        t = pool.task(i)
        if t.slice in excluded:
            continue
        if source == "generator" and not _is_generator_task(i, t):
            continue
        ids.append(i)
    return pool, ids, excluded


def _warn(msg: str) -> None:
    log.warning(msg)
    if not logging.getLogger().handlers:
        print(f"WARNING: {msg}", file=sys.stderr, flush=True)


def check_freshness(
    gen_accepted_dir: Path | str | None = DEFAULT_GEN_ACCEPTED_DIR,
    *,
    reserve_dir: Path | str | None = None,
    catalog_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Check if accepted-<epoch>.jsonl/.done files are newer than reserve-live/generator-ingested.jsonl.

    Never ingests or mutates either directory; logs a WARNING if pending accepted rows exist.
    """
    if gen_accepted_dir is None:
        return {
            "gen_accepted_dir": None,
            "checked": False,
            "pending_epochs": [],
            "pending_accepted_rows": 0,
        }
    gen_dir = Path(gen_accepted_dir)
    if not gen_dir.exists() or not gen_dir.is_dir():
        return {
            "gen_accepted_dir": str(gen_dir),
            "checked": False,
            "pending_epochs": [],
            "pending_accepted_rows": 0,
        }

    res_dir_str = str(reserve_dir) if reserve_dir is not None else os.environ.get("SN120_RESERVE_DIR")
    ingested_ledger = Path(res_dir_str) / "generator-ingested.jsonl" if res_dir_str else None
    ingested_epochs: set[str] = set()
    ledger_mtime = 0.0
    if ingested_ledger is not None and ingested_ledger.exists():
        ledger_mtime = ingested_ledger.stat().st_mtime
        for raw in ingested_ledger.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("epoch"):
                ingested_epochs.add(str(rec["epoch"]))

    pending_epochs: list[str] = []
    pending_rows = 0
    for jsonl_path in sorted(gen_dir.glob("accepted-*.jsonl")):
        done_path = jsonl_path.with_suffix(".done")
        if not done_path.exists():
            continue
        epoch = jsonl_path.stem.removeprefix("accepted-")
        done_mtime = done_path.stat().st_mtime
        newer = (done_mtime > ledger_mtime) or (
            ingested_ledger is not None and ingested_ledger.exists() and epoch not in ingested_epochs
        )
        if not newer:
            continue

        file_pending = 0
        for raw in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw.strip()
            if not s:
                continue
            if catalog_ids is not None:
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    file_pending += 1
                    continue
                if isinstance(rec, dict) and rec.get("task_id"):
                    tid = str(rec["task_id"])
                    if tid in catalog_ids or f"{GEN_PREFIX}{tid}" in catalog_ids:
                        continue
            file_pending += 1
        if file_pending > 0:
            pending_epochs.append(epoch)
            pending_rows += file_pending

    if pending_rows > 0:
        _warn(
            f"generator freshness: {pending_rows} accepted rows across {len(pending_epochs)} epoch(s) "
            f"({', '.join(pending_epochs[:5])}{'...' if len(pending_epochs) > 5 else ''}) in {gen_dir} "
            f"are newer than generator-ingested.jsonl and not yet in the catalog (run validator ingestd)"
        )

    return {
        "gen_accepted_dir": str(gen_dir),
        "checked": True,
        "pending_epochs": pending_epochs,
        "pending_accepted_rows": pending_rows,
    }


def load_used_ids(ledger_path: Path | str | None) -> set[str]:
    """Load previously burned task IDs from a JSONL or plain-text ledger file."""
    if ledger_path is None:
        return set()
    path = Path(ledger_path)
    if not path.exists():
        return set()
    used: set[str] = set()
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("{"):
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                used.add(s)
                continue
            if isinstance(rec, dict):
                if "task_id" in rec and rec["task_id"]:
                    used.add(str(rec["task_id"]))
                elif isinstance(rec.get("task_ids"), list):
                    used.update(str(x) for x in rec["task_ids"] if x)
                continue
        used.add(s)
    return used


def _append_used_file(path: Path, ids: Sequence[str], ts: str, run_id: str | None) -> int:
    existing = load_used_ids(path)
    fresh = [i for i in ids if i not in existing]
    if not fresh:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for tid in fresh:
            rec: dict[str, Any] = {"task_id": tid, "ts": ts}
            if run_id is not None:
                rec["run"] = run_id
            f.write(json.dumps(rec) + "\n")
    return len(fresh)


def mark_used(
    ids: Iterable[str],
    ledger_path: Path | str | None = None,
    *,
    out_dir: Path | str | None = None,
    run_id: str | None = None,
) -> int:
    """Burn task IDs into out_dir/used_tasks.jsonl and/or persistent ledger_path.

    Deduplicates while preserving order. Returns the number of newly recorded IDs
    (from the persistent ledger if provided, else out_dir, else unique input count).
    """
    unique_ids: list[str] = []
    seen: set[str] = set()
    for raw_id in ids:
        tid = str(raw_id)
        if tid and tid not in seen:
            seen.add(tid)
            unique_ids.append(tid)
    if not unique_ids:
        return 0

    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out_added = 0
    ledger_added = 0
    if out_dir is not None:
        out_added = _append_used_file(Path(out_dir) / USED_TASKS_FILENAME, unique_ids, ts, run_id)
    if ledger_path is not None:
        ledger_added = _append_used_file(Path(ledger_path), unique_ids, ts, run_id)
    if ledger_path is not None:
        return ledger_added
    if out_dir is not None:
        return out_added
    return len(unique_ids)


def draw(
    out: Path | str,
    k: int,
    *,
    source: str = DEFAULT_SOURCE,
    used_ledger: Path | str | None = None,
    gen_accepted_dir: Path | str | None = DEFAULT_GEN_ACCEPTED_DIR,
    reserve_dir: Path | str | None = None,
    burn_on_draw: bool = True,
) -> dict[str, str]:
    """Draw k fresh tasks from the eligible pool (default: generator 'gen:' tasks only)."""
    out_path = Path(out)
    pool, eligible_ids, excluded = _eligible_pool(source=source, reserve_dir=reserve_dir)
    freshness = check_freshness(
        gen_accepted_dir,
        reserve_dir=reserve_dir,
        catalog_ids=set(pool.task_ids),
    )
    used_ids = load_used_ids(used_ledger)
    available_ids = [i for i in eligible_ids if i not in used_ids]
    used_excluded = len(eligible_ids) - len(available_ids)

    if k > len(available_ids):
        raise ValueError(
            f"not enough eligible {source} tasks: need {k}, have {len(available_ids)} remaining "
            f"({len(eligible_ids)} eligible, {used_excluded} already used in ledger)"
        )

    seed = secrets.token_bytes(32).hex()
    (out_path / "private.seed").write_text(seed, encoding="utf-8")
    drawn_ids = list(uniform_draw(available_ids, pool.sha256, seed, k).task_ids)
    tasks = []
    for i in drawn_ids:
        t = pool.task(i)
        tasks.append(
            {
                "task_id": i,
                "kind": t.slice,
                "problem": t.problem,
                "answer": t.answer,
                "seed": rollout_seed(seed, i, 0),
            }
        )

    meta = {
        "source": source,
        "eligible_count": len(eligible_ids),
        "used_excluded_count": used_excluded,
        "remaining_before_draw": len(available_ids),
        "burn_on_draw": bool(burn_on_draw),
        "pending_accepted_rows": freshness["pending_accepted_rows"],
        "pending_epochs": freshness["pending_epochs"],
        "gen_accepted_dir": freshness["gen_accepted_dir"],
    }
    (out_path / "tasks.json").write_text(
        json.dumps({"tasks": tasks, "train_seed": train_seed(seed, ""), "excluded": excluded, "meta": meta}),
        encoding="utf-8",
    )
    if burn_on_draw:
        mark_used(drawn_ids, used_ledger, out_dir=out_path, run_id=out_path.name)
    return excluded


def pool_status(
    *,
    source: str = DEFAULT_SOURCE,
    used_ledger: Path | str | None = None,
    k: int = 1024,
    gen_accepted_dir: Path | str | None = DEFAULT_GEN_ACCEPTED_DIR,
    reserve_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Return eligible count, used count, remaining count, and epochs of K remaining."""
    if k < 1:
        raise ValueError("k must be >= 1")
    pool, eligible_ids, excluded = _eligible_pool(source=source, reserve_dir=reserve_dir)
    used_ids = load_used_ids(used_ledger)
    eligible_set = set(eligible_ids)
    used_in_eligible = len(eligible_set & used_ids)
    remaining = len(eligible_ids) - used_in_eligible
    freshness = check_freshness(
        gen_accepted_dir,
        reserve_dir=reserve_dir,
        catalog_ids=set(pool.task_ids),
    )
    return {
        "source": source,
        "eligible": len(eligible_ids),
        "used": used_in_eligible,
        "used_ledger_total": len(used_ids),
        "remaining": remaining,
        "k": int(k),
        "epochs_remaining": remaining // k,
        "epochs_remaining_exact": round(remaining / k, 2),
        "excluded": excluded,
        "freshness": freshness,
    }


def _cli_pool_status(argv: Sequence[str]) -> None:
    parser = argparse.ArgumentParser(prog="python -m tsarena.tasks pool-status")
    parser.add_argument("--k", type=int, default=1024, help="Tasks per epoch (default 1024)")
    parser.add_argument("--source", choices=["generator", "all"], default=DEFAULT_SOURCE)
    parser.add_argument("--used-ledger", type=Path, default=None, help="Persistent used-tasks ledger path")
    parser.add_argument("--reserve-dir", type=Path, default=None, help="Override SN120_RESERVE_DIR")
    parser.add_argument(
        "--gen-accepted-dir",
        type=Path,
        default=DEFAULT_GEN_ACCEPTED_DIR,
        help="Directory of accepted-<epoch>.jsonl/.done files for freshness check",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    args = parser.parse_args(argv)
    st = pool_status(
        source=args.source,
        used_ledger=args.used_ledger,
        k=args.k,
        gen_accepted_dir=args.gen_accepted_dir,
        reserve_dir=args.reserve_dir,
    )
    if args.json:
        print(json.dumps(st, indent=2))
        return
    print(
        f"pool-status ({st['source']}): "
        f"eligible={st['eligible']}  used={st['used']}  remaining={st['remaining']}  "
        f"epochs_of_{st['k']}={st['epochs_remaining']} ({st['epochs_remaining_exact']:.2f})"
    )
    if st["freshness"]["pending_accepted_rows"] > 0:
        print(
            f"freshness WARNING: {st['freshness']['pending_accepted_rows']} accepted rows pending "
            f"across {len(st['freshness']['pending_epochs'])} epoch(s)"
        )


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "pool-status":
        _cli_pool_status(args[1:])
        return
    parser = argparse.ArgumentParser(prog="python -m tsarena.tasks")
    parser.add_argument("command", choices=["pool-status"])
    parser.parse_args(args)


if __name__ == "__main__":
    main()
