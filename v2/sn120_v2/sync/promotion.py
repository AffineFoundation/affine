"""Shadow promotion handling: plan-only (default) or optional headfold execution.

In shadow mode, we NEVER mutate live validator caches or production heads.
- ``plan_only`` (default): copies/records the winning LoRA adapter and writes a
  deterministic ``promotion_plan.json`` under the shadow work directory,
  clearly marked ``mode="shadow_plan_only"``.
- ``fold`` (opt-in): invokes ``sn120_v2.headfold`` / ``fold_kernel.replay_fold``
  to fold the winning LoRA into a shadow-local directory, returning the new
  base_hash and fp32_master_digest.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import SyncConfig


@dataclass(frozen=True)
class PromotionRecord:
    round_id: str
    mode: str  # "shadow_plan_only" or "shadow_folded"
    parent_head_version_id: str
    new_head_version_id: str
    winner_hotkey: str
    winner_uid: int
    winner_model_id: str
    credit: float
    delta: float
    se: float
    adapter_path: str
    plan_path: str
    folded_base_dir: str | None = None
    folded_master_dir: str | None = None
    wall_s: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "mode": self.mode,
            "parent_head_version_id": self.parent_head_version_id,
            "new_head_version_id": self.new_head_version_id,
            "winner_hotkey": self.winner_hotkey,
            "winner_uid": self.winner_uid,
            "winner_model_id": self.winner_model_id,
            "credit": self.credit,
            "delta": self.delta,
            "se": self.se,
            "adapter_path": self.adapter_path,
            "plan_path": self.plan_path,
            "folded_base_dir": self.folded_base_dir,
            "folded_master_dir": self.folded_master_dir,
            "wall_s": self.wall_s,
            "notes": self.notes,
        }


def _derive_shadow_head_id(parent_head: str, round_id: str, adapter_hash: str) -> str:
    payload = f"{parent_head}|{round_id}|{adapter_hash}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def promote_winner(
    *,
    round_id: str,
    config: SyncConfig,
    parent_head_version_id: str,
    winner_hotkey: str,
    winner_uid: int,
    winner_model_id: str,
    adapter_path: Path,
    adapter_hash: str,
    credit: float,
    delta: float,
    se: float,
) -> PromotionRecord:
    """Record a shadow promotion and optionally fold via ``sn120_v2.headfold``."""
    t0 = time.monotonic()
    promo_dir = config.work_dir / "promotions" / round_id
    promo_dir.mkdir(parents=True, exist_ok=True)

    # Copy winning adapter into shadow promotion archive so it is preserved.
    saved_adapter = promo_dir / "winner_adapter"
    if saved_adapter.exists():
        shutil.rmtree(saved_adapter)
    if adapter_path.is_dir():
        shutil.copytree(adapter_path, saved_adapter)
    else:
        saved_adapter.mkdir(parents=True, exist_ok=True)

    new_head_id = _derive_shadow_head_id(parent_head_version_id, round_id, adapter_hash or winner_model_id)
    plan_path = promo_dir / "promotion_plan.json"

    folded_base: str | None = None
    folded_master: str | None = None
    mode = "shadow_plan_only"
    notes = "Shadow plan only: adapter archived and promotion plan written; live caches untouched."

    if config.promotion_mode == "fold":
        try:
            from ..headfold import FoldJob, run_fold  # type: ignore[attr-defined]

            out_base = promo_dir / "folded_base"
            out_master = promo_dir / "folded_master"
            job = FoldJob(
                master_dir=config.fp32_master_dir,
                base_dir=config.base_model_dir,
                loras=((saved_adapter, config.lora_rank),),
                out_master=out_master,
                out_base=out_base,
            )
            run_fold(job)
            folded_base = str(out_base)
            folded_master = str(out_master)
            mode = "shadow_folded"
            notes = "Folded winning LoRA into shadow-local base and fp32 master via sn120_v2.headfold."
        except Exception as exc:  # noqa: BLE001 - fall back to plan_only cleanly in shadow
            mode = "shadow_plan_only"
            notes = f"Fold requested but fell back to shadow_plan_only ({type(exc).__name__}: {exc})."

    wall_s = time.monotonic() - t0
    rec = PromotionRecord(
        round_id=round_id,
        mode=mode,
        parent_head_version_id=parent_head_version_id,
        new_head_version_id=new_head_id,
        winner_hotkey=winner_hotkey,
        winner_uid=winner_uid,
        winner_model_id=winner_model_id,
        credit=credit,
        delta=delta,
        se=se,
        adapter_path=str(saved_adapter),
        plan_path=str(plan_path),
        folded_base_dir=folded_base,
        folded_master_dir=folded_master,
        wall_s=wall_s,
        notes=notes,
    )
    plan_path.write_text(json.dumps(rec.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return rec
