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


def _hash_files(path: Path) -> dict[str, str]:
    """sha256 of every regular file below ``path``, ignoring dotfiles such as ``.sn120-verified.json``."""
    from ..gpu.resident import hash_tree

    return {k: v for k, v in hash_tree(path).items() if not any(part.startswith(".") for part in Path(k).parts)}


def _adapter_files(adapter: Path) -> dict[str, str]:
    return _hash_files(adapter)


def _checkpoint_view(src: Path, dst: Path) -> Path:
    """Symlink every non-dotfile of a cache entry into dst (metadata dotfiles are left out)."""
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name.startswith("."):
            continue
        target = dst / item.name
        if not target.exists():
            target.symlink_to(item.resolve())
    return dst


def fold_winner_live(
    *,
    round_id: str,
    config: SyncConfig,
    parent_head_version_id: str,
    parent_manifest: dict[str, Any],
    winner_hotkey: str,
    winner_uid: int,
    winner_model_id: str,
    adapter_path: Path,
    credit: float,
    delta: float,
    se: float,
) -> PromotionRecord:
    """Fold the winning LoRA into the parent fp32 master and export the bf16 base.

    Uses the same pipeline as continuous promotion (continuous_code/promotion.py):
    ``sn120_v2.headfold.run_fold(FoldJob(master, base, ((adapter, rank),), ...))`` and
    installs the verified results into the shared cache under their manifest digests.
    The child head version id is computed exactly like the continuous promoter
    (``HeadVersion.make`` with ``round_id`` = winner LoRA manifest digest).
    """
    import fcntl
    import os
    import tempfile
    import time as _time

    from ..canonical import manifest_digest
    from ..gpu.resident import hash_tree
    from ..headfold import FoldJob, run_fold
    from ..types import HeadManifest, HeadVersion

    t0 = time.monotonic()
    promo_dir = config.work_dir / "promotions" / round_id
    promo_dir.mkdir(parents=True, exist_ok=True)
    saved_adapter = promo_dir / "winner_adapter"
    if saved_adapter.exists():
        shutil.rmtree(saved_adapter)
    shutil.copytree(adapter_path, saved_adapter, symlinks=False)
    adapter_files = _adapter_files(saved_adapter)
    lora_hash = manifest_digest(adapter_files)
    rank = int(json.loads((saved_adapter / "adapter_config.json").read_text(encoding="utf-8"))["r"])

    parent = HeadManifest.from_dict(parent_manifest)
    if parent.head.version_id != parent_head_version_id:
        raise ValueError("parent manifest does not match the active head")
    cache = Path(config.cache_root)

    def hash_tree_checked(pth: Path) -> dict[str, str]:
        return _hash_files(pth.resolve())

    base = cache / parent.head.base_hash
    master = cache / parent.head.base_fp32_master_digest
    if hash_tree_checked(base) != parent.base_files:
        raise ValueError("parent bf16 base failed verification")
    if hash_tree_checked(master) != parent.master_files:
        raise ValueError("parent fp32 master failed verification")

    def _install(staged: Path, dest: Path, files: dict[str, str]) -> None:
        if dest.exists():
            if _hash_files(dest.resolve()) != files:
                raise ValueError(f"existing cache entry {dest.name[:12]} differs from folded output")
            shutil.rmtree(staged)
            return
        if _hash_files(staged) != files or manifest_digest(files) != dest.name:
            raise ValueError("folded output digest mismatch")
        staged.rename(dest)

    with (cache / ".sn120-fold.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=cache, prefix=".building-sync-") as folder:
            stage = Path(folder)
            # The shared cache also holds .sn120-verified.json / .sn120-verify.lock; the fold kernel
            # requires the master dir to hold only weight parts (continuous folds from a clean job cache).
            clean_master = _checkpoint_view(master.resolve(), stage / "src_master")
            clean_base = _checkpoint_view(base.resolve(), stage / "src_base")
            built = run_fold(FoldJob(clean_master, clean_base, ((saved_adapter, rank),),
                                     stage / "master", stage / "base", threads=16))
            base_id, master_id = built.ids
            version = HeadVersion.make(
                parent_version_id=parent.head.version_id,
                base_hash=base_id,
                base_fp32_master_digest=master_id,
                loras=(),
                round_id=lora_hash,
                applied_at=int(_time.time()),
            )
            child = HeadManifest(version, built.base_files, built.master_files, {})
            _install(stage / "base", cache / base_id, child.base_files)
            _install(stage / "master", cache / master_id, child.master_files)

    manifest_path = promo_dir / "head_manifest.json"
    manifest_path.write_text(json.dumps(child.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    heads_dir = config.work_dir / "heads"
    heads_dir.mkdir(parents=True, exist_ok=True)
    (heads_dir / f"{version.version_id}.json").write_text(json.dumps(child.to_dict(), sort_keys=True), encoding="utf-8")

    # Publication bundle: everything the validator needs to publish the new king.
    bundle = {
        "round_id": round_id,
        "version": version.version_id,
        "parent": parent.head.version_id,
        "candidate": lora_hash,
        "winner_hotkey": winner_hotkey,
        "winner_uid": winner_uid,
        "winner_model_id": winner_model_id,
        "head": child.to_dict(),
        "adapter_files": adapter_files,
        "rank": rank,
        "adapter_path": str(saved_adapter),
        "publish_mode": config.publish_mode,
    }
    (promo_dir / "publish_bundle.json").write_text(json.dumps(bundle, indent=2, sort_keys=True), encoding="utf-8")

    rec = PromotionRecord(
        round_id=round_id,
        mode="live_folded",
        parent_head_version_id=parent.head.version_id,
        new_head_version_id=version.version_id,
        winner_hotkey=winner_hotkey,
        winner_uid=winner_uid,
        winner_model_id=winner_model_id,
        credit=credit,
        delta=delta,
        se=se,
        adapter_path=str(saved_adapter),
        plan_path=str(promo_dir / "publish_bundle.json"),
        folded_base_dir=str(cache / base_id),
        folded_master_dir=str(cache / master_id),
        wall_s=time.monotonic() - t0,
        notes=f"Folded winning LoRA {lora_hash[:12]} into bf16 base {base_id[:12]} and fp32 master {master_id[:12]}.",
    )
    (promo_dir / "promotion_plan.json").write_text(json.dumps(rec.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return rec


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
