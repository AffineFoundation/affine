"""Read only staged paid seats. Freeze the bytes actually checked."""

import json
import re
from pathlib import Path

from sn120_v2.admission import check_batch
from sn120_v2.canonical import canonical_json, sha256_hex
from sn120_v2.errors import ContractError

from .budget import load_model_spec, reject_over_budget
from .hparams import validate
from .train_cap import (
    DEFAULT_EST_SCORE_TOK_S,
    DEFAULT_EST_TRAIN_TOK_S,
    DEFAULT_TRAIN_OVERHEAD_S,
    check_train_cap,
)


def select(
    directory,
    n,
    params,
    out,
    *,
    base_dir=None,
    max_weighted_tokens=None,
    train_cap_min=None,
    est_score_tok_s=DEFAULT_EST_SCORE_TOK_S,
    est_train_tok_s=DEFAULT_EST_TRAIN_TOK_S,
    overhead_s=DEFAULT_TRAIN_OVERHEAD_S,
    tokenizer=None,
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model_spec = load_model_spec(base_dir) if (max_weighted_tokens is not None and base_dir is not None) else None
    ordered = []
    skipped = []
    selected = []
    seen = set()
    for path in sorted(Path(directory).iterdir()):
        if not path.is_dir():
            continue
        try:
            meta = json.loads((path / "seat.json").read_bytes())
            seat = str(meta["seat"])
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", seat) or seat == "base":
                raise ValueError("invalid seat")
            if (
                type(meta["position"]) != int
                or type(meta["uid"]) != int
                or not isinstance(meta["hotkey"], str)
                or len(meta["hotkey"]) <= 4
            ):
                raise ValueError("invalid metadata")
            ordered.append((meta["position"], path, seat, meta))
        except (OSError, ValueError, KeyError, TypeError):
            skipped.append({"directory": path.name, "reason": "invalid seat metadata"})
    for _, path, seat, meta in sorted(ordered):
        if len(selected) == n:
            break
        try:
            if meta.get("eligible") is False or meta.get("paid") is False:
                raise ValueError("ineligible or unpaid")
            with (path / "batch.json").open("rb") as f:
                raw = f.read(params.max_batch_bytes + 1)
            if len(raw) > params.max_batch_bytes:
                raise ValueError("too large")
            if sha256_hex(raw) != meta["batch_sha256"]:
                raise ValueError("batch digest mismatch")
            batch = json.loads(raw)
            if not isinstance(batch, dict):
                raise TypeError("invalid batch")
            digest = sha256_hex(canonical_json({k: v for k, v in batch.items() if k != "hotkey"}))
            if digest in seen:
                raise ValueError("duplicate apart from hotkey")
            seen.add(digest)
            check_batch(raw, meta["hotkey"], params)
            ok, reasons = validate(batch, params, size=len(raw))
            if not ok:
                raise ValueError(", ".join(reasons))
            if max_weighted_tokens is not None and base_dir is not None:
                rejected, budget_reason = reject_over_budget(
                    path,
                    max_weighted_tokens,
                    params=params,
                    base_dir=base_dir,
                    tokenizer=tokenizer,
                    model_spec=model_spec,
                )
                if rejected:
                    raise ValueError(budget_reason)
            if any(s["seat"] == seat for s in selected):
                raise ValueError("duplicate seat")
            cap_info = None
            if train_cap_min is not None:
                cap_info = check_train_cap(
                    raw,
                    meta["hotkey"],
                    params,
                    cap_min=train_cap_min,
                    est_score_tok_s=est_score_tok_s,
                    est_train_tok_s=est_train_tok_s,
                    overhead_s=overhead_s,
                    tokenizer=tokenizer,
                )
                if cap_info["status"] == "over_train_cap":
                    skipped.append(
                        {
                            "seat": seat,
                            "reason": "over_train_cap",
                            "est_s": cap_info["est_s"],
                            "cap_s": cap_info["cap_s"],
                            "score_old_tokens": cap_info["score_old_tokens"],
                            "train_tokens": cap_info["train_tokens"],
                        }
                    )
                    continue
        except (
            ContractError,
            ValueError,
            OSError,
            KeyError,
            TypeError,
            RecursionError,
            OverflowError,
        ) as exc:
            skipped.append({"seat": seat, "reason": str(exc)})
            continue
        dest = out / "batches" / seat
        dest.mkdir(parents=True)
        meta["seat"] = seat
        if cap_info is not None:
            meta["train_est_s"] = cap_info["est_s"]
            if cap_info["status"] == "near_train_cap":
                meta["near_train_cap"] = True
        (dest / "seat.json").write_text(json.dumps(meta))
        (dest / "batch.json").write_bytes(raw)
        selected.append(meta)
    (out / "selection.json").write_text(json.dumps({"selected": selected, "skipped": skipped}, indent=2))
    return selected
