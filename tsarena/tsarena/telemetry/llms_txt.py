"""Clean SN120 v2 ``llms.txt`` generator derived from ``layout.py`` and ``schema.py``.

Every public endpoint path, format, Cache-Control header, and update cadence is
generated directly from ``layout.TELEMETRY_ENDPOINTS`` so ``llms.txt`` and the
publisher can never drift.

Usage:
    python -m tsarena.telemetry.llms_txt --out tsarena/docs/llms.txt
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Mapping

from . import layout, schema

# Legacy terms that MUST NEVER appear in SN120 v2 llms.txt.
BANNED_LEGACY_TERMS: tuple[str, ...] = (
    "qwen3.5-9b",
    "9b",
    "crown bar",
    "z_bar",
    "z >= 1.5",
    "retired_king_z_bar",
    "sprt",
    "gate-pool",
    "gate_pool",
    "gate pool",
    "public/rollouts/gate",
    "public/rollouts/bench",
    "public/mining.json",
    "public/head.json",
    "public/rounds/",
    "public/irt/",
    "public/pool/active",
    "public/ff/links",
    "distillation",
)

_ENDPOINT_LINE_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*`([^`]+)`\s*\|")


def generate_llms_txt(
    *,
    public_base_url: str | None = None,
    hparams: schema.HparamsFeed | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Render the canonical SN120 v2 ``llms.txt`` document."""
    base_url = (public_base_url or layout.get_public_base_url(environ)).rstrip("/")
    hp = hparams or schema.default_sn120_v2_hparams()
    rules = hp.epoch_rules
    lora = hp.lora_config
    boxes = hp.eval_boxes

    lines: list[str] = [
        "# Affine (Bittensor SN120 v2) — Real-Time Public Telemetry",
        "",
        f"> Public base URL: `{base_url}` (configured via `{layout.PUBLIC_BASE_URL_ENV}`)",
        f"> Schema version: `{schema.SCHEMA_VERSION}` | Network version: `{schema.NETWORK_VERSION}`",
        "",
        "## Network Overview",
        "",
        f"- **Base model**: `{hp.base_model}` (`{hp.base_model_key}`, MoE)",
        f"- **LoRA configuration**: mode `{lora['target_mode']}`, expert max rank `{lora['expert_max_rank']}`, dtype `{lora['dtype']}`, merge kernel `{lora['merge_kernel']}`",
        f"- **Eval infrastructure**: `{boxes['topology']}` (`{boxes['sharding']}` LoRA sharding, max `{boxes['max_loras_per_gpu']}` LoRAs/GPU)",
        f"- **Epoch rules**: synchronous epochs; `{rules['per_batch_train_cap_min']}`-minute per-batch training cap; `{rules['stall_trim_min']}`-minute stall trim",
        f"- **Crowning**: always crowns the highest eligible composite score (`{rules['crown_rule']}`); only byte-identical duplicate batches are excluded (`{rules['duplicate_exclusion']}`)",
        f"- **Emission**: crowned king retains emission for `{rules['king_emission_epochs']}` epochs",
        "- **Judge health**: infrastructure errors drop the affected task without penalizing miners; judge circuit-breaker health is published live",
        "",
        "## Public Telemetry Endpoints",
        "",
        "All paths below are relative to the public base URL (`<base_url>/<path>`).",
        "",
        "| Feed | R2 Key Path | Format | Cache-Control | Update Cadence | Description |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for spec in layout.TELEMETRY_ENDPOINTS:
        lines.append(
            f"| `{spec.name}` | `{spec.key_template}` | `{spec.format}` | `{spec.cache_control}` | {spec.cadence} | {spec.description} |"
        )

    lines.extend(
        [
            "",
            "## Update Cadence & Caching",
            "",
            f"- **Live feeds** (`{layout.CACHE_CONTROL_LIVE}`): coalesced on a 5–10 second cadence during active evaluation.",
            "- **Phase transitions**: epoch open, epoch close, crowning, king batch/LoRA publication, pool updates, and hyperparameter updates flush immediately.",
            f"- **Finalized immutable artifacts** (`{layout.CACHE_CONTROL_IMMUTABLE}`): crowned king manifests, batches, LoRA files, and finalized epoch scores/rollouts are write-once and cached permanently.",
            "",
            "## Schema Conventions",
            "",
            f"- Every top-level JSON feed carries `schema_version` (`{schema.SCHEMA_VERSION}`).",
            "- Every public timestamp is UTC ISO-8601 ending in `Z` (for example `2026-04-16T12:00:00Z`).",
            "- Rollout streams use UTF-8 JSON Lines (`.jsonl`), one record per line, indexed by `epoch_rollouts_manifest`.",
            "- Machine telemetry uses stable salted-hash IDs (`<role>-<16-hex>`) for `eval`, `generator`, and `env-runner` nodes.",
            f"- Explorer clients should start at `{layout.static_key('index')}` to discover every feed URL.",
            "",
            "## Public vs. Private Policy (Fail-Closed)",
            "",
            "### Always Public",
            "- Global environment pool (`global_env_pool`), eval pool (`eval_pool`), and active epoch tasks (`active_eval_tasks`) with full prompts, tests, metadata, and content hashes.",
            "- Live and finalized miner rollouts (with free-text stdout/stderr sanitized) and per-task / per-family / composite scores.",
            "- Network hyperparameters, anonymized machine liveness/utilization, aggregate queue/training counts and timing stats, judge circuit-breaker health, and infra-error drop counts.",
            "- Crowned king manifests, training batches, and trained LoRA artifacts, published immediately upon crowning and never retracted upon later demotion.",
            "",
            "### Never Public (Hard-Blocked)",
            "- Batches (payloads, URLs, or storage keys) of queued miners.",
            "- Batches of failed, disqualified, duplicate, or unknown-status (non-king) miners.",
            "- Trained LoRA weights or artifacts of failed, queued, or unknown-status (non-king) miners.",
            "- Credentials, API keys, tokens, mnemonics, private keys, signed URL query strings, raw IPv4/IPv6 addresses, `host:port` strings, SSH URLs, or internal hostnames.",
            "",
        ]
    )

    return "\n".join(lines)


def extract_documented_endpoints(text: str) -> dict[str, str]:
    """Parse ``{feed_name: key_template}`` from the Endpoints table of ``llms.txt``."""
    found: dict[str, str] = {}
    for line in text.splitlines():
        m = _ENDPOINT_LINE_RE.match(line.strip())
        if m:
            name, key_path = m.group(1), m.group(2)
            found[name] = key_path
    return found


def find_banned_terms(text: str) -> list[str]:
    """Return any banned legacy terms found (case-insensitive word/substring match)."""
    low = text.lower()
    hits: list[str] = []
    for term in BANNED_LEGACY_TERMS:
        if term == "9b":
            if re.search(r"\b9b\b", low):
                hits.append(term)
        elif term in low:
            hits.append(term)
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate SN120 v2 llms.txt")
    parser.add_argument("--out", type=Path, default=None, help="Write output to file (default: stdout)")
    parser.add_argument("--base-url", default=None, help=f"Public base URL (default: ${layout.PUBLIC_BASE_URL_ENV} or {layout.DEFAULT_PUBLIC_BASE_URL})")
    args = parser.parse_args(argv)
    rendered = generate_llms_txt(public_base_url=args.base_url)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
