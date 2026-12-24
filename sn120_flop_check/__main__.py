"""Official SN120 batch FLOP budget checker (formula qwen4-35b-a3b-v1).

This runs the exact check the validator runs at dispatch (continuous/intake.py:
``flop_budget.check_batch(batch, budget=270_000_000_000_000_000, refjob_path=template)``).
`_validator/sn120_epoch/flop_budget.py` and the `sn120_v2` modules it calls are
byte-for-byte copies of the validator's files.

Usage (from the repository root):
  python -m sn120_flop_check check batch.json --tokenizer <dir with the Qwen/Qwen4-35B-A3B tokenizer>

Exit status: 0 = within the cap, 1 = over the cap (the validator rejects it), 2 = error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "_validator"
MAX_BATCH_FLOPS = 270_000_000_000_000_000  # continuous/intake.py MAX_BATCH_FLOPS
DEFAULT_REFJOB = HERE / "base_recipe_refjob.json"
TOKENIZER_HINT = (
    "pass --tokenizer DIR pointing at the Qwen/Qwen4-35B-A3B tokenizer files "
    "(revision c93e56b88723044caa5fb44d752795e41f7a0cc8 on Hugging Face; the same files "
    "are in any downloaded king/base directory)"
)


def _load_validator_module():
    # Put the vendored validator copies first and drop any sn120_v2 / sn120_epoch already
    # imported from elsewhere, so the check always runs the validator's code.
    for name in [n for n in sys.modules if n.split(".")[0] in ("sn120_v2", "sn120_epoch")]:
        del sys.modules[name]
    sys.path.insert(0, str(VENDOR))
    from sn120_epoch import flop_budget
    loaded = Path(flop_budget.__file__).resolve()
    if VENDOR not in loaded.parents:
        raise RuntimeError(f"loaded {loaded}, not the vendored validator copy")
    return flop_budget


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sn120_flop_check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="count FLOPs and compare with the 2.7e17 cap")
    p.add_argument("batch", help="path to batch.json")
    p.add_argument("--tokenizer", required=True, help="directory with the Qwen/Qwen4-35B-A3B tokenizer")
    p.add_argument("--budget", type=float, default=MAX_BATCH_FLOPS, help="cap in FLOPs (default: the validator's 2.7e17)")
    p.add_argument("--refjob", default=str(DEFAULT_REFJOB), help="job template / refjob holding the base recipe")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true", help="print the full validator result as JSON")
    args = ap.parse_args(argv)

    fb = _load_validator_module()
    try:
        res = fb.check_batch(Path(args.batch), budget=args.budget, tokenizer_path=args.tokenizer,
                             refjob_path=args.refjob, seed=args.seed)
    except Exception as exc:  # same fail-closed behaviour as the validator
        hint = f" ({TOKENIZER_HINT})" if "tokenizer" in str(exc).lower() or isinstance(exc, OSError) else ""
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}{hint}"}))
        return 2
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        verdict = "PASS" if res["ok"] else "FAIL (validator rejects: rejected by FLOP check)"
        print(f"formula: {res['formula_version']}")
        print(f"batch_sha256: {res['batch_sha256']}")
        print(f"total FLOPs: {res['flops']:,}")
        print(f"cap: {int(res['budget']):,}")
        print(f"percent of cap: {100.0 * res['flops'] / res['budget']:.2f}%")
        print(f"result: {verdict}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
