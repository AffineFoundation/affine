"""The private once-valid ledger of (batch_sha256, params_hash) pairs.

A pair is only appended. A sha that was judged valid under any parameters hash
is enough to refuse a later not-valid drop: a hash change must not turn a
stale, pending, or flaking verdict into a drop. When the ledger cannot be
read, callers treat it as unreadable (None) and drop no seat for a not-valid
file. Mid-round sidecar checks append here with the same merge, so a valid
file found between opens is not invisible at the next switch.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Collection, Iterable

from . import layout
from .canonical import canonical_json, is_sha256


def once_valid(sha: str, judged_valid: Collection[tuple[str, str]] | None) -> bool:
    """True when this batch sha was judged valid under any parameters hash."""
    return judged_valid is not None and any(pair[0] == sha for pair in judged_valid)


def _load(store: Any, note: Callable[[str], None] | None) -> tuple[dict[str, dict[str, int]], set[tuple[str, str]]] | None:
    """The ledger object and its pairs, or None when it cannot be used."""
    try:
        raw = json.loads(store.get(layout.QUEUE_JUDGED_VALID))
    except KeyError:
        raw = {}
    except Exception as exc:
        if note is not None:
            note(f"judged-valid ledger cannot be read ({type(exc).__name__}); no seat moves back for a not-valid file")
        return None
    if not isinstance(raw, dict) or not all(
        isinstance(by_sha, dict) and all(is_sha256(sha) and type(at) is int for sha, at in by_sha.items())
        for by_sha in raw.values()
    ):
        if note is not None:
            note("judged-valid ledger is malformed; left unchanged; no seat moves back for a not-valid file")
        return None
    known = {(sha, ph) for ph, by_sha in raw.items() for sha in by_sha}
    return raw, known


def append_judged_valid(
    store: Any,
    pairs: Iterable[tuple[str, str]],
    now: int,
    *,
    note: Callable[[str], None] | None = None,
) -> set[tuple[str, str]] | None:
    """Union-append valid (sha, params_hash) pairs. None: the ledger could not be read.

    A failed write still returns the pairs that were read together with ``pairs``,
    so this process can keep protecting them in memory. A concurrent writer is
    retried once; a remaining race still keeps those pairs in the return value.
    """
    wanted = {pair for pair in pairs if is_sha256(pair[0]) and is_sha256(pair[1])}
    known: set[tuple[str, str]] = set()
    for _ in range(2):
        loaded = _load(store, note)
        if loaded is None:
            return None
        raw, known = loaded
        added = [pair for pair in sorted(wanted) if pair not in known]
        if not added:
            return known
        for sha, ph in added:
            raw.setdefault(ph, {})[sha] = now
        try:
            store.put(layout.QUEUE_JUDGED_VALID, canonical_json(raw))
        except Exception as exc:
            if note is not None:
                note(f"judged-valid ledger cannot be written ({type(exc).__name__}); kept in memory")
            return known | wanted
        loaded = _load(store, None)
        if loaded is None:
            return known | wanted
        _, again = loaded
        if wanted <= again:
            return again
        known = again
    return known | wanted
