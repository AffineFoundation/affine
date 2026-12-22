"""AFF-237 privacy filter for public SN120 Run 2 feeds (Dec 22 2026).

Jacob's rule: batches of failed and queued miners, including which UID or hash they belong to,
stay private while a run is live. This filters the PUBLIC COPY only; internal state is untouched.

- evals.json: "waiting" becomes a count; Run 2 (>= epoch 4 / head 4894835e) finished entries that
  failed without being scored lose seat/uid/hotkey/batch hash; failed/queued/carried epoch cohort
  rows lose uid/hotkey/queue_pos. Scored eval results and Run 1 rows are left as they are.
- evals/live.json, evals/live-series.json, evals/rollouts/index.json: same rule for Run 2 failed rows.
- mining.json: queued rows (queue.line, queue.next, queue.files.verdicts) lose batch_sha256, uid,
  hotkey and coldkey; the queue length and verdict counts stay.
- api/live: evals.waiting becomes a count; Run 2 failed finished rows lose seat/uid.

After filtering, check() looks for private identifiers in those sections. If any remain, the section
is reduced to counts only, so the feed keeps publishing.
"""
import copy
import json
import re

RUN2_HEAD8 = "4894835e"
RUN2_FIRST_EPOCH = 4
FAILED = {"infra", "infra_final", "invalid", "interrupted", "timed_out", "failed", "disqualified", "trimmed"}
PENDING = {"waiting", "queued", "prepared", "carried", "carry", "carry_infra", "carry_interrupted"}
PRIVATE = FAILED | PENDING
PUBLIC_COHORT = {"running", "done", "won", "scoring", "training"}
ID_FIELDS = ("seat", "uid", "hotkey", "batch_sha256", "coldkey", "lora_hash", "object_key", "credit")
NOTE = "Counts only: batches of failed and queued miners, and which UID or hash they belong to, stay private during a live run."


def _run2_head(h):
    return isinstance(h, str) and h.startswith(RUN2_HEAD8)


def _scored(e):
    ro = e.get("rollouts")
    if isinstance(ro, dict) and (ro.get("rows") or 0) > 0:
        return True
    n = e.get("n")
    return isinstance(n, (int, float)) and n > 0


def _is_run2_seat(seat):
    m = re.search(r"-e(\d{4})(?:-r\d+)?$", str(seat or ""))
    return bool(m) and int(m.group(1)) >= RUN2_FIRST_EPOCH


def _failed_private_eval(e):
    if not isinstance(e, dict) or e.get("status") not in FAILED:
        return False
    run2 = _run2_head(e.get("head_version_id")) or _run2_head(e.get("head")) or _is_run2_seat(e.get("seat"))
    return run2 and not _scored(e)


def _strip(row, fields=ID_FIELDS):
    for k in fields:
        if k in row:
            row[k] = None if k in ("uid",) else None
    row["private"] = True
    return row


def _status_counts(rows, key="status"):
    out = {}
    for r in rows:
        s = str((r or {}).get(key)) if isinstance(r, dict) else "unknown"
        out[s] = out.get(s, 0) + 1
    return out


def filter_evals(doc):
    """Filter a public evals.json document in place. Returns a summary dict."""
    if not isinstance(doc, dict):
        return {}
    summary = {}
    w = doc.get("waiting")
    if isinstance(w, list) and w:
        summary["waiting_hidden"] = len(w)
        doc["waiting_count"] = len(w)
        doc["waiting"] = []
        doc["waiting_note"] = NOTE
    elif isinstance(w, list):
        # already emptied (live_merge re-reads the public copy): keep the stored count, else use counts.waiting
        if "waiting_count" not in doc:
            doc["waiting_count"] = (doc.get("counts") or {}).get("waiting", 0) if isinstance(doc.get("counts"), dict) else 0
    elif w is None and isinstance(doc.get("counts"), dict) and "waiting_count" not in doc:
        doc["waiting_count"] = doc["counts"].get("waiting", 0)
    hidden = 0
    for e in doc.get("evals") or []:
        if _failed_private_eval(e) and not e.get("private"):
            _strip(e)
            hidden += 1
    summary["failed_evals_hidden"] = hidden
    ep = doc.get("epoch")
    if isinstance(ep, dict) and isinstance(ep.get("cohort"), list):
        try:
            run2_epoch = int(ep.get("epoch_id") or 0) >= RUN2_FIRST_EPOCH
        except (TypeError, ValueError):
            run2_epoch = False
        ch = 0
        if run2_epoch:
            new = []
            for c in ep["cohort"]:
                if isinstance(c, dict) and c.get("status") not in PUBLIC_COHORT and not c.get("private"):
                    c = dict(c)
                    for k in ("uid", "hotkey", "seat", "batch_sha256", "queue_pos", "coldkey"):
                        c.pop(k, None)
                    c["private"] = True
                    ch += 1
                new.append(c)
            ep["cohort"] = new
            carried = ep.get("carry")
            if isinstance(carried, list) and carried:
                ep["carry_count"] = len(carried)
                ep["carry"] = []
        summary["cohort_hidden"] = ch
    for key in ("in_flight",):
        pass
    return summary


def filter_live(doc):
    if not isinstance(doc, dict):
        return {}
    n = 0
    for key in ("in_flight", "evals", "seats"):
        for e in doc.get(key) or []:
            if _failed_private_eval(e) and not e.get("private"):
                _strip(e)
                n += 1
    w = doc.get("waiting")
    if isinstance(w, list):
        if w or "waiting_count" not in doc:
            doc["waiting_count"] = len(w)
        doc["waiting"] = []
    return {"hidden": n}


def filter_index(doc):
    if not isinstance(doc, dict):
        return {}
    n = 0
    for e in doc.get("seats") or []:
        if isinstance(e, dict) and e.get("status") in FAILED and (_run2_head(e.get("head_version_id")) or _is_run2_seat(e.get("seat"))) and not (e.get("rows") or 0) and not e.get("private"):
            _strip(e)
            if "path" in e: e["path"] = None
            if "url" in e: e["url"] = None
            n += 1
    return {"hidden": n}


QUEUE_ID_FIELDS = ("batch_sha256", "uid", "hotkey", "coldkey")


def filter_mining(doc):
    if not isinstance(doc, dict):
        return {}
    q = doc.get("queue")
    if not isinstance(q, dict):
        return {}
    n = 0
    for key in ("line", "next", "pending"):
        rows = q.get(key)
        if isinstance(rows, list):
            for r in rows:
                if isinstance(r, dict):
                    for f in QUEUE_ID_FIELDS:
                        if f in r:
                            r.pop(f, None)
                    n += 1
                    r["private"] = True
    files = q.get("files")
    if isinstance(files, dict) and isinstance(files.get("verdicts"), list):
        for r in files["verdicts"]:
            if isinstance(r, dict):
                for f in QUEUE_ID_FIELDS:
                    r.pop(f, None)
                r["private"] = True
    # queue.dropped: batches removed at the Run 2 switch that never became kings. Public copy keeps counts and
    # reasons only (no uid, hotkey, registration block or round).
    dropped = q.get("dropped")
    nd = 0
    if isinstance(dropped, list) and dropped:
        reasons = {}
        for r in dropped:
            reason = str(r.get("reason") or "unknown") if isinstance(r, dict) else "unknown"
            reasons[reason] = reasons.get(reason, 0) + 1
        q["dropped_count"] = len(dropped)
        q["dropped_reasons"] = dict(sorted(reasons.items()))
        q["dropped"] = []
        nd = len(dropped)
    if n or nd or (isinstance(files, dict) and files.get("verdicts")):
        q["privacy_note"] = NOTE
    return {"queued_rows_hidden": n, "dropped_rows_hidden": nd}


def filter_api_live(doc):
    if not isinstance(doc, dict):
        return {}
    ev = doc.get("evals")
    if not isinstance(ev, dict):
        return {}
    w = ev.get("waiting")
    if isinstance(w, list):
        if w or "waiting_count" not in ev:
            ev["waiting_count"] = len(w)
        ev["waiting"] = []
    n = 0
    for e in ev.get("finished") or []:
        if isinstance(e, dict) and e.get("status") in FAILED and (str(e.get("head") or "").startswith(RUN2_HEAD8) or _is_run2_seat(e.get("seat"))) and not _scored(e) and not e.get("private"):
            for k in ("seat", "uid"):
                e.pop(k, None)
            e["private"] = True
            n += 1
    return {"hidden": n}


# ---------------- check ----------------

def _ids_in(obj):
    found = []
    if isinstance(obj, dict):
        if obj.get("private"):
            for k in ID_FIELDS + ("queue_pos",):
                if obj.get(k) not in (None, ""):
                    found.append(k)
        for v in obj.values():
            found += _ids_in(v)
    elif isinstance(obj, list):
        for v in obj:
            found += _ids_in(v)
    return found


def check_evals(doc):
    """Return a list of problems (strings, no identifiers)."""
    probs = []
    if not isinstance(doc, dict):
        return probs
    if doc.get("waiting"):
        probs.append("waiting lists entries")
    for e in doc.get("evals") or []:
        if _failed_private_eval(e) and any(e.get(k) not in (None, "") for k in ID_FIELDS):
            probs.append("failed Run 2 eval names a private identifier")
            break
    ep = doc.get("epoch")
    if isinstance(ep, dict) and isinstance(ep.get("cohort"), list):
        try:
            run2_epoch = int(ep.get("epoch_id") or 0) >= RUN2_FIRST_EPOCH
        except (TypeError, ValueError):
            run2_epoch = False
        if run2_epoch:
            for c in ep["cohort"]:
                if isinstance(c, dict) and c.get("status") not in PUBLIC_COHORT and any(c.get(k) not in (None, "") for k in ("uid", "hotkey", "seat", "batch_sha256", "queue_pos")):
                    probs.append("failed/queued epoch cohort row names a private identifier")
                    break
    return probs


def check_mining(doc):
    probs = []
    q = (doc or {}).get("queue") if isinstance(doc, dict) else None
    if not isinstance(q, dict):
        return probs
    rows = []
    for key in ("line", "next", "pending"):
        if isinstance(q.get(key), list):
            rows += q[key]
    files = q.get("files")
    if isinstance(files, dict) and isinstance(files.get("verdicts"), list):
        rows += files["verdicts"]
    for r in rows:
        if isinstance(r, dict) and any(r.get(k) not in (None, "") for k in QUEUE_ID_FIELDS):
            probs.append("queued row names a private identifier")
            break
    for r in q.get("dropped") or []:
        if isinstance(r, dict) and any(r.get(k) not in (None, "") for k in QUEUE_ID_FIELDS):
            probs.append("dropped row names a private identifier")
            break
    return probs


def check_live(doc):
    probs = []
    if not isinstance(doc, dict):
        return probs
    if doc.get("waiting"):
        probs.append("waiting lists entries")
    for key in ("in_flight", "evals", "seats"):
        for e in doc.get(key) or []:
            if _failed_private_eval(e) and any(e.get(k) not in (None, "") for k in ID_FIELDS):
                probs.append("failed Run 2 row names a private identifier")
                return probs
    return probs


def check_api_live(doc):
    probs = []
    ev = (doc or {}).get("evals") if isinstance(doc, dict) else None
    if not isinstance(ev, dict):
        return probs
    if ev.get("waiting"):
        probs.append("waiting lists entries")
    for e in ev.get("finished") or []:
        if isinstance(e, dict) and e.get("status") in FAILED and (str(e.get("head") or "").startswith(RUN2_HEAD8) or _is_run2_seat(e.get("seat"))) and not _scored(e) and any(e.get(k) not in (None, "") for k in ("seat", "uid")):
            probs.append("failed Run 2 finished row names a private identifier")
            break
    return probs


def _counts_only_evals(doc):
    doc["waiting_count"] = doc.get("waiting_count", len(doc.get("waiting") or []))
    doc["waiting"] = []
    kept = []
    dropped = []
    for e in doc.get("evals") or []:
        (dropped if _failed_private_eval(e) else kept).append(e)
    if dropped:
        doc["evals"] = kept
        doc["failed_unscored_hidden"] = _status_counts(dropped)
    ep = doc.get("epoch")
    if isinstance(ep, dict) and isinstance(ep.get("cohort"), list):
        ep["cohort_counts"] = _status_counts(ep["cohort"])
        ep["cohort"] = [c for c in ep["cohort"] if isinstance(c, dict) and c.get("status") in PUBLIC_COHORT]
    return doc


def enforce_evals(doc):
    """Filter, then check; if the check still finds private identifiers, fall back to counts only."""
    summary = filter_evals(doc)
    probs = check_evals(doc)
    if probs:
        _counts_only_evals(doc)
        summary["fallback"] = probs
        summary["after_fallback"] = check_evals(doc)
    return summary


def enforce_mining(doc):
    summary = filter_mining(doc)
    probs = check_mining(doc)
    if probs:
        q = doc.get("queue") or {}
        for key in ("line", "next", "pending"):
            if isinstance(q.get(key), list):
                q[key + "_count"] = len(q[key])
                q[key] = []
        if isinstance(q.get("files"), dict) and isinstance(q["files"].get("verdicts"), list):
            q["files"]["verdicts_count"] = len(q["files"]["verdicts"])
            q["files"]["verdicts"] = []
        if isinstance(q.get("dropped"), list) and q["dropped"]:
            q["dropped_count"] = len(q["dropped"])
            q["dropped"] = []
        summary["fallback"] = probs
    return summary


def enforce_live(doc):
    summary = filter_live(doc)
    probs = check_live(doc)
    if probs:
        for key in ("in_flight", "evals", "seats"):
            if isinstance(doc.get(key), list):
                doc[key] = [e for e in doc[key] if not _failed_private_eval(e)]
        doc["waiting"] = []
        summary["fallback"] = probs
    return summary


def enforce_index(doc):
    summary = filter_index(doc)
    left = [e for e in (doc.get("seats") or []) if isinstance(e, dict) and e.get("status") in FAILED
            and (_run2_head(e.get("head_version_id")) or _is_run2_seat(e.get("seat"))) and not (e.get("rows") or 0)
            and any(e.get(k) not in (None, "") for k in ID_FIELDS)]
    if left:
        doc["seats"] = [e for e in doc["seats"] if e not in left]
        summary["fallback"] = ["rollouts index listed failed Run 2 seats"]
    return summary


def enforce_api_live(doc):
    summary = filter_api_live(doc)
    probs = check_api_live(doc)
    if probs:
        ev = doc.get("evals") or {}
        ev["waiting"] = []
        ev["finished"] = [e for e in ev.get("finished") or [] if not (isinstance(e, dict) and e.get("status") in FAILED and (str(e.get("head") or "").startswith(RUN2_HEAD8) or _is_run2_seat(e.get("seat"))) and not _scored(e))]
        summary["fallback"] = probs
    return summary


def filter_site_data(doc):
    """site-data.json queue rows: drop uid/hotkey/coldkey/batch hash of queued miners."""
    q = doc.get("queue") if isinstance(doc, dict) else None
    if not isinstance(q, dict):
        return {}
    n = 0
    for key in ("waiting", "rows"):  # "round" holds seats in the current round, not queued ones
        rows = q.get(key)
        if isinstance(rows, list):
            for r in rows:
                if isinstance(r, dict):
                    for f in QUEUE_ID_FIELDS:
                        r.pop(f, None)
                    r["private"] = True
                    n += 1
    if n:
        q["privacy_note"] = NOTE
    return {"queued_rows_hidden": n}


def check_site_data(doc):
    q = doc.get("queue") if isinstance(doc, dict) else None
    if not isinstance(q, dict):
        return []
    for key in ("waiting", "rows"):
        for r in q.get(key) or []:
            if isinstance(r, dict) and any(r.get(k) not in (None, "") for k in QUEUE_ID_FIELDS):
                return ["site-data queue row names a private identifier"]
    return []


def enforce_site_data(doc):
    summary = filter_site_data(doc)
    probs = check_site_data(doc)
    if probs:
        q = doc.get("queue") or {}
        for key in ("waiting", "rows"):
            if isinstance(q.get(key), list):
                q[key] = []
        summary["fallback"] = probs
    return summary


# ---------------- llms.txt queue table (R2 public/llms.txt) ----------------

HK_RE = re.compile(r"\b5[A-HJ-NP-Za-km-z1-9]{47}\b")
SHA_RE = re.compile(r"\b[0-9a-f]{64}\b")
LLMS_QUEUE_ID_COLUMNS = ("uid", "hotkey", "batch_sha256", "coldkey")


def _queue_table_span(lines):
    """Line indexes [start, end) of the data rows of the '## 4. The queue' table, and its header cells."""
    start = None
    for i, line in enumerate(lines):
        if line.startswith("## 4. The queue"):
            start = i
            break
    if start is None:
        return None
    j = start + 1
    while j < len(lines) and not lines[j].startswith("|"):
        if lines[j].startswith("## "):
            return None
        j += 1
    if j + 1 >= len(lines):
        return None
    header = [c.strip() for c in lines[j].strip().strip("|").split("|")]
    k = j + 2
    while k < len(lines) and lines[k].startswith("|"):
        k += 1
    return j + 2, k, header


def filter_llms(text):
    """Public copy of llms.txt: the queue table keeps every column but uid, hotkey, batch_sha256 and coldkey
    become 'private'. Kings/history tables and the rest of the text are unchanged."""
    lines = text.split("\n")
    span = _queue_table_span(lines)
    if span is None:
        return text
    a, b, header = span
    cols = [header.index(c) for c in LLMS_QUEUE_ID_COLUMNS if c in header]
    for i in range(a, b):
        cells = lines[i].split("|")
        # cells[0] and cells[-1] are the empty edges
        for c in cols:
            if c + 1 < len(cells) - 1:
                cells[c + 1] = " private "
        lines[i] = "|".join(cells)
    return "\n".join(lines)


def check_llms(text):
    """Queued hotkeys/batch hashes left in the queue table of llms.txt (counts only in the result)."""
    lines = text.split("\n")
    span = _queue_table_span(lines)
    if span is None:
        return []
    a, b, header = span
    bad = sum(1 for i in range(a, b) if HK_RE.search(lines[i]))
    return [f"{bad} queue rows name a hotkey"] if bad else []
