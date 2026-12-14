#!/usr/bin/env python3
"""Rewrite affine.io llms.txt (root and public/ copies) for the live epoch system. Idempotent.
The v2 site pull rewrites llms.txt from the store each run; this restores the live text right after (path unit + timer).
1. Adds a short notice after the title that points to the live rules.
2. Removes round-era guidance the live code no longer follows: the round intro, start-here steps 6-9 (one entry per round,
   z crown gate, confirmation, round payout), "## 3. The round now", "### Duplicate and null batches", "## 6. Judging" and
   "## 7. Payout" (with the crown confirmation record). The rule changelog is kept but labelled as history.
3. Appends the live section (llms_liquid_section.md): epochs, cohort, draw, sampling, score, eligibility, crown, payout.
The snapshot_digest paragraph is untouched, so the mining.json / llms.txt pair check still holds.
History: Jacob pt1079u (2026-12-11 19:19 UTC); epoch rewrite 2026-12-14 (UTC), Jacob via Codex."""
import os, re, sys
from pathlib import Path
SITE = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/operator/subnet120/affine/website")
SECTION = (Path(__file__).resolve().parent / "llms_liquid_section.md").read_bytes()
BEGIN = b"<!-- sn120-liquid-public-evals:begin -->"
TB, TE = b"<!-- sn120-liquid-public-evals:top -->", b"<!-- sn120-liquid-public-evals:top-end -->"
TOP = (TB + b"\n> **Live now: epochs, one crown per completed epoch (since 2026-12-14 17:40 UTC).** Every batch in an epoch runs the same\n"
       b"> 4,000 tasks; the highest final eligible score wins, with no bar. The full live rules, checked against the public source, are in\n"
       b"> the section \"Live system now\" at the end of this file. It wins over everything else here. Round-era rules (z gates,\n"
       b"> confirmation, SEQ early stops, round payout) are retired and were removed from this file.\n" + TE + b"\n\n")
CR_OLD = (b"- A newly paid king first gets weights from the next hourly write (:05 UTC); with commit-reveal that shows in\n"
          b"  incentive one to two epochs later (about 1\xe2\x80\x932.5 h after the round closes).\n")
CR_NEW = (b"- A newly paid king first gets weights from the next hourly write (:05 UTC). Commit-reveal is off since\n"
          b"  2026-12-13 19:25 UTC (block 9715469), so the weights are set directly and apply at the next epoch.\n")
INTRO_NEW = (b"You upload one JSON file per hotkey: prompts, rollouts and rewards. The validator trains one bounded LoRA from the\n"
             b"current head with the published recipe and scores it in the next epoch. How epochs, scoring, eligibility, the crown and\n"
             b"payout work now is in the section \"Live system now\" at the end of this file.\n\n")
STEPS_NEW = (b"6. **Epochs.** Paid, valid batches join the next epoch's cohort; every batch in an epoch runs the same 4,000 tasks and the\n"
             b"highest final eligible score is crowned once the epoch completes (section \"Live system now\").\n\n")
NOTE = (b"> Round-era text: `z_crown`, `z_bar`, confirmation, anchors and gate draws below no longer decide crowns. The live\n"
        b"> rules are in the section \"Live system now\" at the end of this file.\n")
def cut(data, start, stops):
    """Remove from the line that starts with start up to (not including) the first following line that starts with any stop."""
    i = data.find(b"\n" + start)
    if i < 0:
        return data
    ends = [j for j in (data.find(b"\n" + s, i + 1) for s in stops) if j > 0]
    if not ends:
        return data
    return data[:i] + data[min(ends):]
def build(data: bytes) -> bytes:
    data = data.replace(CR_OLD, CR_NEW)
    if BEGIN in data:
        data = data.split(BEGIN)[0].rstrip(b"\n") + b"\n"
    if TB in data and TE in data:
        a, rest = data.split(TB, 1); data = a + rest.split(TE, 1)[1].lstrip(b"\n")
    # round intro paragraph -> short pointer
    i = data.find(b"You upload one JSON file per hotkey"); j = data.find(b"## Start here", i)
    if i >= 0 and j > i:
        data = data[:i] + INTRO_NEW + data[j:]
    # start-here steps 6-9
    i = data.find(b"6. **One entry per hotkey per round"); j = data.find(b"\n### Live task bodies", i)
    if i >= 0 and j > i:
        data = data[:i] + STEPS_NEW + data[j + 1:]
    data = cut(data, b"## 3. The round now", [b"## 4. "])
    data = cut(data, b"### Duplicate and null batches", [b"### ", b"## "])
    data = cut(data, b"## 6. Judging", [b"## 8. "])
    data = data.replace(b"## Start here: live-pool mining in nine steps", b"## Start here: live-pool mining in six steps", 1)
    for h in (b"## 10. ", b"## 11. "):
        i = data.find(b"\n" + h)
        if i >= 0:
            e = data.find(b"\n", i + 1)
            if NOTE not in data[e:e + len(NOTE) + 4]:
                data = data[:e + 1] + b"\n" + NOTE + data[e + 1:]
    data = data.replace(b"\n## Rule changelog\n", b"\n## Rule changelog (history; the live rules are in \"Live system now\")\n", 1)
    first, nl, rest = data.partition(b"\n")
    body = first + b"\n\n" + TOP + rest.lstrip(b"\n") if first.startswith(b"# ") else TOP + data
    return body.rstrip(b"\n") + b"\n\n" + SECTION.lstrip(b"\n")
if __name__ == "__main__":
    for p in (SITE / "llms.txt", SITE / "public" / "llms.txt"):
        if not p.is_file():
            continue
        data = p.read_bytes(); new = build(data)
        if new == data:
            continue
        tmp = p.with_name("." + p.name + ".aug.tmp")
        tmp.write_bytes(new); os.chmod(tmp, 0o644); os.replace(tmp, p)
        print("augmented", p.relative_to(SITE))
