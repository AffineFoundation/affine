"""carryfwd.py MODE NEW_H8 SEAT [SEAT...]   (AV)  -- one-time FREE re-eval on the new head (Jacob 2026-12-11)
MODE passer : SEAT passed the SEQ-Balanced crown bar on a superseded head while another model crowned first. It does NOT enter
              the king list; it gets exactly ONE free re-eval on the new head: seat <uid-hk8-batch8>-cf1, seat.json
              carry_forward_count=1, free_reeval=true, carried_from=<seat>. A seat that is itself a carry (-cf1) is never carried again.
MODE aborted: SEAT was stopped (stale-head abort at a crown) or never started before it produced a scored record; the miner's paid eval
              is honoured once on the new head (free_reeval=true, carry_forward_count=0, reason aborted_stale_head).
Sybil/loop safety: ledger state/carry-forward.jsonl keyed (uid-hk8-batch8, new head): at most one per key per head, never for a
seat that already has a scored record on the new head, never when the miner's live commit changed (newsubs handles that as a
normal new submission), never for -cf seats in passer mode. No miner payment is charged (prepsel FREE_REEVAL=1). Prints no secrets."""
import json, os, re, subprocess, sys, tarfile, time
from pathlib import Path
R = Path("/home/operator/sn120-liquid"); LED = R / "state" / "carry-forward.jsonl"
MODE, H8, SEATS = sys.argv[1], sys.argv[2], sys.argv[3:]
assert MODE in ("passer", "aborted") and re.fullmatch(r"[0-9a-f]{8}", H8)
def key(seat): return "-".join(re.sub(r"-r\d+$", "", seat).split("-")[:3])
def scored_on(k, h8):
    for d in (R / "results").glob(k + "*"):
        t = d / "seat.tgz"
        if not t.exists() or t.stat().st_size == 0: continue
        try:
            with tarfile.open(t) as tf:
                m = next((x for x in tf.getmembers() if x.name.endswith("record.json")), None)
                r = json.load(tf.extractfile(m)) if m else {}
        except Exception: continue
        if r.get("status") not in (None, "infra") and (r.get("head_version_id") or "")[:8] == h8: return True
    return False
led = [json.loads(l) for l in open(LED)] if LED.exists() else []
seen = {(e["key"], e["head"]) for e in led}
line = json.loads((R / "state/public-queue-refresh.json").read_text())["queue"]["line"]
live = {f"{s['uid']}-{s['hotkey'][:8]}-{s['batch_sha256'][:8]}" for s in line if s.get("file_valid") and not s.get("held")}
have = {re.sub(r"-r\d+$", "", n) for n in os.listdir(R / "seats")}
sel = []
for seat in SEATS:
    k = key(seat)
    if MODE == "passer" and "-cf" in seat: print(seat, "refused: already a carry-forward (one only)"); continue
    if (k, H8) in seen: print(seat, "refused: already carried/requeued on", H8); continue
    if k not in live: print(seat, "skip: commit changed or not in the live line (handled as a new submission)"); continue
    if any(h == k or h.startswith(k + "-") for h in have): print(seat, "skip: already has a seat on", H8); continue
    if scored_on(k, H8): print(seat, "skip: already scored on", H8); continue
    sel.append((seat, k))
if not sel: sys.exit(0)
stage = R / f"prep-cf-{H8}-{int(time.time())}"; selp = stage.with_suffix(".sel.json")
selp.write_text(json.dumps([k for _, k in sel]))
env = dict(os.environ, SELECT=str(selp), FREE_REEVAL="1", REPOINT_REF=str(R / f"headapply/refjob-{H8}/job.template.json"), SN120_CODE=str(R / "code"))
p = subprocess.run([str(R / "venv/bin/python"), str(R / "prepsel.py"), "https://affine.io/mining.json", str(stage), str(len(sel)),
                    "irt-fc0e94b908e4da813d0053c62c07f2e1b1bd930de4553b2f77e6e58e5099da55"], env=env, capture_output=True, text=True, timeout=900)
print("prepsel:", p.stdout.strip()[-300:].replace("\n", " | "), p.stderr.strip()[-200:].replace("\n", " | "))
for seat, k in sel:
    d = stage / k
    if not (d / "job.template.json").exists(): print(seat, "prep failed; not carried"); continue
    nk = k + "-cf1" if MODE == "passer" else k + "-ab1"
    jd = json.loads((d / "job.template.json").read_text())
    if "runner_id" in jd: jd["runner_id"] = "seat-" + nk
    (d / "job.template.json").write_text(json.dumps(jd, sort_keys=True))
    sj = json.loads((d / "seat.json").read_text())
    sj.update(seat=nk, free_reeval=True, carry_forward_count=1 if MODE == "passer" else 0, carried_from=seat,
              carry_reason="superseded_seq_passer" if MODE == "passer" else "aborted_stale_head", carried_to_head=H8)
    (d / "seat.json").write_text(json.dumps(sj))
    d.rename(stage / nk)
    with open(LED, "a") as f:
        f.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": MODE, "key": k, "head": H8, "from": seat, "seat": nk}) + "\n")
    print(seat, "->", nk, "free re-eval on", H8)
m = subprocess.run([sys.executable, str(R / "movestage.py"), str(stage)], capture_output=True, text=True, timeout=600)
print(m.stdout.strip()[-400:].replace("\n", " | "))
