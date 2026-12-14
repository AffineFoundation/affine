
import re, sys
from pathlib import Path
P = Path("/home/operator/sn120-liquid/epoch/pkg/sn120_epoch")
def sub(path, old, new, count=1):
    s = path.read_text()
    assert old in s, (path.name, old[:60])
    path.write_text(s.replace(old, new, count))

# ---------- open_epoch.py ----------
o = P / "open_epoch.py"
sub(o, '''def find_bank(cfg: dict, digest: str, head8: str) -> dict:''', '''def fresh_seed(root: Path, cfg: dict, hooks, epoch_id: int) -> str:
    """Seed for an epoch after the first: its own, never the head's round_seed or an earlier epoch's seed.

    A seed file already present for this epoch id is a pre-drawn seed (bank built ahead of time) and is used as is.
    """
    pre = st.seed_path(root, epoch_id)
    if pre.exists() and pre.read_text().strip():
        return pre.read_text().strip()
    forbidden = {str((read_json(cfg["head_refjob"], {}) or {}).get("round_seed") or "")}
    for path in st.epochs_dir(root).glob("epoch-*.seed"):
        forbidden.add(path.read_text().strip())
    for _ in range(8):
        seed = hooks.new_seed()
        if seed and seed not in forbidden:
            return seed
    raise RuntimeError("could not draw a fresh epoch seed distinct from round_seed and earlier epoch seeds")


def find_bank(cfg: dict, digest: str, head8: str) -> dict:''')
sub(o, '''        seed, source = hooks.new_seed(), "fresh"''', '''        seed, source = fresh_seed(root, cfg, hooks, epoch_id), "fresh"''')
sub(o, '''    if not bank["ready"] and not bank["name"]:
        problems.append("bank_building needs king_bank_name")''', '''    if not bank["ready"] and not bank["name"]:
        problems.append("bank_building needs king_bank_name")
    if not bank["ready"] and bank["name"]:
        built = read_json(cfgmod.bank_dir(cfg) / bank["name"] / "bank.json", None)
        if built and built.get("draw_digest") != digest:
            problems.append(f"king_bank_name {bank['name']} is a bank for a different draw; this epoch's "
                            f"{source} draw needs its own bank")''')
sub(o, '''"draw": {"seed_commit": seed_commit(seed), "seed": None, "digest": digest,
                     "n_tasks": cfg["n_tasks"], "source": source},''', '''"draw": {"seed_commit": seed_commit(seed), "seed": None, "digest": digest,
                     "n_tasks": cfg["n_tasks"], "source": source,
                     # Epoch 1 reuses the head's own draw (head round_seed): that seed is never revealed.
                     "seed_private": source == "head_refjob"},''')

# ---------- publish.py ----------
pb = P / "publish.py"
sub(pb, '''- At open the validator fixes the head, one task draw ({cfg["n_tasks"]} tasks, fresh each epoch) shared by every batch,
  and each batch's credited rollouts. The draw seed is committed (sha256) at open and revealed at close.''', '''- At open the validator fixes the head, one task draw ({cfg["n_tasks"]} tasks) shared by every batch, and each
  batch's credited rollouts. Each epoch's draw seed is committed (sha256) at open. Epochs after the first use their own
  fresh seed and reveal it at close. Epoch 1's seed stays private: it reuses the head's own draw, so its seed is never
  revealed.''')
sub(pb, '''                  "seed_commit": state["draw"]["seed_commit"],
                  "seed": state["draw"].get("seed") if closed else None},''', '''                  "seed_commit": state["draw"]["seed_commit"],
                  "seed_policy": "private (reuses the head's draw)" if state["draw"].get("seed_private")
                  else "revealed at close",
                  "seed": None if state["draw"].get("seed_private") else (state["draw"].get("seed") if closed else None)},''')

# ---------- close_epoch.py ----------
c = P / "close_epoch.py"
sub(c, '''def _outcomes(record: dict) -> list[str]:''', '''class EligibilityError(RuntimeError):
    """The eligibility command failed to run to a verdict (exit code other than 0/1): the close must not guess."""


def next_epoch_ready(cfg: dict, hooks: open_epoch.Hooks) -> bool:
    """True when epoch N+1 could open right now: no crown pending, restart checks pass, a cohort and a bank exist."""
    try:
        plan = open_epoch.plan(cfg, hooks)
    except Exception:  # noqa: BLE001 - readiness is advisory
        return False
    return not plan.get("problems") and bool(plan.get("cohort"))


def _outcomes(record: dict) -> list[str]:''')
sub(c, '''    def hook(row: dict) -> bool:
        argv = cfgmod.fill(cfg["eligibility_cmd"], seat=row["seat"], epoch=state["epoch_id"])
        if not argv:
            return True
        ok = hooks.run(argv).returncode == 0
        out(f"eligibility {row['seat']}: {'pass' if ok else 'FAIL'}")
        return ok

    cfg_frozen = state["config"]
    result = score.decide(entries, weights, king, rule=cfg_frozen["crown_bar"], fwer=cfg_frozen["fwer"], eligible=hook)
    return result, [], bank''', '''    verdicts: dict[str, bool] = {}

    def hook(row: dict) -> bool:
        """exit 0 eligible, 1 ineligible, anything else aborts the close (never guess, never crown unscreened)."""
        if row["seat"] in verdicts:
            return verdicts[row["seat"]]
        argv = cfgmod.fill(cfg["eligibility_cmd"], seat=row["seat"], epoch=state["epoch_id"])
        if not argv:
            raise EligibilityError("eligibility_cmd is not configured")
        code = hooks.run(argv).returncode
        if code not in (0, 1):
            raise EligibilityError(f"eligibility check for {row['seat']} exited {code}")
        verdicts[row["seat"]] = code == 0
        out(f"eligibility {row['seat']}: {'pass' if code == 0 else 'FAIL'}")
        return verdicts[row["seat"]]

    for row in entries:  # audit every complete, otherwise eligible batch, not only the ones that reach the top
        if row["eligible"] and score.is_complete(row["outcomes"], len(weights)):
            hook(row)
    cfg_frozen = state["config"]
    result = score.decide(entries, weights, king, rule=cfg_frozen["crown_bar"], fwer=cfg_frozen["fwer"], eligible=hook)
    result["eligibility"] = {"checked": len(verdicts), "failed": sorted(s for s, ok in verdicts.items() if not ok)}
    return result, [], bank''')
sub(c, '''    result, problems, bank = evaluate(cfg, state, hooks, out)
    if problems:''', '''    try:
        result, problems, bank = evaluate(cfg, state, hooks, out)
    except EligibilityError as exc:
        out(json.dumps({"epoch": state["epoch_id"], "problems": [f"eligibility: {exc}"]}, indent=2))
        return 1
    if problems:''')
sub(c, '''        seed = st.seed_path(root, state["epoch_id"]).read_text().strip()
        state["draw"]["seed"] = seed
        state = st.transition(state, "closed", hooks.now())
        atomic_write_json(st.epochs_dir(root) / f"epoch-{state['epoch_id']:04d}.seed-reveal.json",
                          {"epoch": state["epoch_id"], "seed": seed, "seed_commit": state["draw"]["seed_commit"],
                           "revealed_at": state["closed_at"]})
        st.save(root, state)''', '''        seed = st.seed_path(root, state["epoch_id"]).read_text().strip()
        private = bool(state["draw"].get("seed_private"))
        if not private:
            state["draw"]["seed"] = seed
        state = st.transition(state, "closed", hooks.now())
        if not private:
            atomic_write_json(st.epochs_dir(root) / f"epoch-{state['epoch_id']:04d}.seed-reveal.json",
                              {"epoch": state["epoch_id"], "seed": seed, "seed_commit": state["draw"]["seed_commit"],
                               "revealed_at": state["closed_at"]})
        st.save(root, state)''')
sub(c, '''        (root / "EPOCH_OPEN").unlink(missing_ok=True)
    out(f"epoch {state['epoch_id']} closed; crown plan written")''', '''        (root / "EPOCH_OPEN").unlink(missing_ok=True)
        # Between epochs nothing dispatches (refill/dispatch.sh honour EPOCH_PAUSED); the open step removes it again.
        (root / "EPOCH_PAUSED").write_text(f"epoch {state['epoch_id']} closed {state['closed_at']}\\n")
        (root / "EPOCH_NEXT_READY").unlink(missing_ok=True)
    out(f"epoch {state['epoch_id']} closed; crown plan written; seed {'kept private' if private else 'revealed'}")
    # Teardown (box nodeteardown via epoch/hold_status.py) holds nodes only while batches are unfinished or EPOCH_NEXT_READY is fresh.
    if not result["crown"] and not cfg["auto_next"] and next_epoch_ready(cfg, hooks):
        (root / "EPOCH_NEXT_READY").write_text(f"{hooks.now()}\\n")
        out("next epoch is ready to open: EPOCH_NEXT_READY written (nodes are kept for a short window)")
    elif not cfg["auto_next"]:
        out("next epoch is not ready (crown pending, or no cohort/bank): nodes are released by teardown once idle")''')
print("patched")
