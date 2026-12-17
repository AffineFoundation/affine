import json


def build(out, rating, timings, seats, excluded, usd_per_hour, base_hash):
    labels = {"base": "base"}
    for m in seats:
        label = f"{m['uid']}-{m['hotkey'][:4]}…"
        if label in labels.values():
            label += f" (position {m['position']})"
        labels[m["seat"]] = label

    def players(mapping):
        return {labels[k]: v for k, v in mapping.items()}

    public = dict(rating)
    public["players"] = players(rating["players"])
    public["matrix"] = players({p: players(row) for p, row in rating["matrix"].items()})
    summary = rating["stability"]
    public["stability"] = dict(summary, bootstrap_top1=players(summary["bootstrap_top1"]))
    phases = timings["phases"]
    safe = dict(timings, failed=players(timings["failed"]), tokens=players(timings.get("tokens", {})))

    def mask_phase(k):
        for prefix in ("train/", "merge/"):
            if k.startswith(prefix) and k[len(prefix):] in labels:
                return prefix + labels[k[len(prefix):]]
        return k

    safe["phases"] = {mask_phase(k): v for k, v in phases.items()}
    if "per_gpu" in timings:
        safe["per_gpu"] = {
            g: (
                dict(entry, player=labels.get(entry.get("player"), entry.get("player")))
                if isinstance(entry, dict)
                else entry
            )
            for g, entry in timings["per_gpu"].items()
        }
    if "train_order" in timings:
        safe["train_order"] = [labels.get(s, s) for s in timings["train_order"]]
    if "reused_train" in timings:
        safe["reused_train"] = [labels.get(s, s) for s in timings["reused_train"]]
    if isinstance(timings.get("train_plan"), dict):
        tp = dict(timings["train_plan"])
        if isinstance(tp.get("seats"), list):
            tp["seats"] = [
                dict(e, seat=labels.get(e.get("seat"), e.get("seat"))) if isinstance(e, dict) else e
                for e in tp["seats"]
            ]
        safe["train_plan"] = tp
    if isinstance(timings.get("train_estimates"), dict):
        safe["train_estimates"] = {
            labels.get(k, k): v for k, v in timings["train_estimates"].items()
        }
    safe["longest"] = dict(timings["longest"], player=labels[timings["longest"]["player"]])
    seconds = phases["epoch"]["seconds"]
    winner = labels[rating["winner"]]
    doc = dict(
        public,
        winner=winner,
        serve_layout=timings.get("serve_layout", "multi"),
        timings=safe,
        wall_s=seconds,
        cost_usd=seconds * usd_per_hour / 3600,
        usd_per_hour=usd_per_hour,
        excluded=excluded,
        base_hash=base_hash,
    )
    if timings.get("single_mode") is not None:
        doc["single_mode"] = timings["single_mode"]
    lines = [
        "# Dry-run arena",
        f"Winner **{winner}** · {seconds:.2f} s · ${doc['cost_usd']:.2f}",
        f"Next base `{base_hash}`",
        "",
        "| Player | μ | σ | μ−3σ | Accuracy | W | D | L | Errors | Dropped pairs | Bootstrap top |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    s = doc["stability"]
    for p, r in sorted(doc["players"].items(), key=lambda item: -item[1]["mu"]):
        acc = "—" if r["accuracy"] is None else f"{r['accuracy']:.2%}"
        lines.append(
            f"| {p} | {r['mu']:.4f} | {r['sigma']:.4f} | {r['conservative']:.4f} | {acc} | {r['win']} | {r['draw']} | {r['loss']} | {r['errors']} | {r['dropped']} | {s['bootstrap_top1'][p]:.1%} |"
        )
    lines += [
        "",
        f"Split-half Kendall τ {s['kendall_tau']:.3f} · top-1 agreement {s['top1_agreement']:.1%}",
        "",
        "Offline admission omits tokenizer and reward checks.",
        "",
    ]
    for kind, why in excluded.items():
        lines.append(f"- Excluded {kind} ({why})")
    for p, why in doc["timings"]["failed"].items():
        lines.append(f"- Failed {p} ({why})")
    lines += ["", "| Phase | Seconds |", "|---|---:|"]
    for name, t in safe["phases"].items():
        lines.append(f"| {name} | {t['seconds']:.3f} |")
    (out / "report.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    (out / "report.md").write_text("\n".join(lines) + "\n")
