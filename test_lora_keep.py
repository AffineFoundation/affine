import sys, tempfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from sn120_v2.liquid.runner import keep_winner_lora, cleanup
with tempfile.TemporaryDirectory() as t:
    w = Path(t); l = w / "store/pending/rounds/liquid/e0/loras/000"; l.mkdir(parents=True)
    for f in ("adapter_model.safetensors", "adapter_config.json", "train_report.json"): (l / f).write_text(f)
    (w / "result").mkdir(); (w / "result" / "seat.tgz").write_text("x"); (w / "batch.json").write_text("{}")
    (w / "rollouts/liquid/captures").mkdir(parents=True); (w / "rollouts/liquid/captures/a.jsonl").write_text("r")
    k = keep_winner_lora(w); assert k == w / "lora-keep" and sorted(p.name for p in k.iterdir()) == ["adapter_config.json", "adapter_model.safetensors", "train_report.json"]
    cleanup(w, keep=w / "result", keep_dir=w / "rollouts/liquid/captures", keep_dirs=(k,))
    left = sorted(str(p.relative_to(w)) for p in w.rglob("*") if p.is_file())
    assert "lora-keep/adapter_model.safetensors" in left and "rollouts/liquid/captures/a.jsonl" in left, left
    assert not any(x.startswith("store/") for x in left) and "batch.json" not in left, left
    with tempfile.TemporaryDirectory() as t2: assert keep_winner_lora(Path(t2)) is None
print("lora keep: PASS", left)
