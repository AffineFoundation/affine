"""AV: build king-bank requests for the current head/draw (prod chat_body, prod rollout seeds). Writes requests.jsonl. No secrets printed."""
import json, os, sys
sys.path.insert(0, os.environ.get("SN120_CODE", "/home/operator/sn120-liquid/current-code") + "/v2")
os.environ.setdefault("SN120_RESERVE_DIR", "/home/operator/sn120-liquid/reserve-live")
from pathlib import Path
from sn120_v2.liquid.schema import Job
from sn120_v2.liquid.runner import contract_for, draw_for_job
from sn120_v2.catalog_view import LiveCatalog
from sn120_v2.gpu.evaluator import chat_body
from sn120_v2.sampling import rollout_seed
from sn120_v2.types import NULL_MODEL
seat, out = sys.argv[1], Path(sys.argv[2])
raw = Path(seat).read_text().replace("WORK/", "/tmp/WORK/")
job = Job.from_json(raw.encode())
params = contract_for(job).params; draw = draw_for_job(job, params)
cat = LiveCatalog(allow_retired=True)
pos = {t: i for i, t in enumerate(job.task_schedule)} if job.task_schedule else {}
order = sorted(range(len(draw.task_ids)), key=lambda i: pos.get(draw.task_ids[i], i))
K = int(os.environ.get("KB_K") or 8)  # AFF-154 (Jacob 2026-12-13 03:00 UTC): K=8 king samples per task by default (was params.null_samples=2)
out.mkdir(parents=True, exist_ok=True)
with open(out / "requests.jsonl", "w") as f:
    for s in range(K):
        for i in order:
            t = draw.task_ids[i]
            body = chat_body(NULL_MODEL, cat.task(t).messages(), rollout_seed(job.round_seed, t, s), params)
            body["priority"] = -10
            f.write(json.dumps({"i": i, "s": s, "t": t, "body": body}) + "\n")
meta = {"head_version_id": job.contract["head"]["head"]["version_id"] if "head" in job.contract["head"] else None,
        "n_tasks": len(draw.task_ids), "K": K, "max_output_tokens": params.max_output_tokens}
(out / "meta.json").write_text(json.dumps(meta))
print(json.dumps(meta))
