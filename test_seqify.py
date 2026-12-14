import json, sys, shutil, tempfile, importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("seqify", "/home/operator/sn120-liquid/seqify.py"); sq = importlib.util.module_from_spec(spec); spec.loader.exec_module(sq)
from sn120_v2.liquid.schema import Job
from sn120_v2.liquid.runner import contract_for, draw_for_job
from sn120_v2.liquid.decide import SEQ_PRESET
seat = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as t:
    R = Path(t); (R / "SEQ_ENABLED").touch(); (R / "kingbank/9d834c92-s4000").mkdir(parents=True)
    sq.R = R
    d = R / seat.name; shutil.copytree(seat, d)
    assert sq.seqify(d).startswith("legacy (no pushed"), "must wait for the pushed bank"
    (R / "kingbank/9d834c92-s4000/PUSHED").touch()
    print(sq.seqify(d)); assert sq.seqify(d) == "already seq"
    jd = json.loads((d / "job.template.json").read_text())
    job = Job.from_json(json.dumps(jd).replace("WORK/", "/tmp/WORK/").replace("PODID", "h-1").replace("GPUIDX", "0").encode())
    assert job.decision.preset == SEQ_PRESET and jd["task_start"] == 0 and jd["task_stop"] == 4000 and jd["king_bank_path"].endswith("9d834c92-s4000.json")
    draw = draw_for_job(job, contract_for(job).params)
    req = {}
    for l in open("/home/operator/sn120-liquid/kingbank/9d834c92-s4000/requests.jsonl"):
        r = json.loads(l); req[r["i"]] = r["t"]
    ids = list(draw.task_ids); assert len(ids) == 4000 and len(set(ids)) == 4000
    assert all(str(ids[i]) == req[i] or req[i].endswith(str(ids[i])) for i in range(4000)), (ids[:3], [req[i] for i in range(3)])
    print("seqify: PASS (waits for PUSHED, converts, idempotent, draw == s4000 bank requests, 4000 unique)")
