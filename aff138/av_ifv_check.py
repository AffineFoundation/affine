"""AV go-live check for AFF-138 if_verify_v1 (run with the code dir under test; never touches the live reserve):
1. official 'reserve ingest --env if_verify_v1' into a TEMP COPY of reserve-live;
2. catalog load: ifv rows -> IfTask, math (and swe, if present) rows unchanged, prompt<->task lookup both ways;
3. mixed grading with build_grader: math via GradePool, IF via IfScorer (oracle-built compliant replies pass, violations fail).
Usage (on the validator host):  SN120_CODE_V2=<code-dir>/v2 <venv>/bin/python av_ifv_check.py <ingest_ifv1.jsonl>"""
import json, os, shutil, subprocess, sys, tempfile
CODE = os.environ["SN120_CODE_V2"]; PY = sys.executable; INGEST = os.path.abspath(sys.argv[1])
LIVE = "/home/operator/sn120-liquid/reserve-live"
AUDIT = ["--source", "sn120/if_verify_v1@aff138-seed138 (fresh, decontaminated vs IFEval+IFBench)", "--license", "CC0-1.0",
         "--audit-method", "if_verify_v1-oracle-satisfiable+king-9d834c92-filter-0<p<1", "--audit-ref", "sn120-ifeval-tasks/REPORT.md"]
tmp = tempfile.mkdtemp(prefix="ifv-av-"); res = os.path.join(tmp, "reserve"); shutil.copytree(LIVE, res)
env = dict(os.environ, SN120_RESERVE_DIR=res, PYTHONPATH=CODE)
env.pop("SN120_SWE_REFS", None)
n_in = sum(1 for _ in open(INGEST))
r = subprocess.run([PY, "-m", "sn120_v2.envs.reserve", "ingest", INGEST, "--env", "if_verify_v1", "--prefix", "ifv", *AUDIT],
                   env=env, capture_output=True, text=True, cwd=tmp)
print("ingest rc", r.returncode, r.stdout[-600:], r.stderr[-1200:]); assert r.returncode == 0
code = r'''
import json, sys
from sn120_v2.envs.reserve import load_reserve
from sn120_v2.envs.math_grader import GradePool
from sn120_v2.envs.mixed_grader import build_grader, MixedGrader
from sn120_v2.envs.ifv.task import IfTask
from sn120_v2.envs.ifv.verifier import parse_spec
reserve, cat = load_reserve(with_catalog=True)
ifv = [t for t in cat.task_ids if t.startswith("ifv:")]; mth = [t for t in cat.task_ids if t.split(":")[0] in ("math", "dapo")]
print("catalog", len(cat.task_ids), "ifv", len(ifv), "math", len(mth))
assert len(ifv) == int(sys.argv[1]), (len(ifv), sys.argv[1])
t = cat.task(ifv[0]); m = cat.task(mth[-1])
assert isinstance(t, IfTask) and type(m).__name__ == "Task"
assert cat.task_for_prompt(t.batch_prompt()) is t and cat.task_for_prompt(t.problem) is t and cat.task_for_prompt(m.batch_prompt()) is m
g = build_grader(lambda: GradePool(workers=2, timeout_s=20.0)); assert isinstance(g, MixedGrader) and g.ifv is not None
jobs = [(m, "\\boxed{" + m.answer + "}", False), (t, "<think>x</think>", False), (t, "anything", True), (m, "\\boxed{definitely wrong 12345}", False)]
codes = [x.code for x in g.grade_many(jobs)]; g.close(); print("mixed codes", codes)
assert codes == ["P", "F", "C", "F"], codes
for i in ifv: parse_spec(cat.task(i).answer)
print("AV_IFV_CHECK_OK")
'''
r = subprocess.run([PY, "-c", code, str(n_in)], env=env, capture_output=True, text=True, cwd=tmp)
print(r.stdout[-1500:], r.stderr[-3000:]); shutil.rmtree(tmp); assert r.returncode == 0
