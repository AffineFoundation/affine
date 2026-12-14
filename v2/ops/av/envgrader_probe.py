# eval-node EnvGrader probe (no secrets): mirrors liquid runner admission grader (LiveCatalog + build_grader(GradePool) + pool_grader).probe(),
# then grades math gold, SWE gold (via relay 127.0.0.1:18120) and known-wrong rows through the same MixedGrader.
import os, sys, time
os.environ.setdefault("SN120_RESERVE_DIR", "/root/liq/reserve-live")
sys.path.insert(0, "/root/liq/code/v2")
from sn120_v2.catalog_view import LiveCatalog
from sn120_v2.admission import LazyPool, pool_grader
from sn120_v2.envs.mixed_grader import build_grader
from sn120_v2.envs.math_grader import GradePool
from sn120_v2.replicate import GRADE_TIMEOUT_S, GRADE_WORKERS
if __name__ == "__main__":
    t0 = time.time()
    cat = LiveCatalog(allow_retired=True)
    adm = LazyPool(lambda: build_grader(lambda: GradePool(workers=GRADE_WORKERS, timeout_s=GRADE_TIMEOUT_S)))
    g = pool_grader(cat, adm, chunk=GRADE_WORKERS)
    try:
        allok = g.probe()
        print("envgrader_probe", "all" if allok else "partial", round(time.time() - t0, 1), "s", flush=True)
        ids = list(cat.task_ids)
        swe = [i for i in ids if i.startswith("swe:")]; ifv = [i for i in ids if "if" in i.split(":")[0]]; mth = [i for i in ids if not i.startswith("swe:") and i not in set(ifv)]
        print("catalog", len(ids), "swe", len(swe), "ifv", len(ifv), "other", len(mth), flush=True)
        inner = adm._start() if adm._pool is None else adm._pool
        jobs = [(cat.task(i), "\\boxed{" + cat.task(i).answer + "}", False) for i in mth[-3:]]
        want = ["P"] * 3
        if swe and getattr(inner, "swe", None) is not None:
            from sn120_v2.envs.swe.goldedits import gold_output
            for i in swe[:3]:
                t = cat.task(i); jobs.append((t, gold_output(t.problem, inner.swe.refs[t.answer]["gold"]), False)); want.append("P")
            jobs.append((cat.task(swe[0]), "no edits", False)); want.append("F")
        jobs.append((cat.task(mth[-1]), "\\boxed{definitely wrong 12345}", False)); want.append("F")
        t1 = time.time(); codes = [getattr(x, "code", None) for x in inner.grade_many(jobs)]
        print("mixed codes", codes, "want", want, round(time.time() - t1, 1), "s", flush=True)
        if inner is not adm._pool: inner.close()
        print("ENVPROBE_OK" if allok and codes == want else "ENVPROBE_BAD", flush=True)
    finally:
        adm.close()
