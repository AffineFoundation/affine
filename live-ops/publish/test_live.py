
import sys, json, tarfile, os
sys.path.insert(0,"/home/operator/sn120-liquid-publish")
import live_evals as L
from seq_params import seq_params
for sid in sys.argv[1:]:
    tgz = L.RES/sid/"seat.tgz"
    with tarfile.open(tgz) as tf:
        rec = json.load(tf.extractfile("./record.json"))
        caps=[n for n in tf.getnames() if "/captures/" in n and n.endswith(".jsonl")]
        rows=[]
        for n in caps:
            for l in tf.extractfile(n):
                rows.append(json.loads(l))
    ctx = L.ctx_for(sid)
    ok = sum(1 for r in rows if ctx["task_ids"][r["task_pos"]]==r["task_id"]); print(sid,"rows",len(rows),"task_id matches draw order",ok)
    n=ctx["n"]; cand=["?"*n]
    for r in rows:
        if r.get("role")=="candidate":
            p=r["task_pos"]; cand[0]=cand[0][:p]+r["outcome"]+cand[0][p+1:]
    sp=seq_params(None, rec["sequential"])
    pre=L.prefix_len(cand); print("prefix",pre, "stop_n", rec["sequential"].get("stop_n"))
    traj=rec["sequential"]["trajectory"]
    bad=0
    for t in traj:
        c=L.stats_at(ctx,[cand[0][:t["n"]]],t["n"],sp)
        d=max(abs((c[k] or 0)-(t[k] or 0)) for k in ("delta","se","z","ln_lambda","ln_fut"))
        if d>2e-6 or c["status"]!=t["status"]: bad+=1; print("MISMATCH",t,c)
    print("looks",len(traj),"mismatches",bad, "bank K", len(ctx["bank"]), "kbank", rec["sequential"].get("king_bank_k"))
