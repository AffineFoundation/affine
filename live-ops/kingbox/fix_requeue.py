import json, re
from pathlib import Path
R=Path("/home/operator/sn120-liquid"); A=R/"assignments.jsonl"; S=R/"seats"
rows=[json.loads(l) for l in A.read_text().splitlines()]
assigned={d.get("seat") for d in rows} | {d.get("new_seat") for d in rows if d.get("event")=="seat_requeued_infra" and d.get("utc","")<"2026-12-09T00:58"}
final={"194-5EHpagVe-b8396f5b-r1":"194-5EHpagVe-b8396f5b","197-5Drvg5FV-beb5540a-r1":"197-5Drvg5FV-beb5540a","370-5DX1P4Yk-30595c22-r1":"370-5DX1P4Yk-30595c22"}
for cur,orig in final.items():
    if (S/cur).exists() and not (S/orig).exists():
        (S/cur).rename(S/orig); print("final, not re-run:",orig)
        with open(A,"a") as f: f.write(json.dumps({"event":"requeue_reverted_final","seat":cur,"restored":orig})+"\n")
infra_bases=["10-5DV7F7qJ-93957dce","107-5FfmM6AL-6b79655a","129-5HCc1TkU-4b5d9320","140-5C4hrfxm-594999b1","141-5C4hrgE7-1b51820a","157-5C4hrg3H-1c2ecfd8","180-5GF7p4si-55d85dc0","388-5Ey8Ffv3-8c68d3ad"]
used={d.get("seat") for d in rows}|{d.get("new_seat") for d in rows}
for b in infra_bases:
    dirs=[p.name for p in S.iterdir() if p.name==b or re.fullmatch(re.escape(b)+r"-r\d+",p.name)]
    pending=[d for d in dirs if d not in {x.get("seat") for x in rows if "host" in x and "event" not in x}]
    for d in dirs:
        if d in {x.get("seat") for x in rows if "host" in x and "event" not in x}:
            k=1
            while (S/f"{b}-r{k}").exists() or f"{b}-r{k}" in used: k+=1
            new=f"{b}-r{k}"; (S/d).rename(S/new); used.add(new)
            with open(A,"a") as f: f.write(json.dumps({"event":"seat_requeued_infra","seat":d,"new_seat":new,"reason":"fresh id (previous id already dispatched)"})+"\n")
            print("requeue",d,"->",new)
        else: print("pending ok",d)
