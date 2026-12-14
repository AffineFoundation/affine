
import sys,json,tarfile
sys.path.insert(0,"/home/operator/sn120-liquid-publish")
import seq_recon as S
for sid,st in (("635-5C4hri68-53baca2b","2026-12-13T14:07:52Z"),("724-5E34RKon-0c48a7b3","2026-12-13T14:07:57Z")):
    rec=json.load(tarfile.open("/home/operator/sn120-liquid/results/%s/seat.tgz"%sid).extractfile("./record.json"))
    r=S.reconstruct(sid, rec["challenger_outcomes"], st)
    print(sid, "n_out", len(rec["challenger_outcomes"][0]), "rec n",rec["n"], r["sp"]["seq_l"], r["verdict"], r["stop_n"], r["ln_lambda"], r["ln_fut"], "rec z",rec["z"], "recon last z", r["trajectory"][-1]["z"], "looks", len(r["trajectory"]))
    for L in (1.151,1.002,0.766):
        sp=dict(r["sp"]); sp["seq_l"]=L
        w,bank=S._ctx(sid); c=[x.rstrip("-") for x in rec["challenger_outcomes"]]
        first=None
        for stop in range(128,len(c[0])+1,128):
            lk=S._look(w,bank,c,stop,sp)
            if lk["status"]!="continue": first=(stop,lk["status"],lk["ln_lambda"]); break
        print("  with L",L,"first crossing",first)
