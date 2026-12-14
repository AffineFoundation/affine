#!/bin/bash
# Generator intake vs. its 3.15 rollouts/s and 13,500 s budget (reads the scorer box's progress.json; prints no secrets)
/workspace/sn120-liquid-watch/kb.sh 'cd /root/gen/jobs && E=$(ls | tail -1) && python3 - "$E" <<"PY"
import json,os,sys,time
e=sys.argv[1]; p=json.load(open(f"{e}/out/progress.json")); t0=os.path.getmtime(f"{e}/job.json")
n=sum(t.get("n",0) for t in p["tasks"]); el=time.time()-t0; done=os.path.exists(f"{e}/out/DONE")
dec={}
for t in p["tasks"]: dec[t["decision"]]=dec.get(t["decision"],0)+1
print(json.dumps({"utc":time.strftime("%H:%MZ",time.gmtime()),"epoch":e,"stage":p.get("stage"),"done":done,"rollouts":n,"elapsed_s":int(el),
 "rate_per_s":round(n/max(el,1),2),"target_rate":3.15,"budget_s":13500,"decisions":dec}))
PY'
