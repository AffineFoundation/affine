import json
f=lambda p: json.loads(open(p).read()[4:])
b,c=f("/tmp/n2"),f("/tmp/o1")
d=[k for k in c if k not in ("newest_started","running","idle_gpus") and c[k]!=b[k]]
print("compared",len(c),"diffs",d)
