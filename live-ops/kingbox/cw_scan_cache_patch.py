p="/home/operator/sn120-liquid/cw_scan.py"; s=open(p).read()
old='''def rec(seat):
    t = R / "results" / seat / "seat.tgz"
    if not t.exists(): return None
    try:'''
new='''_CP = R / "state" / "cw_scan_cache.json"
try: _C = json.loads(_CP.read_text())
except Exception: _C = {}
_C2 = {}
def rec(seat):
    t = R / "results" / seat / "seat.tgz"
    if not t.exists(): return None
    st = t.stat(); key = "%d:%d" % (st.st_mtime_ns, st.st_size)
    c = _C.get(seat)
    if c and c.get("k") == key and c.get("r") is not None:
        _C2[seat] = c; return c["r"]
    r = _rec(t)
    if r is not None: _C2[seat] = {"k": key, "r": r}
    return r
def _rec(t):
    try:'''
assert s.count(old)==1
s=s.replace(old,new)
old2='print("JSON" + json.dumps(out))'
assert s.count(old2)==1
s=s.replace(old2,'''try:
    _tmp = _CP.with_suffix(".tmp"); _tmp.write_text(json.dumps(_C2)); os.replace(_tmp, _CP)
except Exception: pass
'''+old2)
open(p,"w").write(s)
print("patched")
