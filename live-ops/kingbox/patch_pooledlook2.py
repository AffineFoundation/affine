from pathlib import Path
p=Path("/home/operator/sn120-liquid/pooledlook.py"); s=p.read_text()
old='contract = Contract.load('
assert old in s and "_kingw" not in s
new='''# KING FILTER (01:55Z Dec 9): seat pool stores also hold challenger rows (their own weights_sha256). King rows are the
# weights present in every seat's pool; everything else is a challenger and is not king evidence.
_ws = [set(r["weights_sha256"] for r in s["king"]) for s in data.values() if s["king"]]
_kingw = set.intersection(*_ws) if _ws else set()
if len(_kingw) > 1 and len(_ws) == 1: _kingw = set()  # one seat only: cannot tell king from challenger yet
for _s in data.values(): _s["king"] = [r for r in _s["king"] if r["weights_sha256"] in _kingw]
contract = Contract.load('''
p.write_text(s.replace(old,new,1)); print("patched")
