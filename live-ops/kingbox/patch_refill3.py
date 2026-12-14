from pathlib import Path
p=Path("/home/operator/sn120-liquid/refill.py"); s=p.read_text()
old='''    k = 1
    while (R / "seats" / f"{base}-r{k}").exists(): k += 1
    dst = R / "seats" / f"{base}-r{k}"; src.rename(dst)'''
new='''    used = set()
    for l in A.read_text().splitlines():
        d = json.loads(l); used.add(d.get("seat")); used.add(d.get("new_seat"))
    k = 1
    while (R / "seats" / f"{base}-r{k}").exists() or f"{base}-r{k}" in used: k += 1
    dst = R / "seats" / f"{base}-r{k}"; src.rename(dst)'''
assert old in s; p.write_text(s.replace(old,new)); print("patched3")
