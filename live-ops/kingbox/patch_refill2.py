from pathlib import Path
p=Path("/home/operator/sn120-liquid/refill.py"); s=p.read_text()
old='''    try:
        with tarfile.open(tgz) as tf: names = tf.getnames()
    except Exception: names = []
    if any(n.endswith("record.json") for n in names): return
'''
new='''    status = None
    try:
        with tarfile.open(tgz) as tf: status = json.load(tf.extractfile("./record.json")).get("status")
    except Exception: status = None
    if status not in (None, "infra"): return  # judged record (drop/crown/null/...) is final
'''
assert old in s; p.write_text(s.replace(old,new)); print("patched2")
