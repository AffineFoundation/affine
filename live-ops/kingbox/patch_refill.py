from pathlib import Path
p=Path("/home/operator/sn120-liquid/refill.py"); s=p.read_text()
old='        log(event="seat_finished", seat=sid, host=h, port=p, gpu=g)\n'
assert old in s and "requeue_crashed" not in s
new=old+'''        requeue_crashed(sid, out / "seat.tgz", h)
'''
s=s.replace(old,new)
fn='''
def requeue_crashed(sid, tgz, host):
    """A runner that exits without record.json crashed (infra/code): requeue its batch under a new -rN seat id."""
    import tarfile
    try:
        with tarfile.open(tgz) as tf: names = tf.getnames()
    except Exception: names = []
    if any(n.endswith("record.json") for n in names): return
    src = R / "seats" / sid
    if not src.exists(): return
    base = sid.rsplit("-r", 1)[0] if "-r" in sid[-4:] else sid
    k = 1
    while (R / "seats" / f"{base}-r{k}").exists(): k += 1
    dst = R / "seats" / f"{base}-r{k}"; src.rename(dst)
    log(event="seat_requeued_crash", seat=sid, new_seat=dst.name, host=host)
    print("requeued_crash", sid, "->", dst.name, flush=True)

def step():'''
s=s.replace("\ndef step():",fn,1)
p.write_text(s); print("patched")
