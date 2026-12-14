"""(code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13)
node_fold.py: fold the crowned LoRA into the OLD head ON THIS MACHINE (eval node or king box) instead of copying 54 GB.
Shipped by AV pushhead_fold.sh / kingbox_fold.sh. Same kernel as AV fold_local.py (FIXED_ORDER, REFERENCE, CPU), so the output is
bit-identical when the inputs are; every output is checked before it becomes visible:
  r.ids == (fold.json base_hash, master_digest), per-file sha256 == fold.json base_files / master_files,
  and the directory listing (name + size) == AV's folds/<W>/{base,master} listing (want files, `stat -c '%n %s' *` lines).
Writes into TMP (same filesystem as the outputs), renames TMP/base -> OUT_BASE and TMP/master -> OUT_MASTER only if absent
(final dir == complete contract). One fold per target at a time (flock on --lock). UTC only; prints no secrets.
Exit codes: 0 ok/ready, 10 old head dirs missing, 11 not enough disk, 12 ids mismatch, 13 listing mismatch, 14 sha256 mismatch,
15 an existing final dir has the wrong listing, 16 fold exception, 17 fold.json carries no per-file sha256, 2 usage.
"""
import argparse, fcntl, hashlib, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(*a):
    print(utc(), *a, flush=True)


def listing(d: Path):
    """Same set as `cd d && stat -c '%n %s' *` (non-hidden entries, lstat size)."""
    return {"%s %d" % (p.name, p.lstat().st_size) for p in d.iterdir() if not p.name.startswith(".")}


def want_listing(f: Path):
    return {l.strip() for l in f.read_text().splitlines() if l.strip()}


def file_shas(files):
    """fold.json base_files / master_files -> {name: sha256}. Accepts {name: sha}, {name: {"sha256": ..}}, [{"name"/"path", "sha256"}],
    [[name, sha, ...]]. Returns None when no per-file sha256 can be found (caller fails closed)."""
    out = {}
    if isinstance(files, dict):
        for n, v in files.items():
            if isinstance(v, str): out[n] = v
            elif isinstance(v, dict) and isinstance(v.get("sha256"), str): out[n] = v["sha256"]
            else: return None
    elif isinstance(files, list):
        for v in files:
            if isinstance(v, dict) and isinstance(v.get("sha256"), str) and (v.get("name") or v.get("path")):
                out[Path(v.get("name") or v.get("path")).name] = v["sha256"]
            elif isinstance(v, (list, tuple)) and len(v) >= 2 and isinstance(v[1], str): out[Path(v[0]).name] = v[1]
            else: return None
    else:
        return None
    if not out or not all(len(s) == 64 and all(c in "0123456789abcdef" for c in s.lower()) for s in out.values()): return None
    return {n: s.lower() for n, s in out.items()}


def sha256_file(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b: break
            h.update(b)
    return h.hexdigest()


def verify_shas(d: Path, shas, threads):
    with ThreadPoolExecutor(max(1, min(threads, 32))) as ex:
        got = dict(zip(shas, ex.map(lambda n: sha256_file(d / n) if (d / n).is_file() else "", shas)))
    return sorted(n for n in shas if got[n] != shas[n])


def main():
    ap = argparse.ArgumentParser()
    for a in ("old-master", "old-base", "lora", "fold-json", "want-base", "want-master", "out-base", "out-master", "tmp", "lock"):
        ap.add_argument("--" + a, required=True)
    ap.add_argument("--rank", type=int, default=0, help="LoRA rank; 0 = adapter_config.json 'r'")
    ap.add_argument("--threads", type=int, default=0, help="0 = min(nproc, 128)")
    ap.add_argument("--min-free-gb", type=int, default=60)
    a = ap.parse_args()
    old_master, old_base, lora = Path(a.old_master), Path(a.old_base), Path(a.lora)
    out_base, out_master, tmp = Path(a.out_base), Path(a.out_master), Path(a.tmp)
    fj = json.loads(Path(a.fold_json).read_text())
    want_b, want_m = want_listing(Path(a.want_base)), want_listing(Path(a.want_master))
    threads = a.threads or min(os.cpu_count() or 1, 128)
    rank = a.rank or int(json.loads((lora / "adapter_config.json").read_text())["r"])
    bshas, mshas = file_shas(fj.get("base_files")), file_shas(fj.get("master_files"))

    def ready():
        return out_base.is_dir() and out_master.is_dir() and listing(out_base) == want_b and listing(out_master) == want_m

    tmp.parent.mkdir(parents=True, exist_ok=True)
    lk = open(a.lock, "a")
    t_lock = time.time()
    fcntl.flock(lk, fcntl.LOCK_EX)  # a concurrent fold of the same target finishes first; then we only re-check
    if time.time() - t_lock > 1: say("waited %ds for a concurrent fold of the same target" % (time.time() - t_lock))
    if ready():
        say("READY: both final dirs already complete"); print(json.dumps({"ok": True, "already": True})); return 0
    if bshas is None or mshas is None:
        say("FAIL: fold.json has no per-file sha256 for base_files/master_files; refusing an unverifiable fold"); return 17
    if not old_master.is_dir() or not old_base.is_dir():
        say("FAIL: old head dirs missing (master %s, base %s)" % (old_master.is_dir(), old_base.is_dir())); return 10
    free_gb = shutil.disk_usage(tmp.parent).free // (1 << 30)
    if free_gb < a.min_free_gb:
        say("FAIL: only %dG free (< %dG)" % (free_gb, a.min_free_gb)); return 11
    if tmp.exists(): shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    t0 = time.time()
    try:
        from sn120_v2.headfold import FoldJob, run_fold, REFERENCE, CPU
        from sn120_v2.headchain import FIXED_ORDER
        say("fold start: rank %d threads %d" % (rank, threads))
        r = run_fold(FoldJob(old_master, old_base, ((lora, rank),), tmp / "master", tmp / "base",
                             kernel=FIXED_ORDER, implementation=REFERENCE, device=CPU, threads=threads))
        ids = tuple(r.ids)
    except Exception as e:  # noqa: BLE001 - any failure -> caller falls back to the rsync copy
        say("FAIL: fold exception %s: %s" % (type(e).__name__, str(e)[:300])); shutil.rmtree(tmp, ignore_errors=True); return 16
    t_fold = time.time() - t0
    say("fold done in %ds" % t_fold)
    if ids != (fj["base_hash"], fj["master_digest"]):
        say("FAIL: ids %s/%s != fold.json %s/%s" % (ids[0][:8], ids[1][:8], fj["base_hash"][:8], fj["master_digest"][:8]))
        shutil.rmtree(tmp, ignore_errors=True); return 12
    lb, lm = listing(tmp / "base"), listing(tmp / "master")
    if lb != want_b or lm != want_m:
        say("FAIL: listing mismatch base %s master %s (extra/missing: %s)" % (lb == want_b, lm == want_m,
            sorted((lb ^ want_b) | (lm ^ want_m))[:6]))
        shutil.rmtree(tmp, ignore_errors=True); return 13
    t1 = time.time()
    bad = verify_shas(tmp / "base", bshas, threads) + verify_shas(tmp / "master", mshas, threads)
    if bad:
        say("FAIL: sha256 mismatch in %d files: %s" % (len(bad), bad[:6])); shutil.rmtree(tmp, ignore_errors=True); return 14
    t_ver = time.time() - t1
    say("verified ids + %d file sha256 + listings in %ds" % (len(bshas) + len(mshas), t_ver))
    rc = 0
    for src, dst, want in ((tmp / "base", out_base, want_b), (tmp / "master", out_master, want_m)):
        if dst.exists():
            if dst.is_dir() and listing(dst) == want: say("%s already present and complete; keeping it" % dst.name)
            else: say("FAIL: %s exists with a different listing; left untouched" % dst.name); rc = 15
        else:
            os.rename(src, dst); say("renamed into place: %s" % dst.name)
    shutil.rmtree(tmp, ignore_errors=True)
    if rc == 0 and not ready(): say("FAIL: final dirs incomplete after rename"); rc = 15
    print(json.dumps({"ok": rc == 0, "fold_s": round(t_fold), "verify_s": round(t_ver), "threads": threads}))
    return rc


if __name__ == "__main__":
    sys.exit(main())
