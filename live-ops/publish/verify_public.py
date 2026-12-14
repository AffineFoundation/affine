#!/usr/bin/env python3
"""Fetch the live public files and check them: HTTP 200, valid JSON / gzip JSONL, and no private material."""
import gzip, json, re, sys, time, urllib.request, random
from pathlib import Path
LIQ = Path("/home/operator/sn120-liquid")
hosts = set()
for p in LIQ.glob("allowed_*.txt*"):
    hosts |= {t.split(":")[0] for t in p.read_text().split()}
hosts |= {p.name[8:-4] for p in LIQ.glob("addnode-*.log")}
for l in (LIQ / "assignments.jsonl").read_text().splitlines():
    try: h = json.loads(l).get("host")
    except Exception: continue
    if h: hosts.add(h)
hosts = {h for h in hosts if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", h)}
BAD = ["/root/liq", "/home/operator", "batch.json", "private/ff", "r2.cloudflarestorage", "X-Amz-", "pending/rounds", "SECRET_ACCESS",
       "ACCESS_KEY_ID", "presign", "Signature=", "affine-verification-mock", "job.json", "-0600", "CST"]
pat = re.compile("|".join([re.escape(b) for b in BAD] + [r"(?<![\d.])" + re.escape(h) + r"(?![\d])" for h in hosts]))
ipv4 = re.compile(r"(?<![\d.])\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![\d.])")
def get(url):
    req = urllib.request.Request(url + ("&" if "?" in url else "?") + f"cb={int(time.time())}", headers={"User-Agent": "sn120-verify/1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, r.read()
fails = []
def check_text(name, text, strict_ip):
    m = pat.search(text)
    if m: fails.append(f"{name}: private pattern found")
    if strict_ip and ipv4.search(text): fails.append(f"{name}: IPv4 text found")
s, llms = get("https://affine.io/llms.txt"); print("llms.txt", s, len(llms), "section" if b"sn120-liquid-public-evals:begin" in llms else "NO SECTION")
if s != 200 or b"public/evals.json" not in llms: fails.append("llms.txt")
s, ev = get("https://affine.io/public/evals.json"); d = json.loads(ev); print("evals.json", s, len(ev), d["generated_at"], d["counts"])
check_text("evals.json", ev.decode(), True)
s, ix = get("https://affine.io/public/evals/rollouts/index.json"); idx = json.loads(ix); print("rollouts/index.json", s, len(ix), len(idx["seats"]), "seat files", len(idx["kings"]), "king files")
check_text("index.json", ix.decode(), True)
s, mj = get("https://affine.io/mining.json"); m = json.loads(mj); print("mining.json", s, "head", m["head"]["head"]["version_id"][:8], "phase", m["phase"], "generated", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(m["generated_at"])))
s, bj = get("https://affine.io/public/benchmarks.json"); print("benchmarks.json", s, len(bj))
files = [x["url"] for x in idx["seats"]] + [x["url"] for x in idx["kings"]]
sample = files if "--all" in sys.argv else random.sample(idx["seats"] and [x["url"] for x in idx["seats"]], min(3, len(idx["seats"]))) + [x["url"] for x in idx["kings"]][:1]
rows = 0
for u in sample:
    s, b = get(u); t = gzip.decompress(b).decode()
    n = 0
    for line in t.splitlines():
        json.loads(line); n += 1
    rows += n
    check_text(u.rsplit("/", 1)[-1], t, False)
    print("rollout", s, u.rsplit("/", 1)[-1], n, "rows")
print("checked rollout files:", len(sample), "rows:", rows)
print("FAIL" if fails else "PASS", fails)
