#!/usr/bin/env python3
"""nodeteardown.py [--release] [--loop] [--interval S]   (box; pm2 service sn120-nodeteardown)
Jacob t948u/t958u: tear down runner nodes automatically as the queue drains. When NO queued seats remain, release each spot node
(n12-n14 first, then n1) once all 8 GPUs have been idle >= 10 min (always before 15 min). Release is by EXACT Lium pod id from a hard
allowlist, only after `lium ps` confirms id+name+ip match. Never: king box golden-orbit-6e 32081bae-..., golden-lion-48, or any
protected pod (casper c44cb565, golden-shark-4b, swift-fox-c8, cosmic-fox-14 3a876a86, eager-matrix-a5 3a161852, brave-lion-34 abcdfd73,
casper-sn120-v28a/b, nist-miner-hybrid). Every release -> devops_events.jsonl + devops_outbox.jsonl (message for DevOps).
Errors/death -> /workspace/sn120-kingbox/WATCHER_DOWN. Default = observe only. UTC only."""
import json, re, signal, subprocess, sys, time, traceback
from pathlib import Path
D = Path("/workspace/sn120-cutover2"); KB = Path("/workspace/sn120-kingbox")
STATE = D / "nodeteardown.state.json"; LOG = D / "nodeteardown.log"; HB = D / "nodeteardown.heartbeat"
EVENTS = KB / "devops_events.jsonl"; OUTBOX = KB / "devops_outbox.jsonl"; FLAG = KB / "WATCHER_DOWN"
RELEASE = "--release" in sys.argv; LOOP = "--loop" in sys.argv
INTERVAL = int(sys.argv[sys.argv.index("--interval") + 1]) if "--interval" in sys.argv else 90
IDLE_MIN = 10.0
NODES = [  # Dec 10 22:40Z (hourly repair): current runner pods, most expensive first. HARD ALLOWLIST (exact pod ids from lium ps).
    # Dec 14 16:0xZ (epoch cutover, Jacob 2026-12-14 16:03 UTC "scale runners up at epoch open, tear down when it finishes"): Validator-rented 8x B300 for epoch 1.
    {"name": "eval-36", "id": "ID_REDACTED", "huid": "golden-hawk-7b", "pname": "sn120-liquid-eval-36", "hp": "NODE_IP_REDACTED:40500", "gpus": 8},
    {"name": "eval-37", "id": "ID_REDACTED", "huid": "gentle-eagle-d0", "pname": "sn120-liquid-eval-37", "hp": "NODE_IP_REDACTED:40200", "gpus": 8},
    {"name": "eval-38", "id": "ID_REDACTED", "huid": "eager-matrix-6b", "pname": "sn120-liquid-eval-38", "hp": "NODE_IP_REDACTED:40200", "gpus": 8},
    {"name": "eval-39", "id": "ID_REDACTED", "huid": "gentle-lion-36", "pname": "sn120-liquid-eval-39", "hp": "NODE_IP_REDACTED:46051", "gpus": 8},
    {"name": "eval-40", "id": "ID_REDACTED", "huid": "eager-fox-00", "pname": "sn120-liquid-eval-40", "hp": "NODE_IP_REDACTED:46301", "gpus": 8},
    {"name": "eval-43", "id": "ID_REDACTED", "huid": "cosmic-eagle-f6", "pname": "sn120-liquid-eval-43", "hp": "NODE_IP_REDACTED:40500", "gpus": 8},
    {"name": "eval-41", "id": "ID_REDACTED", "huid": "cosmic-matrix-79", "pname": "sn120-liquid-eval-41", "hp": "NODE_IP_REDACTED:40200", "gpus": 8},
    # n15 (cosmic-lion-74, 76ae6a22) is deliberately NOT listed: it stays as the always-on floor so new commits never wait for a rent.
    # Dec 11 16:35Z (hourly repair): DevOps-rented runners eval-13 (14:43Z) and eval-12 (12:31Z) added so idle ones are auto-released too.
    # Dec 11 21:45Z: DevOps-rented runners eval-14 (8xH200 spot, lunar-lion-12) and eval-15 (8xB300 spot, lunar-matrix-37) for the 11-batch no-queue drain.
    # Dec 11 23:05Z: DevOps-rented eval-16 (4x RTX PRO 6000 Blackwell 96 GB spot, swift-orbit-17, node noble-matrix-30, $6.80/h) for the no-queue drain.
    # Dec 11 23:40Z: DevOps-rented eval-17 (8x H200 spot, zesty-matrix-c2, node golden-matrix-4b, $28.00/h) for the 5 waiting batches.
    # Dec 12 03:40Z: DevOps-rented eval-18 (8x RTX PRO 6000 Blackwell 96 GB SECURE, gentle-shark-99, node eager-comet-7c Eugene OR, $11.12/h) for the 7 waiting batches.
    # Dec 12 05:40Z: DevOps-rented eval-19 (8x RTX PRO 6000 Blackwell 96 GB SECURE, cosmic-comet-07, node zesty-shark-be Irving TX, $15.12/h) for the waiting queue.
    # Dec 12 11:00Z: DevOps-rented eval-20 (8x RTX PRO 6000 Blackwell 96 GB SECURE, cosmic-matrix-55, node zesty-eagle-dd Tokyo, $12.00/h) for the waiting queue.
    # Dec 12 14:35Z: old Tokyo eval-20 (cosmic-matrix-55) gone; DevOps re-rented eval-20 as 3x H200 SECURE (cosmic-raven-ef, node cosmic-wolf-e2, $12.75/h) for the waiting queue.
    # Dec 12 15:08Z: DevOps-rented eval-21 (8x B300 SXM6 AC SPOT, golden-raven-4f, node noble-lion-1e London UK, $32.00/h) for the waiting queue (B300-first rule, $400/h cap).
    # Dec 12 16:08Z: DevOps-rented eval-22 (8x B300 SXM6 AC SPOT, brave-shark-6a, $32.00/h) for the waiting queue (B300-first, net-of-gamma policy).
    # Dec 12 18:3xZ (AFF-146): DevOps-rented eval-23/24/25 (8x B300 SXM6 SPOT, $32.00/h each) for the 39 requeued/waiting seats (B300-first, net-of-gamma policy).
    # Dec 12 19:1xZ: DevOps-rented eval-26/27 (8x B300 SXM6 SPOT, Greenville US, $52.00/h and $55.92/h) for the 17 remaining waiting seats (B300-first, net-of-gamma policy).
    # Dec 13 01:0xZ (AFF-147): DevOps-rented eval-28 (8x B300 SXM6 AC SPOT, zesty-wolf-ef, node calm-matrix-42 Greenville US, $52.00/h) for the waiting paid seat(s) (B300-first, net-of-gamma policy).
    # Dec 13 04:0xZ: DevOps-rented eval-29 (8x B300 SXM6 SPOT, brave-raven-3d, node eager-hawk-84 Paris FR, $32.00/h) for the waiting paid seats (B300-first, net-of-gamma policy).
    # Dec 13 14:2xZ: eval-29 (brave-raven-3d 86c27392) unreachable, terminated by DevOps; replaced by eval-30 (8x B300 SPOT, noble-fox-27, host swift-hawk-6f Greenville US, $55.92/h).
    # Dec 13 16:0xZ: DevOps-rented eval-31 (8x B300 SXM6 SPOT, cosmic-raven-57, node golden-hawk-4b Paris FR, $32.00/h) for the waiting paid seats (no-queue rule, B300-first, net-of-gamma policy).
    # Dec 13 16:2xZ: DevOps-rented eval-32 (8x B300 SXM6 AC SPOT, brave-orbit-cf, London UK, $32.00/h) and eval-33 (8x B300 SXM6 AC SPOT, brave-eagle-5a, London UK, $32.00/h) for the 12 waiting batches (no-queue rule, B300-first, net-of-gamma policy).
    {"name": "eval-33", "id": "ID_REDACTED", "huid": "brave-eagle-5a", "pname": "sn120-liquid-eval-33", "hp": "NODE_IP_REDACTED:20299", "gpus": 8},
    # Dec 13 23:13Z: Validator-rented eval-34 (8x B300 SPOT, cosmic-comet-9f, FR, $32.00/h; whole-node only) for the 4 waiting batches after the 8af29056 swap (no-queue rule, B300-first, net-of-gamma).
    {"name": "eval-34", "id": "ID_REDACTED", "huid": "cosmic-comet-9f", "pname": "sn120-liquid-eval-34", "hp": "NODE_IP_REDACTED:20310", "gpus": 8},
    # Dec 14 14:2xZ: DevOps-rented eval-35 (8x B300 SPOT capped 1001 W, noble-orbit-7c, node calm-matrix-d3 Greenville US, $60.00/h) for the paid batch waiting since 14:02Z (no-queue rule, B300-first, net-of-gamma).
    {"name": "eval-35", "id": "ID_REDACTED", "huid": "noble-orbit-7c", "pname": "sn120-liquid-eval-35", "hp": "NODE_IP_REDACTED:46301", "gpus": 8},
    {"name": "eval-32", "id": "ID_REDACTED", "huid": "brave-orbit-cf", "pname": "sn120-liquid-eval-32", "hp": "NODE_IP_REDACTED:20299", "gpus": 8},
    {"name": "eval-31", "id": "ID_REDACTED", "huid": "cosmic-raven-57", "pname": "sn120-liquid-eval-31", "hp": "NODE_IP_REDACTED:20310", "gpus": 8},
    {"name": "eval-30", "id": "ID_REDACTED", "huid": "noble-fox-27", "pname": "sn120-liquid-eval-30", "hp": "NODE_IP_REDACTED:40311", "gpus": 8},
    {"name": "eval-28", "id": "ID_REDACTED", "huid": "zesty-wolf-ef", "pname": "sn120-liquid-eval-28", "hp": "NODE_IP_REDACTED:40310", "gpus": 8},
    {"name": "eval-27", "id": "ID_REDACTED", "huid": "calm-fox-9c", "pname": "sn120-liquid-eval-27", "hp": "NODE_IP_REDACTED:40310", "gpus": 8},
    {"name": "eval-26", "id": "ID_REDACTED", "huid": "eager-wolf-d3", "pname": "sn120-liquid-eval-26", "hp": "NODE_IP_REDACTED:40301", "gpus": 8},
    {"name": "eval-25", "id": "ID_REDACTED", "huid": "calm-fox-b9", "pname": "sn120-liquid-eval-25", "hp": "NODE_IP_REDACTED:20298", "gpus": 8},
    {"name": "eval-24", "id": "ID_REDACTED", "huid": "lunar-orbit-fd", "pname": "sn120-liquid-eval-24", "hp": "NODE_IP_REDACTED:20311", "gpus": 8},
    {"name": "eval-23", "id": "ID_REDACTED", "huid": "eager-shark-0e", "pname": "sn120-liquid-eval-23", "hp": "NODE_IP_REDACTED:20299", "gpus": 8},
    {"name": "eval-22", "id": "ID_REDACTED", "huid": "brave-shark-6a", "pname": "sn120-liquid-eval-22", "hp": "NODE_IP_REDACTED:20311", "gpus": 8},
    {"name": "eval-21", "id": "ID_REDACTED", "huid": "golden-raven-4f", "pname": "sn120-liquid-eval-21", "hp": "NODE_IP_REDACTED:20310", "gpus": 8},
    # eval-3 (66e7526a) entry removed Dec 11 23:50Z: pod is gone and its endpoint NODE_IP_REDACTED:20310 is now eval-17 (was double-counted).
    {"name": "eval-15", "id": "ID_REDACTED", "huid": "lunar-matrix-37", "pname": "sn120-liquid-eval-15", "hp": "NODE_IP_REDACTED:20301", "gpus": 8},
    {"name": "eval-14", "id": "ID_REDACTED", "huid": "lunar-lion-12", "pname": "sn120-liquid-eval-14", "hp": "NODE_IP_REDACTED:20310", "gpus": 8},
    {"name": "eval-13", "id": "ID_REDACTED", "huid": "cosmic-matrix-29", "pname": "sn120-liquid-eval-13", "hp": "NODE_IP_REDACTED:20011", "gpus": 8},
    {"name": "eval-12", "id": "ID_REDACTED", "huid": "cosmic-wolf-9a", "pname": "sn120-liquid-eval-12", "hp": "NODE_IP_REDACTED:40495", "gpus": 2},
    {"name": "eval-1", "id": "ID_REDACTED", "huid": "brave-fox-40", "pname": "sn120-liquid-eval-1", "hp": "NODE_IP_REDACTED:20301", "gpus": 8},
    {"name": "eval-6", "id": "ID_REDACTED", "huid": "zesty-lion-ac", "pname": "sn120-liquid-eval-6", "hp": "NODE_IP_REDACTED:20100", "gpus": 8},
    {"name": "eval-5", "id": "ID_REDACTED", "huid": "gentle-comet-f6", "pname": "sn120-liquid-eval-5", "hp": "NODE_IP_REDACTED:40498", "gpus": 8},
    {"name": "eval-4", "id": "ID_REDACTED", "huid": "noble-matrix-ff", "pname": "sn120-liquid-eval-4", "hp": "NODE_IP_REDACTED:40499", "gpus": 8},
    {"name": "eval-7", "id": "ID_REDACTED", "huid": "zesty-wolf-36", "pname": "sn120-liquid-eval-7", "hp": "NODE_IP_REDACTED:40424", "gpus": 7},
    {"name": "eval-2", "id": "ID_REDACTED", "huid": "noble-orbit-e4", "pname": "sn120-liquid-eval-2", "hp": "NODE_IP_REDACTED:20311", "gpus": 8},
    {"name": "eval-8", "id": "ID_REDACTED", "huid": "brave-eagle-22", "pname": "sn120-liquid-eval-8", "hp": "NODE_IP_REDACTED:3100", "gpus": 2},
    {"name": "eval-10", "id": "ID_REDACTED", "huid": "calm-orbit-96", "pname": "sn120-liquid-eval-10", "hp": "NODE_IP_REDACTED:20284", "gpus": 1},
    {"name": "eval-9", "id": "ID_REDACTED", "huid": "calm-matrix-de", "pname": "sn120-liquid-eval-9", "hp": "NODE_IP_REDACTED:40500", "gpus": 1},
    {"name": "eval-11", "id": "ID_REDACTED", "huid": "golden-lion-c2", "pname": "sn120-liquid-eval-11", "hp": "NODE_IP_REDACTED:40301", "gpus": 4},
]
DENY_PREFIX = ("913e1d64", "34d6557b", "32081bae", "1a78c0d5", "c44cb565", "3a876a86", "3a161852", "abcdfd73")
DENY_HUID = ("calm-wolf-05", "lunar-eagle-c9", "golden-orbit-6e", "golden-lion-48", "golden-shark-4b", "swift-fox-c8", "cosmic-fox-14", "eager-matrix-a5", "brave-lion-34", "casper", "nist-miner")
LIUM = "/home/box/.local/bin/lium"
# NET-OF-GAMMA SPEND POLICY (Jacob 2026-12-12 16:05Z, pt1126u): no gross $/h cap and no gross node/GPU cap for miner-paid eval runners; no queue wait.
# All gamma sent to us (miner eval-fee credits + owner gamma) is subtracted from Lium burn; the only spend gate is net_spend_usd_h < NET_CAP_USD_H.
# (History: gross $300/h Dec 11 -> $400/h Dec 12 15:03Z with 10 nodes / 72 GPUs; both gross caps removed 16:05Z.)
NET_CAP_USD_H = 400.0; GAMMA_USD = 1.0; GAMMA_WINDOW_H = 24.0; BLOCK_S = 12.0
SANITY_REQ_GPUS = 64; SANITY_FLAG_EVAL_GPUS = 400  # bug protection only: one outbox ask is clipped to 64 GPUs (re-asked next cycle if still short); a fleet > 400 eval GPUs raises a flag but never blocks
NEED_REPEAT_S = 1800  # dedup: the same unfulfilled rent ask is re-sent at most every 30 min; a larger deficit is sent at once
OWNER_GAMMA = Path("/workspace/sn120-econ/owner_gamma.jsonl")  # optional local record of owner gamma inflows: {"utc": "...Z", "gamma": float} per line
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def log(*a):
    line = utc() + " " + " ".join(str(x) for x in a)
    with open(LOG, "a") as f: f.write(line + "\n")
    print(line, flush=True)
def flag(reason):
    with open(FLAG, "a") as f: f.write(f"{utc()} nodeteardown {reason}\n")
    log("WATCHER_DOWN flag:", reason)
def av(cmd, t=120): return subprocess.run(["ssh", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "validator-host", cmd], capture_output=True, text=True, timeout=t).stdout
_GPX = {"usd": None, "t": 0.0, "src": "fallback 1.0"}
def gamma_usd():
    """USD per SN51 gamma (alpha) = on-chain TAO/alpha x TAO/USD via gamma_price.py (chainvenv), cached 30 min; last good value on error,
    GAMMA_USD (1.0) only if never fetched. 2026-12-12 17:25Z hourly repair: real price was ~$15.5, not $1."""
    if _GPX["usd"] is None or time.time() - _GPX["t"] > 1800:
        try:
            r = subprocess.run(["/workspace/chainvenv/bin/python", str(D / "gamma_price.py")], capture_output=True, text=True, timeout=90)
            j = json.loads(r.stdout.strip().splitlines()[-1]); v = float(j["gamma_usd"])
            if not (0.01 < v < 10000): raise ValueError("implausible gamma_usd %r" % v)
            _GPX.update(usd=v, t=time.time(), src="chain %s TAO/gamma x $%s/TAO @%s" % (j["tao_per_gamma"], j["tao_usd"], j["utc"]))
        except Exception as e:
            log("gamma price fetch failed (using %s):" % ("last" if _GPX["usd"] else "1.0"), str(e)[:150]); _GPX["t"] = time.time() - 1500
    return (_GPX["usd"] or GAMMA_USD), _GPX["src"]
def gamma_inflow(now=None, credits_txt=None, cursor_txt=None, owner_lines=None):
    """Rolling GAMMA_WINDOW_H gamma sent to us, in USD (gamma_usd(): live SN51 price; was 1 gamma = $1 until 2026-12-12 17:25Z). Miner eval-fee credits come from AV evalfee/state/credits.jsonl
    (nano = 1e-9 gamma; block -> time via the cursor's (block, updated_unix) at 12 s/block); owner gamma from OWNER_GAMMA if present."""
    now = now or time.time(); since = now - GAMMA_WINDOW_H * 3600
    if credits_txt is None:
        out = av("cd /home/operator/sn120-liquid/evalfee/state && cat cursor.json && echo '#####' && cat credits.jsonl", 60)
        if "#####" not in out: raise RuntimeError("evalfee credits unreadable over ssh")
        cursor_txt, credits_txt = out.split("#####", 1)
    cur = json.loads(cursor_txt); cb, cu = int(cur["block"]), float(cur["updated_unix"])
    miner = 0.0; n = 0
    for l in credits_txt.splitlines():
        if not l.strip(): continue
        c = json.loads(l); t = cu - (cb - int(c["block"])) * BLOCK_S
        if t >= since: miner += int(c.get("nano") or 0) / 1e9; n += 1
    owner = 0.0
    if owner_lines is None: owner_lines = OWNER_GAMMA.read_text().splitlines() if OWNER_GAMMA.exists() else []
    for l in owner_lines:
        if not l.strip(): continue
        o = json.loads(l); t = time.mktime(time.strptime(o["utc"], "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
        if t >= since: owner += float(o.get("gamma") or 0)
    gpx, gsrc = gamma_usd(); tot = (miner + owner) * gpx
    return {"gamma_window_h": GAMMA_WINDOW_H, "gamma_inflow_24h_usd": round(tot, 2), "gamma_inflow_usd_h": round(tot / GAMMA_WINDOW_H, 2),
            "miner_fee_gamma_24h": round(miner, 4), "miner_fee_credits_24h": n, "owner_gamma_24h": round(owner, 4), "gamma_usd": round(gpx, 4), "gamma_usd_src": gsrc}
def live_endpoints():
    """allowed_endpoints.txt from AV. A failed/empty ssh read must NOT look like 'no live nodes' (false NEED_NODES 13:33Z Dec 10): retry, then raise."""
    for _ in range(3):
        # 2026-12-12T23:05Z watch: scale-to-zero (all runners released, queue 0) leaves the file legitimately empty. A sentinel
        # proves the read itself succeeded, so an empty-but-read file is "no live nodes", while a failed ssh still raises.
        r = subprocess.run(["ssh", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "validator-host", "cat /home/operator/sn120-liquid/allowed_endpoints.txt && echo && echo __AE_READ_OK__"], capture_output=True, text=True, timeout=120)
        if r.returncode == 0 and "__AE_READ_OK__" in r.stdout:
            return set(r.stdout.split()) - {"__AE_READ_OK__"}
        time.sleep(5)
    raise RuntimeError("allowed_endpoints.txt unreadable or empty over ssh")
def scan():
    for l in av("python3 /home/operator/sn120-liquid/cw_scan.py", 360).splitlines():
        if l.startswith("JSON"): return json.loads(l[4:])
    raise RuntimeError("scan failed")
def guard(n, ps):
    """True only if exact id is allowlisted, not denied, and lium ps agrees on id, huid, name, ip."""
    assert n["id"] in {x["id"] for x in NODES}
    if n["id"].startswith(DENY_PREFIX) or n["huid"] in DENY_HUID or any(d in n["huid"] for d in DENY_HUID): return False, "denylisted"
    m = [p for p in ps if p.get("id") == n["id"]]
    if len(m) != 1: return False, "pod id not found in lium ps"
    p = m[0]
    if p.get("huid") != n["huid"] or p.get("name") != n["pname"] or p.get("ip") != n["hp"].split(":")[0]: return False, "lium ps mismatch %s/%s/%s" % (p.get("huid"), p.get("name"), p.get("ip"))
    if p["id"].startswith(DENY_PREFIX) or any(d in str(p.get("huid")) + str(p.get("name")) for d in DENY_HUID): return False, "denylisted by lium ps"
    return True, "ok"
def probe(n):
    """(busy_gpus, alive_seats) on a node, or None if unreachable."""
    h, p = n["hp"].split(":")
    out = av(f"timeout 40 ssh -p {p} -o BatchMode=yes -o ConnectTimeout=15 -o UserKnownHostsFile=/home/operator/sn120-liquid/known_hosts_nodes root@{h} "
             "'nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u | wc -l; for d in /root/liq/seats/*/; do s=$(basename $d); [[ $s == *traceback* ]] && continue; "
             "P=$(cat $d/pid 2>/dev/null); kill -0 $P 2>/dev/null && echo alive; done | wc -l'", 90)
    vals = [x for x in out.split() if x.isdigit()]
    if len(vals) < 2: return None
    return int(vals[0]), int(vals[1])
def claim_and_unlist(n):
    """Under AV .dispatch.lock: re-probe the node; only if fully idle remove its endpoint from the allowed files (so no dispatcher can place on it). Returns 'REMOVED' / 'BUSY' / other."""
    h, p = n["hp"].split(":")
    cmd = ("cd /home/operator/sn120-liquid && exec 9>.dispatch.lock && flock 9 && "
           f"O=$(timeout 40 ssh -p {p} -o BatchMode=yes -o ConnectTimeout=15 -o UserKnownHostsFile=/home/operator/sn120-liquid/known_hosts_nodes root@{h} "
           "'nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; for d in /root/liq/seats/*/; do s=$(basename $d); [[ $s == *traceback* ]] && continue; P=$(cat $d/pid 2>/dev/null); kill -0 $P 2>/dev/null && echo alive; done | wc -l' | tr '\\n' ' '); "
           "set -- $O; if [ \"${1:-x}\" = 0 ] && [ \"${2:-x}\" = 0 ]; then "
           "for f in allowed_endpoints.txt allowed_nodes.txt; do cp $f $f.bak-teardown; grep -vx -e %s -e %s $f.bak-teardown > $f.new; mv $f.new $f; done; echo REMOVED; else echo BUSY $O; fi" % (n["hp"], h))
    return av(cmd, 150).strip()
def relist(n):
    h = n["hp"].split(":")[0]
    av("cd /home/operator/sn120-liquid && exec 9>.dispatch.lock && flock 9 && { grep -qx %s allowed_endpoints.txt || echo %s >> allowed_endpoints.txt; grep -qx %s allowed_nodes.txt || echo %s >> allowed_nodes.txt; }" % (n["hp"], n["hp"], h, h))
def cycle(st):
    s = scan(); queued = s["unjudged_prepared"] + s["undispatched"]
    # WAITING work = prepared seats nobody started yet + valid miners still to be prepared (each needs one GPU). Running seats are NOT queued work.
    # Dec 10 22:40Z: only prepared-but-undispatched seats are real waiting work. "unprepared_unjudged" counts every public-line batch not judged on the
    # current head; after a crown that is the whole line (no bulk retest), which held every idle node forever.
    waiting = s["undispatched"]
    cw = json.loads((D / "crownwatch.state.json").read_text()) if (D / "crownwatch.state.json").exists() else {}
    hold = None
    if cw.get("crowning"): hold = "crown in progress"
    missing = [g for g in s["gate_wins"] if ("c" + re.sub(r"-r\d+$", "", g)) not in s["confs"] and ("c" + re.sub(r"-r\d+$", "", g)) not in s["assigned_confs"]]
    if missing: hold = "confirmations still to launch: %d" % len(missing)
    # 2026-12-14 epoch cutover: nodes are held while an epoch has unfinished batches (or EPOCH_NEXT_READY is fresh); once the cohort has
    # finished they are released like any idle node (10 min idle, one per cycle). State is read on AV by epoch/hold_status.py;
    # any error or unreadable state HOLDS (never release mid-epoch). The epoch pause marker no longer holds nodes.
    try:
        _hs = av("cd /home/operator/sn120-liquid && venv/bin/python epoch/hold_status.py", 60).strip()
    except Exception as _e:
        _hs = "hold: hold_status failed (%s)" % type(_e).__name__
    if not _hs: _hs = "hold: hold_status empty"
    if _hs.startswith("hold"): hold = _hs
    live = live_endpoints()
    ps = json.loads(subprocess.run([LIUM, "ps", "--format", "json"], capture_output=True, text=True, timeout=90).stdout)
    report = []; stat = {}
    for n in NODES:
        if n["hp"] not in live: report.append((n["name"], "not live")); st.pop(n["name"], None); continue
        pr = probe(n)
        if pr is None: report.append((n["name"], "unreachable: not counted idle")); st.pop(n["name"], None); continue
        stat[n["name"]] = {"busy_gpus": max(pr[0], pr[1]), "busy": pr[0] > 0 or pr[1] > 0}
    gpus = {n["name"]: n.get("gpus", 8) for n in NODES}
    free = {k: max(0, gpus[k] - v["busy_gpus"]) for k, v in stat.items()}
    released = False
    for n in NODES:
        if n["name"] not in stat: continue
        h, p = n["hp"].split(":"); v = stat[n["name"]]
        if v["busy"]: st.pop(n["name"], None); report.append((n["name"], f"busy={v['busy_gpus']} gpus waiting={waiting} hold={hold}")); continue
        room = sum(free[k] for k in stat if k != n["name"])  # free GPUs on the OTHER live nodes (this node is fully idle)
        if hold: st.pop(n["name"], None); report.append((n["name"], f"idle but hold={hold}")); continue
        if waiting > room: st.pop(n["name"], None); report.append((n["name"], f"idle but waiting {waiting} > free GPUs elsewhere {room}")); continue
        t0 = st.setdefault(n["name"], time.time()); idle = (time.time() - t0) / 60
        if idle < IDLE_MIN: report.append((n["name"], f"idle {idle:.1f} min (release at {IDLE_MIN:.0f}; waiting {waiting} fits in {room})")); continue
        if released: report.append((n["name"], "idle, release next cycle (one node per cycle)")); continue
        ok, why = guard(n, ps)
        if not ok: report.append((n["name"], "REFUSED: " + why)); flag("release refused for %s: %s" % (n["name"], why)); continue
        ev = {"utc": utc(), "event": "release_node" if RELEASE else "would_release_node", "node": n["name"], "pod_id": n["id"], "huid": n["huid"], "pod_name": n["pname"],
              "endpoint": n["hp"], "idle_min": round(idle, 1), "waiting": waiting, "free_gpus_elsewhere": room,
              "reason": "node fully idle >= %d min; waiting work (%d) fits on free GPUs of the remaining nodes (%d)" % (IDLE_MIN, waiting, room), "by": "validator nodeteardown (Jacob t948u/t977u)"}
        if RELEASE:
            try:
                c = claim_and_unlist(n)  # atomic recheck + unlist under .dispatch.lock; never release anything that has a job
            except Exception as e:  # 2026-12-12 17:23Z: a timed-out ssh may have unlisted the node remotely without lium rm -> stranded rented idle node counted as "onboarding"; re-list it
                try: relist(n)
                except Exception: pass
                flag("claim_and_unlist failed for %s (%s); endpoint re-listed" % (n["name"], str(e)[:80]))
                st.pop(n["name"], None); report.append((n["name"], "release aborted (claim error, re-listed)")); continue
            if not c.endswith("REMOVED"):
                st.pop(n["name"], None); report.append((n["name"], "release aborted at recheck: " + c[-60:])); continue
            r = subprocess.run([LIUM, "rm", n["id"], "--name-only", "--yes", "--format", "json"], capture_output=True, text=True, timeout=180)
            ev["lium_rc"] = r.returncode; ev["lium_out"] = (r.stdout or r.stderr)[-400:]
            if r.returncode == 0:
                st.pop(n["name"], None); released = True
            else:
                relist(n); flag("lium rm failed for %s rc=%s (endpoint re-listed)" % (n["name"], r.returncode))
            with open(OUTBOX, "a") as f:
                f.write(json.dumps({"to": "devops ID_REDACTED", "priority": False, "sent": False,
                    "text": "Released runner node %s (%s, pod id %s, %s) at %s via `lium rm` by exact id: node fully idle %.0f min and the remaining work (%d waiting) fits on the free GPUs of the other nodes (Jacob t948u/t977u auto-teardown). Not the king box. rc=%s. Logged in devops_events.jsonl." % (n["name"], n["huid"], n["id"], n["hp"], utc(), idle, waiting, r.returncode)}) + "\n")
            if r.returncode == 0: free.pop(n["name"], None); stat.pop(n["name"], None)
        with open(EVENTS, "a") as f: f.write(json.dumps(ev) + "\n")
        report.append((n["name"], ev["event"]))
    free_total = sum(free.values())
    # NET-OF-GAMMA SPEND (Jacob 2026-12-12 16:05Z): gross Lium burn minus all gamma sent to us (rolling 24h); no gross $/h, node or GPU cap.
    burn = sum(float(p.get("price_per_hour") or 0) for p in ps if p.get("status") in ("RUNNING", "PENDING", "STARTING", "CREATING", None))
    evp = [p for p in ps if str(p.get("name", "")).startswith("sn120-liquid-")]
    ev_nodes, ev_gpus = len(evp), sum(int(p.get("gpu_count") or 0) for p in evp)
    gpu_px = max([float(p["price_per_hour"]) / max(1, int(p.get("gpu_count") or 1)) for p in evp if p.get("price_per_hour")] + [4.25])
    try: gi = gamma_inflow(); st["_gamma_last"] = gi
    except Exception as e: gi = st.get("_gamma_last") or {"gamma_window_h": GAMMA_WINDOW_H, "gamma_inflow_24h_usd": 0.0, "gamma_inflow_usd_h": 0.0}; log("gamma inflow read failed (using last):", str(e)[:150])
    net = round(burn - gi["gamma_inflow_usd_h"], 2); head_usd = round(NET_CAP_USD_H - net, 2)
    # tracked pods already rented (in lium ps) but not yet live in allowed_endpoints = GPUs on the way (onboarding); don't ask for them twice
    ps_ids = {p.get("id") for p in ps}
    # 2026-12-12 18:40Z hourly-repair: nodes deliberately delisted (parked_nodes.txt, e.g. AFF-145 B300-only: H200/RTX PRO seats killed 18:02Z) are NOT onboarding;
    # counting them as incoming suppressed NEED_NODES while 38 requeued seats waited for B300s.
    pk = D / "parked_nodes.txt"; parked = set(pk.read_text().split()) if pk.exists() else set()
    incoming = sum(n.get("gpus", 8) for n in NODES if n["id"] in ps_ids and n["hp"] not in live and n["name"] not in parked)
    cap_gpus = max(0, int(head_usd // gpu_px))
    spend = {"utc": utc(), "lium_burn_usd_h": round(burn, 2), **gi, "net_spend_usd_h": net, "net_cap_usd_h": NET_CAP_USD_H, "net_headroom_usd_h": head_usd,
             "eval_nodes": ev_nodes, "eval_gpus": ev_gpus, "incoming_gpus": incoming, "rentable_gpus_net": cap_gpus, "gross_caps": None,
             "policy": "net-of-gamma (Jacob 2026-12-12 16:05Z): no gross cap, no queue wait; gate net_spend_usd_h < net_cap_usd_h"}
    (D / "spend.json").write_text(json.dumps(spend))
    subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "validator-host", "cat > /home/operator/sn120-liquid/state/spend.json"],
                   input=json.dumps(spend), text=True, capture_output=True, timeout=60)
    if (net >= NET_CAP_USD_H or ev_gpus > SANITY_FLAG_EVAL_GPUS) and time.time() - st.get("_capflag", 0) > 3600:
        st["_capflag"] = time.time(); flag("SN120 net spend cap / sanity ceiling hit: %s" % json.dumps(spend))
    deficit = waiting - free_total - incoming
    if waiting > free_total and not cw.get("crowning") and deficit <= 0:
        log("NEED_NODES not needed: waiting=%d free=%d incoming(onboarding)=%d" % (waiting, free_total, incoming))
    elif waiting > free_total and not cw.get("crowning") and net >= NET_CAP_USD_H:
        log("NEED_NODES suppressed by NET cap: waiting=%d free=%d %s" % (waiting, free_total, json.dumps(spend)))
    elif waiting > free_total and not cw.get("crowning"):
        # ZERO WAIT: ask at once on the first cycle a paid committed batch has no GPU. Dedup: same-or-smaller ask is repeated at most every NEED_REPEAT_S.
        need = min(deficit, SANITY_REQ_GPUS)
        if need > st.get("_need_gpus", 0) or time.time() - st.get("_need_last", 0) >= NEED_REPEAT_S:
            (KB / "NEED_NODES").write_text("%s waiting=%d free_gpus_on_tracked_nodes=%d incoming=%d queued=%d: rent %d runner GPUs now (no-queue rule, net-of-gamma)\n" % (utc(), waiting, free_total, incoming, queued, need))
            with open(OUTBOX, "a") as f:
                f.write(json.dumps({"to": "devops ID_REDACTED", "priority": True, "sent": False,
                    "text": "SN120 liquid eval at %s: %d paid committed batches waiting with no free GPU (%d GPUs already onboarding). Jacob's rule (2026-12-12 16:05Z): NO queue, rent a machine as soon as a miner commits and pays gamma; no gross spend/node cap for miner-paid runners. Please rent %d more runner GPUs for Validator now: B300 almost always (spot preferred, then secure B300; Jacob 2026-12-12, AFF-145); fall back to other GPUs with >= 96 GB per GPU (H200/B200/RTX PRO 6000) ONLY in the worst case when no B300 can be had at all, and only now that the AFF-145 rollout timeout guard is live (slower GPUs used to truncate long replies); ideally one 8-GPU node per 8 waiting, Pytorch (Cuda + DinD) template, box SSH key access, untrusted (no keys, wallets or tokens on host). Spend (net of gamma): gross Lium burn $%.2f/h, gamma inflow $%.2f/h ($%.2f over the last 24h, miner eval fees + owner gamma), net $%.2f/h vs net cap $%.0f/h (headroom $%.2f/h). Duration: until the waiting batches drain; nodeteardown auto-releases nodes idle >= 10 min. Then add them to allowed_endpoints (addnode) and the nodeteardown NODES allowlist as before." % (utc(), waiting, incoming, need, burn, gi["gamma_inflow_usd_h"], gi["gamma_inflow_24h_usd"], net, NET_CAP_USD_H, head_usd)}) + "\n")
            st["_need_last"] = time.time(); st["_need_gpus"] = need; log("NEED_NODES raised (zero-wait): waiting=%d free=%d incoming=%d need=%d net=%.2f" % (waiting, free_total, incoming, need, net))
        else:
            log("NEED_NODES dedup: same ask (%d GPUs) sent %.0f s ago; waiting=%d free=%d incoming=%d" % (st.get("_need_gpus", 0), time.time() - st.get("_need_last", 0), waiting, free_total, incoming))
    else:
        st.pop("_need_gpus", None)  # demand met: next shortfall is asked at once
    live2 = live_endpoints()
    if (waiting > 0 or queued > 0) and not live2 and RELEASE:
        (KB / "NEED_NODES").write_text("%s waiting=%d queued=%d and no live runner nodes: rent nodes (DevOps; net-of-gamma policy)\n" % (utc(), waiting, queued))
    info = {"queued": queued, "waiting": waiting, "hold": hold, "nodes": report}; HB.write_text(json.dumps({"utc": utc(), "ts": time.time(), "info": info}))
    log(json.dumps(info))
def main():
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    def term(sig, fr): flag("terminated by signal %s" % sig); sys.exit(0)
    signal.signal(signal.SIGTERM, term)
    log("nodeteardown start", "RELEASE" if RELEASE else "observe-only", "loop" if LOOP else "once"); fails = 0
    while True:
        try: cycle(st); STATE.write_text(json.dumps(st)); fails = 0
        except Exception as e:
            fails += 1; log("cycle error:", type(e).__name__, str(e)[:300], traceback.format_exc()[-300:].replace("\n", " | "))
            if fails == 3: flag("3 consecutive cycle errors: %s %s" % (type(e).__name__, str(e)[:150]))
        if not LOOP: return
        time.sleep(INTERVAL)
if __name__ == "__main__":
    try: main()
    except SystemExit: raise
    except BaseException as e:
        flag("fatal %s %s" % (type(e).__name__, str(e)[:200])); raise
