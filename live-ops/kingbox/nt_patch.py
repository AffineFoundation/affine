p="/workspace/sn120-cutover2/nodeteardown.py"; s=open(p).read()
old='''        r = subprocess.run(["ssh", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "validator-host", "cat /home/operator/sn120-liquid/allowed_endpoints.txt"], capture_output=True, text=True, timeout=120)
        if r.returncode == 0 and r.stdout.strip(): return set(r.stdout.split())'''
new='''        # 2026-12-12T23:05Z watch: scale-to-zero (all runners released, queue 0) leaves the file legitimately empty. A sentinel
        # proves the read itself succeeded, so an empty-but-read file is "no live nodes", while a failed ssh still raises.
        r = subprocess.run(["ssh", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "validator-host", "test -f /home/operator/sn120-liquid/allowed_endpoints.txt && cat /home/operator/sn120-liquid/allowed_endpoints.txt && echo; echo __AE_READ_OK__"], capture_output=True, text=True, timeout=120)
        if r.returncode == 0 and "__AE_READ_OK__" in r.stdout and r.stdout.strip() != "__AE_READ_OK__" or (r.returncode == 0 and r.stdout.strip() == "__AE_READ_OK__"):
            return set(r.stdout.split()) - {"__AE_READ_OK__"}'''
assert s.count(old)==1
s=s.replace(old,new); open(p,"w").write(s); print("patched")
