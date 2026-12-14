import sys, json, os, glob
spec = json.loads(sys.argv[1]); MAXB = int(spec.get("max_bytes", 12 << 20)); out = []
for sid, offs in spec["seats"].items():
    d = "/root/liq/seats/" + sid + "/rollouts/liquid/captures"
    for p in sorted(glob.glob(d + "/*.jsonl")):
        name = os.path.basename(p)
        try:
            size = os.path.getsize(p); off = int(offs.get(name, 0)); reset = False
            if size < off: off, reset = 0, True
            if size <= off:
                out.append({"seat": sid, "file": name, "from": off, "to": off, "size": size, "lines": [], "reset": reset}); continue
            with open(p, "rb") as f:
                f.seek(off); data = f.read(MAXB)
            cut = data.rfind(b"\n")
            if cut < 0: data = b""
            else: data = data[:cut + 1]
            out.append({"seat": sid, "file": name, "from": off, "to": off + len(data), "size": size, "reset": reset,
                        "lines": data.decode("utf-8", "replace").splitlines()})
        except Exception as e:
            out.append({"seat": sid, "file": name, "error": type(e).__name__})
sys.stdout.write("\n".join(json.dumps(o, separators=(",", ":")) for o in out) + "\n")
