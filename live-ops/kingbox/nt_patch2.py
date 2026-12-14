p="/workspace/sn120-cutover2/nodeteardown.py"; s=open(p).read()
a='"test -f /home/operator/sn120-liquid/allowed_endpoints.txt && cat /home/operator/sn120-liquid/allowed_endpoints.txt && echo; echo __AE_READ_OK__"'
b='"cat /home/operator/sn120-liquid/allowed_endpoints.txt && echo && echo __AE_READ_OK__"'
c='''        if r.returncode == 0 and "__AE_READ_OK__" in r.stdout and r.stdout.strip() != "__AE_READ_OK__" or (r.returncode == 0 and r.stdout.strip() == "__AE_READ_OK__"):'''
d='''        if r.returncode == 0 and "__AE_READ_OK__" in r.stdout:'''
assert s.count(a)==1 and s.count(c)==1
s=s.replace(a,b).replace(c,d); open(p,"w").write(s); print("patched2")
