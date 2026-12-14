import re,sys,datetime
for f in sys.argv[1:]:
    toks=0; first=None; last=None; posts=0
    for l in open(f,errors='ignore'):
        m=re.search(r'INFO (\d\d-\d\d \d\d:\d\d:\d\d).*Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+)',l)
        if m:
            t=datetime.datetime.strptime("2026-"+m.group(1),"%Y-%m-%d %H:%M:%S")
            first=first or t; last=t; toks+=float(m.group(2))*10
        if 'POST /v1/chat' in l: posts+=1
    if first:
        mins=(last-first).total_seconds()/60
        print(f.split('/')[-3][:12], f.split('/')[-1], f"window={mins:.1f}min gen_tokens={toks/1e6:.1f}M completions={posts} tok_per_completion={toks/max(posts,1):.0f} completions_per_min={posts/max(mins,0.1):.1f} tok/s={toks/max(mins*60,1):.0f}")
