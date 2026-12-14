import sys
from pathlib import Path
p=Path(sys.argv[1]); s=p.read_text()
hook=open(sys.argv[2]).read()
if "kingbox-eval-priority" in s: print("hook already present"); sys.exit(0)
anchor="set -euo pipefail\n"; assert anchor in s
p.with_suffix(".sh.bak-kingbox").write_text(s)
p.write_text(s.replace(anchor, anchor+hook, 1)); print("hook applied", p)
