from playwright.sync_api import sync_playwright
from pathlib import Path
import sys
with sync_playwright() as p:
 b=p.chromium.launch(channel='chrome')
 for w in [1280,390]:
  page=b.new_page(viewport={'width':w,'height':990},device_scale_factor=.75)
  page.on('pageerror',lambda e:print(e.stack[:380]))
  page.goto((sys.argv[1] if len(sys.argv)>1 else Path('dashboard.html').resolve().as_uri()))
  for name in ['status','evals','rollouts','kings','benchmarks','market','miner','miner/225','rules','fees','pool','v1']:
   page.evaluate('name=>location.hash=name',name)
   page.wait_for_timeout(180)
   print(w,name,page.evaluate("""()=>[document.body.scrollWidth,document.querySelector('#view').innerText.slice(0,40),document.querySelector('#view').innerText.match(/NaN|undefined|Infinity/g)?.length]"""))
   page.screenshot(path='review/terminal/test-'+name.replace('/','-')+str(w)+'.jpg',quality=85)
  page.close()
