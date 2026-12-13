from playwright.sync_api import sync_playwright
from pathlib import Path
import time
root=Path('review/terminal')
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome')
 for width in [390,1280]:
  page=b.new_page(viewport={'width':width,'height':1000})
  errors=[]
  page.on('pageerror',lambda e:errors.append(e.stack[:240]))
  page.goto('http://127.0.0.1:52820/dashboard.html')
  page.wait_for_selector('#stamp:has-text("Fetched")',timeout=90000)
  print(width,page.locator('#stamp').inner_text())
  page.wait_for_timeout(500)
  for name in ['status','evals','rollouts','kings','benchmarks','market','miner','miner/225','rules','fees','pool','v1']:
   start=time.monotonic()
   page.evaluate('name=>location.hash=name',name)
   page.wait_for_function("name=>document.querySelector('#sections [aria-current]').hash==='#'+name.split('/')[0]",arg=name,timeout=3000)
   result=page.evaluate("""()=>({width:document.body.scrollWidth,title:document.querySelector('.mast h1').innerText,invalid:/NaN|undefined|Infinity/.test(document.querySelector('#view').innerText),charts:document.querySelectorAll('#view svg').length})""")
   print(name,round(1000*(time.monotonic()-start)),result)
   assert result['width']==width and not result['invalid'] and not errors,errors
   if name in ('status','benchmarks','market','miner'):
    page.screenshot(path=str(root/f'current-{name}-{width}.jpg'),quality=91)
  page.keyboard.press('F1')
  page.wait_for_url('**#status')
  page.route('**/data',lambda r:r.abort())
  page.keyboard.press('r')
  page.wait_for_selector('#stamp:has-text("unavailable")',timeout=3000)
  assert page.locator('#race').count()==1
  assert not errors,errors
  print('Recovery passed')
  page.close()
