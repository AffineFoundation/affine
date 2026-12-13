from pathlib import Path
from playwright.sync_api import sync_playwright
import math,json
from terminal_data import subnet_metrics
root=Path('review/terminal')
m=subnet_metrics(json.loads((root/'tmc120.raw').read_text()))
assert math.isclose(m['supplyAlpha']+m['protocolAlpha'],m['totalSupplyAlpha'],rel_tol=.00001)
assert math.isclose(m['dailyAlpha']-m['dailyBurnAlpha'],m['effectiveDailyAlpha'])
assert math.isclose(m['tmcPrice']*m['supplyAlpha'],m['marketCapTao'],rel_tol=.0001)
print('Subnet validation',m['block'])
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome')
 for w in [1280,390]:
  page=b.new_page(viewport={'width':w,'height':990},device_scale_factor=.75)
  page.set_default_timeout(4000)
  err=[]
  page.on('pageerror',lambda e:err.append(e.stack[:250]))
  page.goto(Path('dashboard.html').resolve().as_uri()+'#market')
  page.wait_for_timeout(550)
  q=page.locator
  print(w,q('#price .rowline').inner_text(),q('#impact .kv').nth(1).inner_text(),q('#issuance').inner_text()[:190])
  page.screenshot(path=str(root/f'market-pass{w}.jpg'),quality=93,full_page=True)
  assert '8,171' in q('#price').inner_text()
  assert '+1.36%' in q('#impact').inner_text()
  assert q('#holders tbody tr').count()==25
  for span,n in [(1,25),(7,169),(30,720),(90,50)]:
   q(f'[data-v="span:{span}"]').click()
   q('[data-v="kind:area"]').click()
   assert q('#price .cross').count()==n,(span,q('#price .cross').count())
   q('[data-v="kind:ohlc"]').click()
   assert q('#price .cross').count()=={1:25,7:85,30:120,90:50}[span]
   q('#price input').press('Home')
   assert q('#price output').inner_text()==q('#price .cross').first.get_attribute('data-tip')
   q('[data-v="ma"]').click()
   if span<90:
    q(f'[data-v="reg:{span}"]').click()
    assert q('#registration .cross').count()==span*24+1
   assert page.evaluate('document.body.scrollWidth')==w
  assert not err,err
  print('Passed',w)
  page.close()
