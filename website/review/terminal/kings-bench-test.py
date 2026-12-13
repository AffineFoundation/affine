from pathlib import Path
from playwright.sync_api import sync_playwright
import json,math
root=Path('review/terminal')
ref=json.loads((root/'live.json').read_text())
data=json.loads(Path('terminal-data.js').read_text()[22:-1])
checks=0
for b,r in zip(data['bench'],ref['bench']['rows']):
 assert b['label']==r['label']
 for k in data['cols']:
  c=b['cells'].get(k) or {}
  t=r['cells'].get(k) or {}
  assert all(c.get(a)==t.get(a) for a in ['score','se','samples']),(b['label'],k,c,t)
  checks+=1
 if b['avg']!=None:assert math.isclose(b['avg'],r['avg'])
 else:assert r['avg']==None
assert checks==310
for b,r in zip(data['kings'],ref['kings']):
 assert (b['uid'],b['seat'],b['at'],b['share'])==(r['uid'],r['roundId'],r['at'],r['share'])
print('Verified 310 cells, 10 slots')
with sync_playwright() as pw:
 browser=pw.chromium.launch(channel='chrome')
 for width in (1280,390):
  p=browser.new_page(viewport={'width':width,'height':1050},device_scale_factor=.78)
  p.set_default_timeout(4000)
  errors=[]
  p.on('pageerror',lambda e:errors.append(str(e)))
  q=p.locator
  p.goto(Path('dashboard.html').resolve().as_uri()+'#kings')
  p.wait_for_timeout(500)
  print(q('#view .stats').inner_text())
  assert '18.2 h' in q('#view .stats').inner_text()
  assert q('#cadence circle').count()==16
  p.screenshot(path=str(root/f'kings-pass{width}.jpg'),quality=94)
  q('[data-v="seq:time"]').click()
  q('#cadence g').first.focus()
  p.keyboard.press('Enter')
  assert 'lineage' in q('#dtitle').inner_text()
  p.keyboard.press('Escape')
  q('#rewards tbody tr').first.click(modifiers=['Shift'])
  q('#rewards tbody tr').nth(1).click()
  assert 'Compare' in q('#dtitle').inner_text()
  p.keyboard.press('Escape')
  q('[data-v="ledger:old"]').click()
  assert q('#rewards tbody tr').count()==10
  q('#sections a[href="#benchmarks"]').click()
  p.wait_for_timeout(300)
  assert q('.matrix tbody tr').count()==31
  print(q('#beats .lane span:last-child').all_text_contents())
  p.screenshot(path=str(root/f'benchmarks-pass{width}.jpg'),quality=94)
  for key in data['cols']:
   q('[data-v="bench:'+key+'"]').click()
   expected=sum(key in b['cells'] for b in data['bench'][1:9])
   assert q('#suite circle').count()==expected
  q('[data-v="avg"]').click()
  print(q('.matrix tbody tr td:first-child').all_text_contents()[:5])
  assert '289' in q('.matrix tbody tr').nth(1).inner_text()
  q('[data-v="older"]').click()
  assert q('.matrix tbody tr').count()==40
  q('[data-v="noSE"]').click()
  assert q('.measurement small').count()==0
  assert p.evaluate('document.body.scrollWidth')==width
  assert not errors,errors
  p.close()
