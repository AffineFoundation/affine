from pathlib import Path
from playwright.sync_api import sync_playwright
import json,math
root=Path('review/terminal')
d=json.loads(Path('terminal-data.js').read_text()[22:-1])
assert math.isclose(d['fees']['credited']-d['fees']['charged'],d['fees']['balance'])
for w in [1280,390]:
 with sync_playwright() as pw:
  b=pw.chromium.launch(channel='chrome')
  p=b.new_page(viewport={'width':w,'height':970},device_scale_factor=.8)
  errors=[]
  p.on('pageerror',lambda e:errors.append(str(e)))
  p.goto(Path('dashboard.html').resolve().as_uri()+'#rules')
  q=p.locator
  p.wait_for_timeout(450)
  for key in ['rules','fees','pool','v1']:
   q('#sections a[href="#'+key+'"]').click()
   q('#sections a[aria-current][href="#'+key+'"]').wait_for()
   if key=='rules':
    assert '1.151' in q('#view').inner_text()
    assert q('.ruletext').count()>=3
    q('.ruletext summary').first.click()
   if key=='fees':
    q('#ledger summary').click()
    assert '583.82' in q('#ledger').inner_text()
    assert 'charged' in q('#ledger details').inner_text()
   if key=='pool':
    assert q('.bin').count()==20
    assert sum(int(x.replace(',','')) for x in q('.bin span:last-child').all_text_contents())==10000
    assert sum(int(x.replace(',','')) for x in q('#prefix td:nth-child(2)').all_text_contents())==10000
   if key=='v1':
    assert q('#view tbody tr').count()==10
    for line in (root/'v1.txt').read_text().splitlines():
     if '\t' in line and line[0].isdigit():assert line in q('#view').inner_text(),line
   assert p.evaluate('document.body.scrollWidth')==w
   p.screenshot(path=str(root/f'{key}-pass{w}.jpg'),quality=90)
   print(key,w)
  assert not errors,errors
