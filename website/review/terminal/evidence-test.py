import json,csv
from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome')
 for w in (1280,390):
  page=b.new_page(viewport={'width':w,'height':940},device_scale_factor=.8)
  page.set_default_timeout(4000)
  err=[]
  page.on('pageerror',lambda e:err.append(e.stack[:350]))
  page.goto(Path('dashboard.html').resolve().as_uri()+'#evals')
  q=page.locator
  page.wait_for_timeout(500)
  def click(v):q('#activity [data-v="'+v+'"]').first.click()
  def download(kind):
   page.wait_for_timeout(270)
   with page.expect_download() as event:click('evaluations:'+kind)
   path=event.value.path()
   return json.loads(path.read_text()) if kind=='JSON' else list(csv.DictReader(path.open()))
  def check(n):
   a=download('JSON')
   assert len(a)==n,(len(a),n)
   assert [r['seat'] for r in a]==[r['seat'] for r in download('CSV')]
  assert '0.0045' in q('#kl').inner_text()
  print('KL',q('#kl .stats').inner_text())
  check(318)
  rows=q('#activity tr[data-op="inspect"]')
  assert rows.count()==80
  click('limitRows')
  assert rows.count()==160
  click('mode:infra')
  check(339)
  print(rows.first.inner_text())
  assert rows.first.locator('td').nth(4).inner_text()=='—'
  click('mode:live')
  check(1)
  rows.first.click()
  assert 'running' in q('#drawer').inner_text()
  page.keyboard.press('Escape')
  click('mode:all')
  check(657)
  assert not q('[data-v^="phase:"],[data-v="sequential"],[data-v="gate"],[data-v="confirm"]').count()
  click('head')
  head=page.evaluate('window.affineSnapshot.head.version_id')
  current=download('JSON')
  assert current and all(r['head_version_id']==head for r in current)
  q('[data-op=resetLedger]').click()
  q('[data-field=filter]').fill('372')
  assert all(r['uid']==372 for r in download('JSON'))
  q('[data-op=resetLedger]').click()
  rows.first.click()
  heat=q('#heat0')
  heat.focus()
  page.keyboard.press('ArrowRight')
  page.keyboard.press('Enter')
  assert 'Position 1' in q('#readtask').inner_text() and 'pinned' in q('#readtask').inner_text()
  page.screenshot(path=f'review/terminal/evidence-{w}.jpg',quality=92)
  q('#drawer [data-op=compare]').click()
  rows.nth(1).click()
  assert q('#diff').count()==1
  print(q('#drawer p').first.inner_text())
  assert page.evaluate("document.querySelector('#drawer').scrollWidth<=document.querySelector('#drawer').clientWidth")
  page.screenshot(path=f'review/terminal/compare-{w}.jpg',quality=92)
  page.keyboard.press('Escape')
  rows.first.click(modifiers=['Shift'])
  q('[data-field=filter]').fill('482')
  rows.first.click()
  assert q('#diff').count()==0 and 'aggregate' in q('#drawer').inner_text()
  assert not err,err
  print(w,'passed')
  page.close()
