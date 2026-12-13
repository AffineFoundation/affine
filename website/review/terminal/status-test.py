from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome')
 for width in [1280,390,320,1024]:
  page=b.new_page(viewport={'width':width,'height':970},device_scale_factor=.75)
  errors=[]
  page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto(Path('dashboard.html').resolve().as_uri())
  q=page.locator
  assert q('.slot').count()==10
  assert q('.challengers .lane span:first-child').all_text_contents()==['800','375','53','118','157','140','17','107','215','23']
  assert '67.2%' in q('#rates').text_content() and '73.2%' in q('#rates').text_content()
  assert '76.7%' in q('#ticker').text_content()
  print(width,q('#funnel tbody').inner_text()[:150],q('#timeline svg text').all_text_contents(),page.evaluate('document.body.scrollWidth'))
  page.wait_for_timeout(550)
  assert page.evaluate("document.body.scrollWidth") == width
  assert q("#funnel tbody tr td:first-child").all_text_contents()==["1036878d","787147e2","25094b40","9d834c92"]
  page.screenshot(path='review/terminal/status-pass'+str(width)+'.jpg',full_page=True,quality=90)
  q('button[data-v="period:6"]').click()
  q('button[data-v="period:all"]').click()
  q('button[data-v="pass:win"]').click()
  assert q('#rates circle').count()==46
  assert not errors,errors
  page.close()
