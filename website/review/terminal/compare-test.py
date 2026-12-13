from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome')
 for w in [320,390,1280]:
  page=b.new_page(viewport={'width':w,'height':940},device_scale_factor=.8)
  errors=[]
  page.on('pageerror',lambda e:errors.append(e.stack[:320]))
  page.goto(Path('dashboard.html').resolve().as_uri()+'#evals')
  page.wait_for_timeout(350)
  q=page.locator
  rows=q('#activity tr[data-op=inspect]')
  rows.first.click(modifiers=['Shift'])
  rows.nth(1).click()
  page.wait_for_timeout(300)
  print(w,q('#readtask+.scroll').evaluate('e=>[e.scrollWidth,e.clientWidth]'))
  assert q('#readtask+.scroll').evaluate('e=>e.scrollWidth<=e.clientWidth')
  q('#diff').focus()
  page.keyboard.press('ArrowRight')
  page.keyboard.press('Enter')
  assert 'pinned' in q('#readtask').inner_text()
  assert not errors,errors
  page.evaluate('document.querySelector("#drawer").scrollTop=0')
  page.screenshot(path=f'review/terminal/compare-{w}.jpg',quality=93)
  page.close()
