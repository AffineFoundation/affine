from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome')
 for w,h in [(1345,989),(390,844),(1024,631),(1280,741),(320,640)]:
  p=b.new_page(viewport=dict(width=w,height=h),reduced_motion='reduce')
  errors=[]
  p.on('pageerror',lambda e:errors.append(str(e)))
  p.goto('http://127.0.0.1:52820/index.html#network')
  p.wait_for_timeout(250)
  assert p.locator('.diagram svg').count()==4
  for i in range(4):
   a=p.locator('.chapters article').nth(i)
   if w>=1024:a.locator('button').evaluate('b=>b.click()')
   p.wait_for_timeout(100)
   print(w,i,a.locator('.diagram').bounding_box()['height'],a.evaluate('a=>a.scrollHeight-a.clientHeight'))
   if w in (1345,390):a.screenshot(path=f'review/chapter-{w}-{i}.png')
  assert p.locator('.result').count()==36
  p.locator('#comparison').evaluate('e=>e.scrollIntoView()')
  if w in (1345,390):p.screenshot(path=f'review/forest-{w}.png')
  def offsets():return p.locator('.interval').evaluate_all("els=>els.map(e=>parseFloat(e.style.getPropertyValue('--estimate')))")
  x=offsets()
  p.click('#flip')
  assert all(abs(a+b-100)<.01 for a,b in zip(x,offsets()))
  p.select_option('#compare','start')
  print('width',p.evaluate('document.body.scrollWidth'),errors)
  assert p.evaluate('document.body.scrollWidth')==w and not errors
  p.close()
