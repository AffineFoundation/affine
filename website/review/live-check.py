from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome')
 for w in [1345,390,320,768]:
  p=b.new_page(viewport={'width':w,'height':989})
  p.on('pageerror',lambda e:print(e))
  with p.expect_response(lambda response: response.url.endswith('/activity') and response.ok, timeout=30000):
   p.goto('http://127.0.0.1:52820/index.html#live')
  p.wait_for_selector('#plot.connected',timeout=12000)
  print(w,p.locator('#activity-count').inner_text(),p.evaluate('document.body.scrollWidth'))
  if w==1345:p.screenshot(path='review/training-live.png')
  p.locator('#evaluations').evaluate('e=>e.scrollIntoView({behavior:"instant"})')
  p.screenshot(path=f'review/live-{w}.png')
  for hours in (6,72,24):
   p.click('[data-hours="'+str(hours)+'"]')
   print(hours,p.locator('#durations g').count())
  p.goto('http://127.0.0.1:52820/index.html#benchmarks')
  p.wait_for_timeout(500)
  print(p.locator('#benchmarks h2').bounding_box(),p.locator('#links [aria-current]').inner_text())
  p.close()
