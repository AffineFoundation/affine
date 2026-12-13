from pathlib import Path
from playwright.sync_api import sync_playwright
import re
root=Path('review/terminal')
expected=[int(line.split('\t')[0]) for line in (root/'miner.txt').read_text().split('Showing 50')[0].splitlines() if re.match(r'^\d+\t',line)]
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome')
 for width in [1280,390]:
  page=b.new_page(viewport={'width':width,'height':970},device_scale_factor=.8)
  page.set_default_timeout(3500)
  errors=[]
  page.on('pageerror',lambda e:errors.append(e.stack[:240]))
  page.goto(Path('dashboard.html').resolve().as_uri()+'#miner')
  q=page.locator
  page.wait_for_timeout(450)
  assert 'Active 167' in q('#directory').inner_text()
  ids=list(map(int,q('#directory tbody td:first-child').all_text_contents()))
  assert ids==expected,(ids,expected)
  page.screenshot(path=str(root/f'miners{width}.jpg'),quality=93)
  q('[data-v="directory:running"]').click()
  assert q('#directory tbody tr').count()==1
  q('#directory tbody tr').first.click()
  page.wait_for_url('**#miner/858')
  assert 'running' in q('#view').inner_text()
  q('#view a[href="#miner"]').click()
  q('[data-field=miners]').fill('5dokx')
  q('[data-field=miners]').press('Enter')
  page.wait_for_url('**#miner/225')
  q('#seats').wait_for();assert q('#seats tbody tr').count()==5
  q('[data-op=remember]').click()
  assert q('[data-op=remember]').inner_text()=='Forget saved UID'
  q('[data-op=remember]').click()
  assert q('#trajectory polyline').count()==1
  page.screenshot(path=str(root/f'uid225-{width}.jpg'),quality=93)
  page.evaluate("location.hash='miner/180'")
  q('[data-op=vs]').click()
  assert 'UID 225' in q('#drawer').inner_text()
  assert not errors,errors
  print(width,'matched',len(ids),'UIDs, running + payout + comparison passed')
