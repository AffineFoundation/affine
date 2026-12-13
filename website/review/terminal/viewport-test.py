from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
 b=p.chromium.launch(channel='chrome')
 for w in [320,360,412,600,768,820,1024,1440,1920]:
  a=b.new_page(viewport=dict(width=w,height=870), reduced_motion='reduce')
  errors=[]
  a.on('pageerror',lambda e:errors.append(str(e)))
  a.goto(Path('dashboard.html').resolve().as_uri())
  names=a.locator('#sections a').evaluate_all('(els)=>els.map(e=>e.hash)')
  assert len(names)==11
  for i in [7,6,5,4,3,2,1,0,10,9,8,0]:
   if i<8:a.keyboard.press('F'+str(i+1))
   else:a.evaluate('h=>location.hash=h',names[i])
   a.wait_for_function('h=>document.querySelector("#sections [aria-current]").hash===h',arg=names[i])
   a.wait_for_timeout(60)
   x,y,sw=a.evaluate('''()=>{const r=document.querySelector("#sections [aria-current]").getBoundingClientRect();return [r.left,r.right,document.body.scrollWidth]}''')
   if x<0 or y>w or sw>w:print('mismatch',w,names[i],x,y,sw,flush=True)
  a.locator('#sections a[href="#market"]').focus()
  a.keyboard.press('Enter')
  a.wait_for_selector('#sections a[href="#market"][aria-current]',timeout=2000)
  assert a.evaluate("document.activeElement.hash==='#market'")
  a.keyboard.press('Tab')
  assert a.evaluate("document.activeElement.hash==='#miner'")
  a.keyboard.press('Control+k')
  a.wait_for_selector('#lookup',timeout=2000)
  a.keyboard.press('Escape')
  a.wait_for_selector('#lookup',state='hidden',timeout=2000)
  print(w,'errors',errors,flush=True)
  a.close()
