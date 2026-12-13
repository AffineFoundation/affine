from playwright.sync_api import sync_playwright
from guest_api import digest,keys,handle
from io import BytesIO
key='test-expired'
keys[digest(key)]=1
class Fake:
 headers={'Host':'127.0.0.1:52820','Authorization':'Bearer '+key}
 path='/v1/models'
 command='GET'
 wfile=BytesIO()
 def send_response(self,status):assert status==401
 def send_header(self,*a):pass
 def end_headers(self):pass
handle(Fake())
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome')
 root='http://127.0.0.1:52820'
 for page,w in [('index',1345),('index',390),('dashboard',320),('developers',1100)]:
  p=b.new_page(viewport=dict(width=w,height=880))
  errors=[]
  p.on('pageerror',lambda e:errors.append(str(e)))
  p.add_init_script("Object.defineProperty(navigator,'clipboard',{value:{writeText:async t=>window.testCopy=t}})")
  p.goto(root+'/'+page+'.html')
  p.locator('[data-inference]').first.click(timeout=3000)
  p.wait_for_selector('#copy-key:enabled',timeout=3500)
  p.click('#copy-key')
  assert p.evaluate('testCopy===document.querySelector("#guest-secret").value')
  assert p.evaluate("fetch('/v1/models',{headers:{Authorization:'Bearer '+testCopy}}).then(r=>r.status)") == 200
  assert p.evaluate("fetch('/v1/messages',{method:'POST',headers:{Authorization:'Bearer '+testCopy}}).then(r=>r.status)") == 503
  assert p.request.get(root+'/v1/models').status==401
  for i in range(4):
   p.locator('#clients button').nth(i).click()
   p.click('#copy-client')
   assert p.evaluate('testCopy===document.querySelector("#guest-code").textContent')
   assert p.evaluate('document.querySelector("#inference").scrollWidth<=document.querySelector("#inference").clientWidth')
   if i==0:p.screenshot(path=f'review/guest-{w}.png')
  print(w,errors)
  assert not errors
  p.close()
