(()=>{
 const $=id=>document.getElementById(id)
 const dialog=$('inference'),secret=$('guest-secret'),state=$('guest-state')
 const clients=[...$('clients').children]
 const root=location.protocol==='file:'?'http://127.0.0.1:52820':location.origin
 const base=root+'/v1',model='Affine-I-9B'
 const samples=key=>[
  `ANTHROPIC_BASE_URL="${root}" \\
ANTHROPIC_AUTH_TOKEN="${key}" \\
ANTHROPIC_SMALL_FAST_MODEL=${model} \\
CLAUDE_CODE_MAX_CONTEXT_TOKENS=960000 \\
claude --model ${model}`,
  `AFFINE_API_KEY="${key}" codex -m ${model} -c model_context_window=1000000 -c 'model_provider="affine"' \\
  -c 'model_providers.affine.name="Affine"' \\
  -c 'model_providers.affine.base_url="${base}"' \\
  -c 'model_providers.affine.env_key="AFFINE_API_KEY"' \\
  -c 'model_providers.affine.wire_api="responses"'`,
  `Settings → Models → API Keys
OpenAI API Key        ${key}
Override Base URL     ${base}
Add custom model      ${model}`,
  `curl ${base}/chat/completions \\
  -H "Authorization: Bearer ${key}" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${model}","messages":[{"role":"user","content":"What is a gradient?"}]}'`,
  `# pip install openai
from openai import OpenAI
client = OpenAI(base_url="${base}", api_key="${key}")
r = client.chat.completions.create(model="Affine-I-9B", messages=[{"role": "user", "content": "What is a gradient?"}])
print(r.choices[0].message.content)`
 ]
 const mask='af-••••••••'
 function snippet(revealed){
  const key=revealed?(secret.value||'<API key>'):mask
  return samples(key)[selected]
 }
 function render(){$('guest-code').textContent=snippet(secret.type==='text')}
 $('guest-url').textContent=base
 function select(i){
  selected=i
  clients.forEach((b,k)=>b.setAttribute('aria-pressed',String(k===i)))
  render()
  const copy=$('copy-client')
  copy.title=i===2?'Copy settings':'Copy code'
  copy.textContent=''
  delete copy.dataset.selected
 }
 const copy=$('copy-client'),code=$('guest-code')
 // Only expand the masked token when the selection is inside this snippet.
 code.addEventListener('copy',event=>{
  const selection=window.getSelection()
  if(!event.clipboardData||!selection||!code.contains(selection.anchorNode)||!code.contains(selection.focusNode))return
  const text=selection.toString()
  if(secret.type==='text'||!text.includes(mask))return
  event.preventDefault()
  if(secret.value)event.clipboardData.setData('text/plain',text.replace(mask,()=>secret.value))
 })
 let copyTimer,selected=0
 copy.onclick=copySnippet
 async function copySnippet(){
  if(!secret.value)return
  try{
   await navigator.clipboard.writeText(snippet(true))
   delete copy.dataset.selected
   copy.textContent='Copied'
  }catch{
   const range=document.createRange()
   range.selectNodeContents(code)
   const selection=window.getSelection()
   selection.removeAllRanges();selection.addRange(range)
   copy.dataset.selected=''
   copy.textContent='Copy selected text'
  }
  clearTimeout(copyTimer)
  copyTimer=setTimeout(()=>{delete copy.dataset.selected;copy.textContent=''},2300)
 }
 clients.forEach((b,i)=>b.onclick=()=>select(i))
 function reveal(show){
  secret.type=show?'text':'password'
  $('reveal-key').textContent=show?'Hide':'Show'
  render()
 }
 $('reveal-key').onclick=()=>reveal(secret.type==='password')
 select(0)
 $('copy-key').onclick=async()=>{
  try{
   await navigator.clipboard.writeText(secret.value)
   $('copy-key').textContent='Copied'
   setTimeout(()=>$('copy-key').textContent='Copy',1600)
  }catch{reveal(true);secret.select()}
 }
 let expires=0,pending=false,timer
 const store='affine-api-key'
 const saved=()=>{try{const s=JSON.parse(localStorage.getItem(store));return s&&s.key&&s.expires*1000>Date.now()+60000?s:null}catch{return null}}
 const remember=s=>{try{s?localStorage.setItem(store,JSON.stringify({key:s.key,expires:s.expires})):localStorage.removeItem(store)}catch{}}
 const note=$('guest-note')
 function show(data){
  secret.value=data.key
  expires=data.expires*1000
  copy.disabled=$('copy-key').disabled=$('reveal-key').disabled=false
  state.textContent=''
  render()
  if(data.limits&&note)note.textContent=data.limits.tokens_per_minute>=10000000?'Free, unlimited credits while in beta. Fair use: '+data.limits.requests_per_minute+' requests per minute, '+data.limits.concurrent_requests+' at once. Up to 1M tokens of context.':'Free, unlimited credits while in beta. Fair use: '+data.limits.requests_per_minute+' requests and '+Math.round(data.limits.tokens_per_minute/1000)+'k tokens per minute, '+data.limits.concurrent_requests+' at once.'
  clearTimeout(timer)
  // setTimeout fires immediately above 2^31 ms
  timer=setTimeout(()=>{secret.value='';expires=0;if(dialog.open)issue()},Math.min(Math.max(1,expires-Date.now()),2**31-1))
 }
 async function issue(){
  if(pending||expires>Date.now()+10000)return
  pending=true
  reveal(false)
  secret.value=''
  render()
  copy.disabled=$('copy-key').disabled=$('reveal-key').disabled=true
  state.textContent='Requesting API key…'
  try{
   const old=saved()
   if(old){
    // keep one key per browser: reuse it while the server still accepts it
    const ok=await fetch(base+'/models',{headers:{Authorization:'Bearer '+old.key},signal:AbortSignal.timeout(6000)}).then(r=>r.status,()=>0)
    if(ok===200){show(Object.assign({limits:old.limits},old));return}
    if(ok===401)remember(null)
   }
   const r=await fetch(root+'/guest-key',{method:'POST',headers:{'X-Affine-Guest':'1'},signal:AbortSignal.timeout(6000)})
   if(r.status===429){state.textContent='Too many keys requested from this network. Try again in a few minutes.';return}
   if(!r.ok)throw Error()
   const data=await r.json()
   if(!data.key||!data.expires)throw Error()
   remember({key:data.key,expires:data.expires,limits:data.limits})
   show(data)
  }catch{
   state.textContent='API key unavailable. Try again in a moment.'
  }finally{pending=false}
 }
 dialog.addEventListener('connectmodel',issue)
 dialog.onclose=()=>{
  reveal(false)
  if(location.hash==='#use-model')history.replaceState(null,'',location.pathname+location.search)
 }
 function openFromLink(){
  if(location.hash==='#use-model'&&!dialog.open){
   dialog.showModal()
   issue()
  }
 }
 window.addEventListener('hashchange',openFromLink)
 openFromLink()
})()
