(()=>{
 const $=id=>document.getElementById(id)
 const dialog=$('inference'),secret=$('guest-secret'),state=$('guest-state')
 const clients=[...$('clients').children]
 const root=location.protocol==='file:'?'http://127.0.0.1:52820':location.origin
 const base=root+'/v1',model='Affine-I-9B'
 const prompt="printf 'Paste API key: '; read -rs AFFINE_API_KEY; echo"
 const samples=[
  `${prompt}
ANTHROPIC_BASE_URL="${root}" \\
ANTHROPIC_AUTH_TOKEN="$AFFINE_API_KEY" \\
ANTHROPIC_SMALL_FAST_MODEL=${model} \\
claude --model ${model}`,
  `${prompt}
export AFFINE_API_KEY
codex -m ${model} -c 'model_provider="affine"' \\
  -c 'model_providers.affine.name="Affine"' \\
  -c 'model_providers.affine.base_url="${base}"' \\
  -c 'model_providers.affine.env_key="AFFINE_API_KEY"' \\
  -c 'model_providers.affine.wire_api="responses"'`,
  `Settings → Models → API Keys
OpenAI API Key        Paste your API key
Override Base URL     ${base}
Add custom model      ${model}`,
  `${prompt}
curl ${base}/chat/completions \\
  -H "Authorization: Bearer $AFFINE_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${model}","messages":[{"role":"user","content":"What is a gradient?"}]}'`
 ]
 $('guest-url').textContent=base
 function select(i){
  clients.forEach((b,k)=>b.setAttribute('aria-pressed',String(k===i)))
  $('guest-code').textContent=samples[i]
  const copy=$('copy-client')
  copy.title=i===2?'Copy settings':'Copy code'
  copy.textContent=''
  delete copy.dataset.selected
 }
 clients.forEach((b,i)=>b.onclick=()=>select(i))
 select(0)
 function reveal(show){
  secret.type=show?'text':'password'
  $('reveal-key').textContent=show?'Hide':'Show'
 }
 $('reveal-key').onclick=()=>reveal(secret.type==='password')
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
  $('copy-key').disabled=$('reveal-key').disabled=false
  state.textContent=''
  if(data.limits&&note)note.textContent='Free, unlimited credits while in beta. Fair use: '+data.limits.requests_per_minute+' requests and '+Math.round(data.limits.tokens_per_minute/1000)+'k tokens per minute, '+data.limits.concurrent_requests+' at once.'
  clearTimeout(timer)
  // setTimeout fires immediately above 2^31 ms
  timer=setTimeout(()=>{secret.value='';expires=0;if(dialog.open)issue()},Math.min(Math.max(1,expires-Date.now()),2**31-1))
 }
 async function issue(){
  if(pending||expires>Date.now()+10000)return
  pending=true
  reveal(false)
  secret.value=''
  $('copy-key').disabled=$('reveal-key').disabled=true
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
