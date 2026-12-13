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
Override Base URL     <public Affine URL>/v1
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
 async function issue(){
  if(pending||expires>Date.now()+10000)return
  pending=true
  reveal(false)
  secret.value=''
  $('copy-key').disabled=$('reveal-key').disabled=true
  state.textContent='Requesting API key…'
  try{
   const r=await fetch(root+'/guest-key',{method:'POST',headers:{'X-Affine-Guest':'1'},signal:AbortSignal.timeout(6000)})
   if(!r.ok)throw Error()
   const data=await r.json()
   if(!data.key||!data.expires)throw Error()
   secret.value=data.key
   expires=data.expires*1000
   $('copy-key').disabled=$('reveal-key').disabled=false
   state.textContent=''
   clearTimeout(timer)
   timer=setTimeout(()=>{secret.value='';if(dialog.open)issue()},Math.max(1,expires-Date.now()))
  }catch{
   state.textContent='API key unavailable. Open the local preview server and try again.'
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
