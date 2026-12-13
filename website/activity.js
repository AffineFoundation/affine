(()=>{
 const $=s=>document.querySelector(s)
 const box=$('#durations')
 const controls=[...document.querySelectorAll('[data-hours]')]
 const utc=t=>new Date(t).toISOString().slice(11,16)
 const day=t=>new Date(t).toISOString().slice(5,10)
 let data=activitySnapshot,hours=6,busy=false
 let selected=null,offline=true,drop=false
 const tests=[...document.querySelectorAll('#evidence [data-test]')]
 tests.forEach(button=>button.onclick=()=>{
  drop=button.dataset.test==='drop'
  tests.forEach(b=>b.setAttribute('aria-pressed',String(b===button)))
  draw()
 })
 const plane=$('.eval-grid')
 plane.onpointermove=e=>{
  const offset=e.clientX-plane.getBoundingClientRect().left
  plane.style.setProperty('--cursor',offset+'px')
 }
 const scoresBox=$('#score-plot'),reset=$('#all-runs')
 const text=(x,y,t,align='start')=>`<text x="${x}" y="${y}" text-anchor="${align}">${t}</text>`
 function timeline(w,start,now){
  const left=w<540?40:48,right=w-12
  const x=t=>left+(t-start)/(now-start)*(right-left)
  const ticks=w<540?(hours===72?2:3):hours===72&&w<850?3:6
  function grid(top,height,upper=false){
   let svg=''
   for(let i=0;i<=ticks;i++){
    const t=start+i*(now-start)/ticks,p=x(t)
    const title=hours===72?day(t)+' '+utc(t):utc(t)
    svg+=`<path class="time-grid" d="M${p} ${top}V${upper?height:height-35}" stroke="#ddd"/>`+
     (upper?'':text(p,height-9,title,i===0?'start':i===ticks?'end':'middle'))
   }
   return svg
  }
  return {left,right,x,grid}
 }
 function scoresFor(rows,{left,right,x,grid}){
  const focus=rows.find(r=>r.id===selected)
  if(!focus)selected=null
  reset.hidden=!focus
  const current=drop?Math.log(data.dropK):data.threshold
  const name=drop?'Drop':'Crown',metric=drop?'ln fut':'ln λ'
  const accent=drop?'#a53d30':'#19734a'
  const runs=(focus?[focus]:rows).filter(r=>r.points.length&&r.limit>0)
   .map(r=>focus?r:{...r,points:r.points.map(([n,v])=>[n,v/r.limit])})
  // Compare runs under different rules in multiples of their own cutoff.
  // An isolated run uses the original log evidence scale.
  const limit=focus?.limit??1
  const label=focus?limit.toFixed(3):'1×'
  $('#score-note').textContent=(focus?
   'This run’s '+name.toLowerCase()+' threshold is '+metric+' ≥ '+limit.toFixed(3)+'. ':
   'Each line reaches 1× at its own '+name.toLowerCase()+' threshold. Today’s cutoff is '+metric+' ≥ '+current.toFixed(3)+'. ')+
   'Active scores are shown only when published.'
  const info=$('#score-info')
  const identity=r=>'UID '+Number(r.uid)+' · '+day(r.a)+' '+utc(r.a)+'–'+utc(r.b)+' UTC'
  const overview=runs.length+' scored · UTC · Checkpoint times estimated from task counts'
  const state=focus?identity(focus)+' · '+focus.status.replaceAll('_',' '):overview
  const stamp=offline?' · Snapshot '+day(Date.parse(data.asof))+' '+utc(Date.parse(data.asof))+' UTC':''
  info.textContent=state+stamp
  if(!runs.length){
   const pending=focus?.status==='running'?'Scores pending': 'No published checkpoints'
   info.textContent=(focus?state+' · ':'')+pending+stamp
  }
  const h=264
  const points=runs.flatMap(r=>r.points)
  // The feed reports task counts, not wall-clock timestamps for each look.
  // Map the first and last observations to the run bounds before clipping.
  function at(r,n){
   const first=r.points[0][0],last=r.points.at(-1)[0]
   return x(last===first?r.b:r.a+(r.b-r.a)*(n-first)/(last-first))
  }
  const lo=Math.min(-.5,Math.floor(Math.min(...points.map(p=>p[1]))*2)/2)
  const hi=Math.max(limit,...points.map(p=>p[1]))+.25
  const y=v=>18+(hi-v)/(hi-lo)*(h-60)
  let svg=grid(0,h)
  if(focus){
   const a=Math.max(left,x(focus.a)),b=Math.min(right,x(focus.b))
   svg+=`<rect x="${a}" y="18" width="${b-a}" height="${h-53}" fill="${accent}" opacity=".055"/>`
  }
  const step=Math.max(.5,Math.ceil((hi-lo)/3)/2)
  for(let v=lo;v<hi;v+=step){
   if(Math.abs(y(v)-y(limit))<23)continue
   svg+=`<path d="M${left} ${y(v)}H${right}" stroke="${v===0?'#bbb':'#ddd'}"/>`+text(left-9,y(v)+4,v.toFixed(1)+(focus?'':'×'),'end')
  }
  svg+=`<path d="M${left} ${y(limit)}H${right}" stroke="${accent}" stroke-dasharray="4 4"/>`+text(left-9,y(limit)+4,label,'end')
  svg+=`<clipPath id="score-window"><rect x="${left}" width="${right-left}" height="${h}"/></clipPath>`
  for(const r of runs){
   const last=r.points.at(-1),won=r.status===(drop?'lost':'win')&&r.limit!=null&&last[1]>=limit
   const color=won?accent:focus?'#161616':'#595959'
   svg+=`<g stroke="${color}" opacity="${focus||won?1:Math.max(.13,1/Math.sqrt(runs.length))}">
   <polyline clip-path="url(#score-window)" fill="none" stroke-width="${focus||won?2:1.3}" points="${r.points.map(([n,v])=>at(r,n)+','+y(v)).join(' ')}"/>
   <circle cx="${at(r,last[0])}" cy="${y(last[1])}" r="${won?5:3}" fill="${color}"/></g>`
   if(won)svg+=`<circle cx="${at(r,last[0])}" cy="${y(last[1])}" r="9" fill="none" stroke="${accent}"/>`
  }
  scoresBox.innerHTML=`<svg width="100%" height="${h}" role="img" aria-label="Log evidence over time in UTC, threshold ${limit}">${svg}<circle r="5" fill="#161616" stroke="white" stroke-width="2" visibility="hidden"/></svg>`
  const marker=scoresBox.querySelector('svg > circle:last-child')
  function show(r,[n,v]){
   marker.setAttribute('cx',at(r,n));marker.setAttribute('cy',y(v));marker.setAttribute('visibility','visible')
   info.textContent=identity(r)+' · '+n+' tasks · '+metric+' '+(focus?v:v*r.limit).toFixed(3)+' / '+r.limit.toFixed(3)+' · '+r.status.replaceAll('_',' ')+' · Estimated timing'+stamp
  }
  const plot=scoresBox.firstChild
  plot.onpointermove=e=>{
   let nearest=Infinity,best
   for(const r of runs)for(const p of r.points){
    if(at(r,p[0])<left)continue
    const d=Math.hypot(at(r,p[0])-e.offsetX,focus?0:y(p[1])-e.offsetY)
    if(d<nearest){nearest=d;best=[r,p]}
   }
   if(best)show(...best)
  }
  plot.onpointerleave=()=>{
   if(!runs.length)return
   if(focus)show(focus,focus.points.at(-1))
   else{marker.setAttribute('visibility','hidden');info.textContent=state+stamp}
  }
  plot.onpointerleave()
 }
 reset.onclick=()=>{selected=null;draw()}
 function draw(){
  const now=Date.parse(data.asof),start=now-hours*3600000
  const w=box.clientWidth
  if(!w)return
  const axis=timeline(w,start,now)
  const {left,right}=axis
  const x=t=>axis.x(Math.max(start,Math.min(now,t)))
  const rows=data.rows.map(([uid,a,b,status,seat,L,history,K])=>{
   const limit=drop?Math.log(K??data.dropK):L??data.threshold
   const points=history.map(p=>[p[0],p[drop?2:1]]).filter(p=>Number.isFinite(p[1]))
   return {uid,id:seat+"@"+a,limit,points,a:Date.parse(a),b:Date.parse(b),status}
  })
   .filter(r=>r.b>=start&&r.a<=now&&r.a<=r.b).sort((r,s)=>r.a-s.a)
  scoresFor(rows,axis)
  const running=rows.filter(r=>r.status==='running').length
  $('#activity-count').textContent=running+' running'
  controls.forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.hours===hours)))
  const line=(x,y,to,c,width)=>`<path d="M${x} ${y}H${to}" stroke="${c}" stroke-width="${width}" stroke-linecap="round"/>`
  const slots=[]
  for(const r of rows){
   let lane=slots.findIndex(end=>end+6<x(r.a))
   if(lane===-1)lane=slots.length
   slots[lane]=x(r.b)
   r.lane=lane
  }
  const step=Math.min(24,Math.max(5,218/(slots.length||1)))
  const height=80+Math.max(5,slots.length)*step
  let svg=axis.grid(33,height,true)+text(left,15,'King')+text(right,15,'UTC','end')
  const kings=data.kings
  for(let i=0;i<kings.length;i++){
   const [t]=kings[i],from=x(t*1000),to=x(kings[i+1]?.[0]*1000||now)
   if(to<=from)continue
   svg+=line(from,33,to,'#333',1.4)+`<circle cx="${from}" cy="33" r="3" fill="#252525"/>`
   if(from>left)svg+=`<path d="M${from} 35V${height-35}" stroke="#999" stroke-dasharray="3 5"/>`
  }
  const message=r=>{
   const minutes=Math.round((r.b-r.a)/60000)
   return 'UID '+Number(r.uid)+' · '+day(r.a)+' '+utc(r.a)+' UTC · '+Math.floor(minutes/60)+'h '+minutes%60+'m · '+r.status.replaceAll('_',' ')
  }
  rows.forEach((r,i)=>{
   const y=69+step*r.lane,live=r.status==='running',color=live?'#161616':r.status==='win'?'#19734a':'#b3b3b3'
   const a=x(r.a),b=x(r.b)
   svg+=`<g data-i="${i}" tabindex="${i===rows.length-1?0:-1}" role="button" aria-pressed="${selected===r.id}">${line(a,y,b,color,3)}${line(a,y,b,'transparent',Math.min(16,step))}`
   if(live)svg+=`<circle cx="${b}" cy="${y}" r="3" fill="#161616"/>`
   svg+='</g>'
  })
  box.innerHTML=`<svg width="100%" height="${height}" aria-label="Evaluation durations in UTC">${svg}</svg>`
  const marks=[...box.querySelectorAll('g')]
  marks.forEach((g,i)=>{
   g.dataset.id=rows[i].id
   g.setAttribute('aria-label',message(rows[i]))
   g.onclick=()=>{
    selected=selected===rows[i].id?null:rows[i].id
    marks.forEach((el,j)=>el.setAttribute('aria-pressed',String(rows[j].id===selected)))
    scoresFor(rows,axis)
    const panel=$('#score-plot')
    if(panel.getBoundingClientRect().bottom>innerHeight)panel.scrollIntoView({block:'nearest'})
   }
   g.onkeydown=e=>{
    if(e.key==='Enter'||e.key===' '){e.preventDefault();g.onclick();return}
    if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return
    e.preventDefault()
    const next=marks[i+(['ArrowRight','ArrowDown'].includes(e.key)?1:-1)]
    if(next){g.tabIndex=-1;next.tabIndex=0;next.focus()}
   }
  })
 }
 controls.forEach(b=>b.onclick=()=>{hours=+b.dataset.hours;selected=null;draw()})
 let width=0
 new ResizeObserver(()=>{if(width!==box.clientWidth){width=box.clientWidth;draw()}}).observe(box)
 async function refresh(){
  if(busy||document.hidden||location.protocol==='file:')return
  busy=true
  try{
   async function read(url){
    const response=await fetch(url,{cache:'no-store',signal:AbortSignal.timeout(25000)})
    if(!response.ok)throw Error()
    return response.json()
   }
   let next
   if(['localhost','127.0.0.1'].includes(location.hostname))next=await read('/activity')
   else{
    const [feed,mining]=await Promise.all([read('/public/evals.json'),read('/mining.json')])
    const row=(r,live)=>[r.uid,r.started_at,live?feed.generated_at:r.finished_at,live?'running':r.status,r.seat,
     r.sequential?.L,(r.sequential?.trajectory||[]).map(v=>[v.n,v.ln_lambda,v.ln_fut]),r.sequential?.K]
    next={asof:feed.generated_at,dropK:feed.rules.sequential_params.K,threshold:feed.rules.sequential_params.L,
     kings:mining.kings.map(k=>[k.applied_at,k.uid]).sort((a,b)=>a[0]-b[0]),
     rows:[...feed.evals.filter(r=>r.status!=='infra').map(r=>row(r,false)),...feed.in_flight.map(r=>row(r,true))]}
   }
   if(!next.rows||!next.kings||!Date.parse(next.asof)||!Number.isFinite(next.threshold)||!(next.dropK>1))throw Error()
   data=next;offline=false
  }catch{offline=true}
  finally{busy=false}
  const active=box.querySelector('g:focus')?.dataset.id
  draw()
  if(active)box.querySelector('g[data-id="'+CSS.escape(active)+'"]')?.focus({preventScroll:true})
 }
 draw();refresh()
 setInterval(refresh,60000)
 document.addEventListener('visibilitychange',refresh)
})()
