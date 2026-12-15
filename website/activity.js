(()=>{
 const $=s=>document.querySelector(s)
 const box=$('#durations')
 const controls=[...document.querySelectorAll('[data-hours]')]
 const utc=t=>new Date(t).toISOString().slice(11,16)
 const day=t=>new Date(t).toISOString().slice(5,10)
 let data=null,hours=72,busy=false,offline=false,historyLoaded=false
 let kings=[]
 const plane=$('.eval-grid')
 plane.onpointermove=e=>{
  const offset=e.clientX-plane.getBoundingClientRect().left
  plane.style.setProperty('--cursor',offset+'px')
 }
 const info=$('#score-info')
 const text=(x,y,t,align='start')=>`<text x="${x}" y="${y}" text-anchor="${align}">${t}</text>`
 function timeline(w,start,now){
  const left=10,right=w-10
  const x=t=>left+(t-start)/(now-start)*(right-left)
  const ticks=hours===72?(w<300?1:w<540?2:w<850?3:6):w<540?3:6
  function grid(top,height){
   let svg=''
   for(let i=0;i<=ticks;i++){
    const t=start+i*(now-start)/ticks,p=x(t)
    const title=hours===72?day(t)+' '+utc(t):utc(t)
    svg+=`<path class="time-grid" d="M${p} ${top}V${height-35}" stroke="#ddd"/>`+
     text(p,height-9,title,i===0?'start':i===ticks?'end':'middle')
   }
   return svg
  }
  return {left,right,x,grid}
 }
 function draw(){
  controls.forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.hours===hours)))
  if(!data){
   $('#activity-count').textContent='Loading evaluations…'
   return
  }
  const now=Date.parse(data.asof),start=now-hours*3600000
  const w=box.clientWidth
  if(!w)return
  const axis=timeline(w,start,now)
  const {left,right}=axis
  const x=t=>axis.x(Math.max(start,Math.min(now,t)))
  const rows=data.rows.map(([uid,a,b,status,seat])=>({uid,seat,a:Date.parse(a),b:status==='running'?now:Date.parse(b),status}))
   .filter(r=>r.b>=start&&r.a<=now&&r.a<=r.b).sort((r,s)=>r.a-s.a)
  const running=rows.filter(r=>r.status==='running').length
  const stale=offline||Date.now()-now>3*60000
  $('#activity-count').textContent=stale?'Snapshot':running+' running'
  const stamp=stale?' · '+day(now)+' '+utc(now)+' UTC':' · UTC'
  const overview=historyLoaded?rows.length+' evaluations'+stamp:'Showing active evaluations only'+stamp
  info.textContent=overview
  const line=(x,y,to,c,width)=>`<path d="M${x} ${y}H${to}" stroke="${c}" stroke-width="${width}" stroke-linecap="round"/>`
  const slots=[]
  for(const r of rows){
   let lane=slots.findIndex(end=>end+6<x(r.a))
   if(lane===-1)lane=slots.length
   slots[lane]=x(r.b)
   r.lane=lane
  }
  const step=Math.min(24,Math.max(5,218/(slots.length||1)))
  const height=110+Math.max(5,slots.length)*step
  let svg=axis.grid(33,height)+(kings.length?text(left,15,'King'):'')+text(right,15,'UTC','end')
  for(let i=0;i<kings.length;i++){
   const [t]=kings[i],from=x(t*1000),to=x(kings[i+1]?.[0]*1000||now)
   if(to<=from)continue
   svg+=line(from,33,to,'#333',1.4)+`<circle cx="${from}" cy="33" r="3" fill="#252525"/>`
   if(from>left)svg+=`<path d="M${from} 35V${height-35}" stroke="#999" stroke-dasharray="3 5"/>`
  }
  const message=r=>{
   const minutes=Math.round((r.b-r.a)/60000)
   return 'UID '+Number(r.uid)+' · '+day(r.a)+' '+utc(r.a)+' UTC · '+Math.floor(minutes/60)+'h '+minutes%60+'m · '+(stale&&r.status==='running'?'running at snapshot':r.status.replaceAll('_',' '))
  }
  rows.forEach((r,i)=>{
   const y=69+step*r.lane,live=r.status==='running',color=live?'#161616':r.status==='win'?'#19734a':'#b3b3b3'
   const a=x(r.a),b=x(r.b)
   svg+=`<g data-i="${i}" tabindex="${i===rows.length-1?0:-1}">${line(a,y,b,color,3)}${line(a,y,b,'transparent',Math.min(16,step))}`
   if(live)svg+=`<circle cx="${b}" cy="${y}" r="3" fill="#161616"/>`
   svg+='</g>'
  })
  box.innerHTML=`<svg width="100%" height="${height}" aria-label="Evaluation durations in UTC">${svg}</svg>`
  const marks=[...box.querySelectorAll('g')]
  marks.forEach((g,i)=>{
   g.dataset.id=rows[i].seat+'@'+rows[i].a
   g.setAttribute('aria-label',message(rows[i]))
   g.onpointerenter=g.onfocus=()=>{info.textContent=message(rows[i])}
   g.onpointerleave=g.onblur=()=>{info.textContent=overview}
   g.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return
    e.preventDefault()
    const next=marks[i+(['ArrowRight','ArrowDown'].includes(e.key)?1:-1)]
    if(next){g.tabIndex=-1;next.tabIndex=0;next.focus()}
   }
  })
 }
 controls.forEach(b=>b.onclick=()=>{hours=+b.dataset.hours;draw()})
 let width=0
 new ResizeObserver(()=>{if(width!==box.clientWidth){width=box.clientWidth;draw()}}).observe(box)
 function redraw(){
  const active=box.querySelector('g:focus')?.dataset.id
  draw()
  if(active)box.querySelector('g[data-id="'+CSS.escape(active)+'"]')?.focus({preventScroll:true})
 }
 async function read(url){
  const response=await fetch(url,{cache:'no-store',signal:AbortSignal.timeout(25000)})
  if(!response.ok)throw Error()
  return response.json()
 }
 // The small active feed and full history have independent publication times.
 // Never let a slower history request move the timeline or running bars back.
 function apply(asof,active,finished){
  const time=Date.parse(asof)
  if(!Number.isFinite(time)||!Array.isArray(active))throw Error()
  const newer=!data||time>=Date.parse(data.asof)
  if(!newer&&!finished)return
  const previous=data?.rows||[]
  const live=newer?active:previous.filter(row=>row[3]==='running')
  const history=finished||previous.filter(row=>row[3]!=='running')
  data={asof:newer?asof:data.asof,rows:history.concat(live)}
  if(finished)historyLoaded=true
  offline=false
  redraw()
 }
 async function loadRuns(url,full){
  const feed=await read(url)
  const active=feed.in_flight.filter(r=>r.started_at).map(r=>[r.uid,r.started_at,feed.generated_at,'running',r.seat])
  const finished=full?feed.evals.filter(r=>r.status!=='infra'&&r.finished_at&&r.started_at)
   .map(r=>[r.uid,r.started_at,r.finished_at,r.status,r.seat]):null
  apply(feed.generated_at,active,finished)
 }
 async function loadKings(){
  const mining=await read('/mining.json')
  kings=mining.kings.map(k=>[k.applied_at,k.uid]).sort((a,b)=>a[0]-b[0])
  redraw()
 }
 async function refresh(){
  if(busy||document.hidden)return
  busy=true
  try{
   if(location.protocol==='file:')throw Error()
   if(['localhost','127.0.0.1'].includes(location.hostname)){
    const next=await read('/activity')
    kings=next.kings
    apply(next.asof,next.rows.filter(r=>r[3]==='running'),next.rows.filter(r=>r[3]!=='running'))
   }else{
    // King markers are optional. A missing mining manifest must not block evaluations.
    const [live,full]=await Promise.allSettled([
     loadRuns('/public/evals/live.json',false),loadRuns('/public/evals.json',true),loadKings()
    ])
    if(live.status==='rejected'&&full.status==='rejected')throw Error()
   }
  }catch{
   if(!data){
    data=activitySnapshot
    kings=data.kings
    historyLoaded=true
   }
   offline=true
   redraw()
  }finally{busy=false}
 }
 draw();refresh()
 setInterval(refresh,60000)
 document.addEventListener('visibilitychange',refresh)
})()
