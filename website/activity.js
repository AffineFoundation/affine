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
 const detail=$('#run-detail'),plot=$('#run-plot')
 let selected=null
 let requested=location.hash==='#live'?new URLSearchParams(location.search).get('evaluation'):null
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
 const count=n=>n.toLocaleString('en-US')
 const margin=v=>(v>0?'+':'')+(100*v).toFixed(2)+' pp'
 const rate=v=>(100*v).toFixed(2)+'%'
 function renderRun(row,stale){
  const r=row.run||{},live=row.status==='running'
  const status=live&&stale?'running at snapshot':row.status.replaceAll('_',' ')
  const rank=Number.isInteger(r.epoch_rank)?' · Epoch rank #'+r.epoch_rank:''
  const link=document.createElement('a')
  link.href='?evaluation='+encodeURIComponent(row.seat)+'#live'
  link.textContent='UID '+Number(row.uid)
  link.title='Link to this evaluation'
  $('#run-meta').replaceChildren(link,' · '+status+rank+' · '+day(row.a)+' '+utc(row.a)+' UTC')
  detail.classList.toggle('won',row.status==='win')
  // Prefix checkpoints and the live estimate can cover different sets of tasks.
  // Keep the estimate separate and never interpolate across that gap.
  const valid=p=>Number.isInteger(p?.n)&&p.n>0&&Number.isFinite(p.delta)
  const points=new Map()
  for(const p of r.checkpoints?.length?r.checkpoints:r.sequential?.trajectory||[]){
   if(valid(p))points.set(p.n,p)
  }
  const last=live?r.live?.latest||r:r
  // Some unscored verdicts have zero placeholders alongside real checkpoints.
  if(valid(last)&&!(last.pass_rate===0&&last.king_pass_rate===0&&last.se===0)){
   points.set(last.n,{...points.get(last.n),...last})
  }
  const series=[...points.values()].sort((a,b)=>a.n-b.n)
  const estimate=live&&(r.live?.estimate||r.live?.scored_set)
  const provisional=valid(estimate)&&estimate.n>(series.at(-1)?.n||0)
  const score=provisional?estimate:series.at(-1)
  const total=r.live?.n_total||r.sequential?.n_draw||r.n_tasks||score?.n
  const done=live?r.n_scored??r.live?.n_scored??score?.n:r.n_tasks??score?.n
  const stats=$('#run-stats')
  stats.replaceChildren()
  function stat(label,value){
   const item=document.createElement('div')
   const title=document.createElement('dt'),number=document.createElement('dd')
   title.textContent=label
   number.textContent=value
   item.append(title,number)
   stats.append(item)
  }
  if(score){
   stat(provisional?'Estimated gap':'Score gap',margin(score.delta))
   if(Number.isFinite(score.pass_rate))stat('Miner',rate(score.pass_rate))
   if(Number.isFinite(score.king_pass_rate))stat('King',rate(score.king_pass_rate))
  }
  if(Number.isFinite(done))stat('Tasks scored',count(done)+(total?' / '+count(total):''))
  stats.hidden=!stats.childElementCount
  plot.hidden=!score
  plot.replaceChildren()
  plot.onpointermove=plot.onpointerdown=plot.onpointerleave=plot.onkeydown=plot.onblur=null
  const note=$('#run-note'),readout=$('#run-readout')
  readout.textContent=''
  if(!score){
   note.textContent=live&&!stale?'Waiting for the first score. This view updates automatically.':'No score was published for this evaluation.'
   return
  }
  if(!live&&series.length===1&&Number.isFinite(score.pass_rate)&&Number.isFinite(score.king_pass_rate)){
   // Older runs may only publish the two final pass rates.
   const w=plot.clientWidth
   const bar=(label,value,y,color)=>text(0,y+4,label)+
    '<path d="M56 '+y+'H'+w+'" stroke="#e3e3e3" stroke-width="6"/>'+
    '<path d="M56 '+y+'H'+(56+(w-56)*value)+'" stroke="'+color+'" stroke-width="6"/>'
   plot.setAttribute('aria-label','Final pass rates for the miner and the king')
   plot.tabIndex=-1
   plot.innerHTML='<svg width="100%" height="60" aria-hidden="true">'+bar('Miner',score.pass_rate,15,'currentColor')+bar('King',score.king_pass_rate,45,'#aaa')+'</svg>'
   note.textContent='Only the final scores are available.'
   return
  }
  plot.tabIndex=0
  plot.setAttribute('aria-label','Score difference in percentage points. Use the arrow keys to inspect checkpoints.')
  const all=provisional?[...series,estimate]:series
  const uncertainty=p=>Number.isFinite(p.se)&&p.se>0?p.se:0
  const band=series.length>1&&series.every(uncertainty)
  const notes=['Gap in percentage points.']
  if(provisional)notes.push('Open dot shows the estimate across all scored tasks.')
  else if(series.length===1)notes.push(live?'First score published.':'Only the final score is available.')
  else if(!live&&score.n<done)notes.push('Last checkpoint at '+count(score.n)+' tasks.')
  if(band)notes.push('Shading shows ±1 standard error.')
  note.textContent=notes.join(' ')
  const w=plot.clientWidth,small=w<500,h=small?224:268
  const left=38,right=w-13,top=16,bottom=h-34
  const limit=Math.max(total||0,score.n)
  const extent=Math.max(.01,...all.map(p=>Math.abs(p.delta)+uncertainty(p)))
  const halfStep=Math.ceil(extent*50)
  const x=n=>left+n/limit*(right-left)
  const y=v=>(top+bottom)/2-v*100/(2*halfStep)*(bottom-top)/2
  let svg=''
  for(let i=-2;i<=2;i++){
   const tick=i*halfStep,py=y(tick/100)
   svg+='<path d="M'+left+' '+py+'H'+right+'" '+(i?'stroke="#ddd"':'stroke="#888" stroke-dasharray="4 4"')+'/>'
   svg+=text(left-8,py+4,(tick>0?'+':'')+tick,'end')
  }
  const steps=small?2:4
  for(let i=0;i<=steps;i++){
   const n=Math.round(limit*i/steps)
   svg+=text(x(n),h-9,count(n)+(i===steps?' tasks':''),i===0?'start':i===steps?'end':'middle')
  }
  const line=(p,k=0)=>x(p.n)+','+y(p.delta+k*uncertainty(p))
  if(band){
   const edge=series.map(p=>line(p,1)).concat([...series].reverse().map(p=>line(p,-1)))
   svg+='<polygon points="'+edge.join(' ')+'" fill="currentColor" opacity=".08"/>'
  }
  if(series.length>1)svg+='<polyline points="'+series.map(p=>line(p)).join(' ')+'" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" fill="none"/>'
  for(const p of all){
   const end=p===series.at(-1),open=p===estimate
   if(!end&&!open)continue
   if((open||series.length===1)&&uncertainty(p)){
    svg+='<path d="M'+line(p,-1)+'L'+line(p,1)+'" stroke="currentColor" opacity=".5"/>'
   }
   svg+='<circle cx="'+x(p.n)+'" cy="'+y(p.delta)+'" r="4" fill="'+(open?'var(--wash)':'currentColor')+'" stroke="currentColor" stroke-width="1.6"/>'
  }
  plot.innerHTML='<svg width="100%" height="'+h+'" aria-hidden="true">'+svg+'<g hidden><path stroke="#888" stroke-dasharray="2 3"/><circle r="4" fill="currentColor"/></g></svg>'
  const marker=plot.querySelector('g')
  let index=all.length-1
  function inspect(i,highlight=true){
   index=Math.max(0,Math.min(all.length-1,i))
   const p=all[index]
   readout.textContent=count(p.n)+' tasks · '+margin(p.delta)+(p===estimate?' est.':'')
   marker.toggleAttribute('hidden',!highlight)
   marker.firstChild.setAttribute('d','M'+x(p.n)+' '+top+'V'+bottom)
   marker.lastChild.setAttribute('cx',x(p.n))
   marker.lastChild.setAttribute('cy',y(p.delta))
  }
  plot.onpointermove=plot.onpointerdown=e=>{
   const px=e.clientX-plot.getBoundingClientRect().left
   inspect(all.reduce((best,p,i)=>Math.abs(px-x(p.n))<Math.abs(px-x(all[best].n))?i:best,0))
  }
  plot.onblur=plot.onpointerleave=()=>inspect(all.length-1,false)
  plot.onkeydown=e=>{
   if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return
   e.preventDefault()
   inspect(e.key==='Home'?0:e.key==='End'?all.length-1:index+(e.key==='ArrowLeft'?-1:1))
  }
  inspect(index,false)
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
  const rows=data.rows.map(([uid,a,b,status,seat,run])=>({uid,seat,run,id:seat+'@'+Date.parse(a),a:Date.parse(a),b:status==='running'?now:Date.parse(b),status}))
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
   svg+=`<g data-i="${i}" tabindex="${i===rows.length-1?0:-1}">${line(a,y,b,color,3)}<rect x="${a-2}" y="${y-step/2}" width="${b-a+4}" height="${step}" fill="transparent"/>`
   if(live)svg+=`<circle cx="${b}" cy="${y}" r="3" fill="#161616"/>`
   svg+='</g>'
  })
  box.innerHTML=`<svg width="100%" height="${height}" aria-label="Evaluation durations in UTC">${svg}</svg>`
  const marks=[...box.querySelectorAll('g')]
  marks.forEach((g,i)=>{
   g.dataset.id=rows[i].id
   g.setAttribute('role','button')
   g.setAttribute('aria-controls','run-detail')
   g.onclick=()=>{
    requested=null
    const open=selected!==rows[i].id
    selected=open?rows[i].id:null
    showSelection()
    if(open)detail.scrollIntoView({block:'nearest',behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'})
   }
   g.setAttribute('aria-label',message(rows[i]))
   g.onpointerenter=g.onfocus=()=>{info.textContent=message(rows[i])}
   g.onpointerleave=g.onblur=()=>{info.textContent=overview}
   g.onkeydown=e=>{
    if(e.key==='Enter'||e.key===' '){e.preventDefault();g.onclick();return}
    if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return
    e.preventDefault()
    const next=marks[i+(['ArrowRight','ArrowDown'].includes(e.key)?1:-1)]
    if(next){g.tabIndex=-1;next.tabIndex=0;next.focus()}
   }
  })
  function showSelection(){
   const index=rows.findIndex(r=>r.id===selected)
   marks.forEach((g,i)=>g.setAttribute('aria-pressed',String(i===index)))
   detail.hidden=index<0
   if(index>=0)renderRun(rows[index],stale)
  }
  const linked=requested&&rows.find(row=>row.seat===requested)
  if(linked){
   selected=linked.id
   requested=null
  }
  showSelection()
  if(linked)detail.scrollIntoView({block:'center',behavior:'instant'})
 }
 function closeRun(){
  const current=box.querySelector('[aria-pressed=true]')
  current?.setAttribute('aria-pressed','false')
  detail.hidden=true
  selected=null
  current?.focus()
 }
 $('#run-close').onclick=closeRun
 $('#evidence').addEventListener('keydown',e=>{
  if(e.key==='Escape'&&!detail.hidden)closeRun()
 })
 controls.forEach(b=>b.onclick=()=>{
  requested=null
  hours=+b.dataset.hours
  draw()
  if(detail.hidden)selected=null
 })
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
  const active=feed.in_flight.filter(r=>r.started_at).map(r=>[r.uid,r.started_at,feed.generated_at,'running',r.seat,r])
  const finished=full?feed.evals.filter(r=>r.status!=='infra'&&r.finished_at&&r.started_at)
   .map(r=>[r.uid,r.started_at,r.finished_at,r.status,r.seat,r]):null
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
