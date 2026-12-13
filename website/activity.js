(()=>{
 const $=s=>document.querySelector(s)
 const box=$('#durations'),detail=$('#duration-detail')
 const controls=[...document.querySelectorAll('[data-hours]')]
 const utc=t=>new Date(t).toISOString().slice(11,16)
 const day=t=>new Date(t).toISOString().slice(5,10)
 let data=activitySnapshot,hours=6,busy=false
 function draw(){
  const now=Date.parse(data.asof),start=now-hours*3600000
  const w=box.clientWidth
  if(!w)return
  const left=w<540?8:100,right=w-10
  const x=t=>left+(Math.max(start,Math.min(now,t))-start)/(now-start)*(right-left)
  const rows=data.rows.map(([uid,a,b,status])=>({uid,a:Date.parse(a),b:Date.parse(b),status}))
   .filter(r=>r.b>=start&&r.a<=now&&r.a<=r.b).sort((r,s)=>r.a-s.a)
  const running=rows.filter(r=>r.status==='running').length
  $('#activity-count').textContent=running+' running · '+(rows.length-running)+' finished'
  controls.forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.hours===hours)))
  const label=(x,y,t,align='start')=>`<text x="${x}" y="${y}" text-anchor="${align}">${t}</text>`
  const line=(x,y,to,c,width)=>`<path d="M${x} ${y}H${to}" stroke="${c}" stroke-width="${width}" stroke-linecap="round"/>`
  const slots=[]
  for(const r of rows){
   let lane=slots.findIndex(end=>end+6<x(r.a))
   if(lane===-1)lane=slots.length
   slots[lane]=x(r.b)
   r.lane=lane
  }
  const step=Math.min(27,Math.max(5,262/(slots.length||1)))
  const height=115+Math.max(5,slots.length)*step
  let svg='',ticks=w<540?3:6
  for(let i=0;i<=ticks;i++){
   const t=start+i*(now-start)/ticks,p=x(t)
   svg+=`<path d="M${p} 52V${height-35}" stroke="#ddd"/>`+label(p,height-9,(hours===72?day(t)+' ':'')+utc(t),i===0?'start':i===ticks?'end':'middle')
  }
  svg+=label(left,15,'King')+label(right,15,'UTC','end')
  if(w>=540)svg+=label(0,92,'Evaluations')
  const kings=data.kings
  for(let i=0;i<kings.length;i++){
   const [t,id]=kings[i],from=x(t*1000),to=x(kings[i+1]?.[0]*1000||now)
   if(to<=from)continue
   svg+=line(from,52,to,'#333',1.4)+`<circle cx="${from}" cy="52" r="3" fill="#252525"/>`
   if(to-from>55)svg+=label((from+to)/2,41,'UID '+Number(id),'middle')
   if(from>left)svg+=`<path d="M${from} 54V${height-35}" stroke="#999" stroke-dasharray="3 5"/>`
  }
  const message=r=>{
   const minutes=Math.round((r.b-r.a)/60000)
   return 'UID '+Number(r.uid)+' · '+day(r.a)+' '+utc(r.a)+' UTC · '+Math.floor(minutes/60)+'h '+minutes%60+'m · '+r.status.replaceAll('_',' ')
  }
  rows.forEach((r,i)=>{
   const y=88+step*r.lane,live=r.status==='running',color=live?'#161616':r.status==='win'?'#19734a':'#b3b3b3'
   const a=x(r.a),b=x(r.b)
   svg+=`<g data-i="${i}" tabindex="${i===rows.length-1?0:-1}" role="img">${line(a,y,b,color,3)}${line(a,y,b,'transparent',Math.min(16,step))}`
   if(live)svg+=`<circle cx="${b}" cy="${y}" r="3" fill="#161616"/>`
   svg+='</g>'
  })
  box.innerHTML=`<svg width="100%" height="${height}" aria-label="Evaluation durations in UTC">${svg}</svg>`
  const marks=[...box.querySelectorAll('g')]
  function inspect(i){
   box.querySelector('.chosen')?.classList.remove('chosen')
   marks[i].classList.add('chosen')
   detail.textContent=message(rows[i])
  }
  marks.forEach((g,i)=>{
   g.setAttribute('aria-label',message(rows[i]))
   g.onpointerenter=g.onclick=g.onfocus=()=>inspect(i)
   g.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return
    e.preventDefault()
    const next=marks[i+(['ArrowRight','ArrowDown'].includes(e.key)?1:-1)]
    if(next){g.tabIndex=-1;next.tabIndex=0;next.focus()}
   }
  })
  if(rows.length)inspect(rows.length-1)
  else detail.textContent='No evaluations in this window.'
 }
 controls.forEach(b=>b.onclick=()=>{hours=+b.dataset.hours;draw()})
 let width=0
 new ResizeObserver(()=>{if(width!==box.clientWidth){width=box.clientWidth;draw()}}).observe(box)
 async function refresh(){
  if(busy||document.hidden||location.protocol==='file:'||box.contains(document.activeElement))return
  busy=true
  try{
   const response=await fetch('/activity',{cache:'no-store',signal:AbortSignal.timeout(25000)})
   if(!response.ok)throw Error()
   const next=await response.json()
   if(!next.rows||!next.kings||!Date.parse(next.asof))throw Error()
   data=next
  }catch{/* Keep the last available data if the feed fails. */}
  finally{busy=false}
  if(!box.contains(document.activeElement))draw()
 }
 draw();refresh()
 setInterval(refresh,60000)
 document.addEventListener('visibilitychange',refresh)
})()
