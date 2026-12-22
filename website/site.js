(()=>{
const q=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)]
const mobile=matchMedia('(max-width:1023px),(max-height:630px)'),reduce=matchMedia('(prefers-reduced-motion: reduce)')
const story=q('#network'),panels=all('article')
const chapterButtons=panels.map(p=>p.querySelector('h3 button'))
const pictures=panels.map((section,i)=>{
 const canvas=document.createElement('canvas')
 canvas.setAttribute('aria-hidden','true');canvas.dataset.art=i
 chapterButtons[i].onclick=()=>{
  if(mobile.matches)return
  const dest=story.offsetTop+i*(story.offsetHeight-innerHeight)/(panels.length-1)
  scrollTo({top:dest,behavior:reduce.matches?'instant':'smooth'})
 }
 return canvas
})
function layout(){
 panels.forEach((p,i)=>{
  const heading=p.querySelector('h3'),button=chapterButtons[i]
  // Only the pinned layout has collapsible chapters.
  if(mobile.matches){
   heading.replaceChildren(...button.childNodes)
  }else if(!heading.contains(button)){
   button.append(...heading.childNodes)
   heading.append(button)
  }
  ;(mobile.matches?p:q('.figures')).append(pictures[i])
 })
 sync()
}
let prev=-1,scheduled=false,activeIndex=-1
function sync(){
 scheduled=false
 const fraction=mobile.matches?0:Math.min(1,Math.max(0,-story.getBoundingClientRect().top/(story.offsetHeight-innerHeight)))
 const index=fraction*(panels.length-1)
 if(prev===index&&!mobile.matches&&pictures[0].parentNode===q('.figures')&&chapterButtons[0].getAttribute('aria-expanded')!==null)return
 prev=index
 panels.forEach((el,i)=>{
  const w=mobile.matches?1:Math.max(0,1-Math.abs(index-i))
  const active=mobile.matches||i===Math.round(index)
  el.style.setProperty('--weight',w)
  el.style.setProperty('--fraction',Math.min(1,w*2.7)+'fr')
  el.style.setProperty('--fade',Math.min(1,Math.max(0,(w-.42)/.21)))
  if(!mobile.matches&&activeIndex===Math.round(index))return
  if(!mobile.matches)chapterButtons[i].setAttribute('aria-expanded',String(active))
  el.querySelector('.reveal').inert=!active
  pictures[i].classList.toggle('selected',active)
 })
 activeIndex=mobile.matches?-1:Math.round(index)
}
function schedule(){if(!mobile.matches&&!scheduled){scheduled=true;requestAnimationFrame(sync)}}
addEventListener('scroll',schedule,{passive:true});addEventListener('resize',schedule)
mobile.onchange=()=>{prev=-1;layout()};layout()
const fmt=x=>x.toFixed(1),diff=x=>(x>0?'+':'')+fmt(x)
const strip=q('.ribbon')
const samples=strip.appendChild(document.createElement('div'))
new IntersectionObserver(entries=>{
 strip.classList.toggle('offscreen',!entries.at(-1).isIntersecting)
}).observe(strip)
// Interleave the complete comparison so losses don't cluster at the end.
const ahead=scores.tests.filter(([,v])=>v>=0),behind=scores.tests.filter(([,v])=>v<0)
const ribbon=new Array(scores.tests.length)
let loss=0,gain=0
for(let i=0;i<ribbon.length;i++){
 const target=Math.floor((i+1)*behind.length/ribbon.length+.25)
 ribbon[i]=target>loss?behind[loss++]:ahead[gain++]
}
for(let j=0;j<2;j++)for(const [name,value] of ribbon){
 const item=document.createElement('span')
 item.textContent=name
 const delta=document.createElement('em')
 delta.dataset.sign=Math.sign(value)
 delta.textContent=diff(value)+' pts'
 item.append(delta)
 samples.append(item)
}
const compare=q('#compare')
let crownView=null
function benchmarkValues(data,{crowns,selected}){
 const section=q('#benchmark-values'),table=section.querySelector('table')
 const reference=compare.selectedOptions[0].textContent
 const names=new Set(data.map(([name])=>name))
 const columns=[]
 let active
 table.replaceChildren()
 const head=table.createTHead().insertRow(),body=table.createTBody()
 function heading(row,label){
  const cell=document.createElement('th')
  cell.scope=row===head?'col':'row'
  cell.textContent=label
  row.append(cell)
  return cell
 }
 heading(head,'Benchmark')
 if(crowns){
  q('#values-heading').textContent='Benchmark values by crown'
  q('#values-note').textContent='Difference from '+reference+' in points. A dash means the benchmark was not measured.'
  for(let i=crowns.length-1;i>=0;i--){
   const crown=crowns[i],values=new Map(crown.tests)
   for(const [name] of [...crown.tests,...(crown.not_run||[])])names.add(name)
   columns.push(values)
   const cell=heading(head,crown.label+' · UID '+crown.uid)
   const date=document.createElement('small')
   date.textContent=new Date(crown.crowned_at).toLocaleDateString('en-GB',{day:'numeric',month:'short',year:'numeric',timeZone:'UTC'})
   cell.append(date)
   if(i===selected){
    cell.setAttribute('aria-current','true')
    active=cell
   }
  }
 }else{
  // The published comparison predates the crown feed. It has no crown ID.
  q('#values-heading').textContent='Benchmark values'
  q('#values-note').textContent='Scores and point differences are rounded separately.'+(compare.value==='tests'?' New crowns will appear here as results are published.':'')
  for(const label of [reference,'Affine-I-9B (Run 1)','Difference'])heading(head,label)
  columns.push(new Map(data))
 }
 for(const name of names){
  const row=body.insertRow()
  heading(row,name)
  if(!crowns){
   const scoresForTest=scores.absolute[name]
   row.insertCell().textContent=scoresForTest?.[compare.value==='tests'?0:1]??'—'
   row.insertCell().textContent=scoresForTest?.[2]??'—'
  }
  for(const column of columns){
   const value=column.get(name),cell=row.insertCell()
   cell.textContent=Number.isFinite(value)?diff(value):'—'
   if(value>0)cell.className='gain'
   if(active&&cell.cellIndex===active.cellIndex)cell.classList.add('current')
  }
 }
 section.hidden=false
 const viewport=table.parentElement
 if(active){
  const start=active.offsetLeft-head.cells[0].offsetWidth
  const end=active.offsetLeft+active.offsetWidth-viewport.clientWidth
  viewport.scrollLeft=Math.min(start,Math.max(end,viewport.scrollLeft))
 }else viewport.scrollLeft=0
}
function results(){
 const options=compare.value==='tests'&&crownView||{}
 const history=q('#crown-history')
 if(history)history.hidden=!options.crowns

 const data=options.tests||scores[compare.value]
 const wins=data.filter(r=>r[1]>0).length
 const measured=options.measured??data.length
 const values=[...data,...(options.previous||[])].map(row=>row[1])
 const high=Math.ceil(Math.max(30,...values)/10)*10
 const low=Math.floor(Math.min(compare.value==='start'?0:-30,...values)/10)*10
 const y=v=>100*(high-v)/(high-low)
 const chart=q('#results'),readout=q('#benchmark-value')
 q('#description strong').textContent=`Run 1: Affine-I-9B leads on ${wins} of ${measured} benchmarks`
 const ticks=[]
 for(let v=high;v>=low;v-=low===0?5:10){
  ticks.push(`<div class="benchmark-tick ${v===0?'zero':''}" style="top:${y(v)}%"><span>${v>0?'+':''}${v}</span></div>`)
 }
 chart.innerHTML=`<div class="benchmark-frame">${ticks.join('')}<div class="benchmark-columns"></div></div>`
 const columns=chart.querySelector('.benchmark-columns')
 readout.textContent=''
 const previous=new Map((options.previous||[]).map(([name,v])=>[name,v]))
 data.forEach(([name,v])=>{
  const item=document.createElement('div')
  item.tabIndex=0
  item.className='benchmark-item'
  const change=previous.has(name)?v-previous.get(name):null
  const value=name+'  '+diff(v)+' pts'+(change===null?'':` (${diff(change)} vs previous crown)`)
  item.setAttribute('role','img')
  item.setAttribute('aria-label',value)
  item.style.setProperty('--tip',y(v)+'%')
  item.style.setProperty('--base',y(0)+'%')
  item.style.color=v>0?'#186747':'#666'
  const label=document.createElement('span')
  label.textContent=name
  item.append(label)
  if(change!==null&&Math.abs(change)>=0.05){
   const marker=document.createElement('small')
   marker.className='benchmark-change'
   marker.textContent=(change>0?'▲ ':'▼ ')+diff(change)
   item.append(marker)
  }
  if(previous.has(name)){
   const ghost=document.createElement('i')
   ghost.className='benchmark-previous'
   ghost.style.setProperty('--previous',y(previous.get(name))+'%')
   ghost.setAttribute('aria-hidden','true')
   item.append(ghost)
  }
  item.onpointerenter=item.onfocus=item.onclick=()=>{readout.textContent=value}
  item.onpointerleave=item.onblur=()=>{if(document.activeElement!==item)readout.textContent=''}
  columns.append(item)
 })
 chart.scrollLeft=0
 benchmarkValues(data,options)
 if(!reduce.matches){
  chart.animate([{opacity:.65},{opacity:1}],{duration:180,easing:'ease-out'})
 }
}
window.affineRenderBenchmarks=options=>{
 crownView=options
 results()
}
window.dispatchEvent(new Event('benchmarksready'))
compare.onchange=()=>{
 window.dispatchEvent(new Event('comparisonchange'))
 history.replaceState(null,'',compare.value==='start'?'#starting-model':'#comparison')
 window.dispatchEvent(new Event('sectionchange'))
 results()
}
function restore(){
 compare.value=location.hash==='#starting-model'?'start':'tests'
 results()
}
addEventListener('hashchange',restore)
restore()
})()
