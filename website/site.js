(()=>{
const q=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)]
const demos=q('#demos'),film=demos.querySelector('video')
q('#watch-demos').onclick=()=>{
 demos.showModal()
 if(film.ended)film.currentTime=0
 film.play().catch(()=>{}) // Native controls remain available if playback is blocked.
}
demos.onclose=()=>film.pause()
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
q('#current').textContent=fmt(scores.k);q('#baseline').textContent=fmt(scores.r);q('#initial').textContent=fmt(scores.g)
const plot=q('#plot')
function graph(){
 const W=plot.clientWidth,H=plot.clientHeight
 if(!W)return
 const prior=plot.querySelector('input')
 const selected=prior&&prior.value!==prior.max?Math.min(+prior.value,scores.x1):scores.x1
 const focused=prior&&document.activeElement===prior
 const x=v=>34+v/scores.x1*(W-50),y=v=>12+(85-v)/45*(H-50)
 let html=''
 for(let n=40;n<85;n+=10){
  html+='<text x="0" y="'+(y(n)+4)+'">'+n+'</text><path stroke="#ddd" d="M34 '+y(n)+'H'+(W-16)+'"/>'
 }
 for(const n of [0,100,200,scores.x1]){
  html+='<text text-anchor="middle" x="'+x(n)+'" y="'+(H-10)+'">'+n+'</text>'
 }
 let d='M'+x(0)+' '+y(scores.g)
 for(const [id,value] of scores.s)d+='H'+x(id)+'V'+y(value)
 d+='H'+x(scores.x1)
 plot.innerHTML='<svg aria-hidden="true" viewBox="0 0 '+W+' '+H+'">'+html+
 '<path d="M34 '+y(scores.r)+'H'+(W-16)+'" stroke="#858585" stroke-dasharray="4 4"/>'+
 '<path d="'+d+'" stroke="#171717" stroke-width="1.7"/>'+
 '<g transform="translate('+x(scores.x1)+' '+y(scores.s.at(-1)[1])+')"><circle class="beacon" r="4" fill="#171717"/><circle r="4" fill="#171717"/></g><g id="marker"><path stroke="#aaa" d="M0 0V'+(H-38)+'"/><circle r="4" fill="#171717"/></g></svg>'+
 '<input aria-label="Model score by round" type="range" min="0" max="'+scores.x1+'" value="'+scores.x1+'">'
 const selector=plot.querySelector('input')
 function inspect(round){
  const point=scores.s.findLast(p=>p[0]<=round)
  const label='Round '+round+' · '+(point[0]===round?'Affine ':'')+fmt(point[1])+(point[0]===round?'':' from round '+point[0])
  q('#readout').textContent=label
  selector.setAttribute('aria-valuetext',label)
  q('#marker').setAttribute('transform','translate('+x(round)+' 0)')
  q('#marker').style.opacity=round===scores.x1?'0':'1'
  q('#marker circle').setAttribute('cy',y(point[1]))
 }
 selector.oninput=()=>inspect(+selector.value)
 selector.onpointermove=e=>{
  if(e.pointerType==='mouse'&&!e.buttons){selector.value=Math.round((e.offsetX-8)/(W-50)*scores.x1);inspect(+selector.value)}
 }
 selector.value=selected
 inspect(selected)
 if(focused)selector.focus({preventScroll:true})
}
new ResizeObserver(graph).observe(plot)
function trainingText(){
 const last=scores.s.at(-1)
 q('#current').textContent=fmt(last[1])
 q('#baseline').textContent=fmt(scores.r)
 q('#initial').textContent=fmt(scores.g)
}
trainingText()
let checked='',loading=false
async function refreshTraining(){
 if(document.hidden||loading||location.protocol==='file:')return
 loading=true
 try{
  const response=await fetch('/training',{cache:'no-store',signal:AbortSignal.timeout(16000)})
  if(!response.ok)throw Error()
  const data=await response.json()
  if(!data.s?.length||data.x1<scores.x1)throw Error()
  const changed=data.x1!==scores.x1||JSON.stringify(data.s)!==JSON.stringify(scores.s)
  Object.assign(scores,data)
  if(changed){trainingText();graph()}
  checked=new Date().toISOString().slice(11,16)+' UTC'
  plot.classList.add('connected')
  plot.title='Checked '+checked
 }catch{
  plot.classList.remove('connected')
  plot.title=checked?'Offline · last checked '+checked:'Snapshot · 12 Dec 2026'
 }finally{loading=false}
}
refreshTraining()
setInterval(refreshTraining,60000)
document.addEventListener('visibilitychange',refreshTraining)
const compare=q('#compare')
function results(){
 const data=scores[compare.value]
 const wins=data.filter(r=>r[1]>0).length
 const high=30,low=compare.value==='start'?0:-30
 const y=v=>100*(high-v)/(high-low)
 const chart=q('#results'),readout=q('#benchmark-value')
 q('#description strong').textContent=`Affine-I-9B leads on ${wins} of ${data.length} benchmarks`
 const ticks=[]
 for(let v=high;v>=low;v-=low===0?5:10){
  ticks.push(`<div class="benchmark-tick ${v===0?'zero':''}" style="top:${y(v)}%"><span>${v>0?'+':''}${v}</span></div>`)
 }
 chart.innerHTML=`<div class="benchmark-frame">${ticks.join('')}<div class="benchmark-columns"></div></div>`
 const columns=chart.querySelector('.benchmark-columns')
 readout.textContent=''
 data.forEach(([name,v])=>{
  const item=document.createElement('div')
  item.tabIndex=0
  item.className='benchmark-item'
  const value=name+'  '+diff(v)+' pts'
  item.setAttribute('role','img')
  item.setAttribute('aria-label',value)
  item.style.setProperty('--tip',y(v)+'%')
  item.style.setProperty('--base',y(0)+'%')
  item.style.color=v>0?'#186747':'#666'
  const label=document.createElement('span')
  label.textContent=name
  item.append(label)
  item.onpointerenter=item.onfocus=item.onclick=()=>{readout.textContent=value}
  item.onpointerleave=item.onblur=()=>{if(document.activeElement!==item)readout.textContent=''}
  columns.append(item)
 })
 chart.scrollLeft=0
}
compare.onchange=()=>{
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
