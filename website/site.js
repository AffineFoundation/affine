(()=>{
const q=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)]
const mobile=matchMedia('(max-width:1023px),(max-height:630px)'),reduce=matchMedia('(prefers-reduced-motion: reduce)')
// The three recordings share one clock. Keep the typography in the page.
const film=q('#demos video')
const scenes=[
 [0,'Calculator','42','Didn’t open','No result'],
 [147,'Tetris','Playable','Didn’t open','Playable'],
 [281,'Snake','Playable','Didn’t open','Frozen'],
 [416,'Gameplay','Playable','No ground','No files']
]
let scene=0,visible=false
function updateDemo(){
 const next=scenes.findLastIndex(([frame])=>frame<=Math.round(film.currentTime*30))
 if(next===scene)return
 scene=next
 const game=scene===3
 const title=q('#demos h3')
 title.firstChild.nodeValue=game?'Build a platformer ':'Build an operating system '
 title.querySelector('span').textContent=game?'in 45 mins':'in 30 mins'
 q('#demos .label').textContent=scenes[scene][1]
 all('#demos .results span').forEach((el,i)=>el.textContent=scenes[scene][i+2])
}
film.addEventListener('timeupdate',updateDemo)
function animateDemo(){
 if(visible&&!reduce.matches){
  film.muted=true
  film.play().catch(()=>{}) // The static comparison remains visible if autoplay is blocked.
 }else film.pause()
}
new IntersectionObserver(([entry])=>{
 visible=entry.isIntersecting
 animateDemo()
}).observe(film)
reduce.addEventListener('change',animateDemo)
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
