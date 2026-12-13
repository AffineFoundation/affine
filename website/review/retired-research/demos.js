(()=>{
const scores=[[0, "Nov 14", 48.11], [5, "Nov 14", 47.33], [10, "Nov 14", 70.22], [58, "Nov 18", 76.44], [100, "Nov 22", 78.32], [133, "Nov 25", 77.04], [134, "Nov 25", 77.73], [135, "Nov 25", 75.19], [138, "Nov 26", 76.93], [139, "Nov 26", 76.64], [141, "Nov 26", 76.95], [142, "Nov 26", 77.7], [144, "Nov 26", 75.73], [145, "Nov 26", 76.1], [147, "Nov 26", 75.39], [149, "Nov 27", 75.75], [151, "Nov 27", 74.47], [152, "Nov 27", 74.63], [153, "Nov 27", 75.16], [158, "Nov 27", 74.81], [160, "Nov 27", 74.15], [168, "Nov 28", 75.09], [171, "Nov 28", 75.94], [172, "Nov 28", 74.79], [173, "Nov 28", 75.66], [175, "Nov 28", 77.1], [190, "Nov 29", 77.96], [191, "Nov 29", 76.35], [192, "Nov 30", 77.88], [197, "Nov 30", 79.48], [209, "Dec 1", 79.7], [228, "Dec 2", 78.26], [237, "Dec 3", 78.03], [259, "Dec 5", 79.84], [277, "Dec 7", 79.42], [281, "Dec 8", 80.16]]
const q=id=>document.getElementById(id)
const plot=q('trajectory')
const x=i=>6+i*548/35, y=v=>182-(v-45)*4.65
const pts=scores.map(([,date,v],i)=>x(i)+','+y(v))
plot.innerHTML=[50,60,70,80].map(v=>'<path stroke="#ddd" d="M6 '+y(v)+'H554"/>').join('')+
 '<polyline stroke="#bdbdbd" points="'+pts.join(' ')+'"/><polyline stroke="#171717" stroke-width="1.6"/>'+
 scores.map(([,date,v],i)=>'<circle cx="'+x(i)+'" cy="'+y(v)+'" r="2.2"/>').join('')+
 '<circle r="5" fill="#171717"/>'
function chart(i){
 const [round,date,value]=scores[i]
 const gain=value-scores[0][2]
 q('round').textContent=i?'Round '+round:'Genesis'
 q('date').textContent=date+', 2026'
 q('score').textContent=value.toFixed(2)+'%'
 q('change').textContent=i?(gain>0?'+':'')+gain.toFixed(2)+' pts vs. Genesis':'Starting score'
 plot.querySelector('polyline+polyline').setAttribute('points',pts.slice(0,i+1).join(' '))
 plot.lastChild.setAttribute('cx',x(i))
 plot.lastChild.setAttribute('cy',y(value))
 q('checkpoint').setAttribute('aria-valuetext',q('round').textContent+' · '+q('score').textContent)
}
function race(step){
 const passed=step>=26
 q('base-count').textContent=step
 q('new-count').textContent=Math.min(step,26)
 q('base-state').textContent=step===250?'Step limit':'In progress'
 q('new-state').textContent=passed?'Tests passed':'In progress'
 q('fix').style.visibility=passed?'visible':'hidden'
 document.querySelectorAll('.meter b').forEach((el,i)=>el.style.width=100*(i?Math.min(step,26):step)/250+'%')
 q('steps').setAttribute('aria-valuetext',step+' of 250 steps')
 const note=step===250?'Genesis reached the limit. Round 289 passed in 26 steps.':passed?'Round 289 cleared the cache after removing the lookup.':'Both models are working on the same issue.'
 if(q('summary').textContent!==note)q('summary').textContent=note
}
function player(input,control,render,duration,label,initial=null,holdMs=0){
 const slider=q(input),btn=q(control),max=+slider.max
 let first=initial!==null
 let frame
 function stop(){
  cancelAnimationFrame(frame)
  frame=0
  btn.textContent=+slider.value===max?label:'Play'
 }
 function show(n){slider.value=n;render(n)}
 slider.oninput=()=>{first=false;stop();show(+slider.value)}
 btn.onclick=()=>{
  if(frame)return stop()
  const start=first||+slider.value===max?0:+slider.value
  first=false
  const t=performance.now()
  btn.textContent='Pause'
  // Let the peak caption remain readable when playback crosses it.
  const holdAt=holdMs && start<initial ? (initial-start)*duration/max : Infinity
  function tick(now){
   const elapsed=Math.max(0,now-t)
   const travel=elapsed-Math.min(holdMs,Math.max(0,elapsed-holdAt))
   const n=Math.min(max,start+Math.floor(travel*max/duration))
   if(n!==+slider.value)show(n)
   if(n===max)return stop()
   frame=requestAnimationFrame(tick)
  }
  tick(t)
 }
 document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()})
 new IntersectionObserver(([entry])=>{
  if(frame&&!entry.isIntersecting)stop()
 }).observe(slider.closest('.lab'))
 show(initial??max)
 return n=>{first=false;show(n);stop()}
}
player('checkpoint','play',chart,10500,'Replay training')
const seek=player('steps','replay-case',race,8500,'Replay race')
q('jump').onclick=()=>seek(26)
const stages=[
 ['File','140 prompts','The miner grouped 972 sampled answers by prompt and assigned rewards. The validator used this file to train a candidate update.'],
 ['Tests','+1.29 pts','The validator retrained the file for four draws. Its leads over the shared model were +2.03, +0.41, +0.65 and +2.06 points. The pooled estimate was +1.29 points.'],
 ['Merge','1.31 > 1.16','The combined evidence score cleared the required threshold. Only the adapter trained on the fourth draw joined the shared model.'],
 ['Reward','1 paid winner','By December 9, the round 281 winner was the only entry left in the paid set. This record establishes reward weight. It does not specify a token amount.']
]
let current=0
function select(i){
 current=i
 Array.from(q('stages').children).forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)))
 q('progress').textContent=(i+1)+' / 4'
 q('result').textContent=stages[i][1]
 q('detail').textContent=stages[i][2]
 q('advance').textContent=i===3?'Start over':'Next stage →'
}
stages.forEach(([name],i)=>{
 const b=document.createElement('button')
 b.textContent=name
 b.onclick=()=>select(i)
 q('stages').append(b)
})
q('advance').onclick=()=>select((current+1)%4)
select(0)
const recipes=[[190, 284, 568, 0.00025, 1, 1, true], [191, 34, 68, 0.00015, 1, 4, false], [192, 80, 160, 0.00015, 1, 1, true], [197, 238, 476, 0.00025, 1, 1, true], [209, 60, 120, 0.00014, 2, 4, true], [228, 252, 596, 0.00015, 1, 1, true], [237, 40, 80, 0.0001, 2, 4, true], [259, 37, 74, 0.0001, 2, 4, true], [277, 153, 1067, 0.0001, 2, 1, true], [281, 140, 972, 0.0001, 2, 1, true]]
const picks=[q('recipe-a'),q('recipe-b')]
const files=[q('file-a'),q('file-b')]
let selected=[1,8]
function compare(){
 const pair=selected.map(i=>recipes[i])
 pair.forEach(([n],i)=>{
  picks[i].selectedIndex=selected[i]
  files[i].href='https://affine.io/public/rounds/r'+String(n).padStart(6,'0')+'/batch.json'
  files[i].textContent='File '+n+' ↗'
 })
 const stats=q('recipe-stats')
 stats.replaceChildren()
 const metrics=['Prompts','Sampled answers','Learning rate','Minibatches per pass','Training passes','Extra attention projection']
 metrics.forEach((title,j)=>{
  const row=document.createElement('div'), name=document.createElement('h3'), cells=document.createElement('div')
  name.textContent=title
  cells.className='recipe-values'
  for(const r of pair){
   const cell=document.createElement('span'),value=r[j+1]
   cell.textContent=j===5?(value?'Yes':'No'):j===2?Math.round(value*100000)+'×':value.toLocaleString('en-US')
   const prefix=document.createElement('span')
   prefix.className='round-prefix'
   prefix.textContent='Round '+r[0]+', '
   cell.prepend(prefix)
   if(j<3){
    const bar=document.createElement('b')
    bar.style.setProperty('--portion',100*value/Math.max(...recipes.map(r=>r[j+1]))+'%')
    cell.append(bar)
   }
   cells.append(cell)
  }
  row.append(name,cells);stats.append(row)
 })
 const [lo,hi]=pair.slice().sort((a,b)=>a[2]-b[2])
 q('contrast').textContent='Round '+hi[0]+' used '+(hi[2]/lo[2]).toFixed(1)+'× as many sampled answers as round '+lo[0]+'.'
}
picks.forEach((el,i)=>{
 recipes.forEach(([n])=>el.add(new Option('Round '+n,String(n))))
 el.onchange=()=>{
  const next=el.selectedIndex
  if(selected[1-i]===next)selected[1-i]=selected[i]
  selected[i]=next
  compare()
 }
})
compare()
const hill=q('landscape')
hill.innerHTML=Array.from({length:25},(_,i)=>{
 const t=i/24
 return '<path stroke-opacity="'+(i===24?1:.15)+'" d="M7 195 Q250 '+(195-360*t)+' 493 195"/>'
}).join('')+'<path stroke-dasharray="3 4" id="drop"/><circle id="pin" r="6" fill="#171717"/>'
function curriculum(n){
 const p=n/100,x=7+486*p,y=195-720*p*(1-p)
 q('pin').setAttribute('cx',x)
 q('pin').setAttribute('cy',y)
 q('drop').setAttribute('d','M'+x+' '+y+'V195')
 q('solve-rate').textContent=n+'%'
 q('ability').setAttribute('aria-valuetext',n+' percent solve rate')
 const caption=n===50?'At 50%, this problem gives the strongest signal. A change in ability is easiest to detect here.':n<50?'A problem the model rarely solves tells us less about small improvements. Its priority rises as the solve rate approaches 50%.':'Once the model solves a problem reliably, its priority falls. A new problem can take its place after a quality check.'
 if(q('pool-state').textContent!==caption)q('pool-state').textContent=caption
}
const setRate=player('ability','pool-play',curriculum,10000,'Replay',50,3000)
q('peak').onclick=()=>setRate(50)
})()

document.getElementById('anchor-toggle').onclick=function(){
 const panel=document.getElementById('anchor-record')
 panel.hidden=!panel.hidden
 this.setAttribute('aria-expanded',String(!panel.hidden))
 this.textContent=panel.hidden?'See the December 9 record':'Hide the December 9 record'
}

;(()=>{
 const picker=document.querySelector('#study-picker')
 const [prev,next]=document.querySelectorAll('.study-nav a')
 const sections=Array.from(picker.options,o=>document.getElementById(o.value))
 function link(a,section){
  if(section)a.href='#'+section.id
  else a.removeAttribute('href')
  a.setAttribute('aria-disabled',String(!section))
 }
 let active=-1,pending=false
 function sync(){
  pending=false
  const index=sections.findLastIndex(s=>s.getBoundingClientRect().top<=150)
  const current=scrollY+innerHeight>=document.documentElement.scrollHeight-2?sections.length-1:Math.max(index,0)
  if(current===active)return
  active=current
  picker.selectedIndex=current
  link(prev,sections[current-1])
  link(next,sections[current+1])
 }
 function schedule(){
  if(!pending){pending=true;requestAnimationFrame(sync)}
 }
 // Keep keyboard focus on the sticky controls for successive section jumps.
 for(const arrow of [prev,next])arrow.addEventListener('click',event=>{
  if(event.detail!==0||event.ctrlKey||event.metaKey||event.altKey||event.shiftKey||!arrow.hash)return
  const target=document.getElementById(arrow.hash.slice(1))
  event.preventDefault()
  if(location.hash!==arrow.hash)history.pushState(null,'',arrow.hash)
  target.scrollIntoView({behavior:'instant'})
  sync()
  const destination=arrow.hasAttribute('href')?arrow:picker
  destination.focus({preventScroll:true})
 })
 picker.onchange=()=>{
  const target=sections[picker.selectedIndex]
  if(location.hash==='#'+target.id)target.scrollIntoView()
  else location.hash=target.id
 }
 addEventListener('scroll',schedule,{passive:true})
 addEventListener('resize',schedule)
 addEventListener('pageshow',schedule)
 sync()
})()
