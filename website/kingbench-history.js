(()=>{
 const latest=crowns=>crowns[crowns.length-1]
 let previousVersion,selectedCrown,busy=false
 function validTest(test){
  return Array.isArray(test)&&typeof test[0]==='string'&&Number.isFinite(test[1])&&Math.abs(test[1])<=100
 }
 function valid(history){
  return history&&history.schema==='affine-kingbench-history-1'&&typeof history.baseline==='string'&&Array.isArray(history.crowns)&&history.crowns.length>0&&history.crowns.every(crown=>crown&&typeof crown.label==='string'&&Number.isInteger(crown.uid)&&typeof crown.crowned_at==='string'&&Number.isFinite(Date.parse(crown.crowned_at))&&Array.isArray(crown.tests)&&crown.tests.length>0&&crown.tests.every(validTest)&&(crown.not_run===undefined||Array.isArray(crown.not_run)&&crown.not_run.every(test=>Array.isArray(test)&&typeof test[0]==='string')))
 }
 function crownUTC(value){
  const date=new Date(value)
  if(!Number.isFinite(date.getTime()))return 'crowning time unavailable'
  return 'crowned '+new Intl.DateTimeFormat('en-GB',{day:'numeric',month:'short',year:'numeric',hour:'2-digit',minute:'2-digit',hour12:false,timeZone:'UTC'}).format(date).replace(',','')+' UTC'
 }
 function initialize(history,render){
  const crowns=history.crowns.slice().sort((a,b)=>Date.parse(a.crowned_at)-Date.parse(b.crowned_at))
  let selected=crowns.findIndex(c=>c.crowned_at===selectedCrown)
  if(selected<0)selected=crowns.length-1
  const controls=document.createElement('div')
  controls.id='crown-history'
  const navigation=document.createElement('div')
  navigation.className='crown-navigation'
  const previous=document.createElement('button')
  previous.type='button'
  previous.className='crown-step'
  previous.setAttribute('aria-label','Previous crown')
  previous.textContent='← Prev'
  const timeline=document.createElement('div')
  timeline.className='crown-timeline'
  const range=document.createElement('input')
  range.type='range'
  range.min='0'
  range.max=String(crowns.length-1)
  range.step='1'
  range.setAttribute('aria-label','Crown history')
  const ticks=document.createElement('div')
  ticks.className='crown-ticks'
  ticks.setAttribute('aria-hidden','true')
  crowns.forEach((crown,i)=>{
   if(crowns.length>5&&i!==0&&i!==crowns.length-1)return
   const tick=document.createElement('span')
   tick.className='crown-tick'
   tick.dataset.index=i
   tick.style.left=(100*i/Math.max(1,crowns.length-1))+'%'
   tick.textContent=crown.label
   ticks.append(tick)
  })
  const next=document.createElement('button')
  next.type='button'
  next.className='crown-step'
  next.setAttribute('aria-label','Next crown')
  next.textContent='Next →'
  const summary=document.createElement('p')
  summary.className='crown-summary'
  summary.setAttribute('aria-live','polite')
  const notRun=document.createElement('p')
  notRun.className='crown-not-run'
  const compare=document.querySelector('#compare')
  const option=[...compare.options].find(option=>option.value==='tests')
  if(option)option.textContent=history.baseline
  const intro=document.querySelector('#model-summary')
  const updateIntro=()=>{
   if(!intro)return
   const crown=latest(crowns)
   const wins=crown.tests.filter(test=>test[1]>0).length
   const highlight=crown.tests.find(test=>test[1]>0)
   intro.textContent=`Miners around the world are training Affine-I-9B together. Our 9-billion-parameter model already outperforms ${history.baseline} on ${wins} of ${crown.tests.length} benchmarks`
   if(highlight){
    const link=document.createElement('a')
    link.className='report-link'
    link.href='#comparison'
    link.textContent=`${wins} of ${crown.tests.length} benchmarks`
    intro.textContent=`Miners around the world are training Affine-I-9B together. Our 9-billion-parameter model already outperforms ${history.baseline} on `
    intro.append(link,document.createTextNode(`, including a ${highlight[1].toFixed(1)}-point lead on ${highlight[0]}.`))
   }else intro.append(document.createTextNode('.'))
  }
  const select=index=>{
   selected=Math.max(0,Math.min(crowns.length-1,index))
   const crown=crowns[selected]
   selectedCrown=selected===crowns.length-1?null:crown.crowned_at
   const wins=crown.tests.filter(test=>test[1]>0).length
   const measured=Number.isInteger(crown.measured)&&crown.measured>=0?crown.measured:crown.tests.length
   range.value=String(selected)
   range.setAttribute('aria-valuetext',`Crown ${crown.label}, UID ${crown.uid}, ${crownUTC(crown.crowned_at)}`)
   previous.disabled=selected===0
   next.disabled=selected===crowns.length-1
   ticks.querySelectorAll('.crown-tick').forEach(tick=>tick.setAttribute('data-active',String(+tick.dataset.index===selected)))
   summary.textContent=`Crown ${crown.label} · UID ${crown.uid} · ${crownUTC(crown.crowned_at)} · leads on ${wins} of ${measured} measured benchmarks`
   notRun.textContent=crown.not_run&&crown.not_run.length?'Unmeasured · '+crown.not_run.map(test=>test[0]).join(', '):''
   notRun.hidden=!notRun.textContent
   render({crowns,selected,tests:crown.tests,measured,previous:selected>0?crowns[selected-1].tests:[]})
  }
  previous.addEventListener('click',()=>select(selected-1))
  next.addEventListener('click',()=>select(selected+1))
  range.addEventListener('input',()=>select(Number(range.value)))
  range.addEventListener('keydown',event=>{
   let target
   if(event.key==='ArrowLeft'||event.key==='ArrowDown')target=selected-1
   if(event.key==='ArrowRight'||event.key==='ArrowUp')target=selected+1
   if(event.key==='Home')target=0
   if(event.key==='End')target=crowns.length-1
   if(target!==undefined){event.preventDefault();select(target)}
  })
  navigation.hidden=crowns.length===1
  timeline.append(range,ticks)
  navigation.append(previous,timeline,next)
  controls.append(navigation,summary,notRun)
  document.querySelector('#crown-history')?.remove()
  document.querySelector('#tests').append(controls)
  updateIntro()
  select(selected)
 }
 async function refresh(){
  if(busy||document.hidden||location.protocol==='file:')return
  busy=true
  try{
   const response=await fetch('/public/kingbench-history.json',{cache:'no-cache',signal:AbortSignal.timeout(12000)})
   if(!response.ok)return
   const history=await response.json()
   if(!valid(history))return
   const version=JSON.stringify([history.baseline,history.crowns])
   if(version===previousVersion)return
   initialize(history,window.affineRenderBenchmarks)
   previousVersion=version
  }catch{} // Leave the last valid comparison in place if the feed is offline.
  finally{busy=false}
 }
 if(typeof window.affineRenderBenchmarks==='function')refresh()
 else addEventListener('benchmarksready',refresh,{once:true})
 setInterval(refresh,60000)
 document.addEventListener('visibilitychange',refresh)
})()
