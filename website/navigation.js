const dashboardPages={status:'Status',evals:'Evaluations',rollouts:'Rollouts',kings:'Kings',benchmarks:'Benchmarks',market:'Market',miner:'Miners',rules:'Rules',fees:'Fees',pool:'Pool',v1:'V1 archive'};
(()=>{
const q=s=>document.querySelector(s)
const menu=q('#links details'),header=q('header'),toggle=q('.toggle')
for(const [key,label] of Object.entries(dashboardPages)){
 const link=document.createElement('a')
 link.href='dashboard.html#'+key
 link.textContent=label
 q('#dashboard-links').append(link)
}
function expand(open){
 header.classList.toggle('open',open)
 toggle.setAttribute('aria-expanded',String(open))
 if(!open)menu.open=false
}
const compact=matchMedia('(max-width:767px)'),nav=q('#links')
function positionMenu(){
 const wasInside=nav.contains(document.activeElement)
 expand(false)
 if(compact.matches){
  toggle.after(nav)
  if(wasInside)toggle.focus()
 }else header.querySelector('.action').before(nav)
}
compact.addEventListener('change',positionMenu)
positionMenu()
header.addEventListener('focusout',e=>{
 if(!e.relatedTarget)return
 if(!header.contains(e.relatedTarget))expand(false)
 else if(!menu.contains(e.relatedTarget))menu.open=false
})
toggle.onclick=()=>expand(!header.classList.contains('open'))
document.addEventListener('click',e=>{
 if(!menu.contains(e.target))menu.open=false
 if(!header.contains(e.target)||e.target.closest('a'))expand(false)
})
document.addEventListener('keydown',e=>{
 if(e.key==='Escape'){
  if(menu.open){
   menu.open=false
   menu.querySelector('summary').focus()
  }else if(header.classList.contains('open')){
   expand(false)
   toggle.focus()
  }
 }
})
// Page links and homepage anchors keep the same positions across routes.
document.addEventListener('DOMContentLoaded',()=>{
 const all=s=>[...document.querySelectorAll(s)]
 // Keep the current demo or mining path in the URL when bypassing the header.
 const skip=document.createElement('button')
 skip.className='skip-main'
 skip.textContent='Skip to main content'
 skip.onclick=()=>{
  const main=q('main')
  main.tabIndex=-1
  main.focus({preventScroll:true})
  main.scrollIntoView({block:'start',behavior:'instant'})
 }
 header.before(skip)
 const modal=q('#inference')
 all('[data-inference]').forEach(b=>b.onclick=()=>{
  modal.showModal()
  modal.scrollTop=0
  modal.dispatchEvent(new Event('connectmodel'))
 })
 all('dialog').forEach(d=>d.onclick=e=>{
  if(e.target!==d)return
  const rect=d.getBoundingClientRect()
  if(e.clientX<rect.left||e.clientX>rect.right||e.clientY<rect.top||e.clientY>rect.bottom)d.close()
 })
 all('[data-copy]').forEach(button=>{
  const original=button.textContent
  let timer
  button.onclick=async()=>{
   const el=document.getElementById(button.dataset.copy)
   try{
    await navigator.clipboard.writeText(el.textContent)
    delete button.dataset.selected
    button.textContent='Copied'
   }catch{
    const range=document.createRange()
    range.selectNodeContents(el)
    const selection=window.getSelection()
    selection.removeAllRanges();selection.addRange(range)
    button.dataset.selected=''
    button.textContent='Selected for copying'
   }
   clearTimeout(timer)
   timer=setTimeout(()=>{delete button.dataset.selected;button.textContent=original},2300)
  }
 })
})
const page=location.pathname.split('/').pop()
function highlight(){
 const section=['#comparison','#starting-model'].includes(location.hash)?'#benchmarks':location.hash
 const key=location.hash.slice(1).split('/')[0]
 const current=Object.hasOwn(dashboardPages,key)?key:key==='activity'?'evals':key==='rewards'?'kings':'status'
 for(const link of header.querySelectorAll('a')){
  const href=link.getAttribute('href')
  if(href===page||href===page+'#'+current)link.setAttribute('aria-current','page')
  else if(href.startsWith('#')&&href===section)link.setAttribute('aria-current','location')
  else link.removeAttribute('aria-current')
 }
}
highlight()
window.addEventListener('hashchange',highlight)
window.addEventListener('sectionchange',highlight)
window.addEventListener('pageshow',()=>{expand(false);highlight()})
})()
