const picker=document.querySelector('.reader select')
const sections=[...document.querySelectorAll('.reader section')]
const links=[...document.querySelectorAll('aside a')]
picker.onchange=()=>{
 const target=document.getElementById(picker.value)
 if(location.hash==='#'+picker.value)target.scrollIntoView()
 else location.hash=picker.value
}
function track(){
 const atEnd=scrollY+innerHeight>=document.documentElement.scrollHeight-2
 const index=atEnd?sections.length-1:sections.findLastIndex(s=>s.getBoundingClientRect().top<=150)
 if(index<0){
  for(const a of links)a.removeAttribute('aria-current')
  picker.value=''
  return
 }
 if(links[index].hasAttribute('aria-current'))return
 for(const a of links)a.removeAttribute('aria-current')
 links[index].setAttribute('aria-current','location')
 picker.value=sections[index].id
 const menu=links[index].parentNode
 const y=links[index].offsetTop
 if(y<menu.scrollTop||y+32>menu.scrollTop+menu.clientHeight)menu.scrollTop=Math.max(0,y-80)
}
window.addEventListener('resize',track)
document.addEventListener('scroll',track,{passive:true})
track()

// Keep wide examples keyboard-scrollable without extra stops when they fit.
const examples=document.querySelectorAll('.reader pre,.reader .scrollbox')
function updateStops(el){
 if(el.scrollWidth>el.clientWidth)el.tabIndex=0
 else el.removeAttribute('tabindex')
}
const sizes=new ResizeObserver(entries=>entries.forEach(({target})=>updateStops(target)))
examples.forEach(el=>sizes.observe(el))
document.fonts.ready.then(()=>examples.forEach(updateStops))
