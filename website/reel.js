(()=>{
const reduce=matchMedia('(prefers-reduced-motion: reduce)')
// The original desktop and platformer recordings run at 30 fps.
const reel=document.querySelector('.coding-demo')
const film=reel.querySelector('video')
const picker=reel.querySelector('select')
const frames=Array.from(picker.options,option=>Number(option.value))
const outcomes=[
 ['42','Didn’t open','No result'],
 ['Playable','Didn’t open','Playable'],
 ['Playable','Didn’t open','Frozen'],
 ['Playable','No ground','No files']
]
// Let the browser buffer the fast-start MP4 while the visitor reads the page.
// Keep the study's individual comparisons lazy and never start playback offscreen.
if(reel.id==='demos'&&!reduce.matches&&!navigator.connection?.saveData){
 film.preload='auto'
}
let current=-1
function update(){
 const frame=Math.floor(film.currentTime*30+.001)
 const next=frames.findLastIndex(start=>start<=frame)
 if(film.duration)reel.style.setProperty('--elapsed',film.currentTime/film.duration*100+'%')
 if(next===current)return
 current=next
 picker.selectedIndex=current
 reel.querySelector('.reel').classList.toggle('wide',!!outcomes[current])
 reel.querySelectorAll('.results span').forEach((el,i)=>el.textContent=outcomes[current]?.[i]||'')
}
function seek(index){
 const target=frames[(index+frames.length)%frames.length]/30
 if(!film.readyState)film.preload='auto'
 film.currentTime=target
 update()
}
picker.onchange=()=>seek(picker.selectedIndex)
for(const button of reel.querySelectorAll('[data-step]')){
 button.onclick=()=>seek(current+Number(button.dataset.step))
}
film.addEventListener('timeupdate',update)
film.addEventListener('seeked',update)
update()

// Start only the comparison in view. Respect manual pauses across scrolls.
for(const group of document.querySelectorAll('.coding-demo,.web-example')){
 const videos=[...group.querySelectorAll('video')]
 const toggle=group.querySelector('.playback')
 let visible=false,paused=reduce.matches
 function playback(){
  toggle.toggleAttribute('data-paused',paused)
  toggle.setAttribute('aria-label',paused?'Play examples':'Pause examples')
  for(const video of videos){
   if(!visible||paused||document.hidden){
    video.pause()
    continue
   }
   video.muted=true
   video.play().catch(error=>{
    if(error.name==='NotAllowedError'&&!paused){
     paused=true
     playback()
    }
   })
  }
 }
 toggle.onclick=()=>{paused=!paused;playback()}
 reduce.addEventListener('change',()=>{paused=reduce.matches;playback()})
 document.addEventListener('visibilitychange',playback)
 new IntersectionObserver(([entry])=>{
  visible=entry.isIntersecting
  playback()
 }).observe(group.querySelector('.reel,.page-outputs'))
}
})()
