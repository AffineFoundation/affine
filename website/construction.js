(()=>{
 const target=document.querySelector('#construction')
 const figure=target.querySelector('svg')
 const group=figure.querySelector('#tracing')
 const paths=[...figure.querySelectorAll('defs path')].map(el=>el.cloneNode())
 group.replaceChildren(...paths)
 const reduced=matchMedia('(prefers-reduced-motion: reduce)')
 const ramp=(t,a,b)=>{
  const p=Math.max(0,Math.min(1,(t-a)/(b-a)))
  return p*p*p*(p*(p*6-15)+10)
 }
 const spans=[]
 let time=0,last=0,frame=0,x=0,y=0,dx=0,dy=0,expires=0,visible=false,once=false
 function draw(u){
  paths.forEach((path,i)=>{
   const drawn=ramp(u,.035+i*.134,.32+i*.134)
   const erased=ramp(u,.77+i*.023,.928+i*.023)
   const span=Math.max(0,drawn-erased)
   const value=span.toFixed(5)+" 1"
   if(spans[i]!==value){
    spans[i]=value
    path.style.strokeDasharray=value
    path.style.strokeDashoffset=-erased
    path.style.opacity=Math.min(1,span*150)
   }
  })
 }
 function tick(now){
  const dt=last?Math.min(.06,(now-last)/1000):0
  last=now;time+=dt
  if(now>expires)dx=dy=0
  const k=1-Math.exp(-4*dt)
  x+=(dx-x)*k;y+=(dy-y)*k
  figure.style.transform=Math.abs(x)+Math.abs(y)<.001?'none':'perspective(950px) rotateY('+x*11+'deg) rotateX('+y*9+'deg)'
  if(once&&time>=7.4){once=false;draw(.74);return}
  draw((time%10)/10)
  frame=requestAnimationFrame(tick)
 }
 function sync(){
  cancelAnimationFrame(frame);last=0
  if(reduced.matches&&!once){figure.style.transform='none';draw(.74);return}
  if(!document.hidden&&visible)frame=requestAnimationFrame(tick)
 }
 target.onpointermove=e=>{
  if(reduced.matches)return
  const box=target.getBoundingClientRect()
  dx=2*(e.clientX-box.left)/box.width-1
  dy=1-2*(e.clientY-box.top)/box.height
  expires=performance.now()+850
 }
 target.onpointerleave=()=>{dx=dy=0}
 target.onclick=()=>{time=x=y=dx=dy=0;once=reduced.matches;sync()}
 new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;sync()}).observe(target)
 document.addEventListener('visibilitychange',sync)
 reduced.onchange=()=>{once=false;sync()}
 draw(reduced.matches?.74:0)
})()
