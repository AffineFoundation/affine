(()=>{
 const {sin,cos,PI}=Math
 const repeat=(n,f)=>Array.from({length:n},(_,i)=>f(i/(n-1),i)).join('')
 const path=(d,alpha=.32,width=.75)=>`<path d="${d}" stroke="#171717" stroke-opacity="${alpha}" stroke-width="${width}"/>`
 const point=(x,y,r=3)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="#171717"/>`
 // A short dark segment follows the exact curve of the underlying engraving.
 function trace(d,seconds,offset,length=.09){
  return `<path d="${d}" pathLength="1" stroke="#171717" stroke-width="1.4" stroke-linecap="round" stroke-dasharray="${length} ${1-length}">
   <animate attributeName="stroke-dashoffset" from="0" to="-1" dur="${seconds}s" begin="-${offset}s" repeatCount="indefinite"/>
  </path>`
 }
 function swarm(){
  // Each half is a family of cubics meeting at the shared update.
  const strand=t=>{
   const u=2*t-1
   const y=155+u*116
   const bend=113*sin(PI*u)
   return `M48 ${y} C180 ${y} 212 ${155+bend} 360 155 S540 ${310-y} 672 ${310-y}`
  }
  const field=repeat(47,t=>path(strand(t),.22+.24*Math.abs(2*t-1)))
  const pulses=repeat(5,(t,i)=>trace(strand(.025+.95*t),10,i*1.91,.052))
  return field+pulses+'<circle cx="360" cy="155" r="9" fill="#fbfbfb"/>'+point(360,155,4)
 }
 function race(){
  // The upper envelope of each generation seeds the next search.
  const nodes=[[45,235],[248,180],[455,108],[675,33]]
  let envelope='M45 235',field=''
  for(let i=1;i<nodes.length;i++){
   const [x,y]=nodes[i-1],[end,top]=nodes[i]
   const step=end-x
   const candidate=t=>{
    const finish=top+(y-top+55)*t
    return `C${x+step*.42} ${y} ${end-step*.37} ${finish+60*sin(PI*t)} ${end-30*t} ${finish}`
   }
   field+=repeat(30,t=>path(`M${x} ${y}`+candidate(t),.24+.13*t))
   envelope+=candidate(0)
  }
  return field+path(envelope,.8,1.4)+trace(envelope,9,3,.13)+
   `<circle r="3.2" fill="#171717"><animateMotion path="${envelope}" dur="9s" begin="-3s" repeatCount="indefinite"/></circle>`+nodes.map(([x,y])=>point(x,y,3.4)).join('')
 }
 function cycle(){
  // A closed figure eight, with a half twist in the cross section of each lobe.
  // Sample the curve and its tangent to join cubic segments without corners.
  const loop=t=>{
   const u=2*t-1,step=PI/8
   function sample(a,k=0){
    const x=(272+40*u)*sin(a)
    const y=101*sin(2*a)+u*37*cos(a)
    const dx=(272+40*u)*cos(a)
    const dy=202*cos(2*a)-u*37*sin(a)
    return (360+x+k*dx).toFixed(2)+' '+(155+y+k*dy).toFixed(2)
   }
   return 'M'+sample(0)+repeat(16,(_,i)=>{
    const a=i*step,b=a+step
    return 'C'+sample(a,step/3)+' '+sample(b,-step/3)+' '+sample(b)
   })+'Z'
  }
  return repeat(24,t=>path(loop(t),.25+.15*Math.abs(2*t-1)))+
   repeat(3,(t,i)=>trace(loop(.12+.76*t),14,4.67*i,.055))
 }
 const reduce=matchMedia('(prefers-reduced-motion:reduce)')
 const drawings={swarm,race,cycle}
 for(const node of document.querySelectorAll('[data-diagram]')){
  node.innerHTML='<svg viewBox="0 0 720 310" aria-hidden="true" fill="none" stroke-linejoin="round">'+drawings[node.dataset.diagram]()+'</svg>'
  const svg=node.firstChild,content=node.previousElementSibling
  let visible=false
  function sync(){
   if(visible&&!content.inert&&!reduce.matches)svg.unpauseAnimations()
   else svg.pauseAnimations()
  }
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;sync()}).observe(node)
  new MutationObserver(sync).observe(content,{attributes:true,attributeFilter:['inert']})
  reduce.addEventListener('change',sync)
  sync()
 }
})()
