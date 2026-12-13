(()=>{
 const ink='#202020',paper='#fbfbfb'
 const repeat=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join('')
 const path=(d,c=ink,w=1,extras='')=>`<path d="${d}" stroke="${c}" stroke-width="${w}" ${extras}/>`
 const caption=(x,y,t)=>`<text x="${x}" y="${y}" text-anchor="middle" fill="#555" font-size="23" class="diagram-caption">${t}</text>`
 const dot=(x,y,r,fill=ink)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`
 const selected=(x,y)=>`<circle cx="${x}" cy="${y}" r="11" fill="${paper}" stroke="${ink}" stroke-width="1.6"/>`+dot(x,y,5)
 const move=(d,i,r=3)=>`<circle r="${r}" fill="${ink}"><animateMotion path="${d}" dur="6s" begin="-${i}s" repeatCount="indefinite"/></circle>`
 const at=(x,y,body)=>`<g transform="translate(${x} ${y})">${body}</g>`
 function swarm(){
  // Show the first search spread across the contours and the next search around the result.
  const field=(x,trials)=>at(x,146,
   '<g transform="rotate(-26)">'+repeat(5,i=>
    `<ellipse rx="${23+i*23}" ry="${15+i*12}" stroke="${i===0?'#979797':'#c6c6c6'}" stroke-width="1.3"/>`)+
   '</g>'+trials.map(([dx,dy])=>dot(dx,dy,3.8,'#696969')).join('')+selected(0,0))
  const first=[[-95,19],[-75,-27],[-38,38],[-18,-49],[27,44],[55,-44],[88,-20]]
  const next=[[-57,18],[-37,-8],[-21,30],[13,-28],[28,15],[46,-13],[57,-32]]
  const transfer='M280 146H440'
  return field(160,first)+field(560,next)+
   path(transfer,'#777',1.5)+path('M432 139l8 7-8 7','#777',1.5,'stroke-linecap="round"')+
   move(transfer,2,3)+caption(360,190,'Shared settings')
 }
 function race(){
  // Each accepted update is the starting point for the next set of candidates.
  const candidates=(x,y)=>at(x,y,
   path('M0 0H251','#bcbcbc',1.25,'stroke-dasharray="4 6"')+
   path('M0 0C95 0 125-29 204-29 M0 0C80 0 135 28 220 28','#999',1.5)+
   dot(204,-29,3.5,'#888')+dot(220,28,3.5,'#888'))
  const winners='M92 216C209 216 232 136 360 136C477 136 500 56 628 56'
  return candidates(92,216)+candidates(360,136)+
   path(winners,ink,2.7,'stroke-linecap="round"')+move(winners,3,4)+
   selected(92,216)+selected(360,136)+selected(628,56)+
   caption(92,273,'Shared model')+caption(628,27,'New best')
 }
 function cycle(){
  const update=path('M-36 23C-1 23-1-23 36-23',ink,2.4)+dot(-36,23,4)+selected(36,-23)
  const reward=path('M-33-12v26 M33-12v26',ink,1.6)+
   repeat(2,i=>path(`M-33 ${i*13+1}a33 11 0 0 0 66 0`,ink,1.6))+
   `<ellipse cy="-12" rx="33" ry="11" fill="${paper}" stroke="${ink}" stroke-width="1.6"/>`
  const coordinates=[-27,0,27]
  const grid=coordinates.map(n=>`M${n} -27V27 M-27 ${n}H27`).join(' ')
  const compute=path(grid,'#999',1.5)+coordinates.flatMap(x=>coordinates.map(y=>dot(x,y,3.8))).join('')
  const routes=['M178 93H305','M415 93H551','M600 181v26q0 28-28 28H148q-28 0-28-28v-53']
  const arrows='M297 86l8 7-8 7 M543 86l8 7-8 7 M113 162l7-8 7 8'
  return at(120,93,update)+at(360,93,reward)+at(600,93,compute)+
   routes.map((d,i)=>path(d,'#777',1.75)+move(d,6-i*2,3.2)).join('')+
   path(arrows,'#777',1.75,'stroke-linecap="round"')+
   caption(360,158,'Reward')+caption(600,158,'Compute')+caption(360,272,'Next round')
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
