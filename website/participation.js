// Land mask sampled from Natural Earth 1:110m land. Locations illustrate participation.
(()=>{
 const spans=[[55,56,97,98,95,96,63,66,67,84],[135,137,57,59,53,54,110,112,60,61,121,122,122,128,71,84],[59,60,49,51,109,110,119,128,72,84],[50,53,54,55,60,65,56,57,47,49,108,109,114,115,117,118,118,134,138,142,72,83],[34,40,57,58,49,55,61,63,63,67,98,101,114,116,116,146,150,151,71,83],[63,64,26,27,31,49,52,54,55,56,56,59,60,61,64,67,96,105,106,107,109,117,117,155,71,79],[82,83,83,84,84,85,25,28,29,59,63,66,66,68,95,99,99,103,106,156,71,77],[58,59,59,60,82,84,30,57,63,66,94,98,99,104,104,157,71,75],[27,55,61,63,92,97,99,153,153,157,72,74],[27,31,32,33,35,54,60,63,65,66,93,98,99,100,102,151,153,155],[88,89,28,29,37,54,60,66,95,97,100,146,153,155],[95,96,88,89,26,27,37,55,60,66,94,95,99,146,153,156],[36,37,87,88,89,90,37,57,58,67,94,96,97,147,147,148,154,156],[149,150,86,87,88,91,37,57,58,67,92,149,155,156],[36,38,66,67,150,151,38,62,91,150],[65,68,37,38,38,61,61,63,89,150],[37,63,64,65,90,104,105,106,107,150],[153,154,36,60,61,62,90,94,95,96,97,103,108,150],[94,95,35,59,86,92,96,97,99,103,105,106,109,148],[94,95,153,154,35,57,86,91,97,98,99,101,103,144,145,148],[96,98,154,155,35,56,87,90,100,101,103,144,147,149],[153,155,35,56,91,95,107,146,149,150],[152,153,151,152,153,154,36,54,87,95,107,146],[151,152,36,53,86,98,100,102,107,147],[36,37,37,48,50,51,51,52,86,113,114,148],[36,37,38,44,51,52,84,106,106,107,107,114,115,148],[53,54,38,44,51,52,84,107,108,114,118,148],[148,149,37,38,39,43,83,108,109,118,123,147],[49,50,52,53,39,43,82,108,109,119,124,134,135,145],[53,54,39,43,46,48,83,109,110,119,126,132,136,142],[52,53,55,56,40,47,83,109,111,118,126,131,137,143],[149,150,43,44,44,47,82,110,112,116,127,130,137,138,139,144],[150,151,45,49,82,111,112,114,114,115,127,130,139,144],[152,153,48,49,82,112,128,130,139,140,141,145],[151,152,149,150,48,49,53,55,55,59,83,116,128,130,139,140,143,144],[151,153,130,131,51,61,84,115],[148,149,52,62,85,91,93,115,141,142],[139,140,147,149,52,65,95,114,141,142],[140,141,146,149,51,65,95,113,142,143],[150,151,154,155,140,142,145,149,50,65,95,112],[157,158,159,160,150,151,141,143,146,149,50,68,95,111],[158,163,150,151,151,152,142,143,50,71,96,110],[143,144,157,158,165,166,159,164,50,73,97,110],[145,148,159,162,163,164,51,73,97,110],[164,165,52,73,97,110],[156,157,52,72,97,111],[114,115,155,158,160,161,53,71,97,111],[113,115,152,158,160,162,54,71,96,110],[177,178,112,115,150,162,56,71,96,109],[112,114,149,163,56,71,97,107],[111,114,146,163,56,71,97,108],[112,113,145,163,57,68,97,108],[145,164,57,67,98,106],[145,163,57,67,98,106],[145,163,57,67,99,105],[145,150,153,162,57,66,99,104],[144,146,153,154,154,161,57,63,63,66,99,101],[170,171,154,159,57,64],[170,172,154,156,156,158,57,64],[169,170,57,63],[155,156,167,168,58,62],[165,166,58,62],[163,164,58,61],[58,62],[59,62],[65,66,59,62],[61,63],[],[],[],[],[68,69],[66,68,110,111,128,129],[66,67,107,113,113,115,119,143]]
 const mount=document.getElementById('participation')
 const canvas=mount.appendChild(document.createElement('canvas'))
 canvas.setAttribute('aria-hidden','true')
 const ctx=canvas.getContext('2d')
 const rad=Math.PI/180
 function point(lon,lat){
  const r=Math.cos(lat*rad)
  return [r*Math.sin(lon*rad),Math.sin(lat*rad),r*Math.cos(lon*rad)]
 }
 // Recover longitude from the original tapered map before rotating the sphere.
 const land=[]
 spans.forEach((row,i)=>{
  const lat=78-i*2
  for(let j=0;j<row.length;j+=2){
   for(let x=row[j];x<row[j+1];x++){
    const lon=(x-90)*2/Math.cos(lat*.65*rad)
    if(Math.abs(lon)<=180)land.push(point(lon,lat))
   }
  }
 })
 const cities={
  SF:[-122,38],NY:[-74,41],Mexico:[-99,19],Bogota:[-74,5],Lima:[-77,-12],
  SaoPaulo:[-47,-23],Santiago:[-71,-33],Vancouver:[-123,49],Chicago:[-88,42],
  London:[-1,52],Lisbon:[-9,39],Stockholm:[18,59],Istanbul:[29,41],
  Dakar:[-17,15],Lagos:[3,6],Nairobi:[37,-1],CapeTown:[18,-34],Cairo:[31,30],
  Dubai:[55,25],Delhi:[77,29],Bengaluru:[78,13],Singapore:[104,1],
  Beijing:[116,40],Tokyo:[139,36],Manila:[121,15],Guam:[145,13],
  Perth:[116,-32],Sydney:[151,-34],Auckland:[175,-37],Fiji:[178,-18],
  Honolulu:[-158,21],Tahiti:[-150,-18],Anchorage:[-150,61]
 }
 const nodes=Object.values(cities).map(coords=>point(...coords))
 // Sample great-circle links once, so the dots move and fade with the globe.
 const links=[]
 function connect(...route){
  for(let i=1;i<route.length;i++){
   const a=point(...cities[route[i-1]]),b=point(...cities[route[i]])
   const arc=Math.acos(a[0]*b[0]+a[1]*b[1]+a[2]*b[2])
   const count=Math.ceil(arc/.034)
   for(let n=1;n<count;n++){
    const t=arc*n/count
    links.push(a.map((v,k)=>(v*Math.sin(arc-t)+b[k]*Math.sin(t))/Math.sin(arc)))
   }
  }
 }
 connect('Tokyo','Anchorage','Vancouver','SF','Chicago','NY','London','Stockholm','Istanbul','Dubai','Delhi','Beijing','Tokyo')
 connect('SF','Mexico','Bogota','Lima','Santiago','SaoPaulo','Dakar','Lisbon','London')
 connect('NY','Bogota','SaoPaulo','CapeTown','Nairobi','Cairo','Istanbul')
 connect('Dakar','Lagos','Nairobi','Dubai','Bengaluru','Singapore','Manila','Tokyo')
 connect('Lisbon','Cairo','Lagos','CapeTown')
 connect('Delhi','Bengaluru','Perth','Sydney','Auckland','Tahiti','Honolulu','SF')
 connect('Beijing','Manila','Guam','Fiji','Sydney','Singapore','Perth')
 connect('Tokyo','Guam','Honolulu','Fiji','Tahiti','Lima')
 const tilt=15*rad,ct=Math.cos(tilt),st=Math.sin(tilt)
 let angle=-10*rad
 function draw(){
  const size=canvas.width
  if(!size)return
  const r=size*.435,c=Math.cos(angle),s=Math.sin(angle)
  ctx.clearRect(0,0,size,size)
  ctx.save()
  ctx.translate(size/2,size/2)
  ctx.beginPath()
  ctx.arc(0,0,r,0,2*Math.PI)
  ctx.strokeStyle='#ccc'
  ctx.lineWidth=size/530
  ctx.stroke()
  ctx.clip()
  function dots(points,radius,color){
   ctx.fillStyle=color
   for(const [a,b,d] of points){
    const z=d*c-a*s,depth=z*ct+b*st
    if(depth<=0)continue
    ctx.globalAlpha=Math.min(1,depth*4)
    ctx.beginPath()
    ctx.arc((a*c+d*s)*r,(z*st-b*ct)*r,radius*r,0,2*Math.PI)
    ctx.fill()
   }
  }
  dots(land,.006,'#aaa')
  dots(links,.005,'#272727')
  dots(nodes,.024,'#fcfcfc')
  dots(nodes,.015,'#171717')
  ctx.restore()
 }
 new ResizeObserver(()=>{
  const size=Math.round(Math.min(mount.clientWidth,mount.clientHeight,420)*Math.min(devicePixelRatio,2))
  if(canvas.width===size)return
  canvas.width=canvas.height=size
  draw()
 }).observe(mount)
 const reduce=matchMedia('(prefers-reduced-motion: reduce)')
 let visible=false,frame,last
 function tick(now){
  if(now-last>=32){
   angle+=Math.min(100,now-last)*rad*.006
   last=now
   draw()
  }
  frame=requestAnimationFrame(tick)
 }
 function sync(){
  cancelAnimationFrame(frame)
  if(visible&&!reduce.matches&&!mount.previousElementSibling.inert){
   last=performance.now()
   frame=requestAnimationFrame(tick)
  }
 }
 new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;sync()}).observe(mount)
 new MutationObserver(sync).observe(mount.previousElementSibling,{attributes:true,attributeFilter:['inert']})
 reduce.addEventListener('change',sync)
})()
