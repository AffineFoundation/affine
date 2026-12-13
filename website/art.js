(()=>{
 const {sin,cos,exp,sqrt,PI,abs,min,max,floor}=Math,T=PI*2
 const motion=matchMedia('(prefers-reduced-motion:reduce)')
 const canvases=[...document.querySelectorAll('canvas[data-art]')]
 const visible=new Set(),dims=new Map()
 let g,w,h,scale,time,base
 const a=100*sqrt(3)/2,b=150/(2+sqrt(3))
 const ring=new Path2D(),triangle=new Path2D()
 ring.arc(0,0,100,0,T)
 triangle.moveTo(0,-100);triangle.lineTo(a,50);triangle.lineTo(-a,50);triangle.closePath()
 const seal=new Path2D(ring)
 seal.addPath(triangle)
 seal.moveTo(-b,50);seal.lineTo(-b,50-2*b);seal.lineTo(b,50-2*b);seal.lineTo(b,50)
 seal.moveTo(b,50-b);seal.arc(0,50-b,b,0,T)
 let phase=motion.matches ? .27 : 0,previous
 const square=new Path2D(),core=new Path2D()
 square.rect(-b,50-2*b,b*2,b*2)
 core.arc(0,50-b,b,0,T)
 let heldSize
 function experiment(t,size){
  if(!motion.matches&&previous!=null)phase=(phase+min(.075,t-previous)/14)%1
  previous=t
  const blend=.5-.5*cos(T*phase),cols=w<600?11:23,rows=9
  // A resize clears the bitmap.
  const s=min(1,blend*1.14)
  if(s===1&&heldSize===size)return
  heldSize=s===1?size:null
  g.clearRect(0,0,w,h)
  const f=s*s*(3-2*s),drift=sin(f*PI),order=min(1,f*1.9)
  const pitch=min(w/(cols+1),(h-112)/rows)
  const radius=min(w*.32,(h-112)*.445)
  g.save();g.translate(w/2,h/2-4)
  for(let j=0;j<rows;j++)for(let i=0;i<cols;i++){
   const k=j*cols+i,u=i/(cols-1)-.5,v=j/(rows-1)-.5
   const a=sin(k*43.73),c=cos(k*7.31)
   const lane=(k/(rows*cols-1)-.5)
   const x=(1-f)*(u*(w-pitch*2)*(1-order)+lane*(w-1.1*radius)*1.3*order)
   const y=(1-f)*(v*(h-130)*(1-order)-lane*(h-130)*.88*order)+drift*radius*.19*sin(lane*6)
   const r=(1-f)*pitch*(.21+.09*c*(1-order))+f*radius
   g.save();g.translate(x,y)
   g.rotate((1-order)*(a*1.5+sin(phase*T+k)*.7)+drift*lane*.48)
   g.scale(r/100,r/100)
   g.lineWidth=(.85+.65*f**10)*100/r
   g.globalAlpha=(.46+.24*c)*(1-f)**3+.13*drift+.052*f
   g.stroke([ring,triangle,square,core][k%4])
   g.restore()
  }
  g.restore()
 }
 function model(t){
  // A sequence of fine slices shares the same four contours. Angle, depth and
  // spacing change independently so the stack periodically resolves into one mark.
  const phase=t*.37,turn=.92*sin(phase),tip=.23*sin(phase*2)
  const count=53,R=min(h*.326,w*.306)
  const horizon=w*.5,offset=h*.505
  const edge=R/100
  const tower=min(.65*w,1.06*h)*.5
  for(let i=0;i<count;i++){
   const f=(i/(count-1))*2-1
   const yaw=turn+.115*sin(phase*2+f*3)*abs(turn)
   const z=f*tower,depth=cos(yaw)*z/h
   const scale=edge*(1+depth*.165*abs(turn))
   const radius=sin(turn)*z
   const lift=-sin(tip)*cos(turn)*z
   const density=exp(-((f-.8*sin(phase*1.64))**2)*70)
   g.save()
   g.translate(horizon+radius,offset+lift)
   g.transform(cos(yaw)*scale,sin(yaw)*sin(tip)*scale,0,cos(tip)*scale,0,0)
   g.globalAlpha=.04+.093*abs(turn)+density*.245
   g.lineWidth=(.66+.32*density)/scale
   g.stroke(seal)
   g.restore()
  }
 }
 function relay(t){
  const phase=.36*t,curves=[]
  let left=Infinity,right=-Infinity,top=Infinity,bottom=-Infinity
  // Use the rotated ellipses' true extents, independent of the canvas aspect ratio.
  for(let i=0;i<17;i++){
   const u=i/16,f=2*u-1,a=.5*PI*u,r=56-20*sin(PI*u)
   const x=f*36,y=15*sin(PI*f+phase),b=r*(.4+.22*sin(phase+a)),angle=a-.8+.44*sin(phase)
   const dx=Math.hypot(r*cos(angle),b*sin(angle)),dy=Math.hypot(r*sin(angle),b*cos(angle))
   left=min(left,x-dx);right=max(right,x+dx)
   top=min(top,y-dy);bottom=max(bottom,y+dy)
   curves.push([x,y,r,b,angle])
  }
  const sx=180/(right-left),sy=176/(bottom-top)
  const lineWidth=.87/sqrt(sx*sy)
  g.scale(sx,sy)
  g.translate(-(left+right)/2,-(top+bottom)/2)
  curves.forEach(([x,y,r,b,angle],i)=>{
   const light=exp(-((i/8-1-.81*sin(t*.6))**2)*16)
   g.beginPath()
   g.ellipse(x,y,r,b,angle,0,T)
   g.globalAlpha=.24+.44*light
   g.lineWidth=lineWidth
   g.stroke()
  })
 }
 function stack(t){
  for(let i=0;i<16;i++){
   const z=i/15,y=114*z-57,x=19*sin(t*.75+i*.28)
   g.beginPath()
   g.moveTo(x,y-31);g.lineTo(x+72,y);g.lineTo(x,y+31);g.lineTo(x-72,y);g.lineTo(x,y-31)
   g.globalAlpha=.18+.7*abs(sin(t*.6-i*.135))
   g.lineWidth=.87
   g.stroke()
  }
 }
 // Each study uses a different projection of the construction in the model panel.
 function contours(kind,t){
  const phase=t*.36, wave=sin(phase), spread=.5+.5*wave
  if(kind==='community')return relay(t)
  if(kind==='code')return stack(t)
  const layers=35
  for(let i=0;i<layers;i++){
   const f=2*i/(layers-1)-1
   const light=exp(-((f-.78*sin(phase*1.4))**2)*24)
   let x=0,y=0,angle=0,sx=1,sy=1
   switch(kind){
    case '0': // Open participation: a sheaf of circular sections fans out.
     angle=f*(.46+.68*spread)+phase*.2
     sx=.46+.21*cos(phase+f);sy=.89
     x=16*f*cos(phase*.2);y=16*f*sin(phase*.2)
     break
    case '1': // Two ends of one fold slowly come together.
     angle=.85+.34*cos(phase)+f*(.54+.18*wave)
     x=28*f;y=-14*f+6*cos(f*PI+phase)
     sx=.39+.10*sin(phase+f*2);sy=.73-.14*f*f
     break
    case '2': // The two lobes exchange their lead.
     angle=-.25+f*(.64+.25*wave)
     sx=.32+.11*cos(f*PI+phase);sy=.69
     x=28*f;y=17*cos(phase)*sin(f*PI)
     break
    case '3': // Successive contours return through the same aperture.
     angle=phase*.32+1.22*f
     sx=.54+.13*wave;sy=.70+.19*f
     x=10*sin(angle);y=8*cos(angle)
     break
   }
   g.save()
   g.translate(x,y)
   g.rotate(angle);g.scale(sx,sy)
   g.globalAlpha=.145+light*.32
   g.lineWidth=(.63+.18*light)/sqrt(sx*sy)
   g.stroke(ring)
   g.restore()
  }
 }
 function draw(node){
  const size=dims.get(node)
  if(!size)return
  ;[w,h,scale]=size
  g=node.getContext('2d')
  g.setTransform(scale,0,0,scale,0,0)
  const kind=node.dataset.art
  g.fillStyle=g.strokeStyle='#171717'
  if(kind==='engine'){experiment(time,size);return}
  g.clearRect(0,0,w,h)
  if(kind==='model'){model(time);return}
  base=min(w,h)/208
  if(kind==="0"||kind==="2")base*=.91
  g.translate(w/2,h/2);g.scale(base,base)
  contours(kind,time)
 }
 let last=0,raf=0
 time=2.6
 function loop(now){
  if(now-last>=15){
   time+=last?min(.1,(now-last)/1000):0;last=now
   for(const node of visible){
    if(motion.matches)continue
    if(node.closest('.figures')&&!node.classList.contains('selected'))continue
    draw(node)
   }
  }
  raf=requestAnimationFrame(loop)
 }
 function reset(){
  cancelAnimationFrame(raf);last=0
  if(!document.hidden&&visible.size){
   if(motion.matches)visible.forEach(draw)
   else raf=requestAnimationFrame(loop)
  }
 }
 const io=new IntersectionObserver(entries=>{
  for(const {target,isIntersecting} of entries){
   if(isIntersecting)visible.add(target);else visible.delete(target)
  }
  reset()
 })
 const ro=new ResizeObserver(entries=>{
  for(const {target,contentRect:{width,height}} of entries){
   if(!width||!height)continue
   const d=min(2,devicePixelRatio)
   target.width=Math.round(width*d);target.height=Math.round(height*d)
   dims.set(target,[width,height,d]);draw(target)
  }
 })
 canvases.forEach(n=>{ro.observe(n);io.observe(n)})
 document.addEventListener('visibilitychange',reset)
 motion.onchange=reset
})()
