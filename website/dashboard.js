(()=>{
'use strict'
const $=s=>document.querySelector(s),$$=s=>Array.from(document.querySelectorAll(s))
const pages={status:'Status',evals:'Evaluations',rollouts:'Rollouts',kings:'Kings',benchmarks:'Benchmarks',market:'Market',miner:'Miners',rules:'Rules',fees:'Fees',pool:'Pool',v1:'V1 archive'}
const names={status:'Network activity',evals:'Evaluations',rollouts:'Rollout explorer',kings:'Payout window',benchmarks:'Model benchmarks',market:'Subnet market',miner:'Miner directory',rules:'Evaluation rules',fees:'Evaluation fees',pool:'Task pool',v1:'V1 archive'}
const esc=v=>String(v??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
const num=(v,d=0)=>v==null||!Number.isFinite(+v)?'—':Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d})
const pct=(v,d=1)=>v==null?'—':num(v*100,d)+'%',signed=(v,d=2)=>v==null?'—':(v>0?'+':'')+num(v,d)
const time=t=>!t?'—':new Date(typeof t==='number'?t*1000:t).toISOString().slice(0,16).replace('T',' '),date=t=>time(t).slice(5),short=x=>esc(x?.slice(0,8))
const median=a=>{a=a.filter(Number.isFinite).sort((a,b)=>a-b);return a.length?(a[Math.floor(a.length/2)]+a[Math.ceil(a.length/2)-1])/2:null}
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length
const age=t=>!t?'—':now-t<3600?num((now-t)/60)+'m':now-t<86400?num((now-t)/3600,1)+'h':num((now-t)/86400,1)+'d'
const tint=(v,text)=>'<span class="'+(v>0?'good':v<0?'bad':'')+'">'+text+'</span>'
const map=(a,fn)=>a.map(fn).join(''),btn=(op,v,t,cl='')=>'<button class="'+cl+'" data-op="'+op+'" data-v="'+esc(v)+'">'+t+'</button>',go=(page,t)=>'<a class="textlink" href="#'+page+'">'+t+'</a>'
const kv=(k,v)=>'<div class="kv"><span>'+k+'</span><span>'+v+'</span></div>'
const stats=a=>'<div class="stats">'+map(a,([k,n,v])=>'<div class="stat"><small>'+k+'</small><strong>'+n+'</strong><div>'+(v||'')+'</div></div>')+'</div>'
const rail=(...els)=>'<div class="rail">'+els.join('')+'</div>'
const tab=(key,opts)=>map(Object.entries(opts),([v,t])=>'<button data-op="tab" data-v="'+key+':'+v+'" aria-pressed="'+(S[key]==v)+'">'+t+'</button>')
const table=(heads,body,cl='')=>'<div tabindex="0" class="scroll"><table class="'+cl+'"><thead><tr>'+map(heads,h=>'<th scope="col">'+h+'</th>')+'</tr></thead><tbody>'+(body||'<tr><td colspan="'+heads.length+'">No matching records.</td></tr>')+'</tbody></table></div>'
const row=(cells,op='',v='',cl='')=>'<tr class="'+cl+'" '+(op?'tabindex="0" data-op="'+op+'" data-v="'+esc(v)+'"':'')+'>'+map(cells,c=>'<td>'+c+'</td>')+'</tr>'
const uid=v=>btn('miner',v,'UID '+num(v),'link'),ev=(r,t)=>btn('inspect',r.seat,t,'bare')
const S={period:'24',pass:'all',mode:'verdict',sort:'time',desc:true,filter:'',win:false,head:false,net:'all',seq:'order',ledger:'active',bench:'hmmt_feb_2025',metric:'avg',span:'7',ma:true,kind:'area',reg:'7',directory:'active',order:'best',miners:'',limit:50,files:'',fileLimit:14,limitRows:80}
let D,R,J,M,F,N,K,L,now,gate,bar,page,selected,drawer=$('#drawer'),maxed='',closed=new Set(),picked=null,stopSphere=()=>{},syncing=false
const scored=r=>['win','lost'].includes(r.status)&&r.z!=null
const win=r=>r.status==='win',gpu=r=>r.gpu_name?.match(/H200|B300/)?.[0]||'—',kl=r=>r.kl_gate?.kl_tok
const record=seat=>R.find(r=>r.seat===seat)
function hydrate(d){
 D=d;R=d.rows;J=R.filter(scored);M=d.market;F=d.fees;N=d.neurons;now=Date.parse(d.asof)/1000;gate=d.params.z_crown;bar=d.params.z_bar
 K=D.kings.map((k,i)=>({...record(k.seat),...k,rank:i+1}))
 L=D.running.concat(D.waiting).map(r=>({...r,start:Date.parse(r.started_at||r.prepared_at)/1000,at:now,status:r.started_at?'running':'waiting'}))
}
const colors={P:'#247754',F:'#cb7770',C:'#d3ac67',E:'#888'}
function strip(r){
 const sequence=outcomeText(r),n=Math.min(48,sequence.length)
 if(!n)return '—'
 return '<div class="strip" aria-label="'+n+' sampled outcomes from '+sequence.length+' tasks">'+map(Array.from({length:n},(_,i)=>Math.floor(i*sequence.length/n)),i=>'<b style="background:'+colors[sequence[i]]+'" '+hit('Task '+i+' · '+sequence[i])+'></b>')+'</div>'
}
function panel(id,title,n,caption,body){
 const cls=[maxed===id?'full':'',location.search==='?panel='+id?'solo':''].join(' ')
 return '<div class="panel '+cls+'" style="--cols:'+n+'" '+(n>6?'data-big':'')+' id="'+id+'"><div class="between"><h2>'+title+'</h2><div class="ops">'+map([['collapse',closed.has(id)?'+':'−'],['maximize',maxed===id?'↙':'⛶'],['popout','↗']],([op,x])=>'<button data-op="'+op+'" data-v="'+id+'" title="'+op+' '+title+'" aria-label="'+op+' '+title+'">'+x+'</button>')+'</div></div>'+(closed.has(id)?'':'<div class="stage">'+(caption?'<p>'+caption+'</p>':'')+body+'</div>')+'</div>'
}
const grid=(...items)=>'<div class="grid">'+items.join('')+'</div>'
const svg=(w,h,body,label)=>'<svg class="plot" viewBox="0 0 '+w+' '+h+'" role="img" aria-label="'+esc(label)+'">'+body+'</svg>'
const line=(x,y,X,Y,color='var(--hair)',width=1,dash='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+X+'" y2="'+Y+'" stroke="'+color+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'"/>'
const label=(x,y,t,a='start')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'">'+esc(t)+'</text>'
const hit=(t,r)=>' data-tip="'+esc(t)+'" '+(r?'data-op="inspect" data-v="'+esc(r.seat)+'"':'')
const dot=(x,y,c,t,r,size=4)=>'<circle cx="'+x+'" cy="'+y+'" r="'+size+'" fill="'+c+'" '+hit(t,r)+'/>'
const path=(pts,c,w=1.6)=>'<polyline fill="none" stroke="'+c+'" stroke-width="'+w+'" points="'+pts.map(z=>z.join(',')).join(' ')+'"/>'
const tip=r=>'UID '+r.uid+' · '+r.phase+' · '+r.status+'\n'+date(r.at)+' UTC · '+gpu(r)+(scored(r)?'\nz '+num(r.z,3)+' · '+signed(r.delta*100)+' pp':'')
const lane=(k,n,v,max,op='',id='',c='var(--graph)')=>'<button class="lane" '+(op?'data-op="'+op+'" data-v="'+esc(id)+'"':'disabled')+'><span>'+k+'</span><div class="track"><b style="width:'+Math.min(100,Math.max(0,100*v/(max||1)))+'%;background:'+c+'"></b></div><span>'+n+'</span></button>'
const empty='<p>No observations in this window.</p>'
const width=()=>innerWidth<650?370:620
function race(){
 const a=K[0],wins=J.filter(r=>win(r)&&r.phase==='gate')
 const current=wins.filter(r=>r.head_version_id===D.head.version_id)
 const eligible=current.length?current:wins.filter(r=>!K.some(k=>k.uid===r.uid))
 const confirming=r=>D.running.some(l=>l.phase==='confirm'&&l.uid===r.uid)
 const g=[...new Map(eligible.sort((a,b)=>a.z-b.z).map(r=>[r.uid,r])).values()].sort((a,b)=>+confirming(b)-+confirming(a)||b.z-a.z).slice(0,10)
 return panel('race','Crown race',8,'The latest accepted update leads the payout window. Each new crown removes the oldest slot.',
 '<div class="race"><div><small>UID · tenure · z · share</small>'+map(K,k=>btn('inspect',k.seat,'<span>'+k.uid+'</span><span>'+age(k.at)+'</span><span>'+num(k.z,2)+'</span><span>'+pct(k.share,0)+'</span><i style="width:'+100*(K.length+1-k.rank)/K.length+'%"></i>','slot'))+'</div>'+
 '<div class="dial">'+svg(240,240,map(K,(k,i)=>'<circle cx="120" cy="120" r="104" fill="none" stroke="'+(i===9?'var(--bad)':'var(--graph)')+'" stroke-width="7" opacity="'+(i===9?1:1-i*.074)+'" stroke-dasharray="60 600" transform="rotate('+(36*i-90)+' 120 120)" '+hit('UID '+k.uid+' · '+pct(k.share)+' · '+age(k.at),k)+'/>'+line(120+87*Math.cos(i*.628),120+87*Math.sin(i*.628),120+94*Math.cos(i*.628),120+94*Math.sin(i*.628),'#aaa')),'Crown tenure')+'<div><small>Reigning</small><strong>'+ev(a,a.uid)+'</strong><small>z '+num(a.z,2)+' · '+age(a.at)+'</small><small>'+signed(a.delta*100)+' pp · '+pct(a.share,0)+'</small></div></div>'+
 '<div class="challengers" style="--gate:'+gate*100/6+'%;--bar:'+bar*100/6+'%"><small>'+(current.length?'Live head':'Recent passers')+' · z</small>'+map(g,r=>lane(r.uid,num(r.z,2),r.z,6,'inspect',r.seat,confirming(r)?'var(--cool)':'var(--good)'))+'</div></div><div class="rowline micro">'+go('kings','Next out · '+K.at(-1).uid)+'<span>Head '+short(D.head.version_id)+'</span><span>'+D.running.length+' running'+' · '+D.waiting.length+' waiting</span></div>')
}
function scatter(rows=J,id='scatter',title='Z-score distribution',cols=4){
 const a=rows.slice().reverse(),w=cols<=5?395:width(),h=275,x0=44,right=w-14,lo=Math.min(-1,...a.map(r=>r.z)),hi=Math.max(2,...a.map(r=>r.z)),t0=a[0]?.at,t1=a.at(-1)?.at
 const x=t=>x0+(right-x0)*(t-t0)/(t1-t0||1),y=z=>h-38-(h-54)*(z-lo)/(hi-lo)
 let b=''
 for(let i=0;i<4;i++){let z=lo+i*(hi-lo)/3;b+=line(x0,y(z),right,y(z))+label(0,y(z)+4,num(z,1))}
 for(const z of [gate,bar])if(z>=lo&&z<=hi)b+=line(x0,y(z),right,y(z),'#858585',1,'5 4')
 if(id==='trajectory'&&a.length>1)b+=path(a.map(r=>[x(r.at),y(r.z)]),'#999',1.3)
 if(a.length)b+=label(x0,h-6,date(t0))+label(right,h-6,date(t1)+' UTC','end')+map(a,r=>dot(x(r.at),y(r.z),win(r)?'var(--good)':r.phase==='sequential'?'var(--cool)':'var(--bad)',tip(r),r,3.6))
 return panel(id,title,cols,'Log evidence determines promotion. Dashed lines show historical gate and confirmation thresholds.',(a.length?svg(w,h,b,title):empty))
}
function timeline(cols){
 const cutoff=S.period==='all'?0:now-3600*+S.period
 const rows=R.filter(r=>r.at>=cutoff&&r.head_version_id&&r.status!=='infra')
 const live=L.filter(r=>r.status==='running'&&r.start>=cutoff)
 const start=Math.min(now,...rows.map(r=>r.start||r.at),...live.map(r=>r.start))
 const groups=Object.entries(Object.groupBy(rows,r=>short(r.head_version_id)+' '+gpu(r))).sort((a,b)=>b[1].length-a[1].length)
 const lanes=groups.slice(0,S.moreLanes?groups.length:5)
 const w=innerWidth<660?385:675,left=innerWidth<660?108:128,right=w-30,x=t=>left+(right-left)*(t-start)/(now-start||1),h=lanes.length*38+88
 let s=''
 for(let i=0;i<4;i++){
  const t=start+(now-start)*i/3
  s+=line(x(t),25,x(t),h-30)+label(x(t),h-7,time(t).slice(-5),i===0?'start':i===3?'end':'middle')
 }
 lanes.forEach(([k,arr],i)=>{
  const y=49+38*i
  s+=label(0,y+4,k)+line(left,y,right,y)+label(w,y+4,arr.length,'end')
  s+=map(arr.sort((a,b)=>Number(win(a))-Number(win(b))), (r,j)=>{
   const pos=y+j%7*3-9,color=r.crown==='crowned'?'var(--warm)':win(r)?'var(--good)':gpu(r)==='H200'?'#ac99bc':'#abadab'
   return '<g '+hit(tip(r),r)+'>'+line(Math.min(x(r.start||r.at),x(r.at)-2),pos,x(r.at),pos,color,win(r)?4:2)+'</g>'
  })
 })
 const seen=new Set()
 for(const r of [...rows].reverse()){
  if(seen.size&&!seen.has(r.head_version_id))s+=line(x(r.at),22,x(r.at),h-28,'#aaa',1,'3 4')
  seen.add(r.head_version_id)
 }
 s+=map(K.filter(k=>k.at>=start),k=>line(x(k.at),22,x(k.at),h-28,'var(--warm)',1.4)+dot(x(k.at),18,'var(--warm)','Crown · UID '+k.uid+' · '+date(k.at),k,4))
 s+=line(right,22,right,h-28,'var(--cool)')+label(right,14,'Now','end')
 return panel('timeline','Evaluation timeline',cols,'The busiest lanes by head and GPU. Dashed lines mark head changes.',rail(tab('period',{'6':'6h','24':'24h','72':'72h',all:'All'}),'<small>'+live.length+' running · '+rows.filter(win).length+' wins</small>',groups.length>5?toggle('moreLanes',S.moreLanes?'Top five':'All lanes'):'')+svg(w,h,s,'Evaluation durations')+'<div class="legend">UTC · H200 / B300 <span class="good">Won</span><span style="color:var(--warm)">Crowned</span></div>'+rail(...live.map(r=>ev(r,'Running · UID '+r.uid+' · '+short(r.head_version_id)+' →'))))
}
function funnel(){
 const heads=Object.groupBy(J,r=>r.head_version_id)
 for(const r of L)heads[r.head_version_id]??=[]
 const data=Object.entries(heads).map(([head,a])=>{
  const gates=a.filter(r=>r.phase==='gate'),passed=a.filter(r=>r.phase==='confirm'&&win(r))
  return {head,live:D.running.filter(r=>r.head_version_id===head),vs:[gates.length,gates.filter(win).length,passed.length,a.filter(r=>r.crown==='crowned').length]}
 })
 data.sort((a,b)=>Number(b.head===D.head.version_id)-Number(a.head===D.head.version_id)||b.vs[0]-a.vs[0])
 const total=i=>data.reduce((sum,r)=>sum+r.vs[i],0),largest=Math.max(1,...data.map(d=>d.vs[0]))
 return panel('funnel','Selection funnel',5,total(2)+' confirmations passed across '+total(1)+' gate wins. Select a head to inspect its evaluations.',table(['Head','Gates','Wins','Passed','Crowned'],map(data.slice(0,S.allHeads?data.length:4),({head,live,vs})=>{
 return row([short(head),...vs.map((n,i)=>{
 const scale=i?vs[i-1]:largest,rate=scale?n/scale:0
 return (i===3&&live.length&&!n?'<span class="blue">'+live.length+' '+esc(live[0].phase.slice(0,3))+' live</span>':n+(i&&scale?' <small>'+pct(rate,0)+'</small>':''))+'<div class="track"><b style="width:'+Math.min(100,rate*100)+'%"></b></div>'
 })],'head',head)
 }))+(data.length>4?toggle('allHeads',S.allHeads?'Recent heads':'All '+data.length+' heads'):''))
}
function swarm(cols){
 const rows=J.filter(r=>r.phase!=='confirm'&&r.pass_rate!=null)
 const a=rows.filter(r=>S.pass==='all'||(S.pass==='win'?win(r):gpu(r)===S.pass))
 const values=rows.map(r=>r.pass_rate).sort((a,b)=>a-b),q=p=>values[Math.round(p*(values.length-1))]
 const base=mean(rows.map(r=>r.king_pass_rate).filter(Number.isFinite))
 const low=Math.min(q(.03),base),high=Math.max(q(1),base),pad=Math.max(.004,(high-low)*.08)
 const lo=low-pad,hi=high+pad,w=cols<=5?395:width(),x=v=>30+(w-60)*Math.max(0,(v-lo)/(hi-lo)),bins={}
 const points=a.map(r=>{let bin=Math.round(x(r.pass_rate)/10),i=bins[bin]||0;bins[bin]=i+1;return [r,bin,i]})
 const h=Math.max(235,Math.max(0,...Object.values(bins))*10+80)
 let b='<rect x="'+x(q(.25))+'" width="'+(x(q(.75))-x(q(.25)))+'" y="23" height="'+(h-58)+'" fill="var(--tile)"/>'+line(x(q(.5)),25,x(q(.5)),h-35)+line(x(base),25,x(base),h-35,'#222',1,'3 4')+label(x(base),14,pct(base),'middle')
 b+=map(points,([r,bin,i])=>dot(bin*10,h/2+(i-(bins[bin]-1)/2)*10,r.pass_rate>=base?'var(--good)':'var(--bad)',tip(r)+' · '+pct(r.pass_rate)+' vs '+pct(r.king_pass_rate),r,4))
 for(let i=0;i<5;i++)b+=label(x(lo+(hi-lo)*i/4),h-10,(!i&&q(0)<lo?'≤':'')+pct(lo+(hi-lo)*i/4,0),'middle')
 return panel('rates','Pass rates',cols,'Gate and sequential tests. The dashed line marks the mean king pass rate. Shading covers the middle 50%.',rail(tab('pass',{all:'All '+rows.length,win:'Wins '+rows.filter(win).length,H200:'H200',B300:'B300'}))+(a.length?svg(w,h,b,'Pass rates')+kv('King '+pct(base),'Best '+pct(q(1))):empty))
}
function sphere(cols=4){
 return panel('sphere','Subnet sphere',cols,'Each point is a registered neuron. Drag to rotate or select a miner.',rail(tab('net',{all:'All '+N.length,kings:'Kings '+K.length,live:'Live '+L.length}))+'<canvas id="sky" aria-label="Rotating subnet. All UIDs accessible in the miner directory."></canvas>'+go('miner','Miner directory →'))
}
function animate(){
 stopSphere()
 const el=$('#sky');if(!el)return
 const ctx=el.getContext('2d'),gold=new Set(K.map(k=>k.uid)),blue=new Set(L.map(k=>k.uid))
 const list=N.map((r,i)=>{const y=1-2*(i+.5)/N.length;return {y,r:Math.sqrt(1-y*y),a:i*2.399963,uid:r.uid}}).filter(p=>S.net==='all'||(S.net==='live'?blue:gold).has(p.uid))
 let a=0,last=0,raf,visible=false,start=null,points=[],drag=false
 function draw(t){
  if(!visible)return
  if(t-last>32||!t){
   if(!start&&t&&!matchMedia('(prefers-reduced-motion:reduce)').matches)a+=.005
   last=t;ctx.clearRect(0,0,700,500)
   points=list.map(p=>({...p,x:350+221*p.r*Math.cos(a+p.a),cy:250+p.y*221,z:p.r*Math.sin(a+p.a)})).sort((a,b)=>a.z-b.z)
   for(const p of points){
    const king=gold.has(p.uid),live=blue.has(p.uid)
    ctx.globalAlpha=king||live?1:.55+.42*p.z
    ctx.fillStyle=king?'#12774c':live?'#376ed9':'#222'
    ctx.beginPath();ctx.arc(p.x,p.cy,king||live?8:3.2+p.z,0,7);ctx.fill()
   }
  }
  if(t&&!matchMedia('(prefers-reduced-motion:reduce)').matches)raf=requestAnimationFrame(draw)
 }
 el.width=700;el.height=500;visible=true;draw(0);visible=false
 const obs=new IntersectionObserver(([v])=>{visible=v.isIntersecting;cancelAnimationFrame(raf);if(visible){draw(0);raf=requestAnimationFrame(draw)}});obs.observe(el)
 function near(e){let b=el.getBoundingClientRect();return points.findLast(p=>Math.hypot(p.x-(e.clientX-b.x)*700/b.width,p.cy-(e.clientY-b.y)*500/b.height)<13)}
 el.onpointerdown=e=>{start=[e.clientX,a];drag=false;el.setPointerCapture(e.pointerId)}
 el.onpointermove=e=>{if(start){drag ||=Math.abs(e.clientX-start[0])>4;a=start[1]+(e.clientX-start[0])/85;draw(0)}else{let p=near(e);el.dataset.tip=p?'UID '+p.uid:''}}
 el.onpointercancel=()=>start=null
 el.onpointerup=e=>{start=null;let p=near(e);if(!drag&&p)location.hash='miner/'+p.uid}
 stopSphere=()=>{obs.disconnect();cancelAnimationFrame(raf)}
}
function divergence(){
 const a=J.filter(r=>kl(r)>0),l=D.params.min_kl_tok,h=D.params.max_kl_tok,vs=a.map(kl),w=width(),x=n=>22+(w-52)*(Math.log(n/l)+1)/(Math.log(h/l)+2),n=vs.filter(v=>v>=l&&v<=h).length
 const b=map([l,h],v=>line(x(v),18,x(v),136,'#444',1,'3 3')+label(x(v),151,v,'middle'))+map(a,(r,i)=>dot(x(kl(r)),24+104*i/a.length,kl(r)>=l&&kl(r)<=h?'var(--good)':'var(--bad)',tip(r)+' · KL '+num(kl(r),6),r,3))
 return panel('kl','Token KL gate',6,'Divergence per token on a logarithmic scale. Dashed lines mark the permitted interval.',a.length?svg(w,160,b,'KL divergence')+stats([['Median',num(median(vs),4)],['Range',num(Math.min(...vs),4)+'–'+num(Math.max(...vs),4)],['Within bounds',n+' / '+a.length+' ('+pct(n/a.length,0)+')'],['Outside',a.length-n]]):empty)
}
const exports={}
function downloads(key,rows){
 exports[key]=rows
 return ['CSV','JSON'].map(v=>btn('download',key+':'+v,v)).join(' ')
}
function download(key,type){
 const rows=exports[key],cols=[...new Set(rows.flatMap(r=>Object.keys(r)))]
 const cell=x=>{let s=typeof x==='object'?JSON.stringify(x):String(x??'');return '"'+(typeof x==='string'&&/^[=+@-]/.test(s)?"'":'')+s.replaceAll('"','""')+'"'}
 const file=type==='JSON'?JSON.stringify(rows,null,2):[cols.map(cell).join(','),...rows.map(r=>cols.map(c=>cell(r[c])).join(','))].join('\r\n')
 let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([file],{type:type==='JSON'?'application/json':'text/csv'}));a.download='affine-'+key+'.'+type.toLowerCase();a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
const phaseName=r=>esc(r.phase)+(r.seat?.match(/-r(\d+)$/)?.[1]?' · r'+r.seat.match(/-r(\d+)$/)[1]:'')
const summaryScore=(r,n)=>scored(r)?num(r.z,n):'—'
const ratio=r=>scored(r)?pct(r.pass_rate)+' / '+pct(r.king_pass_rate):'—'
const rowTime=r=>['running','waiting'].includes(r.status)?r.start:r.at
function confirmationSummary(){
 const groups=Object.entries(Object.groupBy(J.filter(r=>win(r)&&r.phase!=='sequential'),r=>r.head_version_id)).map(([head,a])=>[head,a.filter(r=>r.phase==='confirm').length,a.filter(r=>r.phase==='gate').length,a.filter(r=>r.crown==='crowned').length]).sort((a,b)=>b[2]-a[2])
 const sum=i=>groups.reduce((total,a)=>total+a[i],0)
 return '<details id="confirmation"><summary>'+sum(1)+' confirmation passes / '+sum(2)+' gate wins · '+sum(3)+' crowned</summary>'+table(['Head','Gate wins','Passed','Pass rate','Crowned'],map(groups,([head,n,w,c])=>row([short(head),w,n,w?pct(n/w):'—',c],'head',head)))+'</details>'
}
function ledger(compact=false){
 const infra=r=>['infra','interrupted'].includes(r.status)
 let rows=(S.mode==='live'?L:R).filter(r=>S.mode==='live'||S.mode==='all'||(S.mode==='infra'?infra(r):!infra(r))).filter(r=>(!S.filter||String(r.uid)===S.filter||r.hotkey?.includes(S.filter))&&(!S.win||win(r))&&(!S.head||r.head_version_id===D.head.version_id)&&(!S.byHead||r.head_version_id===S.byHead))
 rows.sort((a,b)=>{
  if(S.sort==='z'&&scored(a)!==scored(b))return scored(a)?-1:1
  return (S.desc?-1:1)*(S.sort==='time'||!scored(a)?rowTime(a)-rowTime(b):a.z-b.z)
 })
 const tools=rail(tab('mode',{verdict:'Verdicts',live:'Live '+L.length,infra:'Infra '+R.filter(infra).length,all:'All'}),toggle('win','Wins'),btn('sort','time','UTC'+arr('time')),btn('sort','z','Z'+arr('z')))
 const count=compact?12:S.limitRows,show=rows.slice(0,count)
 let contents=map(Object.entries(compact?{all:show}:Object.groupBy(show,r=>r.head_version_id)),([head,a])=>{
 let key='hide'+head
 return (!compact?'<tr><td colspan="11">'+btn('toggle',key,(S[key]?'+ ':'− ')+'Head '+short(head)+' · '+a.length)+'</td></tr>':'')+(S[key]?'':map(a,r=>row(compact?[date(rowTime(r)),r.uid,r.phase.slice(0,3),gpu(r),summaryScore(r,2),scored(r)?tint(r.delta,signed(r.delta*100,1)):'—',strip(r),r.status]:[time(rowTime(r)),phaseName(r),uid(r.uid),gpu(r),summaryScore(r,3),delta(r),scored(r)?pct(r.pass_rate):'—',strip(r),r.crown||'—',r.status,btn('compare',r.seat,'Compare')],'inspect',r.seat,picked===r.seat?'picked':'')))
 })
 const filters=rail(toggle('head','Current head'),S.byHead?btn('head','','Clear '+short(S.byHead)):'','<input data-field="filter" type="search" placeholder="UID or hotkey" aria-label="Filter evaluations" value="'+esc(S.filter)+'">',btn('resetLedger','','Reset filters'),downloads('evaluations',rows))
 const info=compact?'':confirmationSummary()+rail('<small>'+show.filter(win).length+' wins · '+show.filter(r=>r.status==='lost').length+' losses · '+new Set(show.map(r=>r.head_version_id)).size+' heads · '+num(show.length)+' of '+num(rows.length)+' shown</small>',S.mode==='verdict'?btn('tab','mode:all','Include '+R.filter(infra).length+' infrastructure and interrupted records','link'):'')
 const compareBanner=picked?rail('<small>Comparing '+esc(picked)+' · Select another evaluation</small>',btn('pick','','Cancel')):''
 return panel('activity',compact?'Evaluations':'Evaluation ledger',12,'Open a record for per-task outcomes. Shift-click or select Compare on two records.',compareBanner+tools+(compact?'':filters)+info+table(compact?[S.mode==='live'?'Start UTC':'UTC','UID','Phase','GPU','Z','Δ pp','Outcomes','Verdict']:[S.mode==='live'?'Start UTC':'UTC','Phase','Miner','GPU','Z','Δ pp ± 95%','Pass','Outcomes','Crown','Verdict',''],contents)+'<div class="rowline">'+(compact?go('evals','All evaluations →'):rows.length>count?btn('more','limitRows','Load 80 more'):'')+'<small>KL '+D.params.min_kl_tok+' – '+D.params.max_kl_tok+'</small></div>')
}
function toggle(k,t){return '<button data-op="toggle" data-v="'+k+'" aria-pressed="'+!!S[k]+'">'+t+'</button>'}
function arr(k){return S.sort===k?(S.desc?' ↓':' ↑'):''}
function delta(r){return !scored(r)||r.delta==null?'—':tint(r.delta,signed(r.delta*100)+' ± '+num(196*r.se,2)+' pp')+(Math.abs(r.delta)<=1.96*r.se?' · includes 0':'')}
function modal(title,body){
 drawer.innerHTML='<div class="between"><h2 id="dtitle">'+esc(title)+'</h2>'+btn('close','','Close ×')+'</div>'+body
 if(!drawer.open)drawer.showModal()
 drawer.scrollTop=0
}
function compareSummary(a,b){
 const same=!!a.draw_digest&&a.draw_digest===b.draw_digest
 const A=outcomeText(a),B=outcomeText(b)
 const n=Math.min(A.length,B.length),different=Array.from(A.slice(0,n)).filter((c,i)=>c!==B[i]).length
 return table(['Metric','UID '+a.uid,'UID '+b.uid],[
 row(['Phase',phaseName(a),phaseName(b)]),row(['Head',short(a.head_version_id),short(b.head_version_id)]),
 row(['Verdict',esc(a.status),esc(b.status)]),row(['Z',summaryScore(a,3),summaryScore(b,3)]),
 row(['Change',delta(a),delta(b)]),row(['Pass / king',ratio(a),ratio(b)]),row(['Tasks',num(a.n),num(b.n)])
 ].join(''))+(same&&n?'<h3>Shared draw</h3><p>'+num(different)+' outcomes differ across '+num(n)+' shared positions. Only positions present in both records are compared.</p><canvas tabindex="0" aria-label="Differences in shared outcomes" id="diff"></canvas>':'<p>No matching task draw with published letters. Compare aggregate results only.</p>')
}
// Interrupted evaluations can publish an empty array instead of a string.
function outcomeText(row){
 const raw=row.candidate_outcomes
 return typeof raw==='string'?raw:Array.isArray(raw)&&raw.every(x=>typeof x==='string'&&/^[PFCE]$/.test(x))?raw.join(''):''
}
function inspect(r,second){
 if(!r)return
 let heat=[]
 const cards=map([r,second].filter(Boolean),(v,i)=>{
 let seq=v.phase==='sequential',letters=outcomeText(v)
 heat.push(letters)
 return '<h3>'+uid(v.uid)+' · '+phaseName(v)+' / '+esc(v.status)+' · '+time(rowTime(v))+' UTC</h3>'+stats([[seq?'ln λ / L':'z / threshold',!scored(v)?'—':seq?num(v.ln_lambda,3)+' / '+(v.sequential?.L??D.rules.sequential_params.L):num(v.z,3)+' / '+(v.phase==='gate'?gate:bar)],['Δ pp ± 95%',delta(v)],['GPU',gpu(v),esc(v.gpu_name)],['Elapsed',v.wall_s!=null?num(v.wall_s/3600,2)+' h':v.status==='running'?age(v.start):'—'],['Token KL',num(kl(v),5),D.params.min_kl_tok+' – '+D.params.max_kl_tok],['Tasks',num(v.n)],['Pass / king',ratio(v)],['Cap / king',pct(v.cap_hit?.rate)+' / '+pct(v.cap_hit?.null_rate)],['Head',short(v.head_version_id)],['Crown',esc(v.crown)]])+'<p>'+esc(v.reason)+' '+esc(v.note||'')+'</p>'+(seq&&scored(v)?kv('Futility · ln '+num(v.sequential?.K??10)+' ≈ '+num(Math.log(v.sequential?.K??10),3),num(v.ln_fut,3)+' · z '+num(v.z,3)+' · stopped at '+num(v.stopped_at_look)):'')+
 (letters?'<h3>Task outcomes</h3><p>Raw outcomes for '+num(letters.length)+' tasks. These counts differ from the scoring estimator.</p><div class="legend">'+map(Object.keys(colors),k=>'<span style="color:'+colors[k]+'">'+k+' '+num(letters.split(k).length-1)+'</span>')+'</div><canvas id="heat'+i+'" tabindex="0" aria-label="Task outcomes. Use left or right arrows."></canvas>':'<p>No per-task record published.</p>')+
 '<div class="rowline">'+(D.roll.seats.some(f=>f.seat===v.seat)?btn('roll',v.seat,'View rollouts'):'')+btn('compare',v.seat,'Compare with another')+downloads('seat'+i,[v])+'</div><details><summary>Full record</summary><pre>'+esc(JSON.stringify(v,null,2))+'</pre></details>'
 })
 modal(second?'Compare evaluation seats':'Evaluation · UID '+r.uid,'<div id="readtask" class="micro" aria-live="polite">P pass · F fail · C capped · E error. Select a cell to pin.</div>'+(second?compareSummary(r,second):'')+cards)
 let pin=false
 const brushes=[]
 function paint(id,s,diff=false){
 const el=$(id);if(!el)return
 const cols=innerWidth<620?40:80,ctx=el.getContext('2d')
 el.width=cols*16;el.height=Math.max(1,Math.ceil(s.length/cols))*16
 for(let i=0;i<s.length;i++){
 ctx.fillStyle=diff?(heat[0][i]===heat[1][i]?'#ddd':'#151515'):colors[s[i]]||'#ddd';ctx.fillRect(i%cols*16,Math.floor(i/cols)*16,14,14)
 }
 const source=ctx.getImageData(0,0,el.width,el.height)
 let lastCell=-1
 brushes.push(index=>{
  const rect=j=>[j%cols*16,Math.floor(j/cols)*16,16,16]
  if(lastCell>=0)ctx.putImageData(source,0,0,...rect(lastCell))
  if(index>=s.length){lastCell=-1;return}
  lastCell=index
  const [x,y]=rect(index)
  ctx.strokeStyle='#111';ctx.lineWidth=3;ctx.strokeRect(x+2,y+2,12,12)
  ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.strokeRect(x+4,y+4,8,8)
 })
 let at=0
 function read(i){at=Math.max(0,Math.min(s.length-1,i));brushes.forEach(fn=>fn(at));$('#readtask').textContent='Position '+at+' · '+heat.map(x=>x[at]||'—').join(' → ')+(pin?' · pinned':'')}
 function pos(e){let b=el.getBoundingClientRect();return Math.floor((e.clientX-b.x)/b.width*cols)+cols*Math.floor((e.clientY-b.y)/b.height*el.height/16)}
 el.onpointermove=e=>{if(!pin)read(pos(e))}
 el.onclick=e=>{pin=!pin;read(pos(e))}
 el.onkeydown=e=>{
  const step={ArrowLeft:-1,ArrowRight:1,ArrowDown:cols,ArrowUp:-cols}[e.key]
  if(step){e.preventDefault();read(at+step)}
  if(['Enter',' '].includes(e.key)){e.preventDefault();pin=!pin;read(at)}
 }
 }
 heat.forEach((s,i)=>paint('#heat'+i,s))
 if(second)paint('#diff',heat[0].slice(0,heat[1].length),true)
}
function status(){return grid(race(),scatter(),timeline(7),funnel(),sphere(6),swarm(6),ledger(true))}
function evals(){return grid(timeline(7),scatter(J,'scatter','Z-score distribution',5),divergence(),swarm(6),ledger())}
function kings(){
 const first=K[0],last=K.at(-1)
 const lineage=D.lineage.map(k=>{
  const match=J.find(r=>r.uid===k.uid&&r.hotkey===k.hotkey&&win(r)&&Math.abs(k.z-r.z)<1e-8)
  const active=K.find(r=>r.uid===k.uid)
  return {...match,...k,at:k.applied_at,seat:match?.seat,rank:active?.rank,share:active?.share,old:!active}
 })
 const old=lineage.filter(k=>k.old)
 const records=[...K,...old].sort((a,b)=>a.at-b.at)
 const times=[...new Set([...K,...lineage].map(k=>k.at).filter(Boolean))].sort((a,b)=>a-b)
 const gaps=times.slice(1).map((t,i)=>(t-times[i])/3600).filter(n=>n>=.5).sort((a,b)=>a-b)
 const cadence=gaps[Math.floor(gaps.length/2)],slots=D.params.kings_window||K.length,rate=M.minersTaoPerDay/slots
 const w=innerWidth<660?365:530,x=t=>85+(t-last.at)/(now-last.at||1)*(w-145),h=K.length*28+45
 let s=map([0,.25,.5,.75,1],f=>{
  const t=last.at+(now-last.at)*f
  return line(x(t),3,x(t),h-34)+(w<400&&f%0.5?'':label(x(t),h-12,f===1?'Now':date(t),'middle'))
 })+map(K,(k,i)=>{
  const y=18+i*28
  return '<g role="button" tabindex="0" '+hit('UID '+k.uid+' · '+time(k.at)+' · '+age(k.at),k)+'>'+label(0,y+4,k.uid)+label(36,y+4,age(k.at))+line(x(k.at),y,w-60,y,k===last?'var(--bad)':'var(--graph)',12)+label(w-1,y+4,k===last?'Exit 1':'z '+num(k.z,2),'end')+'</g>'
 })
 const peak=records.reduce((a,b)=>a.z>b.z?a:b)
 const X=(k,i)=>32+(w-74)*(S.seq==='order'?i/(records.length-1||1):(k.at-records[0].at)/(first.at-records[0].at||1)),Y=v=>236-181*v/Math.max(peak.z,gate)
 const cut=X(last,records.indexOf(last))
 const used=[]
 let chart='<rect x="'+cut+'" y="27" height="209" width="'+(w-cut-28)+'" fill="var(--tile)"/>'+label(w-18,14,'Peak '+num(peak.z,2)+' · UID '+peak.uid,'end')+map([0,gate,bar],n=>line(26,Y(n),w-10,Y(n),'#aaa',1,'3 3')+label(0,Y(n)+4,n))+path(records.map((k,i)=>[X(k,i),Y(k.z)]),'#999')+map(records,(k,i)=>{
  const cx=X(k,i),cy=Y(k.z),color=k.old?'#979792':k===last?'var(--bad)':'#161616'
  const show=used.every(v=>cx-v>25)
  if(show)used.push(cx)
  return '<g tabindex="0" role="button" data-op="'+(k.seat?'inspect':'lineage')+'" data-v="'+esc(k.seat||k.uid)+'" '+hit('UID '+k.uid+' · z '+num(k.z,3)+' · '+date(k.at))+'>'+line(cx,cy,cx,236,'#ccc')+dot(cx,cy,color,'UID '+k.uid+' · '+time(k.at),null,4.6)+(show?label(cx,257,k.uid,'middle'):'')+'</g>'
 })
 const rows=S.ledger==='active'?K:lineage
 const onHead=D.running.filter(r=>r.head_version_id===D.head.version_id).length
 const ledger=table(['Slot','UID','Z score','Paired Δ ± 95%','Pass / king','GPU','Outcomes','Crowned UTC','Share · rate','Crowns left'],map(rows,(k,i)=>{
  const remaining=k.rank?K.length+1-k.rank:0
  const mini=(value,percent)=>value+'<div class="track"><b style="width:'+percent+'%"></b></div>'
  return row([S.ledger==='active'?'#'+k.rank:esc(k.round_id),uid(k.uid),mini(num(k.z,2),100*k.z/peak.z),delta(k),ratio(k),gpu(k),strip(k),date(k.at)+' · '+age(k.at),k.share?pct(k.share,0)+' · '+num(M.minersTaoPerDay*k.share,2)+' τ/d':'—',remaining?mini(remaining===1?'Next out':remaining,100*remaining/K.length):'—'],k.seat?'inspect':'lineage',k.seat||k.uid)
 }))
 return stats([['Reigning king',uid(first.uid),'z '+num(first.z,2)+' · '+signed(first.delta*100)+' pp · '+age(first.at)],['Next eviction',uid(last.uid),age(last.at)+' · '+onHead+' live on this head'],['Median cadence',num(cadence,1)+' h',num(cadence*slots/24,1)+' days implied'],['Per slot',num(rate,2)+' τ/d','$'+num(rate*M.taoUsd,2)+'/day · estimate'],['Signal strength','z '+num(mean(K.map(k=>k.z)),2),'Mean '+signed(mean(K.map(k=>k.delta))*100)+' pp']])+
 grid(panel('tenure','Payout tenure',6,'From each promotion to the snapshot. Red marks the next exit.',svg(w,h,s,'Payout tenure')),panel('cadence','Crown cadence',6,records.length+' promotions. Grey marks earlier lineage records. Shading marks the active window.',rail(tab('seq',{order:'Promotion order',time:'Time'}))+svg(w,277,chart,'Chronology of z-scores')+'<details><summary>How cadence is measured</summary><p>Distinct timestamps from both histories, excluding gaps under 30 minutes. The upper median gap times '+slots+' estimates the window.</p></details>'))+
 '<br>'+panel('rewards','Payout ledger',12,(lineage.length-old.length)+' of '+K.length+' paid UIDs also appear in the mining lineage. Active scores reflect winning evaluations. Lineage scores come from the mining history.',rail(tab('ledger',{active:'Active ('+K.length+')',old:'Lineage ('+lineage.length+')'}),downloads('kings',rows))+ledger)+
 '<p>Legacy confirmations · '+D.legacy.paid+' paid of '+D.legacy.n+' ('+pct(D.legacy.rate,0)+') · '+go('v1','V1 archive')+'</p>'
}
function benches(){
 const id=S.bench,reference=D.bench.find(r=>r.ref),cols=Object.keys(D.cols)
 const list=D.bench.filter(r=>!r.ref).slice(0,S.older?undefined:30),latest=list.slice(0,8)
 const ref=reference.cells[id]?.score,scores=latest.map(r=>r.cells[id]?.score).filter(Number.isFinite)
 const w=innerWidth<650?375:810,left=w<400?65:140,right=w-47,lo=Math.min(ref,...scores)-.02,hi=Math.max(ref,...scores)+.02
 const x=v=>left+(v-lo)/(hi-lo)*(right-left),base=x(ref),bottom=30+latest.length*32
 const wins=r=>cols.filter(k=>r.cells[k]?.score>reference.cells[k]?.score).length
 const plot=map([0,.25,.5,.75,1],t=>{
  const value=lo+t*(hi-lo)
  return line(x(value),24,x(value),bottom)+label(x(value),bottom+18,pct(value,0),'middle')
 })+line(base,22,base,bottom,'var(--graph)',1.3)+label(base,14,'Qwen '+pct(ref),base>(w-95)?'end':'middle')+
 map(latest,(r,i)=>{
  const c=r.cells[id],y=46+i*32
  const name=label(0,y+4,w<400?r.label.slice(0,7):r.label)+line(left,y,right,y)
  if(!c)return name+label(right,y+4,'—','end')
  const delta=(c.score-ref)*100,color=delta>0?'var(--good)':delta<0?'var(--bad)':'var(--dim)',pos=x(c.score)
  const tip=r.label+' · '+pct(c.score,2)+' · '+signed(delta)+' pp vs '+reference.label+' · ±'+num(196*c.se,1)+' pp'
  return '<g role="button" tabindex="0" aria-label="'+esc(tip)+'" data-op="benchrow" data-v="'+esc(r.label)+'" '+hit(tip)+'>'+name+line(base,y,pos,y,color,2.5)+dot(pos,y,color,tip,null,4)+label(pos+(delta<0?-8:8),y+4,signed(delta,1),delta<0?'end':'start')+'<rect x="0" y="'+(y-15)+'" width="'+w+'" height="30" fill="transparent"/></g>'
 })
 const val=r=>S.metric==='avg'?r.avg:r.cells[S.metric]?.score
 const rows=[reference,...list.sort((a,b)=>{
  const direction=S.direction||1
  if(S.metric==='model')return b.label.localeCompare(a.label)*direction
  if(val(a)==null||val(b)==null)return Number(val(a)==null)-Number(val(b)==null)
  return (val(b)-val(a))*direction
 })]
 function cell(c,baseline){
  if(c?.score==null)return '—'
  const margin=baseline==null?null:(c.score-baseline)*100
  const tip=(c.samples?num(c.n)+' problems · '+num(c.samples)+' samples':'Unweighted mean')+(margin==null?'':' · '+signed(margin)+' pp vs Qwen')
  return '<span class="measurement '+(margin>0?'ahead':margin<0?'behind':'')+'" '+hit(tip)+'>'+pct(c.score,1)+(S.noSE?'':'<small>±'+num(c.se*196,1)+'</small>')+'</span>'
 }
 const rowsOut=rows.map(r=>({model:r.label,avg:r.avg,...Object.fromEntries(cols.flatMap(k=>['score','se','samples','n'].map(key=>[k+'_'+key,r.cells[k]?.[key]??null])))}))
 const tableBody=map(rows,r=>row([esc(r.label)+(r.ref?' <small>Reference</small>':''),cell(r.avg==null?null:{score:r.avg,se:Math.sqrt(Object.values(r.cells).reduce((a,c)=>a+c.se**2,0))/cols.length},r.ref?null:reference.avg),...cols.map(k=>cell(r.cells[k],r.ref?null:reference.cells[k]?.score))],'benchrow',r.label,r.ref?'pinned':''))
 return grid(panel('suite','Performance by suite',8,'Difference in percentage points from '+reference.label+'. Select a checkpoint for sample counts.',rail(tab('bench',D.cols))+svg(w,bottom+30,plot,'Scores relative to Qwen for '+D.cols[id])),panel('beats','Suites ahead',4,'Wins across ten suites. Ties and missing scores are excluded from wins.',map(latest,r=>lane(r.label,wins(r)+'/10',wins(r),10,'benchrow',r.label))+'<p>Green marks higher scores. Red marks lower scores.</p>'))+
 '<br>'+panel('scores','Benchmark matrix',12,'Only complete checkpoints receive an average. Updated '+time(D.benchAt)+' UTC.',rail(btn('toggle','noSE',S.noSE?'Show ± 1.96 SE':'Hide ± 1.96 SE'),D.bench.length>31?btn('toggle','older',S.older?'Latest 30':'Include '+(D.bench.length-31)+' older checkpoints'):'',downloads('benchmarks',rowsOut))+table(['model','avg',...cols].map(k=>btn('metric',k,(D.cols[k]||k)+(k===S.metric?(S.direction===-1?' ↑':' ↓'):''),'bare')),tableBody,'matrix'))
}
function immunity(n){
 if(!n?.regBlock)return '—'
 let left=n.regBlock+M.immunityBlocks-M.block
 return left>0?num(left)+' blocks':'Passed'
}
function savedMiner(){
 try{return localStorage.getItem('affine-dashboard-miner')}catch{return null}
}
function miners(){
 const records=Object.groupBy(R,r=>r.uid),running=Object.groupBy(L.filter(r=>r.status==='running'),r=>r.uid)
 const registered=new Map(N.map(r=>[r.uid,r]))
 const all=Array.from(new Set([...registered.keys(),...K.map(r=>r.uid),...R.map(r=>r.uid),...L.map(r=>r.uid)]),id=>{
  const n=registered.get(id),a=records[id]||[],scores=a.filter(scored),k=K.find(k=>k.uid===id),live=running[id]?.[0]
  return {...n,uid:id,hotkey:n?.hotkey||a[0]?.hotkey||live?.hotkey||'',best:scores.length?Math.max(...scores.map(r=>r.z)):null,latest:a[0],wins:scores.filter(win).length,total:scores.length,live,k}
 })
 const active=n=>n.k||n.live||n.latest,query=S.miners.trim().toLowerCase()
 const list=all.filter(n=>query?String(n.uid).startsWith(query)||n.hotkey.toLowerCase().includes(query):S.directory==='all'||(S.directory==='kings'?n.k:S.directory==='running'?n.live:active(n)))
 list.sort((a,b)=>S.order==='uid'?a.uid-b.uid:S.order==='recent'?(b.latest?.at||0)-(a.latest?.at||0):(b[S.order]??-99)-(a[S.order]??-99)||(a.k?.rank??99)-(b.k?.rank??99)||a.uid-b.uid)
 const slot=M.minersTaoPerDay/(D.params.kings_window||K.length),saved=savedMiner(),target=list.find(n=>String(n.uid)===query)||list[0]
 const live=L.filter(r=>r.status==='running')
 return stats([['Metagraph',num(N.length),all.filter(active).length+' active UIDs'],['Paid slot',num(slot,2)+' τ/d','$'+num(M.taoUsd*slot,2)+' estimated'],['GPU seats',live.length+' running',D.waiting.length+' waiting'],['Registration',num(M.regTao,3)+' τ',num(M.immunityBlocks)+' blocks · '+num(M.immunityBlocks*M.secPerBlock/3600,1)+' h'],['Evaluation fee',F.amount+' γ',F.accounts+' accounts · '+num(F.balance)+' γ balance']])+
 panel('directory','Miner directory',12,'Search all miners by UID or hotkey. Select a row for the full history or a hotkey to copy it.',
 rail('<input type="search" data-field="miners" placeholder="UID or hotkey" aria-label="Miner lookup" value="'+esc(S.miners)+'">',target?btn('miner',target.uid,'Open dossier','solid'):'','<small>'+list.length+' miners</small>',saved&&/^\d+$/.test(saved)?btn('miner',saved,'Saved UID '+saved):'')+
 rail(tab('directory',{active:'Active '+all.filter(active).length,running:'In flight '+Object.keys(running).length,kings:'Kings '+K.length,all:'All '+all.length}),' &nbsp; ',tab('order',{best:'Best z',recent:'Recent',emission:'Emission',uid:'UID'}))+
 table(['UID','Hotkey','Status','Best z','Wins / tests','Last evaluation','Emission','Immunity'],map(list.slice(0,S.limit),n=>row([n.uid,btn('copy',n.hotkey,short(n.hotkey)+'…','link'),n.k?'King #'+n.k.rank:n.live?'Running · '+esc(n.live.phase):n.total?'Scored':n.latest?'Unscored':'Registered',num(n.best,2),n.wins+' / '+n.total,n.latest?ev(n.latest,n.latest.phase+' · '+age(n.latest.at)):'—',num(n.emission,2)+' α',immunity(n)],'miner',n.uid)))+(list.length>S.limit?btn('more','limit','Load '+Math.min(list.length-S.limit,100)+' more'):'') )+'<br>'+
 grid(panel('gpu','Live GPU seats',7,'Current validator work assigned to miners.',table(['Miner','Phase','Head','Elapsed'],map(live,r=>row([uid(r.uid),r.phase,short(r.head_version_id),age(r.start)],'miner',r.uid)))),panel('economics','Slot economics',5,'Registration costs about '+num(24*M.regTao/slot,1)+' hours of one slot’s estimated emission.',kv('Daily slot estimate',num(slot,2)+' τ')+kv('Window',K.length+' × '+pct(1/K.length))+kv('Registration burn',num(M.regTao,3)+' τ')+kv('Evaluation fee',F.amount+' γ')))
}
function dossier(id){
 const n=N.find(n=>n.uid===id),a=R.filter(r=>r.uid===id),j=a.filter(scored),best=j.slice().sort((a,b)=>b.z-a.z)[0],k=K.find(k=>k.uid===id),live=L.filter(r=>r.uid===id)
 const key=n?.hotkey||a[0]?.hotkey||live[0]?.hotkey
 if(!key&&!k)return go('miner','← Directory')+'<p>No published record for this UID.</p>'
 const latest=a[0],match=j.find(win)||j[0],king=K[0],saved=savedMiner()===String(id)
 const threshold=r=>r.phase==='sequential'?'':r.phase==='gate'?' / '+gate:' / '+bar
 const older=a.some(r=>r.hotkey!==key)
 const actions=rail(btn('remember',id,saved?'Forget saved UID':'Remember on this browser'),btn('copy',location.href,'Copy link'),match&&king?.seat&&king.uid!==id?btn('vs',match.seat,'Compare with UID '+king.uid+' →','solid'):'')
 return go('miner','← Directory')+'<p class="micro">'+esc(key)+'</p>'+actions+
 map(live,r=>kv('UID '+id+' · '+esc(r.status),ev(r,esc(r.phase)+' · '+short(r.head_version_id)+' · '+age(r.start)+' →')))+
 stats([['Payout slot',k?'#'+k.rank+' of '+K.length:'—',k?pct(k.share)+' · '+num(k.share*M.minersTaoPerDay,2)+' τ/day · '+(K.length+1-k.rank)+' crowns left':'Outside window'],['Best z',best?num(best.z,3)+threshold(best):'—',best?date(best.at)+' · '+best.phase+' · '+best.status:'No score'],['Record',j.filter(win).length+'W · '+j.filter(r=>!win(r)).length+'L',a.length+' seats · '+(a.length-j.length)+' unscored'],['Emission',num(n?.emission,2)+' α','Rank '+num(n?.emissionRank)+' of '+num(N.length)],['Stake',num(n?.stake)+' α',pct(n?.incentive)+' incentive'],['Immunity',immunity(n),'Block '+num(n?.regBlock)]])+
 (older?'<p>This UID has had multiple hotkeys. Chain metrics apply to the current registration. Earlier evaluations are marked below.</p>':'')+
 (j.length?scatter(j,'trajectory','Score trajectory',12):'')+'<br>'+panel('seats','Evaluation history',12,'Select a seat to inspect. Shift-click another to compare.',table(['UTC','Phase','GPU','Z / bar','Δ pp','Pass / king','KL','N','Strip','Result'],map(a,r=>row([date(r.at),phaseName(r)+(r.hotkey!==key?' · prior key':''),gpu(r),summaryScore(r,3)+(scored(r)?threshold(r):''),delta(r),ratio(r),num(kl(r),4),num(r.n),strip(r),r.crown||r.status],'inspect',r.seat)))+
 (latest?rail('<small>Latest Δ '+delta(latest)+' · Hotkey '+short(latest.hotkey)+' · LoRA '+short(latest.lora_hash)+'</small>',D.roll.seats.some(f=>f.seat===latest.seat)?btn('roll',latest.seat,'Inspect rollout →'):''):''))
}
function candles(rows,step){
 if(step===1)return rows
 const result=[]
 for(let i=0;i<rows.length;i+=step){
  const bars=rows.slice(i,i+step),first=bars[0],last=bars.at(-1)
  result.push({t:first.t,block:last.block,o:first.o,c:last.c,h:Math.max(...bars.map(c=>c.h)),l:Math.min(...bars.map(c=>c.l)),vol:bars.reduce((sum,c)=>sum+c.vol,0),taoUsd:last.taoUsd})
 }
 return result
}
function series(reg=false){
 const span=+(reg?S.reg:S.span),all=reg?M.regPoints:D.quotes.candles,end=all.at(-1)?.t
 if(!end)return empty
 const step=reg||S.kind==='area'?1:span===7?2:span===30?6:1
 let a=candles(all.filter(c=>c.t>=end-span*86400),step)
 if(span===90){
  const days=candles(all,24)
  a=[...D.long.filter(c=>c.t<days[0].t-43200).map(c=>({...c,vol:null})),...days]
 }
 const w=reg?390:width(),h=reg?208:246,y0=14,low=Math.min(...a.map(c=>c.l)),high=Math.max(...a.map(c=>c.h)),start=a[0].t
 const x=t=>60+(w-81)*(t-start)/(end-start||1),y=v=>y0+h*(high-v)/(high-low||1),maxVol=Math.max(1,...a.map(c=>c.vol||0)),dec=reg?3:5
 const ma=a.length>=40?20:Math.max(5,Math.floor(a.length/4)),last=reg?a.at(-1).c:M.alphaTao??a.at(-1).c
 const average=a.map((c,i)=>i<ma-1?null:mean(a.slice(i+1-ma,i+1).map(v=>v.c)))
 const open=reg?a[0].c:a[0].o,change=open?(last/open-1)*100:null
 let body=map([0,1,2,3],i=>line(56,y0+i*h/3,w-10,y0+i*h/3)+label(0,y0+i*h/3+3,num(high-(high-low)*i/3,dec)))
 const pts=a.map(c=>[x(c.t),y(c.c)])
 if(S.kind==='area'||reg)body+='<polygon fill="#999" fill-opacity=".12" points="60,'+(h+y0)+' '+pts.map(p=>p.join(',')).join(' ')+' '+x(a.at(-1).t)+','+(h+y0)+'"/>'+path(pts,'#191919',1.4)
 const descriptions=[]
 body+=map(a,(c,i)=>{
  const cross=x(c.t),color=c.c>=c.o?'var(--good)':'var(--bad)',dx=Math.min(i?cross-x(a[i-1].t):Infinity,i<a.length-1?x(a[i+1].t)-cross:Infinity,(w-81)/Math.max(1,a.length-1)*2)
  descriptions.push(date(c.t)+' UTC · '+(reg?'':'O '+num(c.o,dec)+' · ')+'H '+num(c.h,dec)+' · L '+num(c.l,dec)+' · C '+num(c.c,dec)+(reg?'':' · Vol '+(c.vol==null?'unavailable':num(c.vol,2)+' τ')+(S.ma&&average[i]!=null?' · MA'+ma+' '+num(average[i],5):'')))
  let mark=!reg&&S.kind==='ohlc'?line(cross,y(c.h),cross,y(c.l),color)+'<rect x="'+(cross-dx*.33)+'" y="'+Math.min(y(c.o),y(c.c))+'" width="'+(dx*.66)+'" height="'+Math.max(1,Math.abs(y(c.o)-y(c.c)))+'" fill="'+color+'"/>':''
  if(!reg&&c.vol!=null)mark+=line(cross,323,cross,323-c.vol*46/maxVol,color,dx*.74)
  return mark
 })
 if(!reg&&S.ma)body+=path(a.flatMap((c,i)=>average[i]==null?[]:[[x(c.t),y(average[i])]]),'var(--cool)',1.5)
 body+=map(a,(c,i)=>{
  const left=i?(x(a[i-1].t)+x(c.t))/2:55,right=i<a.length-1?(x(c.t)+x(a[i+1].t))/2:w-10
  return '<rect class="cross" data-i="'+i+'" data-x="'+x(c.t)+'" x="'+left+'" y="0" width="'+(right-left)+'" height="'+(reg?226:324)+'" fill="transparent" '+hit(descriptions[i])+'/>'
 })
 body+=map(K.filter(k=>k.at>=start&&k.at<=end),k=>'<g '+hit('Crown · UID '+k.uid+' · '+time(k.at),k)+'>'+line(x(k.at),10,x(k.at),h+14,'var(--warm)',1,'3 4')+'</g>')
 const H=reg?260:354
 body+=label(58,H-7,date(start))+label(w-8,H-7,date(end)+' UTC','end')
 if(!reg)body+=label(0,315,'Vol τ')
 const marker=Math.max(0,Math.min(100,100*(last-low)/(high-low||1)))
 const note=span===90?'<p>'+(D.long.length?'Earlier history uses three-day chain samples. Volume covers the most recent 30 days.':'Older history unavailable. Showing the last 30 days.')+'</p>':''
 const output='<div class="chart-read"><output>'+esc(descriptions.at(-1))+'</output><input type="range" aria-label="'+(reg?'Registration':'Price')+' observation" min="0" max="'+(a.length-1)+'" value="'+(a.length-1)+'"></div>'
 return rail(reg?tab('reg',{'1':'1d','7':'7d','30':'30d'}):tab('span',{'1':'24h','7':'7d','30':'30d','90':'90d'}),reg?downloads('registration',a):tab('kind',{area:'Area',ohlc:'OHLC'})+toggle('ma','MA'+ma))+
 '<div class="rowline micro">'+tint(change,signed(change)+'%')+'<span>High '+num(high,dec)+' · Low '+num(low,dec)+'</span>'+(reg?'':'<span>Vol '+num(a.reduce((s,c)=>s+c.vol,0))+' τ</span>')+'</div>'+svg(w,H,body+'<line class="cursor" y1="8" y2="'+(H-31)+'" stroke="var(--graph)" pointer-events="none" visibility="hidden"/>',reg?'Registration cost':'Price and volume')+output+note+
 (reg?(M.currentBurn!=null?kv('Block '+num(M.block)+' · burn',num(M.currentBurn,3)+' τ'):'')+kv('Hourly · '+date(M.regAt)+' UTC',num(M.regTao,3)+' τ')+kv('Burned in 24h',num(M.regsBurned24hTao,2)+' τ')+kv('Half-life',M.burnHalfLife+' blocks')+kv('Subnet lock',num(M.networkRegTao,1)+' τ'):kv(span+'d range','<div class="rangebar"><i style="left:'+marker+'%"></i></div> <span>'+num(last,5)+' τ</span>')+kv('Off '+span+'d high',signed((last/high-1)*100)+'%')+rail(downloads('price',a)))
}
function readSeries(panel,idx){
 const rect=panel.querySelector('.cross[data-i="'+idx+'"]')
 if(!rect)return
 const line=panel.querySelector('.cursor')
 line.setAttribute('visibility','visible')
 line.setAttribute('x1',rect.dataset.x)
 line.setAttribute('x2',rect.dataset.x)
 panel.querySelector('output').textContent=rect.dataset.tip
 const slider=panel.querySelector('input[type=range]')
 slider.value=idx;slider.setAttribute('aria-valuetext',rect.dataset.tip)
}
document.addEventListener('input',e=>{if(e.target.matches('.chart-read input'))readSeries(e.target.closest('.panel'),e.target.value)})
document.addEventListener('pointermove',e=>{if(e.target.matches('.cross'))readSeries(e.target.closest('.panel'),e.target.dataset.i)})
function depth(){
 if(!(M.poolTao>0))return empty
 const max=Math.min(10000,Math.max(1000,Math.round(.14*M.poolTao/1000)*1000)),limit=Math.max(2,Math.ceil(100*max/M.poolTao))/100
 const w=390,v=t=>t/M.poolTao,x=t=>40+(w-63)*t/max,y=v=>110-v*95/limit
 let a=line(40,110,w-18,110)
 for(let sign of [-1,1]){
 const pts=Array.from({length:101},(_,i)=>[x(i*max/100),y(sign>0?v(i*max/100):-v(i*max/100)/(1+v(i*max/100)))])
 const c=sign>0?'var(--good)':'var(--bad)'
 a+='<polygon points="40,110 '+pts.map(z=>z.join(',')).join(' ')+' '+(w-18)+',110" fill="'+c+'" opacity=".09"/>'+path(pts,c)
 }
 for(let i=0;i<=100;i++)a+='<rect x="'+(x(i*max/100)-1.7)+'" y="4" width="3.5" height="206" fill="transparent" '+hit(num(i*max/100)+' τ · Buy '+signed(100*v(i*max/100))+'% · Sell '+signed(-100*v(i*max/100)/(1+v(i*max/100)))+'%')+'/>'
 for(const n of [0,max/4,max/2,max*.75,max])a+=label(x(n),233,num(n),'middle')
 for(const n of [-limit,-limit/2,0,limit/2,limit])a+=label(0,y(n)+4,pct(n,0))
 return svg(w,245,a,'Constant-product price impact')+map([100,1000,5000],n=>kv(num(n)+' τ buy',signed(100*v(n))+'%'))+kv('EMA',num(M.movingPrice,5)+' τ')
}
function allocation(rows,total){
 return '<div class="track" style="height:14px">'+map(rows,([k,v],i)=>'<b style="width:'+100*v/total+'%;opacity:'+(1-i*.21)+'" '+hit(k+' · '+pct(v/total))+'></b>')+'</div>'+map(rows,([k,v])=>kv(k,(total>1?num(v)+' α · ':'')+pct(v/total)))
}
function market(){
 const m=M,q=D.quotes,h=q.holders,one=h[0]?.share||0
 const discrepancy=m.stakedAlpha+m.poolAlpha+m.protocolAlpha-m.totalSupplyAlpha
 const balanceNote=Math.abs(discrepancy)>1?'<p>Reported components sum to '+num(Math.abs(discrepancy))+' α '+(discrepancy>0?'above':'below')+' total supply ('+pct(Math.abs(discrepancy/m.totalSupplyAlpha),2)+').</p>':''
 const v=stats([['Alpha spot · #'+m.priceRank,num(m.alphaTao,5)+' τ','$'+num(m.taoUsd*m.alphaTao,2)+' / α · '+signed((m.alphaTao/m.movingPrice-1)*1e4,1)+' bps'],['Market cap · #'+m.marketCapRank,num(m.marketCapTao)+' τ','$'+num(m.marketCapTao*m.taoUsd)+' · FDV '+num(m.fdvTao)+' τ'],['24h volume',num(m.volumeTao,1)+' τ','$'+num(m.volumeTao*m.taoUsd)+' · flow '+signed(m.flowTao,3)+' τ'],['AMM reserve',num(m.poolTao)+' τ',num(m.poolAlpha)+' α · $'+num(2*m.poolTao*m.taoUsd)+' TVL'],['Net issuance',num(m.effectiveDailyAlpha)+' α/d',num(m.dailyAlpha)+' gross · '+pct(m.dailyBurnAlpha/m.dailyAlpha,0)+' burned'],['Miner emission',num(m.minersTaoPerDay,1)+' τ/d',num(m.emissionPct,2)+'% · root '+m.rootProp+'%']])
 const mom=map([['1h','Hour'],['24h','Day'],['7d','Week'],['30d','Month']],([period,k])=>{const n=m['change'+k];return '<div class="kv"><span>'+period+'</span><div class="track" style="position:relative"><b style="position:absolute;height:100%;'+(n>0?'left':'right')+':50%;background:var(--'+(n>0?'good':'bad')+');width:'+Math.min(Math.abs(n)*5,50)+'%"></b></div>'+tint(n,signed(n)+'%')+'</div>'})
 return v+grid(panel('price','Affine / TAO',7,'Price per α, in τ. Vertical lines mark promotions. Block '+num(m.block)+' · '+esc(m.marketSource||'AFN Terminal')+'.',series()),panel('issuance','Momentum and supply',5,'Supply · '+num(m.totalSupplyAlpha)+' α',mom+'<br>'+allocation([['Staked',m.stakedAlpha],['Pool',m.poolAlpha],['Protocol',m.protocolAlpha]],m.totalSupplyAlpha)+balanceNote+'<h3>Daily issuance</h3>'+allocation([['Net',m.effectiveDailyAlpha],['Burned',m.dailyBurnAlpha]],m.dailyAlpha)+kv('Cumulative burn',num(m.burnedAlpha)+' α')+kv('Next halving',m.nextHalvingDate?.slice(0,10))),
 panel('impact','Liquidity and impact',4,'Buy (green) and sell (red) slippage by trade size in τ, excluding fees.',depth()),
 panel('registration','Registration cost',4,'TAO burned to register one hotkey.',series(true)),
 panel('tempo','Tempo and fees',4,'Block '+num(m.block)+' · '+m.blocksUntilEpoch+' blocks left',lane('Epoch',m.tempo-m.blocksUntilEpoch+' / '+m.tempo,m.tempo-m.blocksUntilEpoch,m.tempo)+kv('Time left','~'+num(m.blocksUntilEpoch*m.secPerBlock/60)+' min')+kv('Next distribution',m.nextDistribution+' blocks')+kv('Immunity',num(m.immunityBlocks)+' blocks · '+num(m.immunityBlocks*m.secPerBlock/3600,1)+' h')+kv('Mechanism split',m.mechanismSplit.join('% / ')+'%')+kv('Recycled',num(m.recycledRegTao)+' τ')+kv('Evaluation',F.amount+' γ')+kv('Balance',go('fees',num(F.balance,1)+' γ →'))),
 panel('holders','Top 25 holders',12,num(q.holderCount)+' coldkeys · top 10 hold '+pct(q.top10Share)+' · top 25 hold '+pct(q.top25Share),rail(downloads('holders',h.map(r=>({...r,estimatedTao:r.alpha*m.alphaTao}))),'<small>'+time(q.fetchedAt/1000)+' UTC</small>')+allocation([['Largest',one],['2–10',q.top10Share-one],['11–25',q.top25Share-q.top10Share],['Other '+num(q.holderCount-25),1-q.top25Share]],1)+table(['Rank','Coldkey','Share','Alpha','Estimated τ','Unrealized τ','Realized τ'],map(h,r=>row([r.rank,btn('copy',r.coldkey,short(r.coldkey)+'…'+esc(r.coldkey.slice(-4)),'link'),pct(r.share,2)+'<div class="track"><b style="width:'+(100*r.share/one)+'%"></b></div>',num(r.alpha),num(r.alpha*m.alphaTao),signed(r.unrealizedPnlTao,1),signed(r.realizedPnlTao,1)])))))
}
function rules(){
 const p=D.params,s=D.rules.sequential_params
 const notes=D.notes.split(/^### /m)
 return '<p>'+esc(D.rules.sequential)+'</p>'+stats([['Sequential threshold',s.L,'ln λ ≥ L promotes immediately'],['Interval / maximum',s.chunk+' / '+num(s.max_n),'First decision at '+s.n_min],['Futility θₐ / α',signed(s.theta_a*100,1)+' pp / '+pct(s.alpha,0),'Drop at ln fut ≥ ln '+s.K+' · τ '+s.tau],['Payout window',p.kings_window,pct(1/p.kings_window,0)+' each'],['Legacy gate','> '+gate],['Legacy confirmation','> '+bar],['Legacy tasks',num(p.n_tasks)],['Token KL',p.min_kl_tok+' – '+p.max_kl_tok,'Nats per token']])+
 '<p>'+esc(D.rules.legacy)+' On simultaneous passes against the same head, the higher z wins.</p>'+grid(
 panel('dedup','Duplicate checks',5,p.dedup_enabled?'Enabled':'Disabled',kv('Shared-seed cosine',p.dedup_cos_shared_seed)+kv('Own-seed cosine',p.dedup_cos_own_seed)+kv('Rollout overlap',p.dedup_rollout_overlap)),
 panel('contract','Mining parameters',7,time(D.updates.mining)+' UTC · '+short(D.hash),rail(btn('copy',D.hash,'Copy hash'),external(D.sources.mining,'Mining JSON'),'<a class="textlink" href="developers.html#live">Miner contract →</a>',go('v1','V1 archive →'))+'<details><summary>Published parameters</summary><pre>'+esc(JSON.stringify(p,null,2))+'</pre></details>'))+
 '<h3>Protocol documentation</h3>'+map([['Current rules',notes[0]],...notes.slice(1).map(n=>[n.split('\n')[0],n.slice(n.indexOf('\n')+1)]),['Other published parameters',D.other.map(x=>x.key+' = '+x.value).join('\n')],['Rule changes',D.changelog]],([k,v])=>'<details class="ruletext"><summary>'+esc(k)+'</summary><pre>'+esc(v.trim())+'</pre></details>')
}
function fees(){
 const totals=[{asOf:D.updates.credits,netuid:F.netuid,accounts:F.accounts,perEval:F.amount,charged:F.charged,credited:F.credited,balance:F.balance}]
 return panel('ledger','Gamma credits',12,F.accounts+' accounts · subnet '+F.netuid+' · '+pct(F.charged/F.credited)+' used · '+(F.enforced?'enforced':'not enforced'),allocation([['Charged',F.charged],['Balance',F.balance]],F.credited).replaceAll(' α',' γ')+stats([['Per evaluation',F.amount+' γ'],['Balance',num(F.balance,2)+' γ'],['Charged',num(F.charged,2)+' γ'],['Credited',num(F.credited,2)+' γ']])+rail('<small>'+time(D.updates.credits)+' UTC</small>',downloads('fee-summary',totals))+'<details><summary>Fee flags</summary><p>Counts from the terminal’s evaluation feed. A single account can appear in multiple evaluations.</p>'+map(F.flags,x=>kv(esc(x.flag),x.count))+'</details>')
}
function pool(){
 const p=D.pool,a=p.active,h=a.score_histogram,max=Math.max(1,...h.map(v=>v.count))
 const ordered=Object.entries(a.by_source_prefix).sort((a,b)=>b[1]-a[1])
 const bins=map(h,v=>'<div class="bin" '+hit(pct(v.count/p.active_size,2)+' of active tasks')+'><span>'+num(v.min,2)+'–'+num(v.max,2)+'</span><div class="track"><b style="width:'+v.count/max*100+'%"></b></div><span>'+num(v.count)+'</span></div>')
 return stats([['Active',num(p.active_size)],['Reserve',num(p.reserve_size)],['Families',Object.keys(a.by_env).length,Object.entries(a.by_env).map(([k,v])=>esc(k)+' '+num(v)).join(' · ')],['Pool SHA',short(p.active_sha),btn('copy',p.active_sha,'Copy hash','link')]])+
 grid(panel('histogram','Informativeness',6,'Active tasks by published Bernoulli score interval p(1 − p).',rail(downloads('histogram',h))+bins),
 panel('prefix','Task sources',6,ordered.length+' source prefixes in the active pool.',rail(downloads('sources',ordered.map(([prefix,tasks])=>({prefix,tasks,share:tasks/p.active_size}))))+table(['Source','Tasks','Share'],map(ordered,([s,n])=>row([esc(s),num(n),pct(n/p.active_size,2)])))))
}
function archive(){
 return '<p>Final kings at cutover · '+time(D.archive)+' UTC. This historical snapshot is separate from current payouts.</p>'+rail(go('kings','Current payout window →'),downloads('v1',D.v1))+table(['UID','Epoch','Z','Share'],map(D.v1,r=>row([r.uid,String(r.epoch),num(r.z,3),pct(r.share,0)])))
}
const external=(url,t)=>'<a class="textlink" href="'+esc(url)+'" rel="noopener" target="_blank">'+esc(t)+' ↗</a>'
function rollouts(){
 const {seats,kings}=D.roll,all=seats.concat(kings)
 const priority={win:0,lost:1,infra:2,interrupted:3}
 const files=seats.filter(r=>[r.uid,r.path,r.phase,r.status,r.head_version_id,r.hotkey].join(' ').toLowerCase().includes(S.files.toLowerCase())).sort((a,b)=>priority[a.status]-priority[b.status]||a.uid-b.uid)
 const file=seats.find(r=>r.seat===S.seat)
 const compatible=r=>file&&r.phase===file.phase&&r.head_version_id===file.head_version_id&&!r.bank.includes('BROKEN')
 const king=S.bank===undefined?kings.find(compatible):kings.find(r=>r.bank===S.bank)
 const mismatch=king&&file&&!compatible(king)
 const select=(field,label,list,current,key,title)=>'<select aria-label="'+label+'" data-field="'+field+'"><option value="">Select '+label.toLowerCase()+'…</option>'+map(list,r=>'<option value="'+esc(r[key])+'" '+(r===current?'selected':'')+'>'+esc(title(r))+'</option>')+'</select>'
 const cards=rail(...R.filter(r=>scored(r)&&seats.some(s=>s.seat===r.seat)).slice(0,8).map(r=>btn('roll',r.seat,'UID '+r.uid+' · '+r.status)))
 const chooser=rail(select('seat','Seat file',seats,file,'seat',r=>[r.uid,r.phase==='sequential'?'':r.phase,r.status,r.seat].filter(Boolean).join(' · ')),select('bank','King file',kings,king,'bank',r=>r.phase==='sequential'?r.bank:r.phase+' · '+r.bank),'<label><input type="checkbox" id="anchors"> Include anchors</label>')
 const actions=rail('<input type="number" min="-9999" max="9999" placeholder="Task position" id="pos" aria-label="Task position">',btn('trace','0','Load traces','solid'),file?external(file.url,'Seat file'):'',king?external(king.url,'King bank'):external(D.head.king_bank,'Current king bank'))
 const body=cards+chooser+actions+'<p>'+(mismatch?'This king bank has a different head, phase or invalid file. Select a compatible bank.':'Leave position blank for the first 40 tasks. Comparisons use sample 0. Files are verified against published SHA-256 hashes on first load.')+'</p><div id="trace" aria-live="polite"></div>'
 return panel('traces','Seat vs king',12,seats.length+' seat files · '+kings.length+' king banks. Only published traces are available. Training batches stay private.',body)+
 '<br>'+panel('files','Seat rollout files',12,files.length+' matching files · compressed JSONL',rail('<input type="search" data-field="files" aria-label="Search files" placeholder="UID, phase, filename" value="'+esc(S.files)+'">',downloads('files',all))+table(['UID','Phase','Status','Head','Rows','MiB','SHA-256','File',''],map(files.slice(0,S.fileLimit),r=>row([uid(r.uid),r.phase,r.status,short(r.head_version_id),num(r.rows),num(r.bytes/1048576,1),btn('copy',r.sha256,short(r.sha256),'link'),external(r.url,'Download'),btn('roll',r.seat,'Use')])) )+(files.length>S.fileLimit?btn('more','fileLimit','Load more · '+(files.length-S.fileLimit)+' remaining'):''))
}
let traceController
async function trace(offset){
 const el=$('#trace'),input=$('#pos'),anchors=+$('#anchors').checked
 const file=D.roll.seats.find(r=>r.seat===S.seat),king=D.roll.kings.find(r=>r.bank===$('[data-field=bank]').value)
 if(!input.reportValidity())return
 if(!file&&!king){el.textContent='Select a seat or king file.';return}
 if(file&&king&&(file.phase!==king.phase||file.head_version_id!==king.head_version_id||king.bank.includes('BROKEN'))){el.textContent='These files cannot be compared.';return}
 traceController?.abort()
 const {signal}=traceController=new AbortController()
 async function load(f,positions,pair=0){
  const params=new URLSearchParams({path:f.path,anchors,pair,offset:positions?0:offset,pos:positions})
  const r=await fetch('/trace?'+params,{signal})
  if(!r.ok)throw Error()
  return r.json()
 }
 el.textContent='Reading and verifying '+(file?'seat':'king')+' file…'
 try{
  const rows=await load(file||king,input.value)
  let opponents=[]
  if(file&&king&&rows.length){
   el.textContent='Checking king bank against '+rows.length+' tasks…'
   opponents=await load(king,rows.map(r=>r.task_pos).join(','),1)
  }
  const pairs=rows.map(r=>[r,opponents.find(o=>o.sample_index===r.sample_index&&o.task_pos===r.task_pos&&o.task_id===r.task_id&&JSON.stringify(o.prompt)===JSON.stringify(r.prompt))])
  const size=file?.rows??king.n_tasks
  const next=!input.value&&rows.length===40&&offset+40<size
  const pairCount=pairs.filter(a=>a[1]).length
  const result=r=>({P:'Passed',F:'Failed',C:'Capped',E:'Error'})[r.outcome]||esc(r.outcome)
  function sample(title,r){
   return '<section><h3>'+title+'</h3>'+(r?'<div class="between">'+tint(r.outcome==='P'?1:-1,result(r))+'<small>'+num(r.output_tokens)+' tokens</small></div><pre>'+esc(r.completion?.slice(0,700))+(r.completion?.length>700?'…':'')+'</pre>'+(r.completion?.length>700?'<details><summary>Full completion</summary><pre>'+esc(r.completion)+'</pre></details>':''):'<p>No verified match for this task.</p>')+'</section>'
  }
  el.innerHTML=rail('<input type="search" id="taskfilter" aria-label="Filter loaded rollouts" placeholder="Task, outcome or answer">',offset?btn('trace',offset-40,'← Previous'):'',next?btn('trace',offset+40,'Next 40 →'):'',downloads('traces',pairs.flat().filter(Boolean)))+'<p id="count"></p><div id="samples"></div>'
  const filter=$('#taskfilter')
  filter.oninput=()=>{
   const visible=pairs.filter(pair=>pair.some(r=>r&&[r.task_id,r.task_pos,r.outcome,result(r),r.gold_answer,r.extracted_answer].join(' ').toLowerCase().includes(filter.value.trim().toLowerCase())))
   $('#count').textContent=visible.length+' of '+rows.length+' tasks shown'+(file&&king?' · '+pairCount+' verified pairs in batch':'')+(file&&king&&rows.length&&!pairCount?' · The draws differ. No matching task IDs and prompts at these positions.':'')
   $('#samples').innerHTML=map(visible,([r,o])=>'<article><div class="between"><h3>Task #'+num(r.task_pos)+' · '+esc(r.task_id)+' · Sample '+num(r.sample_index)+'</h3><span>Reference answer'+(o&&o.gold_answer==null?' · seat file':o&&r.gold_answer==null?' · king file':'')+' · '+esc(r.gold_answer??o?.gold_answer)+'</span></div><details><summary>Problem</summary><pre>'+esc(Array.isArray(r.prompt)?r.prompt.map(m=>m.role.toUpperCase()+"\n"+m.content).join("\n\n"):r.prompt)+'</pre></details><div class="answers">'+sample(file?'Seat':'King',r)+(file&&king?sample('King',o):'')+'</div></article>')
  };filter.oninput()
 }catch(e){if(!signal.aborted)el.textContent='Unable to load verified traces. Download the files above or open this page through serve_dashboard.py.'}
}
let syncState='Saved snapshot'
function render(){
 const focus=document.activeElement,field=focus?.dataset.field,caret=focus?.selectionStart
 $('.mast h1').textContent=selected!=null?'Miner '+selected:names[page]
 const sections=$('#sections')
 if(!sections.childElementCount)sections.innerHTML=map(Object.keys(pages),k=>'<a href="#'+k+'">'+pages[k]+'</a>')
 const active=sections.querySelector('a[href="#'+page+'"]')
 if(!active.hasAttribute('aria-current')){
  sections.querySelector('[aria-current]')?.removeAttribute('aria-current')
  active.setAttribute('aria-current','page')
  const box=sections.getBoundingClientRect(),tab=active.getBoundingClientRect()
  if(tab.left<box.left||tab.right>box.right-14)sections.scrollLeft+=tab.left-box.left-20
 }
 $('#stamp').textContent=syncState+' · '+time(D.asof)+' UTC'
 $('#pulse').innerHTML=map([['α',num(M.alphaTao,5)+' τ '+tint(M.changeDay,signed(M.changeDay)+'%')],['TAO','$'+num(M.taoUsd,2)],['Pool',num(M.poolTao)+' τ'],['Miners',num(M.minersTaoPerDay,1)+' τ/d'],['Registration',num(M.regTao,4)+' τ'],['King',K[0].uid+' · '+age(K[0].at)],['Running',D.running.length+' · '+D.waiting.length+' waiting'],['Last crown',date(K[0].at)+' UTC'],['Block',num(M.block)]],([k,v])=>'<span><em>'+k+'</em> '+v+'</span>')
 const top=K[0],headScores=J.filter(r=>r.head_version_id===D.head.version_id)
 const best=D.bench.filter(r=>!r.ref&&r.avg!=null).sort((a,b)=>b.avg-a.avg)[0],ref=D.bench.find(r=>r.ref)
 const count=best?Object.keys(best.cells).filter(k=>best.cells[k].score>=ref.cells[k]?.score).length:0
 const result=(r,d)=>'UID '+r.uid+' · z '+num(r.z,2)+' · '+signed(r.delta*100,d)+' pp'
 const tape=[['kings','Current king',result(top,2)],['kings','Next out','UID '+K.at(-1)?.uid+' · 1 crown left'],['evals','GPUs · '+D.running.length+' active',D.waiting.length+' waiting'],['rules','Head · '+short(D.head.version_id),headScores.filter(win).length+'/'+headScores.length+' wins'],['benchmarks','Best mean · '+esc(best?.label.split(' ')[0]),best?pct(best.avg)+' · '+count+'/'+Object.keys(best.cells).length+' ≥ Qwen':'Pending'],['market','SN120 #'+M.marketCapRank+' · $'+num(M.marketCapTao*M.taoUsd/1e6,1)+'M',num(M.volumeTao)+' τ 24h · '+pct(M.dailyBurnAlpha/M.dailyAlpha,0)+' α burned']]
 $('#ticker').innerHTML=map(tape,([k,l,v])=>btn('goto',k,'<small>'+l+'</small>'+v))+map(J.filter(win).slice(0,4),r=>btn('inspect',r.seat,'<small>'+(r.crown==='crowned'?'Crowned':'Win')+'</small>'+result(r,1)))
 $('#view').innerHTML=selected!=null?dossier(selected):({status,evals,rollouts,kings,benchmarks:benches,market,miner:miners,rules,fees,pool,v1:archive})[page]()
 if(picked&&page!=='evals'&&page!=='status')$('#view').insertAdjacentHTML('afterbegin',rail('<small>Comparing '+esc(picked)+' · Select another record</small>',btn('pick','','Cancel')))
 const solo=$('.panel.solo');if(solo)$('#view').replaceChildren(solo)
 $('#provenance').innerHTML='<details><summary>'+syncState+' · '+time(D.asof)+' UTC · Data sources</summary><p>Public Affine records with supplemental market data, neuron activity and crown annotations from AFN Terminal ('+time(D.auxAt/1000)+' UTC). Source updates may differ.</p>'+rail(...Object.entries(D.sources).map(([k,url])=>external(url,k)))+'</details>'
 animate()
 const next=field?$('[data-field="'+field+'"]'):focus?.dataset.op?$$('#desk [data-op]').find(b=>b.dataset.op===focus.dataset.op&&b.dataset.v===focus.dataset.v):null
 if(next){next.focus({preventScroll:true});if(caret!=null)next.setSelectionRange(caret,caret)}
}
function route(){
 let [key,id]=location.hash.slice(1).split('/')
 page=Object.hasOwn(pages,key)?key:key==='activity'?'evals':key==='rewards'?'kings':'status'
 selected=page==='miner'&&/^\d+$/.test(id)?+id:null
 maxed='';drawer.close();render();window.scrollTo(0,0)
}
function navigate(key){
 if(location.search)history.replaceState(null,'',location.pathname+location.hash)
 if(location.hash==='#'+key)route();else location.hash=key
}
function search(){
 modal('Search','<input id="lookup" type="search" placeholder="View, UID, hotkey, GPU or head" aria-label="Search dashboard"><div id="matches"></div>')
 const input=$('#lookup');input.focus()
 input.oninput=()=>{
 const q=input.value.trim().toLowerCase().replace(/^(uid|gpu|head|evl) +/,'')
 $('#matches').innerHTML=map(Object.entries(pages).filter(([k,t])=>(k+t).toLowerCase().includes(q)),([k,t])=>btn('goto',k,t,'option'))+(q?map(N.filter(n=>String(n.uid)===q||n.hotkey.toLowerCase().includes(q)).slice(0,6),n=>btn('miner',n.uid,'UID '+n.uid+' · '+short(n.hotkey),'option'))+map(R.filter(r=>[r.seat,r.head_version_id,gpu(r),r.status].join(' ').toLowerCase().includes(q)).slice(0,12),r=>btn('inspect',r.seat,esc(r.seat)+' · '+r.status+' · '+date(r.at),'option')):'')||'<p>No matches</p>'
 };input.oninput()
}
async function sync(manual=false){
 if(syncing)return
 if(location.protocol==='file:'){if(manual)modal('Saved snapshot','<p>Run python3 serve_dashboard.py in the site folder to enable refresh and paired traces.</p>');return}
 syncing=true;const b=$('[data-op=sync]');b.textContent='…'
 try{let r=await fetch('/data',{cache:'no-store'});if(!r.ok)throw Error();let d=await r.json();if(!d.rows)throw Error();if(!manual&&(drawer.open||picked||$('#desk :is(input,select):focus')||$('#trace')||$('#desk details[open]')||maxed||$$('#view .scroll').some(el=>el.scrollTop||el.scrollLeft)))return
 hydrate(d);syncState='Fetched';render()
 }catch{syncState='Refresh unavailable · snapshot';$('#stamp').textContent=syncState+' · '+time(D.asof)+' UTC';$('#provenance summary').textContent=syncState+' · '+time(D.asof)+' UTC · Data sources'}
 finally{syncing=false;b.textContent='↻'}
}
document.addEventListener('click',async e=>{
 const b=e.target.closest('[data-op]');if(!b)return
 const {op,v}=b.dataset,[k,val]=(v||'').split(':')
 switch(op){
 case 'tape':return $('#ticker').scrollBy({left:+v*$('#ticker').clientWidth*.75,behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'})
 case 'goto':return navigate(v)
 case 'close':return drawer.close()
 case 'help':return modal('Keyboard shortcuts',map([['F1 – F8','Switch views'],['/ or ⌘ K','Search'],['J / K','Move through records'],['Enter','Open record'],['Shift + click','Compare two seats'],['Esc','Close or cancel'],['R','Refresh'],['T','Toggle theme']],a=>kv(...a)))
 case 'theme':return document.documentElement.classList.toggle('night')
 case 'sync':return sync(true)
 case 'search':return search()
 case 'trace':return trace(+v)
 case 'copy':try{await navigator.clipboard.writeText(v);b.textContent='Copied'}catch{modal('Copy value','<pre>'+esc(v)+'</pre>')}return
 case 'download':return download(k,val)
 case 'lineage':{
 const entry=D.lineage.find(r=>r.uid===+v)
 return modal('Mining lineage · UID '+v,kv('Round',esc(entry.round_id))+kv('Applied',time(entry.applied_at)+' UTC')+kv('Z score',num(entry.z,3))+'<p>No winning evaluation with this hotkey and score was found in the current feed.</p><pre>'+esc(JSON.stringify(entry,null,2))+'</pre>'+uid(entry.uid))}
 case 'vs':return inspect(record(v),K[0])
 case 'remember':try{if(savedMiner()===v)localStorage.removeItem('affine-dashboard-miner');else localStorage.setItem('affine-dashboard-miner',v)}catch{return modal('Storage unavailable','Enable local storage to remember this miner.')}break
 case 'miner':return navigate('miner/'+v)
 case 'roll':S.seat=v;delete S.bank;return navigate('rollouts')
 case 'head':S.byHead=v;S.head=false;S.mode='all';S.filter='';S.win=false;return navigate('evals')
 case 'resetLedger':Object.assign(S,{mode:'verdict',filter:'',head:false,byHead:'',win:false,sort:'time',desc:true,limitRows:80});for(const key of Object.keys(S))if(key.startsWith('hide'))delete S[key];break
 case 'pick':picked=null;break
 case 'compare':case 'inspect':{
 const r=record(v)||L.find(x=>x.seat===v);if(!r)return
 if(picked&&picked!==v){let first=record(picked)||L.find(x=>x.seat===picked);picked=null;render();return inspect(first,r)}
 if(op==='compare'||e.shiftKey){picked=picked===v?null:v;drawer.close();if(page!=='evals'&&page!=='kings'&&page!=='miner'){navigate('evals');requestAnimationFrame(()=>$('#activity')?.scrollIntoView());return}break}
 return inspect(r)}
 case 'benchrow':{
 const r=D.bench.find(r=>r.label===v)
 return modal(v,table(['Suite','Score','SE','Tasks','Samples'],map(Object.entries(r.cells),([key,c])=>row([D.cols[key],pct(c?.score,2),pct(c?.se,2),num(c?.n),num(c?.samples)]))))}
 case 'more':S[v]+=v==='limit'?100:v==='fileLimit'?14:80;break
 case 'tab':S[k]=val;if(k==='directory'){S.miners='';S.limit=50}if(k==='mode'&&['infra','live'].includes(val))S.win=false;break
 case 'toggle':S[v]=!S[v];if(v==='head')S.byHead='';break
 case 'metric':S.direction=S.metric===v?-(S.direction||1):1;S.metric=v;break
 case 'sort':S.desc=S.sort===v?!S.desc:true;S.sort=v;break
 case 'collapse':closed.has(v)?closed.delete(v):closed.add(v);break
 case 'maximize':maxed=maxed===v?'':v;closed.delete(v);break
 case 'popout':return window.open('?panel='+encodeURIComponent(v)+location.hash,'_blank','noopener')
 default:return
 }
 render()
})
document.addEventListener('input',e=>{const key=e.target.dataset.field;if(key){if(key==='seat')delete S.bank;S[key]=e.target.value;render()}})
document.addEventListener('keydown',e=>{
 if(e.key==='Escape'){if(!drawer.open){maxed='';picked=null;render()}return}
 if(e.target.matches('input,select,textarea')&&e.key!=='Enter')return
 let key=e.key.toLowerCase()
 if((e.metaKey||e.ctrlKey)&&key!=='k')return
 if(key==='/'||(key==='k'&&(e.metaKey||e.ctrlKey))){e.preventDefault();return search()}
 if(key==='enter'&&e.target.dataset.field==='miners')return $('#directory .solid')?.click()
 if(key==='enter'&&e.target.id==='lookup')return $('#matches button')?.click()
 if(key==='enter'&&e.target.matches('tr[data-op],g[data-op]'))return e.target.dispatchEvent(new MouseEvent('click',{bubbles:true,shiftKey:e.shiftKey}))
 if(['j','k'].includes(key)){let a=$$(drawer.open?'#drawer .option':'#view tbody tr[data-op]');if(a.length)a[Math.max(0,Math.min(a.length-1,a.indexOf(e.target)+(key==='j'?1:-1)))].focus();return}
 if(drawer.open)return
 if(/^f[1-8]$/.test(key)){e.preventDefault();navigate(Object.keys(pages)[+key[1]-1])}
 const op={r:'sync',t:'theme','?':'help'}[key];if(op)$('[data-op="'+op+'"]').click()
})
const hint=$('#hint')
document.addEventListener('pointermove',e=>{
 const target=e.target.closest('[data-tip]:not(.cross)');hint.hidden=!target;if(!target)return
 hint.textContent=target.dataset.tip;hint.style.left=Math.max(0,Math.min(e.clientX+12,innerWidth-hint.offsetWidth-8))+'px';hint.style.top=Math.max(0,Math.min(e.clientY+14,innerHeight-hint.offsetHeight-8))+'px'
})
document.addEventListener('scroll',()=>hint.hidden=true,true)
window.addEventListener('hashchange',route)
hydrate(window.affineSnapshot);route()
if(location.protocol.startsWith('http')){sync();setInterval(()=>{if(!document.hidden)sync()},60000)}
})()
