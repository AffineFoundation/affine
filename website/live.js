'use strict';
(() => {
const $ = id => document.getElementById(id);
const themeSwitch=$('theme');
const deviceTheme=matchMedia('(prefers-color-scheme: dark)');
function setTheme(theme){
  document.documentElement.dataset.theme=theme;
  themeSwitch.setAttribute('aria-pressed',String(theme==='dark'));
  themeSwitch.title=theme==='dark'?'Switch to light mode':'Switch to night mode';
}
setTheme(document.documentElement.dataset.theme);
themeSwitch.onclick=()=>{
  savedTheme=document.documentElement.dataset.theme==='dark'?'light':'dark';
  setTheme(savedTheme);
  try{localStorage.setItem('affine-live-theme',savedTheme)}catch{}
};
deviceTheme.addEventListener('change',event=>{
  if(!savedTheme)setTheme(event.matches?'dark':'light');
});
const finite = Number.isFinite;
const text = (id,value) => { $(id).textContent=value };
const fmt = (x,n=2) => finite(x) ? x.toLocaleString('en-US',{maximumFractionDigits:n,minimumFractionDigits:n}) : '—';
// Decay leaves nonzero balances that can be much smaller than a thousandth of a point.
const pp = x => finite(x)&&x!==0&&Math.abs(x)<.001 ? x.toExponential(1) : fmt(x,3);
const signed = x => (x>0?'+':'')+pp(x);
const sumModel = () => feeds.miner?.scoring==='decaying-sum-lcb-v10';
const deduction = 1.5;
const pct = x => !finite(x)?'—':x>0&&x<.001?'<0.001%':fmt(x,x===0||x===100?0:3)+'%';
const usd = x => !finite(x)?'—':x>0&&x<.01?'<$0.01':'$'+fmt(x);
const units = (x,n) => x>0&&x<10**-n?'<'+fmt(10**-n,n):fmt(x,n);
const stamp = t => new Date(t*1000).toISOString().slice(5,16).replace('T',' ');
const clock = t => stamp(t).slice(-5);
const node = (tag,cls='',label='') => {
  const n=document.createElement(tag);
  if(cls)n.className=cls;
  n.textContent=label;
  return n;
};
const button = (label,fn,cls='') => {
  const n=node('button',cls,label);
  n.onclick=fn;
  return n;
};
const palette=['var(--primary)','var(--contrast)','var(--third)'];
const panels = {
  king:['King accuracy','15 min accuracy · all environments'],
  commits:['Commitments','Commitment fee, hourly count, burn and miner emissions'],
  shares:['Incentive shares','On-chain distribution · 100% of training incentives'],
  mean:['Decayed gain','Sum of gains · half-life of 64 scored batches · pp',2],
  sd:['Standard error','Uncertainty of the decayed sum, including a 1.0 pp baseline · pp',3],
  score:['Payout score','Decayed gain minus 1.5 × SE (with 1.0 pp baseline), floored at zero · pp',1]
};
// The brief card titles stay compact. Explain the plotted quantity in the expanded view.
function explanation(id){
  switch(id){
    case 'king':
      return 'The king is the model each challenger tries to beat. The thin line shows how often the king answered correctly in each 15-minute interval. The bold line averages all answers over the last '+kingWindow+(kingWindow===1?' hour':' hours')+'. A wider shaded band means more uncertainty in that average.';
    case 'commits':
      if(flowMode==='miner')return 'This view zooms in on the TAO value of miner rewards in each block. We multiply the alpha issued to miners by that block’s alpha price. When issuance stays constant, the line follows the price.';
      return 'Fee, burn and rewards share a log scale in TAO on the left. The gray line counts paid submissions in the past hour on the right. '+
        (flowMode==='hour'?'Burn and miner rewards are hourly totals. Each block’s rewards use its own alpha price.':'Burn is the past hour’s average fee burned per block. Rewards equal the alpha issued to miners in each block times its price.');
    case 'shares':
      return selected
        ? 'This line shows the percentage of training incentives assigned to this miner at each finalized update. A larger share earns a larger fraction of the available rewards. The amount paid also depends on how much the subnet issues.'
        : 'Each band shows one miner’s share of the training incentives recorded on chain. A thicker band means a larger share. Together the bands fill 100%, including any share sent to burn, shown with dots. The amount paid also depends on how much the subnet issues.';
    case 'mean':
      return sumModel()
        ? 'Each line adds up one miner’s gains and losses against the king it trained from. Getting one more answer right per 100 tasks adds one percentage point. Every 64 batches scored across the network, earlier results count half as much.'
        : 'Each line shows the gain the validator estimates for one miner, in percentage points. Positive values mean the miner improved on the king. Negative values mean it did worse.';
    case 'sd':
      return sumModel()
        ? 'Each line estimates how much a miner’s total gain could vary if we asked a different set of questions. A new batch can push the line up. As older results count less, their uncertainty fades too. A low value alone doesn’t mean the miner improved the king.'
        : 'Each line shows how uncertain the validator is about a miner’s gain. A higher line means the estimate is less precise. A low value alone doesn’t mean the miner improved the king.';
    case 'score':
      return sumModel()
        ? 'The validator subtracts '+deduction+' times the standard error from each miner’s decayed gain. If the result is negative, the score is zero. Eligible miners split the training rewards in proportion to their positive scores.'
        : 'Each line shows the score the validator uses to divide training rewards. Higher scores can earn a larger share. The on-chain share updates separately.';
  }
}
const feeds={}, faults=new Set(), cards={};
let rows=[], active=[], selected='', sort='weight', order=-1, modal='', modalKey='';
const dialog=document.querySelector('dialog');
const table=document.querySelector('#miners table');
const reused=new Set();
const focusName = r => r.key==='burn'?'Burn':'UID '+r.uid+(reused.has(r.uid)?' · '+r.key.slice(0,5):'');
const latest = s => s.points.at(-1)[1];
const now=()=>Math.floor(Date.now()/1000);
function status(){
  const d=feeds.miner;
  const delayed=faults.has('miner') || (d&&now()-d.updated>150);
  text('health',delayed?'Feed delayed':d?'':'Connecting');
  $('health').classList.toggle('fresh',!!d&&!delayed);
}
function prices(){
  const q=feeds.prices||{};
  const valid=(x,t)=>finite(x)&&x>0&&finite(t)&&now()-t<900&&now()-t>=-60?x:null;
  const rate=valid(q.alpha_tao,q.alpha_tao_at), dollar=valid(q.tao_usd,q.tao_usd_at);
  text('alphaPrice',rate?fmt(rate,6)+' τ':'—');
  text('taoPrice',usd(dollar));
  text('rates',[rate?'α/TAO '+clock(q.alpha_tao_at)+' UTC':'α/TAO unavailable',
    dollar?'TAO/USD '+clock(q.tao_usd_at)+' UTC':'TAO/USD unavailable'].join('  ·  '));
  const d=feeds.miner;
  const pool=d?.trainingAlphaPerDay;
  const current=finite(pool)&&pool>=0&&now()-d.updated<150&&now()-d.updated>=-60;
  const convert=(value,quote)=>value===0?0:finite(value)&&finite(quote)?value*quote:null;
  for(const r of rows){
    r.dailyAlpha=current&&finite(r.weight)?pool*r.weight/100:null;
    r.dailyTao=convert(r.dailyAlpha,rate);
    r.dailyUsd=convert(r.dailyTao,dollar);
    r.tao=convert(r.alpha,rate);
    r.usd=convert(r.tao,dollar);
  }
  text('rewardStatus',d?.settlementDelayed
    ? (d.settledBlock?'Settlement delayed. Totals through block '+fmt(d.settledBlock,0)+'.':'Waiting for settlement data.')
    : '');
}
// A UID can be reassigned. Join data for this run by hotkey identity.
function standings(){
  const d=feeds.miner;
  setScoringLabels();
  const index=new Map();
  const settled=Number.isInteger(d.settledBlock);
  function ensure(r){
    if(!index.has(r.key))index.set(r.key,{key:r.key,uid:r.uid,actual:0,alpha:settled?0:null,active:false});
    return index.get(r.key);
  }
  for(const r of d.scores){
    const [,score,mean,sd,count]=r.points.at(-1);
    const [samples,raw]=r.evidence.at(-1);
    Object.assign(ensure(r),{active:true,samples,raw,count,mean,sd,score,weight:r.projectedWeight*100,
      penalty:sumModel()?deduction*sd:null,points:r.points,evidence:r.evidence});
  }
  for(const line of d.incentiveShares)if(line.key!=='burn')ensure(line).actual+=latest(line);
  if(settled)for(const line of d.payouts)ensure(line).alpha=latest(line);
  rows=[...index.values()];
  reused.clear();
  const seen=new Set();
  for(const {uid} of rows){
    if(seen.has(uid))reused.add(uid);
    seen.add(uid);
  }
  active=rows.filter(r=>r.active);
  if(!active.some(r=>r.key===selected))selected='';
}
const trainingCols=[
  ['uid','UID','','',v=>String(v)],
  ['count','Batches','Scored submissions','stat detail',v=>fmt(v,0)],
  ['samples','Samples','Paired tasks','stat wide',v=>fmt(v,0)],
  ['raw','Avg. gain','Observed average · pp','stat detail start',signed],
  ['mean','Decayed gain','Weighted sum · pp','stat secondary',signed],
  ['sd','SE','Standard error · pp','stat detail',pp],
  ['penalty','Deduction','1.5 × SE · pp','stat detail',pp],
  ['score','Score','Payout score · pp','stat medium score',pp],
  ['weight','Projected','Next training weight','financial start',pct],
  ['actual','On-chain','Finalized incentive share','financial',pct],
  ['dailyAlpha','Alpha','Projected training α per day','financial wide start',v=>units(v,3),'α/day'],
  ['dailyTao','TAO','Projected TAO per day at current prices','financial secondary',v=>units(v,4),'TAO/day'],
  ['dailyUsd','USD','Projected USD per day at current prices','financial',usd,'USD/day'],
  ['alpha','Alpha','Training α earned this run','financial wide start',v=>units(v,3),'α total'],
  ['tao','TAO','Current TAO value of training α earned this run','financial secondary',v=>units(v,4),'TAO total'],
  ['usd','USD','Current USD value of training α earned this run','financial',usd,'USD total']
];
// Continue displaying the publisher's scores if its scoring model changes.
// Only show calculated deductions and the v10 explanation for a v10 snapshot.
let cols=trainingCols,labelsFor;
const trainingPanels={...panels};
function setScoringLabels(){
  const v10=sumModel();
  if(labelsFor===v10)return;
  labelsFor=v10;
  cols=v10?trainingCols:trainingCols.filter(c=>c[0]!=='penalty').map(c=>{
    if(c[0]==='mean')return ['mean','Gain','pp',c[3],signed];
    if(c[0]==='sd')return ['sd','Uncertainty','pp',c[3],pp];
    return c;
  });
  if(!cols.some(c=>c[0]===sort)){sort='weight';order=-1}
  Object.assign(panels,v10?trainingPanels:{
    mean:['Gain','Validator gain · pp',2],
    sd:['Uncertainty','Validator uncertainty · pp',3],
    score:['Payout score','Validator score · pp',1]
  });
  for(const id of ['mean','sd','score']){
    const title=cards[id].plot.parentNode.querySelector('.title');
    title.querySelector('h2').replaceChildren(panels[id][0],node('small','','pp'));
    title.querySelector('.expand').setAttribute('aria-label','Expand '+panels[id][0]);
  }
  $('groups').replaceChildren();
  for(const [label,span] of [['Miner',3],['Performance · pp',v10?5:4],['Weight',2],['Projected per day',3],['Earned this run',3]]){
    const th=node('th','',label);
    th.colSpan=span;th.scope='colgroup';$('groups').append(th);
  }
  $('columns').replaceChildren();
  for(const [k,title,unit,cls,,short] of cols){
    const th=node('th',cls);
    th.scope='col';
    const b=button(title,()=>{
      order=sort===k?-order:k==='uid'?1:-1;
      sort=k;
      renderRows();
    });
    if(short){
      b.replaceChildren(node('span','fullLabel',title),node('span','compactLabel',short));
      b.setAttribute('aria-label',unit);
    }
    b.title=unit;th.append(b);
    $('columns').append(th);
  }
}
function renderRows(){
  if(!feeds.miner)return;
  const list=rows.slice();
  const by=(a,b)=>Number(finite(b[sort]))-Number(finite(a[sort]))||
    order*(a[sort]-b[sort])||Number(b.active)-Number(a.active)||b.mean-a.mean||a.uid-b.uid;
  list.sort(by);
  cols.forEach(([key],i)=>{
    const th=$('columns').children[i];
    if(key===sort)th.setAttribute('aria-sort',order===1?'ascending':'descending');
    else th.removeAttribute('aria-sort');
  });
  const body=document.createDocumentFragment();
  for(const r of list){
    const tr=node('tr',r.key===selected?'selected':'');
    for(const [k,,,cls,format] of cols){
      const v=r[k],cell=node('td',cls);
      if(k==='uid'){
        const b=button('',()=>openDialog('miner',r.key),'uid');
        b.dataset.key=r.key;
        const name=node('span','',format(v));
        if(reused.has(v))name.append(node('small','keyId',' · '+r.key.slice(0,5)));
        b.append(name);
        b.title='Hotkey ID '+r.key;
        cell.append(b);
      }else if(!finite(v)){
        cell.append(node('span','zero','—'));
      }else if(k==='weight'&&v>0){
        const bar=node('span','weight',format(v));
        bar.style.setProperty('--w',v+'%');cell.append(bar);
      }else{
        cell.textContent=format(v);
        if(v===0)cell.classList.add('zero');
        else if(k==='raw'||k==='mean')cell.classList.add(v>0?'pos':'neg');
      }
      if(finite(v)&&k!=='uid')cell.title=String(v);
      tr.append(cell);
    }
    body.append(tr);
  }
  if(!list.length){
    const tr=node('tr'),cell=tr.insertCell();
    cell.colSpan=cols.length;
    cell.textContent='No miner results yet';
    body.append(tr);
  }
  const current=document.activeElement?.dataset.key;
  $('standings').replaceChildren(body);
  if(current)Array.from($('standings').querySelectorAll('button')).find(b=>b.dataset.key===current)?.focus({preventScroll:true});
  text('rowCount',fmt(rows.length,0)+' hotkeys');
}
document.querySelectorAll('.views button').forEach(b=>b.onclick=()=>{
  table.dataset.view=b.dataset.view;
  for(const item of b.parentNode.children)item.setAttribute('aria-pressed',String(item===b));
  if(!$('columns').querySelector('[aria-sort]')?.offsetWidth){
    sort=b.dataset.view==='results'?'mean':'weight';order=-1;renderRows();
  }
  table.parentNode.scrollLeft=0;
});
function choose(key){
  selected=key;
  renderRows();draw();
}

// Shared time axis. Step series carry their last known value into a shorter time window.
function windowed(points,start,end,step){
  const pts=points.filter(p=>p[0]>=start&&p[0]<=end);
  if(step){
    const prev=points.findLast(p=>p[0]<start);
    if(prev&&pts[0]?.[0]!==start)pts.unshift([start,...prev.slice(1)]);
    if(pts.length&&pts.at(-1)[0]<end)pts.push([end,...pts.at(-1).slice(1)]);
  }
  return pts;
}
function at(points,t){
  let l=0,h=points.length;
  while(l<h){
    const m=(l+h)>>1;
    if(points[m][0]<=t)l=m+1;else h=m;
  }
  return points[l-1];
}
function nearest(points,t){
  const i=points.findIndex(p=>p[0]>=t);
  if(i<0)return points.at(-1);
  return i&&t-points[i-1][0]<points[i][0]-t?points[i-1]:points[i];
}
function card(id){
  const section=node('article',id),head=node('div','title');
  const expand=button('',()=>openDialog(id),'expand');
  expand.setAttribute('aria-label','Expand '+panels[id][0]);
  expand.innerHTML='<svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor" stroke-width="1.3" aria-hidden="true"><path d="M3 11l8-8M3 3h8v8"/></svg>';
  const heading=node('h2','',panels[id][0]);
  if(panels[id][2])heading.append(node('small','','pp'));
  head.append(heading,expand);
  section.append(head);
  $('charts').append(section);
  return parts(section,head);
}
function parts(section,head=section){
  const note=node('p','note'),legend=node('div','legend'),plot=node('div','plot');
  section.append(note);
  head.append(legend);
  section.append(plot);
  return {note,legend,plot};
}
for(const id in panels)cards[id]=card(id);
// Keep grid labels on round values in the original units, including on the asinh scale.
function valueTicks(low,high,log,room){
  if(!log){
    const size=(high-low)/Math.max(2,Math.min(5,Math.floor(room/38)));
    const base=10**Math.floor(Math.log10(size));
    const step=base*[1,2,2.5,5,10].find(m=>m*base>=size);
    const ticks=[];
    for(let i=Math.ceil(low/step);i<=Math.floor(high/step);i++)ticks.push(i*step);
    return ticks;
  }
  const ticks=[0],span=Math.asinh(high/.1)-Math.asinh(low/.1);
  for(const [sign,limit] of [[-1,-low],[1,high]]){
    if(limit<=0)continue;
    const enoughSpace=(a,b)=>room*(Math.asinh(b/.1)-Math.asinh(a/.1))/span>=24;
    let last=0;
    for(let p=Math.floor(Math.log10(limit))-3;p<=Math.floor(Math.log10(limit));p++){
      const value=10**p;
      if(enoughSpace(last,value)){
        ticks.push(sign*value);last=value;
      }
    }
    const edge=[5,2,1].map(m=>m*10**Math.floor(Math.log10(limit))).find(v=>v<=limit);
    if(enoughSpace(last,edge))ticks.push(sign*edge);
  }
  return ticks;
}
const monthDay=new Intl.DateTimeFormat('en-US',{month:'short',day:'numeric',timeZone:'UTC'});
function timeTicks(start,end,width){
  const days=end-start>=36*3600;
  const limit=Math.max(2,Math.floor(width/63));
  const target=(end-start)/limit;
  const step=[60,300,600,900,1800,3600,7200,10800,14400,21600,28800,43200,86400,172800,259200,604800]
    .find(t=>t>=target&&(!days||t>=86400))||Math.ceil(target/86400)*86400;
  const ticks=[];
  for(let t=Math.ceil(start/step)*step;t<=end;t+=step)
    ticks.push([t,days?monthDay.format(t*1000):clock(t)]);
  const format=days?t=>monthDay.format(t*1000):clock;
  return ticks.length>1?ticks:[[start,format(start)],[end,format(end)]];
}
// A pointer on any performance chart traces one hotkey across the three metrics.
const linked=new Map();
function metric(legend,value,color,unit=''){
  const b=node('b','',value);b.style.color=color;
  if(unit)b.append(node('small','',' '+unit));
  legend.append(b);
}
let kingWindow=6,flowMode='block';
// Trailing accuracy weighted by the number of graded answers.
function kingTrend(points,hours){
 const correct=[0],total=[0];
 for(const [,n,count] of points){
   correct.push(correct.at(-1)+n);
   total.push(total.at(-1)+count);
 }
 let left=0,right=0;
 return points.map(([t])=>{
   while(left<points.length&&points[left][0]<=t-hours*3600)left++;
   while(right<points.length&&points[right][0]<=t)right++;
   const n=correct[right]-correct[left],count=total[right]-total[left];
   const p=n/count;
   return [t,100*p,n,count,100*Math.sqrt(p*(1-p)/count)];
 });
}
// All TAO values use the same zero-safe logarithmic axis. The count on
// the right is linear. Zoom uses the actual range of individual blocks.
function taoTicks(high,room){
  const ticks=[0];
  const span=taoScale(high);
  for(let unit=.001;unit<=high;unit*=10){
    for(const v of [unit,3*unit]){
      if(v>high)break;
      if((taoScale(v)-taoScale(ticks.at(-1)))*room/span>=23)ticks.push(v);
    }
  }
  return ticks;
}
const taoScale=value=>Math.asinh(value/.002);

function commitmentLines(d,pts,hourly){
  const burn=[],miner=[];
  // A gap in the trailing hour invalidates its average burn, but the miner
  // value can still be read from a single verified block.
  for(const [t] of pts){
    const window=d.flows.get(t),block=d.emissions.get(t);
    const paid=window?(hourly?window[2]:window[2]/window[1]):null;
    const reward=hourly ? (window?.[3]??null) : (block?block[1]*block[2]:null);
    burn.push([t,paid]);
    miner.push([t,reward]);
  }
  return {burn,miner};
}
function commitmentTip(d,[ts,n,fee],expanded){
  const lines=['Entry fee   '+fmt(fee,5)+' τ','Commitments, 1h   '+n];
  const block=d.emissions.get(ts),window=d.flows.get(ts);
  if(block){
    const [,alpha,price]=block;
    lines.push('Miners / block   '+fmt(alpha*price,8)+' τ',
               'Miner α   '+units(alpha,5)+' α × '+fmt(price,8)+' τ/α');
  }
  if(window){
    const [,blocks,paid,issued,training]=window;
    lines.push('Burn / block   '+fmt(paid/blocks,6)+' τ',
               'Burn, 1h   '+fmt(paid,4)+' τ','Miners, 1h   '+fmt(issued,4)+' τ');
    if(expanded)lines.push('Training miners, 1h   '+fmt(training,4)+' τ','Blocks, 1h   '+fmt(blocks,0));
  }
  return [ts,lines.join('\n')];
}
function chart(id,{plot,legend,note}){
  plot.replaceChildren();legend.replaceChildren();
  if(!plot.closest('dialog'))linked.delete(id);
  plot.onpointermove=plot.onpointerleave=plot.onpointerdown=null;
  const w=plot.clientWidth,h=plot.clientHeight;
  const [title,description,index]=panels[id];
  const source=id==='king'||id==='commits'?id:'miner';
  const d=feeds[source];
  const expanded=plot.closest('dialog');
  note.textContent=expanded?explanation(id):'';
  plot.title='';
  if(!expanded&&id!=='commits')plot.parentNode.querySelector('h2').title=description;
  const empty=msg=>plot.append(node('div','empty',msg));
  if(!d)return empty(faults.has(source)?'Feed unavailable · retrying':'Loading…');
  if(w<100||h<40)return;
  const group=selected?active.filter(r=>r.key===selected):active;
  const input=index?group:id==='shares'?d.incentiveShares:[d];
  if(!input.length||!input[0].points.length)return empty('No results yet');
  const end=source==='miner'?d.updated:d.points.at(-1)[0];
  if(faults.has(source)||(now()-end>(id==='king'?1800:150))){
    note.textContent+=(expanded?' · ':'')+'Last '+clock(end)+' UTC';
  }
  let start=Math.min(...input.map(r=>r.points[0][0]));
  const hasFlows=id==='commits'&&(d.emissions.size||d.flows.size);
  const zoom=id==='commits'&&!!expanded&&flowMode==='miner'&&d.emissions.size>0;
  if(zoom)start=d.emissions.keys().next().value;
  if(start>end)return empty('No samples in this period');
  if(start===end)start-=900;
  const L=zoom?78:id==='commits'?39:35,R=w-(id==='commits'&&!zoom?23:6);
  const T=hasFlows&&!zoom?31:8,B=h-25;
  const x=t=>L+(R-L)*(t-start)/(end-start);
  const log=id==='mean'||id==='score';
  const trans=id==='commits'&&!zoom?taoScale:v=>log?Math.asinh(v/.1):v;
  let low=0,high=100,other=0,series=[],tipAt,bands,flow;
  const rateY=v=>B-(B-T)*v/other;
  const recipients=[];
  const colors=new Map(active.slice(0,3).map((r,i)=>[r.key,palette[i]]));
  if(id==='king'){
    const pts=windowed(d.points,start,end,false).map(([t,n,total])=>[t,100*n/total,n,total]);
    if(!pts.length)return empty('No graded answers in this period');
    const last=pts.at(-1);
    const trend=windowed(kingTrend(d.points,kingWindow),start,end,false);
    const current=trend.at(-1);
    const headline=node('div','kingHeadline');
    metric(headline,fmt(current[1],1)+'%',palette[0]);
    headline.title=kingWindow+'h rolling mean · Last 15 min '+fmt(last[1],1)+'% ('+fmt(last[2],0)+' of '+fmt(last[3],0)+')';
    const controls=node('div','kingWindows');
    controls.setAttribute('role','group');
    controls.setAttribute('aria-label','Smoothing window');
    for(const windowHours of [1,6,24]){
      const b=button(windowHours+'h',()=>{
        const inDialog=!!plot.closest('dialog');
        kingWindow=windowHours;
        draw();
        (inDialog?dialog:$('charts')).querySelector('[data-king-window="'+windowHours+'"]')?.focus({preventScroll:true});
      });
      b.type='button';
      b.dataset.kingWindow=String(windowHours);
      b.setAttribute('aria-pressed',String(windowHours===kingWindow));
      b.setAttribute('aria-label',windowHours+' hour smoothing');
      controls.append(b);
    }
    legend.append(headline,controls);
    series=[{pts,color:'var(--raw)',faint:true},{pts:trend,color:palette[0],trend:true}];
    tipAt=t=>{
      const [ts,v,n,total]=nearest(pts,t);
      const sm=at(trend,ts);
      return [ts,'15 min: '+fmt(v,2)+'% · '+fmt(n,0)+' of '+fmt(total,0)+' correct\n'+
        kingWindow+'h rolling: '+fmt(sm[1],2)+'% ± '+fmt(sm[4],2)+' pp\n'+
        fmt(sm[2],0)+' of '+fmt(sm[3],0)+' correct in trailing '+kingWindow+'h'];
    };
  }else if(id==='commits'){
    const pts=windowed(d.points,start,end,false);
    const [,rate,fee]=pts.at(-1);
    const hourly=!!expanded&&flowMode==='hour';
    const {burn,miner}=commitmentLines(d,pts,hourly);
    if(zoom){
      metric(legend,units(miner.at(-1)[1],8),'var(--emission)','τ/block');
    }else{
      metric(legend,fmt(fee,4),palette[0],'τ');
      metric(legend,fmt(rate,0),'var(--rate)','/h');
    }
    if(expanded&&hasFlows){
      const controls=node('div','kingWindows flowUnits');
      controls.setAttribute('role','group');
      controls.setAttribute('aria-label','Commitment chart view');
      for(const [mode,name] of [['block','Per block'],['hour','Per hour'],['miner','Zoom miners']]){
        if(mode==='miner'&&!d.emissions.size)continue;
        const b=button(name,()=>{
          flowMode=mode;
          detail();
          dialog.querySelector('.flowUnits [aria-pressed=true]')?.focus({preventScroll:true});
        });
        b.setAttribute('aria-pressed',String(mode===flowMode));
        controls.append(b);
      }
      legend.append(controls);
    }
    if(d.partial)note.textContent+=(expanded?' · ':'')+'Partial hour';
    const rewardLine={pts:miner,color:'var(--emission)',kind:'emission'};
    if(zoom){
      const values=miner.map(p=>p[1]).filter(finite);
      if(!values.length)return empty('No block prices available');
      low=Math.min(...values);
      high=Math.max(...values);
      const pad=Math.max((high-low)*.1,high*.00001,1e-8);
      low=Math.max(0,low-pad);
      high+=pad;
      series=[rewardLine];
      tipAt=t=>{
        const [ts]=at(pts,t)||pts[0];
        const block=d.emissions.get(ts);
        if(!block)return [ts,'Block data unavailable'];
        const [,alpha,price]=block;
        return [ts,'Miners / block   '+fmt(alpha*price,8)+' τ\nMiner emission   '+units(alpha,6)+' α\nAlpha price   '+fmt(price,8)+' τ/α'];
      };
    }else{
      const peak=Math.max(.001,...pts.map(p=>p[2]),...burn.map(p=>p[1]),...miner.map(p=>p[1]));
      high=peak*1.08;
      other=Math.max(4,Math.ceil(Math.max(...pts.map(p=>p[1]))/4)*4);
      // Retain each change in hourly volume, and the fee extrema per horizontal pixel.
      const volume=[],price=[];
      for(let i=0;i<pts.length;){
        let j=i,min=i,max=i;
        const px=Math.floor(x(pts[i][0]));
        while(j<pts.length&&Math.floor(x(pts[j][0]))===px){
          if(j===0||j===pts.length-1||pts[j][1]!==pts[j-1][1])volume.push([pts[j][0],pts[j][1]]);
          if(pts[j][2]<pts[min][2])min=j;
          if(pts[j][2]>pts[max][2])max=j;
          j++;
        }
        for(const k of [...new Set([i,min,max,j-1])].sort((a,b)=>a-b))price.push([pts[k][0],pts[k][2]]);
        i=j;
      }
      series.push({pts:volume,color:'var(--rate)',axisY:rateY,step:true,kind:'rate'});
      if(hasFlows){
        flow={burn:burn.at(-1)[1],miner:miner.at(-1)[1],hourly};
        series.push({pts:burn,color:'var(--burn)',step:true,kind:'burn'},rewardLine);
      }
      series.push({pts:price,color:palette[0],kind:'fee'});
      tipAt=t=>commitmentTip(d,at(pts,t)||pts[0],expanded);
    }
  }else if(id==='shares'){
    const lines=d.incentiveShares.slice().sort((a,b)=>latest(b)-latest(a));
    if(selected){
      const focus=lines.find(r=>r.key===selected);
      const pts=windowed(focus?.points||[],start,end,true);
      if(!pts.some(p=>p[1]))return empty('No on-chain share in this period');
      high=Math.max(1,Math.ceil(Math.max(...pts.map(p=>p[1]))));
      series=[{pts,color:palette[0],step:true,area:true}];
      tipAt=t=>[t,focusName(focus)+'   '+pct(at(pts,t)?.[1]||0)];
    }else{
      // Keep each historical recipient visible, including miners who have since left.
      const times=[...new Set([start,end,...lines.flatMap(r=>r.points.map(p=>p[0])).filter(t=>t>=start&&t<=end)])].sort((a,b)=>a-b);
      const leaders=lines.filter(r=>latest(r)>0&&r.key!=='burn').slice(0,3);
      const others=lines.filter(r=>!leaders.includes(r)&&r.key!=='burn').sort((a,b)=>a.points[0][0]-b.points[0][0]);
      const tones=['var(--band1)','var(--band2)','var(--band3)','var(--band4)','var(--band5)','var(--band6)'];
      const layers=[...leaders,...others,...lines.filter(r=>r.key==='burn')];
      for(const [j,r] of layers.entries()){
        const color=r.key==='burn'?null:j<leaders.length?palette[j]:tones[(j-leaders.length)%tones.length];
        recipients.push({r,color,path:''});
      }
      bands=times.map((t,i)=>{
        const parts=[];
        let total=0;
        for(const layer of recipients){
          const {r}=layer;
          const value=at(r.points,t)?.[1]||0;
          if(value<=0)continue;
          parts.push({layer,base:total,value});
          total+=value;
        }
        return [t,times[i+1]??end,parts];
      });
      tipAt=(t, py)=>{
        const [ts,,parts]=at(bands,t);
        const part=parts.find(p=>py>=y(p.base+p.value))||parts.at(-1);
        if(!part)return [t,'No share'];
        const {r}=part.layer;
        return [ts,focusName(r)+'   '+pct(part.value),r.key];
      };
    }
  }else{
    series=group.map(r=>({
      r,pts:windowed(r.points,start,end,true).map(p=>[p[0],p[index]]),
      color:colors.get(r.key)||(selected?palette[0]:'var(--peer)'),dim:!selected&&!colors.has(r.key),step:true
    })).filter(s=>s.pts.length).reverse();
    // History never expires. Avoid spreading a growing result log into function arguments.
    low=Infinity;high=-Infinity;
    for(const line of series)for(const [,v] of line.pts){
      low=Math.min(low,v);high=Math.max(high,v);
    }
    if(id==='mean'||id==='sd')low=Math.min(low,0);
    if(id!=='sd')high=Math.max(high,0);
    if(id==='score')low=0;
    if(high===low){high+=.1;low=id==='mean'?low-.1:Math.max(0,low-.1)}
    if(!series.length)return empty('No scores yet');
    tipAt=(t,py)=>{
      let hit=null,distance=Infinity;
      for(let i=series.length-1;i>=0;i--){
        const line=series[i],p=at(line.pts,t);
        if(!p)continue;
        const diff=Math.abs(y(p[1])-py);
        if(diff<distance){hit=line.r;distance=diff}
      }
      if(!hit)return [t,'No scores yet'];
      const i=hit.points.findLastIndex(p=>p[0]<=t);
      const [,score,mean,sd,n]=hit.points[i], [samples,raw]=hit.evidence[i];
      const values=[focusName(hit),fmt(samples,0)+' tasks · '+n+(n===1?' batch':' batches'),
        'Avg. gain   '+signed(raw),'Decayed gain   '+signed(mean),'SE   '+pp(sd)];
      if(sumModel())values.push('Deduction   '+pp(deduction*sd));
      else values[3]='Gain   '+signed(mean);
      values.push('Payout score   '+pp(score));
      return [t,values.join('\n'),hit.key];
    };
  }
  const y=v=>B-(B-T)*(trans(v)-trans(low))/(trans(high)-trans(low));
  const round=v=>Math.round(v*10)/10;
  let svg='';
  const label=(left,top,str,anchor='end',fill='var(--tick)')=>'<text x="'+left+'" y="'+top+'" text-anchor="'+anchor+'" fill="'+fill+'">'+str+'</text>';
  const steps=B-T<124?2:4;
  let ticks;
  if(zoom)ticks=valueTicks(low,high,false,B-T);
  else if(other)ticks=taoTicks(high,B-T);
  else if(index)ticks=valueTicks(low,high,log,B-T);
  else ticks=Array.from({length:steps+1},(_,i)=>i*high/steps);
  for(const v of ticks){
    const pos=round(y(v));
    const axis=v===0;
    svg+='<path d="M'+L+' '+pos+'H'+R+'" stroke="'+(axis?'var(--axis)':'var(--grid)')+'" stroke-width=".8"'+(axis?'':' stroke-dasharray="1.5 3"')+'/>';
    const tick=zoom?fmt(v,Math.min(10,Math.max(4,Math.ceil(-Math.log10((high-low)/10))))):Number(v.toPrecision(3))+(id==='king'||id==='shares'?'%':'');
    svg+=label(L-6,pos+3.5,tick);
  }
  if(other){
    for(let i=0;i<=steps;i++){
      const count=i*other/steps,pos=round(rateY(count));
      svg+='<path d="M'+R+' '+pos+'h3" stroke="var(--axis)"/>';
      svg+=label(R+7,pos+3.5,fmt(count,0),'start','var(--rate)');
    }
  }
  if(flow){
    const compact=R-L<260;
    const digits=flow.hourly?3:6;
    const left=compact?0:L,right=compact?w:R;
    svg+=label(left,10,'Burn '+units(flow.burn,compact&&!flow.hourly?4:digits),'start','var(--burn)');
    svg+=label(left+(right-left)*.54,10,'Miners '+units(flow.miner,digits),'middle','var(--emission)');
    svg+=label(right,10,flow.hourly?'τ/h':compact?'τ/blk':'τ/block');
  }
  for(const [t,str] of timeTicks(start,end,R-L)){
    const a=round(x(t));
    svg+='<path d="M'+a+' '+B+'v4" stroke="var(--axis)"/>';
    svg+=label(Math.min(w-21,Math.max(21,a)),h-5,str,'middle');
  }
  if(bands){
    const hatch=expanded?'burnLarge':'burnSmall';
    svg+='<defs><pattern id="'+hatch+'" width="4" height="4" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r=".8" fill="var(--hatch)"/></pattern></defs>';
    // One path per hotkey. Adjacent intervals meet exactly at their settlement time.
    for(const [t,next,parts] of bands){
      if(t===next)continue;
      for(const {layer,base,value} of parts){
        layer.path+='M'+round(x(t))+' '+round(y(base+value))+'H'+round(x(next))+'V'+round(y(base))+'H'+round(x(t))+'Z';
      }
    }
    for(const [i,{path,color}] of recipients.entries()){
      svg+='<path class="share" data-series="'+i+'" d="'+path+'" fill="'+(color||'url(#'+hatch+')')+'"/>';
    }
  }
  for(const [i,{pts,color,dim,area,step,faint,trend,axisY=y,kind}] of series.entries()){
    let path='';
    const last=pts.at(-1);
    let prevY;
    pts.forEach(([t,v],i)=>{
      if(!finite(v)){prevY=undefined;return}
      const a=round(x(t)),b=kind==='emission'?Number(axisY(v).toFixed(5)):round(axisY(v));
      if(step&&b===prevY&&finite(pts[i+1]?.[1]))return;
      path+=prevY===undefined?'M'+a+' '+b:step?'H'+a+'V'+b:'L'+a+' '+b;
      prevY=b;
    });
    if(trend){
      let band='';
      pts.forEach(([t,v,,,se],i)=>{band+=(i?'L':'M')+round(x(t))+' '+round(y(Math.min(100,v+se)));});
      for(let i=pts.length-1;i>=0;i--){
        const [t,v,,,se]=pts[i];
        band+='L'+round(x(t))+' '+round(y(Math.max(0,v-se)));
      }
      svg+='<path class="king-band" d="'+band+'Z" fill="'+color+'" fill-opacity=".16"/>';
    }
    if(area){
      svg+='<path d="'+path+'V'+B+'H'+x(pts[0][0])+'Z" fill="'+color+'" fill-opacity=".12"/>';
    }
    const stroke=faint?1:trend?(expanded?2.4:1.95):dim ? .85 : kind==='rate'?1.15:1.55;
    const lineClass=kind||(faint?'king-raw':trend?'king-trend':dim?'peer':'leader');
    svg+='<path class="'+lineClass+'" data-series="'+i+'" d="'+path+'" fill="none" stroke="'+color+'" stroke-opacity="'+(faint ? .3 : dim ? .26 : 1)+'" stroke-width="'+stroke+'" stroke-linejoin="round" stroke-linecap="round"/>';
    if(finite(last[1])&&((!dim&&!faint)||pts.length===1))svg+='<circle cx="'+x(last[0])+'" cy="'+axisY(last[1])+'" r="3" fill="'+color+'" stroke="var(--paper)" stroke-width="1.25"/>';
  }
  plot.innerHTML='<svg aria-hidden="true">'+svg+'<g class="cursor" visibility="hidden"><path stroke="var(--crosshair)" stroke-width=".9"/><circle r="3.5" fill="var(--primary)" stroke="var(--paper)" stroke-width="1.5"/></g></svg>';
  plot.setAttribute('role','img');
  const descriptionText=id==='king'?kingWindow+'h rolling mean '+legend.querySelector('.kingHeadline').textContent:legend.innerText.replaceAll('\n',' ');
  const flowLabel=flow?(flow.hourly?'Past hour in TAO':'TAO per block')+', burn '+units(flow.burn,6)+', miner emissions '+units(flow.miner,6):'';
  plot.setAttribute('aria-label',[title,descriptionText,flowLabel,stamp(start)+' to '+stamp(end)+' UTC'].filter(Boolean).join(' · '));
  const root=plot.firstChild,cursor=root.lastChild,tip=node('div','tip');
  const paths=root.querySelectorAll('path[data-series]');
  tip.hidden=true;plot.append(tip);
  let current;
  function trace(t,key){
    const match=key&&(bands?recipients:series).findIndex(s=>s.r?.key===key);
    const line=paths[match];
    if(line!==current){
      current?.classList.remove('traced');
      line?.classList.add('traced');
      current=line;
      root.classList.toggle('tracking',!!line);
    }
    const visible=finite(t)&&t>=start&&t<=end;
    cursor.setAttribute('visibility',visible?'visible':'hidden');
    if(!visible)return;
    cursor.firstChild.setAttribute('d','M'+x(t)+' '+T+'V'+B);
    const sourceLine=index?series[match]:series.at(-1);
    const value=id==='commits'&&!zoom?at(d.points,t)?.[2]:at(sourceLine?.pts||[],t)?.[1];
    const spot=cursor.lastChild;
    spot.setAttribute('visibility',finite(value)?'inherit':'hidden');
    if(finite(value)){
      spot.setAttribute('cx',x(t));
      spot.setAttribute('cy',y(value));
    }
  }
  if(index&&!expanded)linked.set(id,trace);
  const sync=(t,key)=>{
    if(index&&!expanded)linked.forEach(fn=>fn(t,key));
    else trace(t,key);
  };
  plot.onpointermove=plot.onpointerdown=e=>{
    const rect=plot.getBoundingClientRect();
    const t=start+(end-start)*Math.max(0,Math.min(1,(e.clientX-rect.left-L)/(R-L)));
    const [ts,info,key]=tipAt(t,e.clientY-rect.top);
    sync(bands?t:ts,key);
    const lines=info.split('\n');
    tip.replaceChildren(node('time','',stamp(ts)+' UTC'));
    for(const line of lines){
      const [name,value]=line.split('   ');
      const tone=id==='commits'?(name.startsWith('Burn')?'burn':name.startsWith('Miners')?'emission':''):'';
      const item=node('div',tone,name);
      if(value)item.append(node('b','',value));
      tip.append(item);
    }
    tip.hidden=false;
    const offset=x(bands?t:ts);
    const left=offset+14+tip.offsetWidth>w?offset-tip.offsetWidth-14:offset+14;
    tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,left))+'px';
    tip.style.top=Math.min(h-tip.offsetHeight,Math.max(0,e.clientY-rect.top-tip.offsetHeight/2))+'px';
  };
  plot.onpointerleave=()=>{tip.hidden=true;sync()};
}
// Keep the disclosure independent of the periodic holdout refresh.
function setHoldouts(open){
  $('showBench').setAttribute('aria-expanded',String(open));
  $('benchPanel').hidden=!open;
  nav();
}
$('showBench').onclick=()=>{
  const open=$('benchPanel').hidden;
  setHoldouts(open);
  if(open&&$('benchmarks').getBoundingClientRect().top>innerHeight/2){
    $('benchmarks').scrollIntoView();
  }else if(!open&&location.hash==='#benchmarks'){
    history.replaceState(history.state,'',location.pathname+location.search);
  }
};
function revealHoldouts(){
  if(location.hash==='#benchmarks')setHoldouts(true);
}
window.addEventListener('hashchange',revealHoldouts);
revealHoldouts();

function benchmarks(){
  const d=feeds.bench;
  if(!d){
    text('benchRun','Benchmarks unavailable · retrying');
    return;
  }
  const miners=$('miners');
  const atMiners=location.hash==='#miners'&&Math.abs(miners.getBoundingClientRect().top-document.querySelector('header').offsetHeight)<2;
  const pct=(x,p=1)=>finite(x)?fmt(x,p)+'%':'—';
  const head=d.current||{},base=d.baseline;
  const when=Date.parse(head.finished_at),hv=head.head_version;
  const heading=finite(when)?[hv&&'Head '+hv.slice(0,8),stamp(when/1000)+' UTC'].filter(Boolean).join(' · '):'Current head pending';
  text('benchRun',(faults.has('bench')?'Delayed · ':'')+heading);
  const results=document.createDocumentFragment();
  const labels=document.createDocumentFragment();
  const header=(value,scope)=>{
    const th=node('th','',value);
    th.scope=scope;
    return th;
  };
  const addScore=(row,result)=>{
    const cell=row.insertCell();
    cell.textContent=pct(result?.score,2);
    if(finite(result?.score)&&finite(result.se))cell.append(node('span','se',' ± '+fmt(result.se)));
  };
  labels.append(header('Run · UTC','col'));
  for(const [k,b] of Object.entries(d.benchmarks)){
    const cur=head.benchmarks?.[k],old=base.benchmarks?.[k];
    const row=node('tr'),name=header(b.label,'row');
    const count=b.problems+' × '+b.samples_per_problem;
    name.append(node('span','compactTasks',count));
    row.append(name,node('td','tasks',count));
    addScore(row,old);
    addScore(row,cur);
    const change=row.insertCell();
    if(finite(cur?.score)&&finite(old?.score)){
      const delta=cur.score-old.score;
      change.textContent=signed(delta);
      change.className=delta>0?'up':delta<0?'down':'';
    }else change.textContent='—';
    results.append(row);
    labels.append(header(b.label,'col'));
  }
  $('benchResults').replaceChildren(results);
  text('benchNote','Accuracy ± standard error across problems.'+(base.model?' Baseline · '+base.model:''));
  const history=(d.history||[]).filter(r=>r.benchmarks&&finite(Date.parse(r.finished_at)))
    .sort((a,b)=>Date.parse(b.finished_at)-Date.parse(a.finished_at));
  const runs=document.createDocumentFragment();
  for(const item of history){
    const row=node('tr');
    row.append(header(stamp(Date.parse(item.finished_at)/1000),'row'));
    for(const key of Object.keys(d.benchmarks))addScore(row,item.benchmarks[key]);
    runs.append(row);
  }
  $('historyLabels').replaceChildren(labels);
  $('historyRuns').replaceChildren(runs);
  text('benchSchedule',d.schedule||'');
  $('benchHistory').hidden=!history.length;
  $('benchTables').hidden=false;
  // A late benchmark response can move the target of a direct #miners link.
  if(atMiners)miners.scrollIntoView();
  nav();
}
function openDialog(id,key=''){
  modal=id;modalKey=key;
  if(id==='commits')flowMode='block';
  if(!dialog.open)dialog.showModal();
  detail();
}
function detail(){
  if(!dialog.open)return;
  const el=$('details');
  el.dataset.panel=modal;
  el.replaceChildren();
  if(modal==='miner'){
    const r=rows.find(r=>r.key===modalKey);
    text('dialogTitle',r?focusName(r):'No longer active');
    if(!r)return;
    el.append(node('p','','Hotkey ID '+r.key));
    if(r.active&&sumModel()){
      const formula=node('div','calculation');
      formula.append(node('strong','','Payout score · percentage points'),
        node('p','','max(0, '+(r.mean<0?'('+pp(r.mean)+')':pp(r.mean))+' − 1.5 × '+pp(r.sd)+') ≈ '+pp(r.score)));
      const explanation=r.weight>0
        ? 'This hotkey accounts for '+pct(r.weight)+' of the eligible score total.'
        : r.mean<=r.penalty
          ? 'Decayed gain must exceed the deduction to earn training weight.'
          : 'The validator has excluded this hotkey from projected weights. Check its current registration.';
      formula.append(node('span','',explanation));
      el.append(formula);
    }
    const dl=node('dl');
    for(const [k,title,unit,,format,short] of cols.slice(1)){
      const div=node('div');
      const label=short?(k.startsWith('daily')?'Projected '+short:title+' earned this run')
        :unit.includes(' · pp')?title+' · pp':title;
      div.append(node('dt','',label),node('dd','',finite(r[k])?format(r[k]):'—'));
      dl.append(div);
    }
    el.append(dl);
    if(r.active)el.append(button('View miner charts ↑',()=>{dialog.close();choose(r.key);location.hash='overview'},'outline'));
  }else{
    text('dialogTitle',panels[modal][0]);
    chart(modal,parts(el));
    if(selected&&modal!=='king'&&modal!=='commits')el.append(node('p','',focusName(active.find(r=>r.key===selected))));
  }
}
$('close').onclick=()=>dialog.close();
dialog.onclick=e=>{if(e.target===dialog) {
  const b=dialog.getBoundingClientRect();
  if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)dialog.close();
}};
$('clearMiner').onclick=()=>choose('');
function draw(){
  const miner=selected&&active.find(r=>r.key===selected);
  $('clearMiner').hidden=!miner;
  if(miner)text('clearMiner',focusName(miner)+' ×');
  for(const [id,card] of Object.entries(cards))chart(id,card);
  if(dialog.open&&panels[modal])detail();
}
let frame;
function resize(){
  cancelAnimationFrame(frame);frame=requestAnimationFrame(draw);
}
new ResizeObserver(resize).observe($('charts'));
window.addEventListener('resize',resize);
function nav(){
  const section=['miners','benchmarks'].find(id=>$(id).getBoundingClientRect().top<=innerHeight*.3)||'overview';
  document.querySelectorAll('header a[href^="#"]').forEach(link=>{
    if(link.hash==='#'+section)link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll',nav,{passive:true});
nav();

// Fail independently. A malformed or delayed feed cannot reset other panels or turn missing data into zero.
const validPoints=(arr,size,unordered=false)=>Array.isArray(arr)&&arr.every((p,i)=>Array.isArray(p)&&p.length>=size&&p.slice(0,size).every(finite)&&(unordered||!i||arr[i-1][0]<=p[0]));
function parse(id,d){
  if(id==='prices'){
    if(!d.incentive_prices)throw Error('Missing prices');
    return d.incentive_prices;
  }
  if(id==='bench'){
    if(!d.benchmarks||!d.baseline)throw Error('Missing benchmarks');
  }else if(id==='sync'){
    if(!d||!Array.isArray(d.submission_history))throw Error('Missing submission history');
  }else if(id==='miner'){
    const validLine=r=>Number.isInteger(r.uid)&&typeof r.key==='string'&&r.points?.length&&validPoints(r.points,2);
    if(!finite(d.updated)||!finite(d.block)||!Array.isArray(d.scores)
      ||!d.scores.every(r=>validLine(r)&&validPoints(r.points,5)&&validPoints(r.evidence,2,true)&&r.points.length===r.evidence.length&&finite(r.projectedWeight))
      ||!d.incentiveShares?.every(validLine)||!d.payouts?.every(validLine))throw Error('Incomplete miner snapshot');
    if(feeds.miner?.block>d.block)throw Error('Outdated miner snapshot');
  }else if(!validPoints(d.points,3)||d.points.some(p=>p[1]<0||p[2]<0||id==='king'&&(p[2]===0||p[1]>p[2])))throw Error('Invalid time series');
  if(id==='commits'){
    // Extra fields are optional so the original fee and rate survive an older feed.
    const flows=new Map();
    if(Array.isArray(d.flows))for(const p of d.flows){
      if(Array.isArray(p)&&p.length===5&&p.every(finite)&&Number.isInteger(p[1])&&p[1]>0&&
        p[2]>=0&&p[3]>=0&&p[4]>=0&&p[4]<=p[3])flows.set(p[0],p);
    }
    const emissions=new Map();
    if(validPoints(d.emissions,3))for(const p of d.emissions){
      if(p[1]>=0&&p[2]>0&&finite(p[1]*p[2]))emissions.set(p[0],p);
    }
    return {...d,flows,emissions};
  }
  return d;
}
async function poll(id,file,interval){
  try{
    const res=await fetch(file,{cache:'no-store',signal:AbortSignal.timeout(12000)});
    if(!res.ok)throw Error('HTTP '+res.status);
    feeds[id]=parse(id,await res.json());
    faults.delete(id);
  }catch(e){
    faults.add(id);
    console.warn('Affine Live',id,e.message);
  }
  setTimeout(()=>poll(id,file,interval),interval);
  status();
  if(id==='bench'){benchmarks();return}
  if(id==='sync'){syncHistory();return}
  if(id==='miner'&&feeds.miner)standings();
  if(id==='miner'||id==='prices'){
    prices();renderRows();
    if(modal==='miner')detail();
    if(!feeds.miner&&faults.has('miner'))$('standings').rows[0].cells[0].textContent='Standings unavailable · retrying';
  }
  if(id!=='prices')resize();
}
const root='/public/telemetry/';
poll('miner',root+'miner-series.json',15000);
poll('commits',root+'commitments.json',30000);
poll('king',root+'king-accuracy.json',30000);
poll('prices','/incentive-live.json',60000);
poll('bench',root+'holdout.json',60000);

// Submission history for synchronous rounds (public/telemetry/sync-rounds.json).
let submissionsExpanded=false;
const SUBMISSIONS_PAGE=40;
function syncHistory(){
  const body=$('submissionRows');
  if(!body)return;
  const d=feeds.sync;
  const rows=(d&&Array.isArray(d.submission_history))?d.submission_history:[];
  const rules=$('submissionsRules');
  if(rules&&d&&d.rules)rules.textContent=`${d.rules.candidates_per_round} submissions per round, M = ${d.rules.paired_tasks_per_round} paired tasks, credit = max(0, delta) * max(0, (r - r_king) / M) per challenger, best delta > 0 crowned, half-life ${d.rules.half_life_hours} h`;
  const live=$('submissionsLive');
  const cur=d&&d.current_round;
  if(live){
    if(cur&&cur.round_id){
      const n=v=>(typeof v==='number'&&Number.isFinite(v))?v.toLocaleString('en-US'):'—';
      const started=cur.started_at?cur.started_at.replace('T',' ').replace('Z',''):null;
      live.textContent=`Now: ${cur.round_id} ${cur.status||''}`.trim()+` · ${n(cur.candidates_trained)}/${n(cur.candidates_total)} trained · ${n(cur.rollouts_done)} / ${n(cur.rollouts_expected)} rollouts`+(started?` · started ${started} UTC`:'');
      live.hidden=false;
    }else live.hidden=true;
  }
  body.replaceChildren();
  const more=$('submissionsMore');
  if(!rows.length){
    const tr=document.createElement('tr'),td=document.createElement('td');
    td.colSpan=17;td.textContent=faults.has('sync')&&!d?'Submission history unavailable':'No synchronous rounds finished yet.';
    tr.append(td);body.append(tr);if(more)more.hidden=true;return;
  }
  const ok=v=>typeof v==='number'&&Number.isFinite(v);
  const pct=v=>ok(v)?(v*100).toFixed(2)+'%':'—';
  const pp=v=>ok(v)?(v>=0?'+':'')+(v*100).toFixed(2):'—';
  const num=v=>ok(v)?v.toLocaleString('en-US'):'—';
  const dur=v=>ok(v)?(v>=120?(v/60).toFixed(1)+' min':v.toFixed(0)+' s'):'—';
  const credit=v=>!ok(v)?'—':v===0?'0':v<0.001?v.toExponential(2):v.toFixed(4);
  const labels={king:'king',winner_promoted:'promoted',top_no_credit:'top, king held',no_credit:'king held',not_evaluated:'not evaluated'};
  const shown=submissionsExpanded?rows:rows.slice(0,SUBMISSIONS_PAGE);
  for(const r of shown){
    const tr=document.createElement('tr');
    const isKing=r.role==='king';
    const delta=isKing?'—':(pp(r.delta)+(ok(r.se)?' ± '+(r.se*100).toFixed(2):''));
    const hk=r.hotkey==null?'—':(r.hotkey==='king'?'king':r.hotkey.slice(0,6)+'…'+r.hotkey.slice(-4));
    const kingScore=ok(r.king_pass_rate)?r.king_pass_rate:null;
    const cells=[r.round??'—',r.finished_at?r.finished_at.replace('T',' ').replace('Z',''):'—',r.uid==null?'—':String(r.uid),hk,
      labels[r.outcome]||r.outcome||r.status||'—',
      num(r.samples),num(r.right),num(r.wrong),num(r.capped),num(r.errors),
      isKing?'—':dur(r.train_duration_s),dur(r.eval_duration_s),dur(r.round_duration_s),
      pct(r.pass_rate),pct(kingScore),delta,credit(r.credit)];
    for(const c of cells){const td=document.createElement('td');td.textContent=c==null?'—':String(c);tr.append(td)}
    if(r.winner)tr.dataset.winner='1';
    if(isKing)tr.dataset.king='1';
    if(r.outcome==='winner_promoted')tr.dataset.promoted='1';
    body.append(tr);
  }
  if(more){
    more.hidden=rows.length<=SUBMISSIONS_PAGE;
    more.textContent=submissionsExpanded?`Show latest ${SUBMISSIONS_PAGE}`:`Show all ${rows.length}`;
    more.setAttribute('aria-expanded',String(submissionsExpanded));
  }
}
$('submissionsMore')?.addEventListener('click',()=>{submissionsExpanded=!submissionsExpanded;syncHistory()});

poll('sync',root+'sync-rounds.json',30000);
})();
