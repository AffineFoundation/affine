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
const pct = x => !finite(x)?'—':x>0&&x<.001?'<0.001%':fmt(x,x===0||x===100?0:3)+'%';
const usd = x => !finite(x)?'—':x<0?'−'+usd(-x):x>0&&x<.01?'<$0.01':'$'+fmt(x);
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
  delta:['Delta','Per-UID paired delta against the king in each synchronous round · pp',1],
  rarity:['Rarity lift','Per-UID rarity score minus the king\'s, r − r_king, in each synchronous round',2],
  credit:['Credit','Per-UID round credit c and 6 h half-life decayed ledger credit',3]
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
    case 'delta':
      return 'Each line shows one miner’s paired score difference against the king in each synchronous round, in percentage points. Above zero means the miner scored higher than the king in that round. The challenger with the highest delta above zero is crowned.';
    case 'rarity':
      return 'Each line shows one miner’s rarity score minus the king’s (r − r_king) in each synchronous round. Each valid task splits 1 point equally among the models that pass it, so solving tasks that few other models solve raises the rarity score.';
    case 'credit':
      return 'Each line shows one miner’s decayed rarity credit in the 6 h half-life ledger. Each round scores challengers against the round mean with raw = max(0, pass − mean_pass) × max(0, (r − mean_r) / M), normalized to sum to 1.0 per round. Projected training weights are calculated separately using repeat performance across rounds.';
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
  const d=feeds.miner;
  const pool=d?.trainingAlphaPerDay;
  const current=finite(pool)&&pool>=0&&now()-d.updated<150&&now()-d.updated>=-60;
  const convert=(value,quote)=>value===0?0:finite(value)&&finite(quote)?value*quote:null;
  const fees=feeds.fees;
  const covered=fees&&now()-fees.updated<300&&now()-fees.updated>=-60;
  text('feeStatus',!covered?(fees||faults.has('fees')?'Fee history delayed.':''):
    d&&now()-d.updated>=300?'Net unavailable until the earnings feed refreshes.':'');
  for(const r of rows){
    // A missing hotkey is a true zero only in a complete, recent fee ledger.
    const costs=covered?fees.byKey[r.key]:null;
    r.costs=covered?(costs||{commitRao:0,registrationRao:0,commitCount:0,registrationCount:0}):null;
    r.fees=r.costs?convert((r.costs.commitRao+r.costs.registrationRao)/1e9,dollar):null;
    r.dailyAlpha=current&&finite(r.weight)?pool*r.weight/100:null;
    r.dailyTao=convert(r.dailyAlpha,rate);
    r.dailyUsd=convert(r.dailyTao,dollar);
    r.tao=convert(r.alpha,rate);
    r.usd=convert(r.tao,dollar);
    r.net=finite(r.usd)&&finite(r.fees)&&!d.settlementDelayed&&now()-d.updated<300?r.usd-r.fees:null;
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
  // Performance comes from the synchronous rounds (sync-rounds.json), keyed by the miner-series hotkey ID.
  for(const r of d.scores)ensure(r);
  for(const [key,p] of syncPerf)Object.assign(ensure({key,uid:p.uid}),p);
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
  if(!rows.some(r=>r.key===selected))selected='';
}
const trainingCols=[
  ['uid','UID','','',v=>Number.isInteger(v)?String(v):'—'],
  ['rounds','Rounds','Synchronous rounds this hotkey was evaluated in','stat detail',v=>fmt(v,0)],
  ['delta','Delta','Latest round: paired score difference against the king · pp','stat secondary',v=>signed(v*100)],
  ['rarity','Rarity lift','Latest round: rarity score minus the king\'s, r − r_king','stat detail',v=>signed(v)],
  ['credit','Credit','Latest round: normalized rarity credit (sums to 1.0 per round)','stat detail',v=>creditFmt(v)],
  ['ledger','Ledger','Decayed rarity credit in the 6 h half-life ledger','stat medium score',v=>creditFmt(v)],
  ['weight','Projected','Next training weight under the repeat-pair rule','financial start',pct],
  ['actual','On-chain','Finalized incentive share','financial compactHide',pct],
  ['dailyAlpha','Alpha','Projected training α per day','financial wide start',v=>units(v,3),'α/day'],
  ['dailyTao','TAO','Projected TAO per day at current prices','financial secondary',v=>units(v,4),'TAO/day'],
  ['dailyUsd','USD','Projected USD per day at current prices','financial compactHide',usd,'USD/day'],
  ['alpha','Alpha','Training α earned this run','financial wide start',v=>units(v,3),'α total'],
  ['tao','TAO','Current TAO value of training α earned this run','financial secondary',v=>units(v,4),'TAO total'],
  ['usd','USD','Current USD value of training α earned this run','financial',usd,'Earned $'],
  ['fees','Fees','Paid training commitments and SN120 registrations this run at current TAO/USD','financial start',usd,'Fees $'],
  ['net','Net','Settled earnings less commitment and registration fees this run, in USD','financial',usd,'Net $']
];
const creditFmt = v => !finite(v)?'—':v===0?'0':v>0&&v<.001?v.toExponential(1):fmt(v,4);
let cols=trainingCols,labelsDone=false;
function setScoringLabels(){
  if(labelsDone)return;
  labelsDone=true;
  $('groups').replaceChildren();
  for(const [label,span] of [['Miner',2],['Latest synchronous round',4],['Weight',2],['Projected per day',3],['Earned this run',3],['Run · USD',2]]){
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
    order*(a[sort]-b[sort])||Number(b.active)-Number(a.active)||(b.ledger||0)-(a.ledger||0)||a.uid-b.uid;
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
        else if(k==='delta'||k==='rarity'||k==='net')cell.classList.add(v>0?'pos':'neg');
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
    sort=b.dataset.view==='results'?'ledger':'weight';order=-1;renderRows();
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
  if(id==='delta')heading.append(node('small','','pp'));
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
  if(id==='delta'||id==='rarity'||id==='credit')return syncChart(id,{plot,legend,note});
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
  if(id!=='king'&&(faults.has(source)||now()-end>150)){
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
    headline.title=kingWindow+'h rolling mean · 15 min '+fmt(last[1],1)+'% ('+fmt(last[2],0)+' of '+fmt(last[3],0)+') · '+stamp(end)+' UTC';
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

// Per-UID synchronous-round charts, drawn in the same style as the earlier per-miner score charts.
function syncChart(id,{plot,legend,note}){
  const w=plot.clientWidth,h=plot.clientHeight;
  const [title,description]=panels[id];
  const expanded=plot.closest('dialog');
  note.textContent=expanded?explanation(id):'';
  plot.title='';
  if(!expanded)plot.parentNode.querySelector('h2').title=description;
  const empty=msg=>plot.append(node('div','empty',msg));
  const d=feeds.sync;
  if(!d)return empty(faults.has('sync')?'Feed unavailable · retrying':'Loading…');
  if(w<100||h<40)return;
  let lines=[...syncSeries.values()].filter(l=>l.uid!==null||l.ledger.length);
  if(selected)lines=lines.filter(l=>l.key===selected);
  const field=id==='credit'?'ledger':id;
  lines=lines.filter(l=>l[field].length);
  if(!lines.length)return empty(id==='rarity'?'No rarity scores yet · recorded from sync_0007':selected?'No rounds for this miner yet':'No synchronous rounds finished yet');
  const all=lines.flatMap(l=>l[field]);
  let end=Math.max(now(),...all.map(p=>p[0]));
  let start=Math.min(...all.map(p=>p[0]));
  if(start===end)start-=900;
  start-=(end-start)*0.02;
  const L=35,R=w-6,T=8,B=h-25;
  const x=t=>L+(R-L)*(t-start)/(end-start);
  let low=Infinity,high=-Infinity;
  for(const p of all){low=Math.min(low,p[1]);high=Math.max(high,p[1])}
  if(id!=='credit')low=Math.min(low,0);
  high=Math.max(high,0);
  if(id==='credit')low=0;
  if(high===low){high+=id==='credit'?.0001:.1;if(id!=='credit')low-=.1}
  const pad=(high-low)*.08;
  high+=pad;
  if(id!=='credit'&&low<0)low-=pad;
  // Highlight the three leading miners by current ledger credit, then latest delta.
  const rank=[...syncSeries.values()].sort((a,b)=>(b.ledger.at(-1)?.[1]||0)-(a.ledger.at(-1)?.[1]||0)||(b.delta.at(-1)?.[1]??-Infinity)-(a.delta.at(-1)?.[1]??-Infinity));
  const colors=new Map(rank.slice(0,3).map((r,i)=>[r.key,palette[i]]));
  const series=lines.map(l=>({r:l,pts:l[field].filter(p=>p[0]>=start),color:colors.get(l.key)||(selected?palette[0]:'var(--peer)'),
    dim:!selected&&!colors.has(l.key)})).filter(s=>s.pts.length).reverse();
  if(!series.length)return empty('No scores yet');
  const y=v=>B-(B-T)*(v-low)/(high-low);
  const round=v=>Math.round(v*10)/10;
  let svg='';
  const label=(left,top,str,anchor='end')=>'<text x="'+left+'" y="'+top+'" text-anchor="'+anchor+'" fill="var(--tick)">'+str+'</text>';
  const ticks=valueTicks(low,high,false,B-T);
  for(const v of ticks){
    if(v<low||v>high)continue;
    const pos=round(y(v)),axis=v===0;
    svg+='<path d="M'+L+' '+pos+'H'+R+'" stroke="'+(axis?'var(--axis)':'var(--grid)')+'" stroke-width=".8"'+(axis?'':' stroke-dasharray="1.5 3"')+'/>';
    svg+=label(L-6,pos+3.5,id==='credit'?creditFmt(v):fmt(v,Math.abs(v)<1&&v!==0?2:1));
  }
  const span=end-start;
  const nT=Math.max(2,Math.min(6,Math.floor((R-L)/90)));
  for(let i=0;i<=nT;i++){
    const t=start+span*i/nT;
    svg+=label(x(t),B+16,span>2*86400?stamp(t).slice(0,5):clock(t),i===0?'start':i===nT?'end':'middle');
  }
  series.forEach((s,i)=>{
    let path='';
    s.pts.forEach(([t,v],j)=>{path+=(j?'L':'M')+round(x(t))+' '+round(y(v))});
    const stroke=s.dim?.85:1.55;
    svg+='<path class="'+(s.dim?'peer':'leader')+'" data-series="'+i+'" d="'+path+'" fill="none" stroke="'+s.color+'" stroke-opacity="'+(s.dim?.26:1)+'" stroke-width="'+stroke+'" stroke-linejoin="round" stroke-linecap="round"/>';
    if(id!=='credit'||!s.dim)for(const [t,v,rnd] of s.pts)if(rnd!==undefined)svg+='<circle cx="'+round(x(t))+'" cy="'+round(y(v))+'" r="'+(s.dim?1.8:3)+'" fill="'+s.color+'" fill-opacity="'+(s.dim?.35:1)+'" stroke="var(--paper)" stroke-width="1"/>';
  });
  plot.innerHTML='<svg aria-hidden="true">'+svg+'<g class="cursor" visibility="hidden"><path stroke="var(--crosshair)" stroke-width=".9"/></g></svg>';
  plot.setAttribute('role','img');
  plot.setAttribute('aria-label',title+' · '+description);
  const root=plot.firstChild,cursor=root.lastChild,tip=node('div','tip');
  tip.hidden=true;plot.append(tip);
  plot.onpointermove=plot.onpointerdown=e=>{
    const rect=plot.getBoundingClientRect();
    const t=start+(end-start)*Math.max(0,Math.min(1,(e.clientX-rect.left-L)/(R-L)));
    // Nearest round time across all lines.
    let ts=null;
    for(const s of series)for(const p of s.r.rows)if(ts===null||Math.abs(p.t-t)<Math.abs(ts-t))ts=p.t;
    if(ts===null)ts=t;
    let hit=null,dist=Infinity;
    for(const s of series){
      const p=at(s.pts,ts);
      if(!p)continue;
      const diff=Math.abs(y(p[1])-(e.clientY-rect.top));
      if(diff<dist){dist=diff;hit=s}
    }
    cursor.setAttribute('visibility','visible');
    cursor.firstChild.setAttribute('d','M'+round(x(ts))+' '+T+'V'+B);
    const items=[];
    if(hit){
      const l=hit.r,row=l.rows.find(r=>r.t===ts);
      items.push(focusName({key:l.key,uid:l.uid})+(row?'   '+row.round:''));
      if(row){
        items.push('Delta   '+(row.delta===null?'—':signed(row.delta)+' pp'));
        items.push('Rarity lift   '+(row.rarity===null?'—':signed(row.rarity)));
        items.push('Round credit   '+creditFmt(row.credit));
      }
      const lp=at(l.ledger,ts);
      items.push('Ledger   '+(lp?creditFmt(lp[1]):'—'));
    }
    tip.replaceChildren(node('time','',stamp(ts)+' UTC'));
    for(const line of items){
      const [name,value]=line.split('   ');
      const item=node('div','',name);
      if(value)item.append(node('b','',value));
      tip.append(item);
    }
    tip.hidden=!items.length;
    const offset=x(ts);
    const left=offset+14+tip.offsetWidth>w?offset-tip.offsetWidth-14:offset+14;
    tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,left))+'px';
    tip.style.top=Math.min(h-tip.offsetHeight,Math.max(0,e.clientY-rect.top-tip.offsetHeight/2))+'px';
  };
  plot.onpointerleave=()=>{tip.hidden=true;cursor.setAttribute('visibility','hidden')};
}
// Refresh panel contents without changing the reader's open sections.
const sections=[...document.querySelectorAll('main > section')];
function setOpen(section,open){
  const toggle=section.querySelector('.fold');
  toggle.setAttribute('aria-expanded',String(open));
  $(toggle.getAttribute('aria-controls')).hidden=!open;
  nav();
}
for(const section of sections){
  const toggle=section.querySelector('.fold');
  toggle.onclick=()=>{
    const open=toggle.getAttribute('aria-expanded')!=='true';
    setOpen(section,open);
    if(open&&section.getBoundingClientRect().top>innerHeight/2)section.scrollIntoView();
    if(!open&&location.hash==='#'+section.id){
      history.replaceState(history.state,'',location.pathname+location.search);
    }
  };
}
function revealSection(){
  const target=sections.find(section=>location.hash==='#'+section.id);
  if(target){
    setOpen(target,true);
    target.scrollIntoView();
  }
}
window.addEventListener('hashchange',revealSection);
revealSection();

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
  const heading=head.head_version?'Head '+head.head_version.slice(0,8):'Current head pending';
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
    const dl=node('dl');
    for(const [k,title,unit,,format,short] of cols.slice(1)){
      const div=node('div');
      const label=k==='fees'?'Fees this run · USD':k==='net'?'Net this run · USD':short?(k.startsWith('daily')?'Projected '+short:title+' earned this run')
        :unit.includes(' · pp')?title+' · pp':title;
      div.append(node('dt','',label),node('dd','',finite(r[k])?format(r[k]):'—'));
      dl.append(div);
    }
    if(r.costs){
      for(const [label,n,rao] of [['Commitment fees',r.costs.commitCount,r.costs.commitRao],
                                 ['Registration fees',r.costs.registrationCount,r.costs.registrationRao]]){
        const div=node('div');
        const dollars=rao===0?0:finite(r.fees)?r.fees*rao/(r.costs.commitRao+r.costs.registrationRao):null;
        div.append(node('dt','',label+' ('+n+')'),node('dd','',fmt(rao/1e9,6)+' τ · '+usd(dollars)));
        dl.append(div);
      }
    }
    el.append(dl);
    if(r.costs)el.append(node('p','','Fees from block '+fmt(feeds.fees.startBlock,0)+' through '+fmt(feeds.fees.block,0)+'. USD values use the current TAO price. Fees exclude refundable collateral.'));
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
  const section=['miners','submissions','benchmarks'].find(id=>$(id).getBoundingClientRect().top<=innerHeight*.3)||'overview';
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
  if(id==='fees'){
    const count=x=>Number.isSafeInteger(x)&&x>=0;
    if(!count(d.block)||!count(d.startBlock)||d.startBlock>d.block||!finite(d.updated)||
       !d.byKey||typeof d.byKey!=='object'||Array.isArray(d.byKey)||feeds.fees?.block>d.block)throw Error('Missing fee data');
    let paid=0,registered=0;
    for(const [key,r] of Object.entries(d.byKey)){
      if(!/^[0-9a-f]{16}$/.test(key)||![r.commitRao,r.registrationRao,r.commitCount,r.registrationCount].every(count))
        throw Error('Invalid fee row');
      paid+=r.commitCount;registered+=r.registrationRao;
    }
    if(paid!==d.commitmentCount||registered!==d.registrationRao)throw Error('Incomplete fee history');
    return d;
  }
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
  if(id==='sync'){
    syncHistory();
    buildSyncPerf().then(()=>{
      if(feeds.miner)standings();
      prices();renderRows();
      draw();
      if(modal==='miner')detail();
    }).catch(e=>console.warn('Affine Live sync',e.message));
    return;
  }
  if(id==='miner'&&feeds.miner)standings();
  if(id==='miner'||id==='prices'||id==='fees'){
    prices();renderRows();
    if(modal==='miner')detail();
    if(!feeds.miner&&faults.has('miner'))$('standings').rows[0].cells[0].textContent='Standings unavailable · retrying';
  }
  if(id!=='prices'&&id!=='fees')resize();
}
const root='/public/telemetry/';
poll('fees',root+'miner-fees.json',30000);
poll('miner',root+'miner-series.json',15000);
poll('commits',root+'commitments.json',30000);
poll('king',root+'king-accuracy.json',30000);
poll('prices','/incentive-live.json',60000);
poll('bench',root+'holdout.json',60000);


// Synchronous-round performance per hotkey, from sync-rounds.json.
// miner-series identifies a hotkey by sha256(hotkey)[:16]; match the two feeds on that ID.
let syncPerf=new Map();
// Per-hotkey-ID time series for the per-UID charts: delta (pp), rarity lift, round credit and decayed ledger.
let syncSeries=new Map();
const keyCache=new Map();
async function hotkeyId(hk){
  if(keyCache.has(hk))return keyCache.get(hk);
  if(!globalThis.crypto?.subtle)return null;
  const buf=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(hk));
  const id=[...new Uint8Array(buf)].map(b=>b.toString(16).padStart(2,'0')).join('').slice(0,16);
  keyCache.set(hk,id);
  return id;
}
async function buildSyncPerf(){
  const d=feeds.sync,next=new Map();
  if(d&&Array.isArray(d.submission_history)){
    const w=d.weights&&typeof d.weights==='object'?d.weights:null;
    const ledger=w&&w.decayed_scores&&typeof w.decayed_scores==='object'?w.decayed_scores:{};
    const share=w&&w.weights_by_hotkey&&typeof w.weights_by_hotkey==='object'?w.weights_by_hotkey:{};
    const byHotkey=new Map();
    const get=hk=>{
      if(!byHotkey.has(hk))byHotkey.set(hk,{rounds:0,latest:null,latestRound:''});
      return byHotkey.get(hk);
    };
    // History is newest round first; keep the newest evaluated row per hotkey.
    for(const r of d.submission_history){
      if(!r||r.role==='king'||typeof r.hotkey!=='string'||r.hotkey==='king')continue;
      const e=get(r.hotkey);
      if(r.status==='not_evaluated')continue;
      e.rounds++;
      if(typeof r.round==='string'&&(!e.latest||r.round>e.latestRound)){e.latest=r;e.latestRound=r.round}
      if(Number.isInteger(r.uid))e.uid=r.uid;
    }
    for(const hk of [...Object.keys(ledger),...Object.keys(share)])if(hk!=='burn')get(hk);
    for(const [hk,e] of byHotkey){
      const id=await hotkeyId(hk);
      if(!id)continue;
      const r=e.latest||{};
      const p={rounds:e.rounds,delta:finite(r.delta)?r.delta:null,rarity:finite(r.rarity_diff)?r.rarity_diff:null,
        credit:finite(r.credit)?r.credit:null,ledger:w?(finite(ledger[hk])?ledger[hk]:0):null,
        weight:w?(finite(share[hk])?share[hk]*100:0):null,active:true};
      if(Number.isInteger(e.uid))p.uid=e.uid;
      next.set(id,p);
    }
  }
  syncPerf=next;
  await buildSyncSeries();
}

async function buildSyncSeries(){
  const d=feeds.sync,next=new Map();
  if(!d||!Array.isArray(d.submission_history)){syncSeries=next;return}
  const halfLife=finite(d.rules?.half_life_hours)&&d.rules.half_life_hours>0?d.rules.half_life_hours*3600:6*3600;
  const byHotkey=new Map();
  for(const r of d.submission_history){
    if(!r||typeof r!=='object'||r.role==='king'||typeof r.hotkey!=='string'||r.hotkey==='king'||r.status==='not_evaluated')continue;
    const t=Date.parse(r.finished_at)/1000;
    if(!finite(t))continue;
    if(!byHotkey.has(r.hotkey))byHotkey.set(r.hotkey,{uid:null,rows:[]});
    const e=byHotkey.get(r.hotkey);
    if(Number.isInteger(r.uid))e.uid=r.uid;
    e.rows.push({t,round:r.round,delta:finite(r.delta)?r.delta*100:null,rarity:finite(r.rarity_diff)?r.rarity_diff:null,
      credit:finite(r.credit)?r.credit:0});
  }
  const ledger=d.weights&&typeof d.weights.decayed_scores==='object'&&d.weights.decayed_scores?d.weights.decayed_scores:{};
  for(const hk of Object.keys(ledger))if(hk!=='burn'&&!byHotkey.has(hk))byHotkey.set(hk,{uid:null,rows:[]});
  const end=Math.max(now(),finite(d.weights?.now_ts)?d.weights.now_ts:0);
  for(const [hk,e] of byHotkey){
    const id=await hotkeyId(hk);
    if(!id)continue;
    const rs=e.rows.slice().sort((a,b)=>a.t-b.t);
    // Replay the ledger: decay to each award, add the round credit, then decay to now.
    const led=[];
    let bal=0,last=null;
    for(const r of rs){
      if(last!==null&&r.t>last){
        for(let k=1;k<6;k++){const t=last+(r.t-last)*k/6;led.push([t,bal*Math.pow(0.5,(t-last)/halfLife)])}
        bal*=Math.pow(0.5,(r.t-last)/halfLife);
      }
      bal+=r.credit;
      led.push([r.t,bal]);
      last=r.t;
    }
    if(last!==null&&end>last){
      for(let k=1;k<6;k++){const t=last+(end-last)*k/6;led.push([t,bal*Math.pow(0.5,(t-last)/halfLife)])}
      bal*=Math.pow(0.5,(end-last)/halfLife);
      led.push([end,bal]);
    }
    // The published ledger is authoritative for the current balance.
    if(finite(ledger[hk])&&led.length)led[led.length-1][1]=ledger[hk];
    next.set(id,{key:id,uid:e.uid,hotkey:hk,
      delta:rs.filter(r=>r.delta!==null).map(r=>[r.t,r.delta,r.round]),
      rarity:rs.filter(r=>r.rarity!==null).map(r=>[r.t,r.rarity,r.round]),
      roundCredit:rs.map(r=>[r.t,r.credit,r.round]),
      ledger:led,rows:rs});
  }
  syncSeries=next;
}
// Submission history for synchronous rounds (public/telemetry/sync-rounds.json).
let submissionsExpanded=false;
const SUBMISSIONS_PAGE=40;
function timeAgo(seconds){
  if(seconds<6)return 'just now';
  if(seconds<60)return Math.floor(seconds)+' secs ago';
  const [size,unit]=seconds<3600?[60,'min']:seconds<86400?[3600,'hr']:[86400,'day'];
  const value=(seconds/size).toFixed(1);
  return value==='1.0'?'1 '+unit+' ago':value+' '+unit+'s ago';
}
function finishedTime(value){
  const finished=Date.parse(value);
  if(!finite(finished))return '—';
  const time=document.createElement('time');
  time.dateTime=new Date(finished).toISOString();
  time.title=time.dateTime.slice(0,19).replace('T',' ')+' UTC';
  return time;
}
function refreshFinished(){
  const current=Date.now();
  for(const time of $('submissionRows').querySelectorAll('time')){
    const label=timeAgo((current-Date.parse(time.dateTime))/1000);
    if(time.textContent!==label)time.textContent=label;
  }
}
// A tenth of a minute passes every six seconds, between history refreshes.
setInterval(refreshFinished,6000);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)refreshFinished()});
function syncHistory(){
  const body=$('submissionRows');
  if(!body)return;
  const d=feeds.sync;
  const rows=(d&&Array.isArray(d.submission_history))?d.submission_history.filter(r=>r&&typeof r==='object'):[];
  const rules=$('submissionsRules');
  if(rules&&d&&d.rules){const dr=d.rules.draw;const drawTxt=dr?` (${Math.round((dr.active_frac||0.95)*100)}% active/informative + ${Math.round((dr.regression_easy_frac||0.05)*100)}% easy regression)`:'';const barTxt=d.weights&&finite(d.weights.bar_pp)?` (B = +${d.weights.bar_pp.toFixed(2)} pp)`:'';rules.textContent=`${d.rules.candidates_per_round} submissions per round, M = ${d.rules.paired_tasks_per_round} paired tasks${dr&&dr.effective_from_round?` from ${dr.effective_from_round}`:''}${drawTxt}, repeat-pair weights over last ${d.rules.weights_window_rounds||16} rounds${barTxt}, best delta > 0 crowned`;}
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
    td.colSpan=19;td.textContent=faults.has('sync')&&!d?'Submission history unavailable':'No synchronous rounds finished yet.';
    tr.append(td);body.append(tr);if(more)more.hidden=true;return;
  }
  const ok=v=>typeof v==='number'&&Number.isFinite(v);
  const pct=v=>ok(v)?(v*100).toFixed(2)+'%':'—';
  const pp=v=>ok(v)?(v>=0?'+':'')+(v*100).toFixed(2):'—';
  const num=v=>ok(v)?v.toLocaleString('en-US'):'—';
  const dur=v=>ok(v)?(v>=120?(v/60).toFixed(1)+' min':v.toFixed(0)+' s'):'—';
  const credit=v=>!ok(v)?'—':v===0?'0':v<0.001?v.toExponential(2):v.toFixed(4);
  const rar=v=>ok(v)?fmt(v,2):'—';
  const lift=v=>ok(v)?(v>0?'+':'')+fmt(v,2):'—';
  const labels={king:'king',winner_promoted:'crowned',top_no_credit:'top, king held',no_credit:'no credit',not_evaluated:'not evaluated'};
  // From sync_0007 every challenger can earn credit, so a non-top challenger with credit > 0 is an earner.
  const result=r=>{
    if(r.role!=='king'&&r.outcome==='no_credit'&&ok(r.credit)&&r.credit>0)return 'earned credit';
    return labels[r.outcome]||r.outcome||r.status||'—';
  };
  const shown=submissionsExpanded?rows:rows.slice(0,SUBMISSIONS_PAGE);
  for(const r of shown){
    const tr=document.createElement('tr');
    const isKing=r.role==='king';
    const delta=isKing?'—':pp(r.delta);
    const hk=r.hotkey==null?'—':(r.hotkey==='king'?'king':r.hotkey.slice(0,6)+'…'+r.hotkey.slice(-4));
    const kingScore=ok(r.king_pass_rate)?r.king_pass_rate:null;
    const cells=[r.round??'—',finishedTime(r.finished_at),r.uid==null?'—':String(r.uid),hk,
      result(r),
      num(r.samples),num(r.right),num(r.wrong),num(r.capped),num(r.errors),
      isKing?'—':dur(r.train_duration_s),dur(r.eval_duration_s),dur(r.round_duration_s),
      pct(r.pass_rate),pct(kingScore),delta,rar(r.rarity_score),isKing?'—':lift(r.rarity_diff),credit(r.credit)];
    for(const cell of cells)tr.insertCell().append(cell??'—');
    if(r.winner&&r.outcome==='winner_promoted')tr.dataset.winner='1';
    if(isKing)tr.dataset.king='1';
    if(r.outcome==='winner_promoted')tr.dataset.promoted='1';
    body.append(tr);
  }
  refreshFinished();
  if(more){
    more.hidden=rows.length<=SUBMISSIONS_PAGE;
    more.textContent=submissionsExpanded?`Show latest ${SUBMISSIONS_PAGE}`:`Show all ${rows.length}`;
    more.setAttribute('aria-expanded',String(submissionsExpanded));
  }
}
$('submissionsMore')?.addEventListener('click',()=>{submissionsExpanded=!submissionsExpanded;syncHistory()});

poll('sync',root+'sync-rounds.json',30000);
})();
