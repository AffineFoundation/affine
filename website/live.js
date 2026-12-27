'use strict';
(() => {
const $ = id => document.getElementById(id);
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
const palette=['#166647','#405f92','#b15b2d'];
const dot = color => {
  const n=node('i','dot');
  n.style.setProperty('--c',color);
  return n;
};
const panels = {
  king:['King accuracy','15 min accuracy · all environments'],
  commits:['Commitments','Entry fee and trailing hourly volume'],
  shares:['Incentive shares','On-chain distribution · 100% of training incentives'],
  mean:['Decayed gain','Sum of gains · half-life of 32 scored batches · pp',2],
  sd:['Standard error','Uncertainty of the decayed sum · pp',3],
  score:['Payout score','Decayed gain minus 1.5 × SE, floored at zero · pp',1]
};
const feeds={}, faults=new Set(), cards={};
let rows=[], active=[], selected='', sort='weight', order=-1, modal='', modalKey='';
const dialog=document.querySelector('dialog');
const table=document.querySelector('.scroll table');
const reused=new Set();
const focusName = r => r.key==='burn'?'Burn':'UID '+r.uid+(reused.has(r.uid)?' · '+r.key.slice(0,5):'');
const latest = s => s.points.at(-1)[1];
const inputs=['focus','period','scale'];
const now=()=>Math.floor(Date.now()/1000);
const liveStamp=()=>Math.max(feeds.miner?.updated||0,feeds.commits?.points.at(-1)?.[0]||0);
function status(){
  const d=feeds.miner;
  const delayed=faults.has('miner') || (d&&now()-d.updated>150);
  text('health',delayed?'Feed delayed':d?'':'Connecting');
  $('health').classList.toggle('fresh',!!d&&!delayed);
  text('block',d?'SN120  /  '+fmt(d.block,0)+'  /  '+clock(d.updated)+' UTC':'');
}
function activity(){
  const d=feeds.activity,el=$('activity');
  el.replaceChildren();
  if(!d||faults.has('activity')||now()-d.generated_at>180){
    el.append(node('span','delayed','Worker status unavailable'));
    return;
  }
  const counts=d.counts;
  const stat=(name,v)=>{
    const item=node('span');
    item.append(node('b','',v),' '+name);
    el.append(item);
  };
  stat('running',counts.in_flight);
  stat('queued',counts.waiting);
  stat('scored',fmt(counts.finished,0));
  const id=d.head?.head?.version_id?.slice(0,8);
  if(id){
    const item=node('span','headId','King ');
    item.append(node('b','',id));el.append(item);
  }
  if(!d.submissions_open)el.append(node('span','delayed','Intake closed'));
}
function prices(){
  const q=feeds.prices||{};
  const valid=(x,t)=>finite(x)&&x>0&&finite(t)&&now()-t<900&&now()-t>=-60?x:null;
  const rate=valid(q.alpha_tao,q.alpha_tao_at), dollar=valid(q.tao_usd,q.tao_usd_at);
  text('alphaPrice',rate?fmt(rate,6)+' τ':'—');
  text('taoPrice',usd(dollar));
  text('rates',[rate?'α/TAO '+clock(q.alpha_tao_at)+' UTC':'α/TAO unavailable',
    dollar?'TAO/USD '+clock(q.tao_usd_at)+' UTC':'TAO/USD unavailable'].join('  ·  '));
  for(const r of rows){
    r.tao=r.alpha===0?0:rate?r.alpha*rate:null;
    r.usd=r.tao===0?0:finite(r.tao)&&dollar?r.tao*dollar:null;
  }
}
// A UID can be reassigned. Join scores, current incentives and lifetime earnings by hotkey identity.
function standings(){
  const d=feeds.miner;
  setScoringLabels();
  const index=new Map();
  function ensure(r){
    if(!index.has(r.key))index.set(r.key,{key:r.key,uid:r.uid,actual:0,alpha:0,active:false});
    return index.get(r.key);
  }
  for(const r of d.scores){
    const [,score,mean,sd,count]=r.points.at(-1);
    const [samples,raw]=r.evidence.at(-1);
    Object.assign(ensure(r),{active:true,samples,raw,count,mean,sd,score,weight:r.projectedWeight*100,
      penalty:sumModel()?deduction*sd:null,points:r.points,evidence:r.evidence});
  }
  for(const line of d.incentiveShares)if(line.key!=='burn')ensure(line).actual+=latest(line);
  for(const line of d.payouts)ensure(line).alpha=latest(line);
  rows=[...index.values()];
  reused.clear();
  const seen=new Set();
  for(const {uid} of rows){
    if(seen.has(uid))reused.add(uid);
    seen.add(uid);
  }
  active=rows.filter(r=>r.active);
  const paid=active.filter(r=>r.weight>0).length;
  text('count',fmt(rows.length,0));
  $('count').title='Hotkeys with scores or past earnings';
  const paidLabel=paid?(' projected recipient'+(paid===1?'':'s')):' eligible · burn to UID 0';
  $('paid').replaceChildren(node('b','',String(paid)),paidLabel);
  text('split',fmt(d.minerShare,d.minerShare%1?2:0)+'%');
  const options=active.slice().sort((a,b)=>a.uid-b.uid);
  if(!active.some(r=>r.key===selected))selected='';
  if($('focus').dataset.keys!==JSON.stringify(options.map(r=>[r.uid,r.key]))){
    $('focus').dataset.keys=JSON.stringify(options.map(r=>[r.uid,r.key]));
    $('focus').replaceChildren(new Option('All miners',''),...options.map(r=>{
      const option=new Option(focusName(r),r.key);
      if(reused.has(r.uid))option.className='reused';
      return option;
    }));
  }
  $('focus').value=selected;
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
  ['alpha','Alpha','Cumulative α','financial wide start',v=>units(v,3)],
  ['tao','TAO','Current value','financial secondary',v=>units(v,4)],
  ['usd','USD','Current value','financial',usd]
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
    title.firstChild.replaceChildren(panels[id][0],node('small','','pp'));
    title.lastChild.setAttribute('aria-label','Expand '+panels[id][0]);
  }
  $('groups').replaceChildren();
  for(const [label,span] of [['Miner',3],['Performance · pp',v10?5:4],['Weight',2],['Est. earnings',3]]){
    const th=node('th','',label);
    th.colSpan=span;th.scope='colgroup';$('groups').append(th);
  }
  $('columns').replaceChildren();
  for(const [k,title,unit,cls] of cols){
    const th=node('th',cls);
    th.scope='col';
    const b=button(title,()=>{
      order=sort===k?-order:k==='uid'?1:-1;
      sort=k;
      renderRows();
    });
    b.title=unit;th.append(b);
    $('columns').append(th);
  }
}
function renderRows(){
  if(!feeds.miner)return;
  const query=$('searchUID').value.trim().replace(/^uid\s*/i,'');
  const mode=$('group').value;
  const list=rows.filter(r=>String(r.uid).includes(query)&&
    ({all:true,active:r.active,chain:r.actual>0,projected:r.weight>0,past:!r.active})[mode]);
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
    cell.textContent=rows.length?'No miners match the filters':'No miner results yet';
    body.append(tr);
  }
  const current=document.activeElement?.dataset.key;
  $('standings').replaceChildren(body);
  if(current)Array.from($('standings').querySelectorAll('button')).find(b=>b.dataset.key===current)?.focus({preventScroll:true});
  text('rowCount',list.length===rows.length?fmt(rows.length,0)+' hotkeys':list.length+' of '+rows.length+' hotkeys');
}
for(const id of ['searchUID','group'])$(id).oninput=()=>{renderRows();table.parentNode.scrollTop=0};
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
  $('focus').value=key;
  renderRows();draw();
}
for(const id of inputs)$(id).onchange=()=>choose($('focus').value);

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
  expand.innerHTML='<svg width="17" height="17" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 8V4h4m4 0h4v4m0 4v4h-4m-4 0H4v-4"/></svg>';
  const heading=node('h2','',panels[id][0]);
  if(panels[id][2])heading.append(node('small','','pp'));
  head.append(heading,expand);
  section.append(head);
  $('charts').append(section);
  return parts(section);
}
function parts(section){
  const note=node('p','note'),legend=node('div','legend'),plot=node('div','plot');
  section.append(note,legend,plot);
  return {note,legend,plot};
}
for(const id in panels)cards[id]=card(id);
const labelValue=(x,axis=false)=>{
  if(!x)return '0';
  if(axis&&Math.abs(x)<.001)return x.toExponential(0);
  return Number(x.toPrecision(axis?2:3)).toString();
};
function metric(legend,value,color,unit=''){
  const b=node('b','',value);b.style.color=color;
  if(unit)b.append(node('small','',' '+unit));
  legend.append(b);
}
function legendItem(legend,r,color,value){
  const b=button('',()=>choose(selected===r.key?'':r.key),'series');
  b.title=selected===r.key?'Show all miners':'Focus '+focusName(r);
  b.append(dot(color),focusName(r),node('b','',value));
  legend.append(b);
}
let kingWindow=6;
// Trailing, count-weighted accuracy. Use the full history so a shorter displayed period
// still includes the preceding results in each window.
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
function chart(id,{plot,legend,note}){
  plot.replaceChildren();legend.replaceChildren();
  legend.classList.remove('kingLegend');
  plot.onpointermove=plot.onpointerleave=plot.onpointerdown=null;
  let w=plot.clientWidth,h=plot.clientHeight;
  const [title,description,index]=panels[id];
  const source=id==='king'||id==='commits'?id:'miner';
  const d=feeds[source];
  const expanded=plot.closest('dialog');
  note.textContent=expanded?description:'';
  plot.title='';
  if(!expanded)plot.parentNode.querySelector('h2').title=description;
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
  const hours=Number($('period').value);
  const first=Math.min(...input.map(r=>r.points[0][0]));
  let start=hours?Math.max(first,(liveStamp()||end)-hours*3600):first;
  if(start>end)return empty('No samples in this period');
  if(start===end)start-=900;
  const L=42,R=w-(id==='commits'?26:9),T=9,B=h-22;
  const x=t=>L+(R-L)*(t-start)/(end-start);
  const log=$('scale').value==='log'&&(id==='mean'||id==='score');
  const trans=v=>log?Math.asinh(v/.1):v;
  const inv=v=>log ? .1*Math.sinh(v):v;
  let low=0,high=100,other=0,series=[],tipAt;
  const colors=new Map(active.slice(0,3).map((r,i)=>[r.key,palette[i]]));
  if(id==='king'){
    const pts=windowed(d.points,start,end,false).map(([t,n,total])=>[t,100*n/total,n,total]);
    if(!pts.length)return empty('No graded answers in this period');
    const last=pts.at(-1);
    const trend=windowed(kingTrend(d.points,kingWindow),start,end,false);
    const current=trend.at(-1);
    legend.classList.add('kingLegend');
    const headline=node('div','kingHeadline');
    metric(headline,fmt(last[1],1)+'%','#575757','15 min');
    metric(headline,fmt(current[1],1)+'%',palette[0],kingWindow+'h rolling');
    headline.title=fmt(last[2],0)+' of '+fmt(last[3],0)+' correct · shading shows ±1 SE';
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
    const top=node('div','kingTop');
    top.append(headline,controls);
    legend.append(top);
    if(expanded)note.textContent='15 min accuracy · count-weighted rolling mean ±1 SE';
    w=plot.clientWidth;h=plot.clientHeight;
    series=[{pts,color:palette[0],faint:true},{pts:trend,color:'#005f49',trend:true}];
    tipAt=t=>{
      const [ts,v,n,total]=nearest(pts,t);
      const sm=at(trend,ts);
      return [ts,'15 min: '+fmt(v,2)+'% · '+fmt(n,0)+' of '+fmt(total,0)+' correct\n'+
        kingWindow+'h rolling: '+fmt(sm[1],2)+'% ± '+fmt(sm[4],2)+' pp\n'+
        fmt(sm[2],0)+' of '+fmt(sm[3],0)+' correct in trailing '+kingWindow+'h'];
    };
  }else if(id==='commits'){
    const pts=windowed(d.points,start,end,true);
    const [,rate,fee]=pts.at(-1);
    metric(legend,fmt(fee,4),palette[0],'τ');
    metric(legend,fmt(rate,0),palette[1],'/ hr');
    if(d.partial)note.textContent+=(expanded?' · ':'')+'Partial hour';
    high=Math.max(.01,Math.ceil(Math.max(...pts.map(p=>p[2]))*10)/10);
    other=Math.max(1,Math.ceil(Math.max(...pts.map(p=>p[1]))/4)*4);
    // Retain each change in hourly volume, and the fee extrema per horizontal pixel.
    const volume=[],price=[];
    for(let i=0;i<pts.length;){
      let j=i,min=i,max=i;
      const px=Math.floor(x(pts[i][0]));
      while(j<pts.length&&Math.floor(x(pts[j][0]))===px){
        if(j===0||j===pts.length-1||pts[j][1]!==pts[j-1][1])volume.push([pts[j][0],pts[j][1]*high/other]);
        if(pts[j][2]<pts[min][2])min=j;
        if(pts[j][2]>pts[max][2])max=j;
        j++;
      }
      for(const k of [...new Set([i,min,max,j-1])].sort((a,b)=>a-b))price.push([pts[k][0],pts[k][2]]);
      i=j;
    }
    series=[{pts:volume,color:palette[1],area:true,step:true,thin:true},{pts:price,color:palette[0]}];
    tipAt=t=>{
      const [ts,n,fee]=at(pts,t)||pts[0];
      return [ts,fmt(fee,5)+' τ per commitment\n'+n+' in the preceding hour'];
    };
  }else if(id==='shares'){
    const lines=d.incentiveShares.slice().sort((a,b)=>latest(b)-latest(a));
    const top=lines.filter(r=>latest(r)>0&&r.key!=='burn').slice(0,3);
    const focus=selected&&lines.find(r=>r.key===selected);
    if(selected){
      metric(legend,pct(focus?latest(focus):0),palette[0],focusName(group[0]));
      const pts=windowed(focus?.points||[],start,end,true);
      if(!pts.length||!pts.some(p=>p[1]))return empty('No on-chain share in this period');
      high=Math.max(1,Math.ceil(Math.max(...pts.map(p=>p[1]))));
      series=[{pts,color:palette[0],step:true,area:true}];
    }else{
      const color=r=>r.key==='burn'?'#dbdbdb':palette[top.indexOf(r)];
      const names=top.slice();
      const burn=lines.find(r=>r.key==='burn');
      if(burn&&latest(burn)&&names.length<3)names.push(burn);
      for(const r of names){
        if(active.some(a=>a.key===r.key))legendItem(legend,r,color(r),fmt(latest(r),2)+'%');
        else{
          const item=node('span','key');
          item.append(dot(color(r)),focusName(r),node('b','',fmt(latest(r),1)+'%'));legend.append(item);
        }
      }
      const times=[...new Set([start,end,...lines.flatMap(r=>r.points.map(p=>p[0])).filter(t=>t>=start&&t<=end)])].sort((a,b)=>a-b);
      const layers=[...top,null,...(burn?[burn]:[])];
      const totals=times.map(()=>0);
      for(const line of layers){
        const sources=line?[line]:lines.filter(r=>!top.includes(r)&&r!==burn);
        const pts=times.map((t,i)=>{
          const v=sources.reduce((sum,r)=>sum+(at(r.points,t)?.[1]||0),0);
          totals[i]+=v;
          return [t,totals[i]];
        });
        series.unshift({pts,color:line?color(line):'#b4c3d6',stack:true,step:true});
      }
      if(expanded)note.textContent='Top three by current on-chain share · others in blue-grey · burn in grey';
    }
    tipAt=t=>{
      const list=lines.filter(r=>!selected||selected===r.key).map(r=>[focusName(r),at(r.points,t)?.[1]||0]).filter(r=>r[1]>0).sort((a,b)=>b[1]-a[1]);
      return [t,list.map(([name,n])=>name+'   '+pct(n)).join('\n')||'No share'];
    };
  }else{
    const leaders=group.slice(0,3);
    for(const r of leaders)legendItem(legend,r,colors.get(r.key)||palette[0],pp(r.points.at(-1)[index]));
    series=group.map(r=>({
      r,pts:windowed(r.points,start,end,true).map(p=>[p[0],p[index]]),
      color:colors.get(r.key)||(selected?palette[0]:'#a8b2ba'),dim:!selected&&!colors.has(r.key),step:true
    })).filter(s=>s.pts.length).reverse();
    // History never expires. Avoid spreading a growing result log into function arguments.
    low=Infinity;high=-Infinity;
    for(const line of series)for(const [,v] of line.pts){
      low=Math.min(low,v);high=Math.max(high,v);
    }
    if(id==='mean')low=Math.min(low,0);
    if(id!=='sd')high=Math.max(high,0);
    if(id==='score')low=0;
    if(high===low){high+=.1;low=id==='mean'?low-.1:Math.max(0,low-.1)}
    tipAt=(t,py)=>{
      const hits=series.map(s=>({s,point:at(s.pts,t)})).filter(m=>m.point);
      const closest=hits.reverse().sort((a,b)=>Math.abs(y(a.point[1])-py)-Math.abs(y(b.point[1])-py))[0];
      if(!closest)return [t,'No scores yet'];
      const r=closest.s.r,i=r.points.findLastIndex(p=>p[0]<=t);
      const [,score,mean,sd,n]=r.points[i];
      const [samples,raw]=r.evidence[i];
      if(!sumModel())return [t,focusName(r)+' · '+fmt(samples,0)+' tasks\nGain '+signed(mean)+' pp\nUncertainty '+pp(sd)+' pp\nPayout score '+pp(score)+' pp'];
      return [t,focusName(r)+' · '+fmt(samples,0)+' tasks · '+n+' batches\nObserved average '+signed(raw)+' pp\nDecayed gain '+signed(mean)+' pp\nStandard error '+pp(sd)+' pp\nDeduction '+pp(deduction*sd)+' pp\nPayout score '+pp(score)+' pp'];
    };
  }
  const y=v=>B-(B-T)*(trans(v)-trans(low))/(trans(high)-trans(low));
  const grid=h<160?2:4;
  let svg='';
  const label=(left,top,str,anchor='end',fill='#696969')=>'<text x="'+left+'" y="'+top+'" text-anchor="'+anchor+'" fill="'+fill+'">'+str+'</text>';
  const ticks=Array.from({length:grid+1},(_,i)=>inv(trans(low)+(trans(high)-trans(low))*i/grid));
  if(low<0&&high>0){
    const i=ticks.findIndex(v=>Math.abs(y(v)-y(0))<19);
    if(i<0)ticks.push(0);else ticks[i]=0;
  }
  for(const v of ticks){
    const pos=y(v);
    svg+='<path d="M'+L+' '+pos+'H'+R+'" stroke="'+(v===0?'#b6b6b6':'#e4e4e4')+'"/>';
    const tick=id==='commits'?fmt(v,high<.1?3:2):labelValue(v,true)+(id==='king'||id==='shares'?'%':'');
    svg+=label(L-7,pos+4,tick,'end',other?palette[0]:undefined);
    if(other)svg+=label(R+6,pos+4,fmt(v*other/high,0),'start',palette[1]);
  }
  const nt=Math.max(2,Math.min(7,1+Math.floor((R-L)/(end-start>=86400?121:77))));
  for(let i=0;i<nt;i++){
    const t=start+(end-start)*i/(nt-1);
    svg+=label(x(t),h-3,end-start>=86400?stamp(t):clock(t),i===0?'start':i===nt-1?'end':'middle');
  }
  const round=v=>Math.round(v*10)/10;
  for(const {pts,color,dim,area,step,stack,thin,faint,trend} of series){
    let path='';
    const last=pts.at(-1);
    let prevY;
    pts.forEach(([t,v],i)=>{
      const a=round(x(t)),b=round(y(v));
      if(step&&b===prevY&&i<pts.length-1)return;
      path+=!i?'M'+a+' '+b:step?'H'+a+'V'+b:'L'+a+' '+b;
      prevY=b;
    });
    if(trend){
      let band='';
      pts.forEach(([t,v,,,se],i)=>{band+=(i?'L':'M')+round(x(t))+' '+round(y(Math.min(100,v+se)));});
      for(let i=pts.length-1;i>=0;i--){
        const [t,v,,,se]=pts[i];
        band+='L'+round(x(t))+' '+round(y(Math.max(0,v-se)));
      }
      svg+='<path class="king-band" d="'+band+'Z" fill="'+color+'" fill-opacity=".2"/>';
    }
    if(stack||area){
      const key=id+(plot.closest('dialog')?'Large':'Small');
      if(area)svg+='<defs><linearGradient id="'+key+'" x2="0" y2="1"><stop stop-color="'+color+'" stop-opacity=".19"/><stop offset="1" stop-color="'+color+'" stop-opacity=".015"/></linearGradient></defs>';
      svg+='<path d="'+path+'V'+B+'H'+x(pts[0][0])+'Z" fill="'+(stack?color:'url(#'+key+')')+'"/>';
    }
    if(stack)continue;
    svg+='<path'+(faint?' class="king-raw"':trend?' class="king-trend"':'')+' d="'+path+'" fill="none" stroke="'+color+'" stroke-opacity="'+(faint ? .3 : dim ? .32 : 1)+'" stroke-width="'+(faint?1:trend?(plot.closest('dialog')?3.5:2.8):dim ? .85 : thin?1.4:1.9)+'" stroke-linejoin="round"'+(trend?' stroke-linecap="round"':'')+'/>';
    if(faint&&pts.length===1)svg+='<circle cx="'+x(last[0])+'" cy="'+y(last[1])+'" r="2" fill="'+color+'" fill-opacity=".4"/>';
    if(!dim&&!faint)svg+='<circle cx="'+x(last[0])+'" cy="'+y(last[1])+'" r="3.6" fill="'+color+'" stroke="white" stroke-width="1.5"/>';
  }
  plot.innerHTML='<svg aria-hidden="true">'+svg+'<path stroke="#55667a" stroke-dasharray="3 3"/></svg>';
  plot.setAttribute('role','img');
  plot.setAttribute('aria-label',title+' · '+legend.innerText.replaceAll('\n',' ')+' · '+stamp(start)+' to '+stamp(end)+' UTC');
  const guide=plot.firstChild.lastChild,tip=node('div','tip');
  tip.hidden=true;plot.append(tip);
  plot.onpointermove=plot.onpointerdown=e=>{
    const rect=plot.getBoundingClientRect();
    const t=start+(end-start)*Math.max(0,Math.min(1,(e.clientX-rect.left-L)/(R-L)));
    const [ts,info]=tipAt(t,e.clientY-rect.top);
    guide.setAttribute('d','M'+x(ts)+' '+T+'V'+B);
    tip.hidden=false;tip.textContent=stamp(ts)+' UTC\n'+info;
    tip.style.left=Math.max(0,x(ts)+tip.offsetWidth+12>w?x(ts)-tip.offsetWidth-10:x(ts)+10)+'px';
    tip.style.top=Math.min(0,h-tip.offsetHeight)+'px';
  };
  plot.onpointerleave=()=>{tip.hidden=true;guide.removeAttribute('d')};
}
function benchmarks(){
  const d=feeds.bench;
  if(!d){text('benchState','Unavailable · retrying');return}
  const isCurrent=Object.values(d.current?.benchmarks||{}).some(r=>finite(r.score));
  const hv=d.current?.head_version;
  text('benchState',faults.has('bench')?'Delayed':isCurrent?(hv?hv.slice(0,8)+' vs. baseline':'vs. baseline'):'King pending');
  const values=$('benchValues');values.replaceChildren();
  const pct=(x,p=1)=>finite(x)?fmt(x,p)+'%':'—';
  const pm=x=>finite(x)?' ± '+fmt(x,1):'';
  for(const [key,b] of Object.entries(d.benchmarks)){
    const n=node('span','ho-item'), cur=d.current?.benchmarks?.[key], base=d.baseline?.benchmarks?.[key];
    n.append(node('span','ho-name',b.label));
    n.append(node('b','',pct(cur?.score)));
    n.title='King '+pct(cur?.score)+pm(cur?.se)+' · baseline '+pct(base?.score)+pm(base?.se);
    if(finite(cur?.score)&&finite(base?.score)){const dd=cur.score-base.score;n.append(node('span','ho-delta '+(dd>0.05?'up':dd<-0.05?'down':''),(dd>0?'+':'')+fmt(dd,1)+' pp'))}
    values.append(n);
  }
}
function benchmarkDetails(el){
  const d=feeds.bench;
  if(!d){el.append(node('p','','Waiting for benchmark data.'));return}
  const head=d.current||{},base=d.baseline||{};
  const heading=head.finished_at?'Head '+(head.head_version||'').slice(0,8)+' · '+stamp(Date.parse(head.finished_at)/1000)+' UTC':'Current head pending';
  el.append(node('p','',heading+' · '+d.schedule));
  const scroller=node('div','scroll'),t=node('table'),tr=t.createTHead().insertRow();
  for(const name of ['Benchmark','Tasks × samples','Baseline','King','Change'])tr.append(node('th','',name));
  const body=t.createTBody();
  const summary=b=>finite(b?.score)?fmt(b.score)+'%'+(finite(b.se)?' ± '+fmt(b.se):''):'—';
  for(const [k,b] of Object.entries(d.benchmarks)){
    const old=base.benchmarks?.[k],cur=head.benchmarks?.[k],row=body.insertRow();
    const delta=finite(cur?.score)&&finite(old?.score)?signed(cur.score-old.score)+' pp':'—';
    for(const value of [b.label,b.problems+' × '+b.samples_per_problem,summary(old),summary(cur),delta])row.insertCell().textContent=value;
  }
  scroller.append(t);el.append(scroller,node('p','','Scores show mean accuracy ± standard error across problems. Baseline model · '+(base.model||'—')));
  const history=(d.history||[]).filter(r=>r.benchmarks&&r.finished_at);
  if(!history.length)return;
  el.append(node('h2','','History'));
  const list=node('div','scroll'),table=node('table'),h=table.createTHead().insertRow();
  h.append(node('th','','Run · UTC'));
  for(const b of Object.values(d.benchmarks))h.append(node('th','',b.label));
  const tbody=table.createTBody();
  for(const item of history.slice().reverse()){
    const row=tbody.insertRow();
    row.insertCell().textContent=stamp(Date.parse(item.finished_at)/1000);
    for(const k of Object.keys(d.benchmarks))row.insertCell().textContent=summary(item.benchmarks[k]);
  }
  list.append(table);el.append(list);
}
function openDialog(id,key=''){
  modal=id;modalKey=key;
  if(!dialog.open)dialog.showModal();
  detail();
}
function detail(){
  if(!dialog.open)return;
  const el=$('details');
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
    for(const [k,title,unit,,format] of cols.slice(1)){
      const div=node('div');
      div.append(node('dt','',unit.includes(' · pp')&&['mean','sd','penalty','score'].includes(k)?title+' · pp':title),node('dd','',finite(r[k])?format(r[k]):'—'));
      dl.append(div);
    }
    el.append(dl);
    if(r.active)el.append(button('View miner charts ↑',()=>{dialog.close();choose(r.key);location.hash='overview'},'outline'));
  }else if(modal==='help'){
    text('dialogTitle','Training payouts');
    if(sumModel()){
      el.append(node('p','','Score = max(0, decayed gain − 1.5 × standard error)'));
      const lines=[
        ['Gain','Average gain compares the challenger with its starting king across paired tasks. Decayed gain sums batch gains, including losses. Each contribution halves every 32 completed evaluations across the network.'],
        ['Deduction','The standard error measures uncertainty in the decayed sum. The deduction is 1.5 times that error. Gains, deductions and scores are in percentage points (pp).'],
        ['Weight','Registered hotkeys share training weight in proportion to positive scores. If none qualify, the weight burns to UID 0. Projections update with each evaluation. Finalized shares can lag the hourly weight update.']
      ];
      for(const [title,copy] of lines)el.append(node('h3','',title),node('p','',copy));
    }
    el.append(node('h3','','Earnings'),node('p','','Estimates use completed epochs and current prices. Scores and earnings follow the hotkey. A short ID distinguishes hotkeys that used the same UID.'));
    const link=node('a','','Full scoring rules ↗');
    link.href='/developers.html#payout';
    el.append(link);
  }else if(modal==='bench'){
    text('dialogTitle','Holdout benchmarks');benchmarkDetails(el);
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
$('showBench').onclick=document.querySelector('.benchLink').onclick=()=>openDialog('bench');
$('help').onclick=()=>openDialog('help');
function draw(){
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
  const inTable=$('miners').getBoundingClientRect().top<=innerHeight*.38;
  document.querySelectorAll('header a[href^="#"]').forEach(link=>{
    if(link.hash===(inTable?'#miners':'#overview'))link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll',nav,{passive:true});
nav();

// Fail independently. A malformed or delayed feed cannot reset other panels or turn missing data into zero.
const validPoints=(arr,size,unordered=false)=>Array.isArray(arr)&&arr.every((p,i)=>Array.isArray(p)&&p.length>=size&&p.slice(0,size).every(finite)&&(unordered||!i||arr[i-1][0]<=p[0]));
function parse(id,d){
  if(id==='activity'){
    if(!finite(d.generated_at)||!['in_flight','waiting','finished'].every(k=>finite(d.counts?.[k])))throw Error('Missing counts');
    return d;
  }
  if(id==='prices'){
    if(!d.incentive_prices)throw Error('Missing prices');
    return d.incentive_prices;
  }
  if(id==='bench'){
    if(!d.benchmarks||!d.baseline)throw Error('Missing benchmarks');
  }else if(id==='miner'){
    const validLine=r=>Number.isInteger(r.uid)&&typeof r.key==='string'&&r.points?.length&&validPoints(r.points,2);
    if(!finite(d.updated)||!finite(d.block)||!finite(d.minerShare)||!Array.isArray(d.scores)
      ||!d.scores.every(r=>validLine(r)&&validPoints(r.points,5)&&validPoints(r.evidence,2,true)&&r.points.length===r.evidence.length&&finite(r.projectedWeight))
      ||!d.incentiveShares?.every(validLine)||!d.payouts?.every(validLine))throw Error('Incomplete miner snapshot');
    if(feeds.miner?.block>d.block)throw Error('Outdated miner snapshot');
  }else if(!validPoints(d.points,3)||d.points.some(p=>p[1]<0||p[2]<0||id==='king'&&(p[2]===0||p[1]>p[2])))throw Error('Invalid time series');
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
  if(id==='activity'){activity();return}
  if(id==='bench'){benchmarks();if(modal==='bench')detail();return}
  if(id==='miner'&&feeds.miner)standings();
  if(id==='miner'||id==='prices'){
    prices();renderRows();
    if(modal==='miner'||modal==='help')detail();
    if(!feeds.miner&&faults.has('miner'))$('standings').rows[0].cells[0].textContent='Standings unavailable · retrying';
  }
  if(id!=='prices')resize();
}
const root='/public/telemetry/';
poll('activity','/public/mining.json',30000);
poll('miner',root+'miner-series.json',15000);
poll('commits',root+'commitments.json',30000);
poll('king',root+'king-accuracy.json',30000);
poll('prices','/incentive-live.json',60000);
poll('bench',root+'holdout.json',60000);
})();
