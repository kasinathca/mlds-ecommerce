/* PurchaseIntent static UI: no external requests, frameworks, or tracking. */
(() => {
'use strict';
const D=window.PURCHASEINTENT_DATA;
if (!D) {document.body.textContent='Required model data is missing. Check assets/model_data.js.';return;}
const el=(id)=>document.getElementById(id);
const fmt=(n)=>Number(n).toLocaleString('en-IN');
const pct=(x,d=1)=>(100*x).toFixed(d)+'%';
const esc=(v)=>String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const SVG='http://www.w3.org/2000/svg';
const M=D.reference_model;
const BM=D.browser_model;
const mOrder=['Feb','Mar','May','June','Jul','Aug','Sep','Oct','Nov','Dec'];
const fullMonth={Feb:2,Mar:3,May:5,June:6,Jul:7,Aug:8,Sep:9,Oct:10,Nov:11,Dec:12};
let currentPage='overview', currentCurve='roc', currentTable=[];
function navigate(page){const target=el('page-'+page);if(!target)return;document.querySelectorAll('.page').forEach(p=>{p.hidden=p!==target;p.classList.toggle('active',p===target)});document.querySelectorAll('.nav-link').forEach(n=>{const active=n.dataset.page===page;n.classList.toggle('active',active);if(active)n.setAttribute('aria-current','page');else n.removeAttribute('aria-current')});currentPage=page;window.location.hash=page;window.scrollTo({top:0,behavior:'instant'});if(page==='predict')requestAnimationFrame(()=>el('product')?.focus({preventScroll:true}));}
document.querySelectorAll('.nav-link').forEach(b=>b.addEventListener('click',()=>navigate(b.dataset.page)));
document.querySelectorAll('[data-goto]').forEach(b=>b.addEventListener('click',()=>navigate(b.dataset.goto)));
const parsedHash=window.location.hash.replace(/^#/,'');navigate(['overview','dataset','models','predict','method'].includes(parsedHash)?parsedHash:'overview');
window.addEventListener('hashchange',()=>{const h=window.location.hash.slice(1);if(h!==currentPage&&['overview','dataset','models','predict','method'].includes(h))navigate(h)});
const monthly=mOrder.map(k=>({name:k,sessions:D.month_counts[k].sessions,purchases:D.month_counts[k].purchases,rate:D.month_counts[k].purchases/D.month_counts[k].sessions}));
const visitors=Object.entries(D.visitor_counts).map(([name,v])=>({name:name.replace('_',' '),sessions:v.sessions,purchases:v.purchases,rate:v.purchases/v.sessions}));
const bins=D.product_page_bins.map(v=>({name:v.label,sessions:v.sessions,purchases:v.purchases,rate:v.purchases/v.sessions}));
function chartBars(target,rows,opts={}){
 const w=600,h=opts.compact?252:290, left=44,right=14, top=12,bottom=opts.compact?43:49;
 const max=Math.max(...rows.map(r=>r.rate))*1.18, cw=w-left-right,ch=h-top-bottom;
 const step=cw/rows.length, barW=Math.min(40,step*.57);
 let parts=[];for(let i=0;i<=4;i++){const value=max*i/4,y=top+ch-(value/max)*ch;parts.push(`<line class="gridline" x1="${left}" y1="${y.toFixed(2)}" x2="${w-right}" y2="${y.toFixed(2)}"/><text class="axis" x="${left-8}" y="${(y+3).toFixed(2)}" text-anchor="end">${Math.round(value*100)}%</text>`)}
 rows.forEach((r,i)=>{const cx=left+i*step+step/2,bh=Math.max(1,ch*r.rate/max), y=top+ch-bh;
  parts.push(`<rect tabindex="0" role="img" aria-label="${esc(r.name)}: ${fmt(r.purchases)} purchases in ${fmt(r.sessions)} sessions, ${pct(r.rate)} rate" data-tip="${esc(r.name)}: ${fmt(r.purchases)} purchases / ${fmt(r.sessions)} sessions · ${pct(r.rate)}" class="bar" x="${(cx-barW/2).toFixed(2)}" y="${y.toFixed(2)}" width="${barW.toFixed(2)}" height="${bh.toFixed(2)}" rx="1"/>`);
  parts.push(`<text class="bar-label" x="${cx.toFixed(2)}" y="${h-bottom+17}" text-anchor="middle">${esc(r.name)}</text>`);
 });
 el(target).innerHTML=`<svg role="img" aria-label="Observed purchase rates" viewBox="0 0 ${w} ${h}" xmlns="${SVG}">${parts.join('')}</svg>`;
}
chartBars('monthly-chart',monthly,{compact:true});
function currentRows(){const dim=el('dimension').value;return dim==='month'?monthly:dim==='visitor'?visitors:bins;}
function renderDataset(){currentTable=currentRows();chartBars('segment-chart',currentTable);const body=el('segment-table').querySelector('tbody');body.innerHTML=currentTable.map(r=>`<tr tabindex="0" data-tip="${esc(r.name)}: ${fmt(r.purchases)} / ${fmt(r.sessions)} sessions, ${pct(r.rate)} purchased"><td>${esc(r.name)}</td><td>${fmt(r.sessions)}</td><td>${fmt(r.purchases)}</td><td>${pct(r.rate)}</td></tr>`).join('');el('segment-summary').textContent=`${currentTable.length} groups · ${fmt(currentTable.reduce((s,r)=>s+r.sessions,0))} source sessions represented`}
el('dimension').addEventListener('change',renderDataset);renderDataset();
el('export-segment').addEventListener('click',()=>{const header=['Group','Sessions','Purchases','Observed purchase rate'];const output=[header,...currentTable.map(r=>[r.name,r.sessions,r.purchases,Number((r.rate*100).toFixed(5))])].map(row=>row.map(v=>'"'+String(v).replace(/"/g,'""')+'"').join(',')).join('\r\n');const blob=new Blob(['\uFEFF'+output],{type:'text/csv;charset=utf-8;'});const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='purchaseintent_'+el('dimension').value+'_groups.csv';document.body.appendChild(a);a.click();a.remove();URL.revokeObjectURL(url)});
const R=M.test_metrics;for(const [id,v] of [['stat-sessions',D.source_records],['stat-purchases',D.purchase_sessions],['stat-rate',pct(D.purchase_sessions/D.source_records)],['stat-test',M.test_n],['met-precision',pct(R.precision)],['met-recall',pct(R.recall)],['met-f1',R.f1.toFixed(3)],['met-auc',R.roc_auc.toFixed(3)],['met-ap',R.average_precision.toFixed(3)],['met-balanced',pct(R.balanced_accuracy)],['cm-tn',R.tn],['cm-fp',R.fp],['cm-fn',R.fn],['cm-tp',R.tp]]){const x=el(id);if(x){if(id.startsWith('cm-'))x.innerHTML=`${fmt(v)}<small>${id.substring(3).toUpperCase()}</small>`;else x.textContent=typeof v==='number'&&v>100?fmt(v):v;}}
el('selected-model-label').textContent=`Selected · ${M.name}`;el('prediction-threshold').textContent=pct(M.operating_threshold,0);
const primaryModels=['DummyClassifier','Logistic Regression','Decision Tree','Random Forest','HistGradientBoosting'];
el('model-comparison-body').innerHTML=primaryModels.map(name=>{const r=D.model_comparison[name];return `<tr tabindex="0" data-tip="${esc(name)} test F1 ${r.test.f1.toFixed(3)}"><td>${esc(name)}</td><td>${r.validation.f1.toFixed(3)}</td><td>${r.test.f1.toFixed(3)}</td><td>${r.test.precision.toFixed(3)}</td><td>${r.test.recall.toFixed(3)}</td><td>${r.test.roc_auc.toFixed(3)}</td><td>${r.test.average_precision.toFixed(3)}</td></tr>`}).join('');
function drawCurve(type){const roc=type==='roc', points=D.curves[M.name][roc?'roc':'pr'];
 const w=600,h=284,l=49,r=16,t=17,b=42,cw=w-l-r,ch=h-t-b;
 const xy=(p)=>[l+cw*p[0],t+ch*(1-p[1])];let s=[];
 for(let v=0;v<=1.0001;v+=.25){let y=t+ch*(1-v),x=l+cw*v;s.push(`<line class="gridline" x1="${l}" x2="${w-r}" y1="${y}" y2="${y}"/><text class="axis" x="${l-8}" y="${y+4}" text-anchor="end">${Math.round(v*100)}%</text>`);s.push(`<text class="axis" x="${x}" y="${h-b+18}" text-anchor="middle">${Math.round(v*100)}%</text>`)}
 if(roc)s.push(`<path class="reference" d="M${l} ${t+ch} L${l+cw} ${t}"/>`);
 const path=points.map((p,i)=>{const [x,y]=xy(p);return `${i?'L':'M'}${x.toFixed(1)},${y.toFixed(1)}`}).join(' ');
 s.push(`<path class="line" d="${path}"/>`);
 for(const p of points){const [x,y]=xy(p);s.push(`<circle tabindex="0" role="img" aria-label="${roc?'False positive rate':'Recall'} ${pct(p[0])}, ${roc?'true positive rate':'precision'} ${pct(p[1])}" data-tip="${roc?'FPR':'Recall'} ${pct(p[0])} · ${roc?'TPR':'Precision'} ${pct(p[1])}" class="focus-node" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4"/>`)}
 s.push(`<text class="axis" x="${l+cw/2}" y="${h-5}" text-anchor="middle">${roc?'False positive rate':'Recall'}</text>`);
 s.push(`<text class="axis" transform="translate(13,${t+ch/2}) rotate(-90)" text-anchor="middle">${roc?'True positive rate':'Precision'}</text>`);
 el('curve-chart').innerHTML=`<svg role="img" aria-label="${roc?'ROC':'Precision recall'} curve decimated from holdout predictions" viewBox="0 0 ${w} ${h}">${s.join('')}</svg>`;
 el('curve-caption').textContent=roc?`${M.name}: ROC-AUC = ${R.roc_auc.toFixed(3)} on the frozen test set. Diagonal shows random ranking.`:`${M.name}: Average Precision = ${R.average_precision.toFixed(3)} on the frozen test set; operating-threshold precision = ${pct(R.precision)}, recall = ${pct(R.recall)}.`;
 document.querySelectorAll('[data-curve]').forEach(b=>{b.classList.toggle('selected',b.dataset.curve===type);b.setAttribute('aria-pressed',String(b.dataset.curve===type))});
}
document.querySelectorAll('[data-curve]').forEach(b=>b.addEventListener('click',()=>{currentCurve=b.dataset.curve;drawCurve(currentCurve)}));drawCurve('roc');
function transformed(record){const totalPages=record.admin+record.info+record.product,totalDuration=record.adminDuration+record.infoDuration+record.duration;const values={Administrative:record.admin,Administrative_Duration:record.adminDuration,Informational:record.info,Informational_Duration:record.infoDuration,ProductRelated:record.product,ProductRelated_Duration:record.duration,BounceRates:record.bounce,ExitRates:record.exit,SpecialDay:record.specialDay,TotalPages:totalPages,TotalDuration:totalDuration,AvgAdministrativeDuration:record.admin?record.adminDuration/record.admin:0,AvgInformationalDuration:record.info?record.infoDuration/record.info:0,AvgProductDuration:record.product?record.duration/record.product:0,ProductPageShare:totalPages?record.product/totalPages:0,ProductEngagementIntensity:Math.log1p(record.product)*Math.log1p(record.duration)};const vector=BM.numeric_features.map(name=>values[name]);const cats={Month:record.month,OperatingSystems:record.operatingSystem,Browser:record.browser,Region:record.region,TrafficType:record.trafficType,VisitorType:record.visitor,Weekend:record.weekend?'TRUE':'FALSE'};BM.categorical_features.forEach((name,i)=>BM.categories[i].forEach(value=>vector.push(cats[name]===value?1:0)));return vector;}
function treeValue(tree,x){let i=0;if(tree.positive){while(tree.left[i]!==-1)i=x[tree.feature[i]]<=tree.threshold[i]?tree.left[i]:tree.right[i];return tree.positive[i];}while(!tree.leaf[i]){const v=x[tree.feature[i]],left=Number.isNaN(v)?Boolean(tree.missing_left[i]):v<=tree.threshold[i];i=left?tree.left[i]:tree.right[i];}return tree.value[i];}
function score(record){const x=transformed(record);if(BM.type==='hist_gradient_boosting'){let z=BM.baseline;BM.trees.forEach(tree=>{z+=treeValue(tree,x)});return z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z));}if(BM.type==='random_forest')return BM.trees.reduce((sum,tree)=>sum+treeValue(tree,x),0)/BM.trees.length;throw new Error('Unsupported local model artifact');}
function getRecord(){const mapping={product:'product',duration:'duration',admin:'admin',info:'info',bounce:'bounce',exit:'exit','admin-duration':'adminDuration','info-duration':'infoDuration','special-day':'specialDay','traffic-type':'trafficType'};const r={};for(const [id,key] of Object.entries(mapping)){const input=el(id),v=Number(input.value);if(input.value.trim()===''||!Number.isFinite(v)||!input.checkValidity())throw new Error('Please enter valid numbers within the labelled ranges.');r[key]=v;}r.month=el('month').value;r.visitor=el('visitor').value;r.operatingSystem=el('operating-system').value;r.browser=el('browser').value;r.region=el('region').value;r.trafficType=String(r.trafficType);r.weekend=el('weekend').checked;return r;}
function updatePrediction(){try{const r=getRecord();const p=score(r);el('form-error').textContent='';el('prediction-value').textContent=pct(p);el('score-fill').style.width=pct(p);const selected=p>=M.operating_threshold;el('prediction-class').textContent=selected?'Predicted class: Purchase':'Predicted class: No purchase';el('prediction-explanation').textContent=`The ${M.name} score is ${pct(p)} for this hypothetical completed session. The validation-selected rule uses a ${pct(M.operating_threshold,0)} threshold. The score is not a calibrated probability or certainty.`;return p;}catch(err){el('form-error').textContent=err.message;return null}}
el('session-form').addEventListener('submit',e=>{e.preventDefault();updatePrediction()});el('session-form').addEventListener('change',()=>updatePrediction());
el('reset-form').addEventListener('click',()=>{el('session-form').reset();for(const [id,v] of Object.entries({product:18,duration:500,admin:2,info:1,bounce:.02,exit:.04,'admin-duration':45,'info-duration':20,'special-day':0,'traffic-type':2})){el(id).value=v;}el('month').value='Nov';el('visitor').value='Returning_Visitor';el('operating-system').value='2';el('browser').value='2';el('region').value='2';el('weekend').checked=false;updatePrediction()});updatePrediction();
// Unified accessible tooltip: hover, focus and tapping information controls.
const tip=el('floating-tip');let active=null;
function placeTip(node){const box=node.getBoundingClientRect();tip.hidden=false;const width=tip.offsetWidth||250,height=tip.offsetHeight||40;let x=box.left+box.width/2-width/2;x=Math.max(8,Math.min(window.innerWidth-width-8,x));let y=box.top-height-12;if(y<8)y=box.bottom+10;if(y+height>window.innerHeight-8)y=Math.max(8,window.innerHeight-height-8);tip.style.left=x+'px';tip.style.top=y+'px';}
function showTip(node){if(!node||!node.dataset.tip)return;active=node;tip.textContent=node.dataset.tip;placeTip(node)}
function hideTip(node){if(!node||active===node){tip.hidden=true;active=null}}
document.addEventListener('pointerover',e=>{const node=e.target.closest?.('[data-tip]');if(node&&node!==active)showTip(node)});
document.addEventListener('pointerout',e=>{const node=e.target.closest?.('[data-tip]');if(node&&!node.contains(e.relatedTarget)&&!node.matches(':focus'))hideTip(node)});
document.addEventListener('focusin',e=>{const node=e.target.closest?.('[data-tip]');if(node)showTip(node)});
document.addEventListener('focusout',e=>{const node=e.target.closest?.('[data-tip]');if(node)hideTip(node)});
document.addEventListener('click',e=>{const node=e.target.closest?.('.help[data-tip]');if(node){if(node===active&&!tip.hidden)hideTip(node);else showTip(node)}});
document.addEventListener('keydown',e=>{if(e.key==='Escape')hideTip()});window.addEventListener('scroll',()=>hideTip(),{passive:true});window.addEventListener('resize',()=>hideTip());
window.PurchaseIntentTest={score,model:M};
})();
