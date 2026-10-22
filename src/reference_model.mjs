/** Deterministic self-contained reference trainer; Node >=18; no packages.
 * Reads an original UCI CSV, shuffles each class with LCG seed, trains logistic
 * regression by batch gradient descent and picks a validation F1 threshold.
 * Mirrors the browser reference engine and permits independent re-computation.
 * The source CSV must be fetched with `python src/fetch_data.py` first.
 */
import fs from 'node:fs';
import path from 'node:path';
const file=process.argv[2]??path.resolve('data/raw/online_shoppers_intention.csv');
if(!fs.existsSync(file)){console.error(`Missing ${file}. Run: python src/fetch_data.py`);process.exit(2)}
const lines=fs.readFileSync(file,'utf8').trim().split(/\r?\n/);
const headers=lines.shift().split(',');
if(headers.length!==18)throw Error('Unexpected CSV schema');
const rr=lines.map(l=>l.split(','));
if(rr.length!==12330)throw Error(`Expected 12330 rows, got ${rr.length}`);
const monthCodes={Jan:1,Feb:2,Mar:3,Apr:4,May:5,June:6,Jul:7,Aug:8,Sep:9,Oct:10,Nov:11,Dec:12};
const data=rr.map((a,i)=>({x:[Math.log1p(+a[0]),Math.log1p(+a[2]),Math.log1p(+a[4]),Math.log1p(+a[5]),+a[6]*10,+a[7]*10,a[15]==='New_Visitor'?1:0,a[15]==='Other'?1:0,a[16]==='TRUE'?1:0,Math.sin(2*Math.PI*(monthCodes[a[10]]||1)/12),Math.cos(2*Math.PI*(monthCodes[a[10]]||1)/12)],y:a[17]==='TRUE'?1:0,i}));
const rng=(seed)=>()=>{seed=(1664525*seed+1013904223)>>>0;return seed/4294967296};const rand=rng(20261022);
const groups=[data.filter(d=>!d.y),data.filter(d=>d.y)];for(const group of groups){for(let i=group.length-1;i>0;i--){let j=Math.floor(rand()*(i+1));[group[i],group[j]]=[group[j],group[i]];}}
const train=[],val=[],test=[];for(const group of groups){for(let i=0;i<group.length;i++){(i<Math.floor(group.length*.65)?train:i<Math.floor(group.length*.8)?val:test).push(group[i]);}}
const k=11,means=Array.from({length:k},(_,j)=>train.reduce((s,d)=>s+d.x[j],0)/train.length),sds=Array.from({length:k},(_,j)=>Math.sqrt(train.reduce((s,d)=>s+(d.x[j]-means[j])**2,0)/train.length)||1);
const normalized=(d)=>d.x.map((x,j)=>(x-means[j])/sds[j]), trainX=train.map(normalized),weights=Array(k+1).fill(0),sigmoid=v=>v>=0?1/(1+Math.exp(-v)):Math.exp(v)/(1+Math.exp(v)),prob=x=>sigmoid(weights[0]+x.reduce((s,v,j)=>s+v*weights[j+1],0));
for(let epoch=0;epoch<1200;epoch++){const grad=new Float64Array(k+1);for(let i=0;i<train.length;i++){const err=prob(trainX[i])-train[i].y;grad[0]+=err;for(let j=0;j<k;j++)grad[j+1]+=err*trainX[i][j];}const step=.35/Math.sqrt(1+epoch/120);weights[0]-=step*grad[0]/train.length;for(let j=0;j<k;j++)weights[j+1]-=step*(grad[j+1]/train.length+.0008*weights[j+1]);}
const vals=t=>t.map(d=>({y:d.y,p:prob(normalized(d))}));const valP=vals(val),testP=vals(test);
function metrics(p,thr){let tp=0,tn=0,fp=0,fn=0;for(const x of p){const a=x.p>=thr?1:0;if(x.y&&a)tp++;if(!x.y&&!a)tn++;if(!x.y&&a)fp++;if(x.y&&!a)fn++;}const precision=tp/(tp+fp)||0,recall=tp/(tp+fn)||0;return {tp,tn,fp,fn,accuracy:(tp+tn)/p.length,precision,recall,f1:2*precision*recall/(precision+recall)||0,balanced_accuracy:(recall+tn/(tn+fp))/2};}
let best={f1:-1,thr:.5};for(let i=15;i<=65;i++){let thr=i/100,m=metrics(valP,thr);if(m.f1>best.f1)best={thr,f1:m.f1}}
function curve(p,type){const st=[...p].sort((a,b)=>b.p-a.p),P=st.reduce((s,d)=>s+d.y,0),N=st.length-P;let tp=0,fp=0;const c=[type==='roc'?[0,0]:[0,1]];for(let i=0;i<st.length;i++){tp+=st[i].y;fp+=1-st[i].y;if(i===st.length-1||st[i].p!==st[i+1].p)c.push(type==='roc'?[fp/N,tp/P]:[tp/P,tp/(tp+fp)]);}return c}
function auc(c){let v=0;for(let i=1;i<c.length;i++)v+=(c[i][0]-c[i-1][0])*(c[i][1]+c[i-1][1])/2;return v}
const result={source_rows:rr.length,splits:{train:train.length,validation:val.length,test:test.length},best_threshold:best.thr,validation:metrics(valP,best.thr),test:metrics(testP,best.thr),roc_auc:auc(curve(testP,'roc')),pr_auc_trapezoidal_approx:auc(curve(testP,'pr')),means,stds:sds,intercept:weights[0],coefs:weights.slice(1)};
console.log(JSON.stringify(result,null,2));
