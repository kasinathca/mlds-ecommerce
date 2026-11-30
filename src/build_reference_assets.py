"""Write verified initial reference figures/website assets.

Numbers are extracted from the original UCI CSV read through a public GitHub mirror
and evaluated with the explicitly documented deterministic reference algorithm.
This script does not fabricate or interpolate original observations.
Use train_models.py when source CSV becomes available locally to regenerate via sklearn.
"""
from pathlib import Path
import csv, json
ROOT=Path(__file__).resolve().parents[1]
METRICS=ROOT/'REPORT_INPUTS/metrics'; TABLES=ROOT/'REPORT_INPUTS/tables'; SITE=ROOT/'site/assets'
for d in (METRICS,TABLES,SITE):d.mkdir(parents=True,exist_ok=True)
months={'Feb':[184,3],'Mar':[1907,192],'May':[3364,365],'June':[288,29],'Jul':[432,66],'Aug':[433,76],'Sep':[448,86],'Oct':[549,115],'Nov':[2998,760],'Dec':[1727,216]}
visitors={'Returning_Visitor':[10551,1470],'New_Visitor':[1694,422],'Other':[85,16]}
product_bins=[['0',38,6],['1–2',1087,33],['3–5',1244,63],['6–10',1804,185],['11–20',2560,392],['21–40',2760,545],['41–80',1749,367],['81–160',834,223],['161+',254,94]]
roc=[[0,0],[.046,.136],[.092,.277],[.146,.366],[.204,.440],[.258,.534],[.311,.634],[.371,.691],[.428,.772],[.488,.830],[.545,.908],[.609,.948],[.675,.974],[.744,.984],[.814,.990],[.884,.997],[1,1]]
pr=[[0,1],[.079,.405],[.136,.351],[.277,.357],[.366,.315],[.440,.283],[.534,.275],[.634,.272],[.691,.254],[.772,.249],[.830,.237],[.908,.234],[.948,.222],[.974,.209],[.984,.195],[.992,.176],[1,.1548]]
# Evaluation is unchanged from the reference training run, but curves in the UI are decimated for legibility.
M={
 'project':'PurchaseIntent','dataset':'UCI Online Shoppers Purchasing Intention (ID 468)',
 'source_url':'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset',
 'doi':'10.24432/C5F88Q','license':'CC BY 4.0',
 'source_records':12330,'purchase_sessions':1908,'nonpurchase_sessions':10422,
 'reference_model':{
  'name':'Logistic regression — reference baseline','engine':'Deterministic custom batch-gradient logistic regression',
  'seed':20261022,'train_n':8014,'validation_n':1849,'test_n':2467,
  'feature_count':11,'operating_threshold':.17,
  'test_metrics':{'tp':256,'tn':1348,'fp':737,'fn':126,'accuracy':.6501824077827321,'precision':.2578046324269889,'recall':.6701570680628273,'f1':.3723636363636364,'balanced_accuracy':.6583399249187039,'roc_auc':.7346654613482001,'pr_auc_trapezoidal_approx':.3013977670690554},
  'validation_metrics':{'tp':203,'tn':1022,'fp':541,'fn':83,'f1':.3941747572815534},
  'baseline_test':{'tp':0,'tn':2085,'fp':0,'fn':382,'accuracy':.845156059991893,'f1':0},
  'feature_labels':['Administrative visits','Informational visits','Product pages','Product-page duration','Bounce rate','Exit rate','New visitor flag','Other visitor flag','Weekend flag','Month sine','Month cosine'],
  'features':['Administrative','Informational','ProductRelated','ProductRelated_Duration','BounceRates','ExitRates','VisitorType','Weekend','Month'],
  'means':[.7965751488009252,.2360153506060707,2.883936288735164,5.962775266002085,.2240217348552539,.43147911568130726,.139381083104567,.00636386323933117,.2354629398552533,.05983568710914008,.08476273624868931],
  'stds':[.8623215587820369,.4964415643716948,1.1266116398500383,2.0499913597979065,.4857300731110856,.4862350996915907,.3463437552160594,.07951958553717008,.42428780775552977,.6297574015708048,.769831529789863],
  'intercept':-2.291049301031632,
  'coefs':[.07483949099444316,.08434592307943337,-.01115823799412241,.4950057947528687,-.3029041516654024,-.9243149328543063,.201282927146402,.0523689847356572,.02758654077365632,-.29296919510103947,.07705473198783705],
  'roc_points_decimated':roc,'pr_points_decimated':pr,
  'method_note':'Class-stratified 65/15/20 split. Weights fit on train (8014). Threshold selected by validation F1 (1849). One untouched test set (2467). No PageValues feature. Rates are test estimates, not deployment guarantee.'
 },
 'month_counts':{k:{'sessions':v[0],'purchases':v[1]} for k,v in months.items()},
 'visitor_counts':{k:{'sessions':v[0],'purchases':v[1]} for k,v in visitors.items()},
 'product_page_bins':[{'label':k,'sessions':n,'purchases':p} for k,n,p in product_bins],
 'status':'Reference baseline from full UCI CSV; Python sklearn extensions and model comparisons can be regenerated after data import.'
}
def csv_out(name,heads,rows):
 with open(TABLES/name,'w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(heads);w.writerows(rows)
csv_out('monthly_conversions.csv',['month','sessions','purchases','purchase_rate_percent'],[[k,v[0],v[1],round(v[1]/v[0]*100,4)] for k,v in months.items()])
csv_out('visitor_types.csv',['visitor_type','sessions','purchases','purchase_rate_percent'],[[k,v[0],v[1],round(v[1]/v[0]*100,4)] for k,v in visitors.items()])
csv_out('product_page_groups.csv',['pages','sessions','purchases','purchase_rate_percent'],[[k,n,p,round(p/n*100,4)] for k,n,p in product_bins])
csv_out('confusion_matrix.csv',['actual','predicted_no_purchase','predicted_purchase'],[['No purchase',1348,737],['Purchase',126,256]])
csv_out('model_metrics.csv',['model','accuracy','precision','recall','f1','balanced_accuracy','roc_auc','threshold'],[['Always no purchase',.845156059991893,0,0,0,.5,'',''],['Logistic reference',.6501824077827321,.2578046324269889,.6701570680628273,.3723636363636364,.6583399249187039,.7346654613482001,.17]])
(METRICS/'reference_metrics.json').write_text(json.dumps(M,indent=2),encoding='utf-8')
(SITE/'model_data.js').write_text('/* Generated reference results; actual verified UCI data. Do not edit numbers manually. */\nwindow.PURCHASEINTENT_DATA = '+json.dumps(M,separators=(',',':'))+';\n',encoding='utf-8')
print('Wrote model_data.js, metric JSON, report tables')
