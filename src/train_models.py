"""Scikit-learn model-comparison extension and canonical asset generator.

Run `python src/fetch_data.py` first (network required once), then
`python src/train_models.py`. This overwrites the website's initial verified
reference model metrics with freshly computed local scikit-learn results.

No PageValues or other target-derived fields are included. Model selection
and threshold tuning use train/validation only; the test is held out.
"""
from __future__ import annotations
import csv,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,precision_score,recall_score,
                             f1_score,confusion_matrix,roc_auc_score,average_precision_score,roc_curve,precision_recall_curve)
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/online_shoppers_intention.csv'
ASSETS=ROOT/'site/assets'; METRICS=ROOT/'REPORT_INPUTS/metrics';TABLES=ROOT/'REPORT_INPUTS/tables'
MONTHS={m:i for i,m in enumerate(['Jan','Feb','Mar','Apr','May','June','Jul','Aug','Sep','Oct','Nov','Dec'],start=1)}
FEATURES=['Administrative','Informational','ProductRelated','ProductRelated_Duration','BounceRates','ExitRates','VisitorType','Weekend','Month']

def load_and_validate():
    if not RAW.exists():raise FileNotFoundError(f'{RAW} is missing. Run: python src/fetch_data.py')
    frame=pd.read_csv(RAW)
    if len(frame)!=12330 or 'Revenue' not in frame:raise ValueError('Unexpected dataset size or columns')
    labels=frame['Revenue'].astype(str).str.upper().str.strip().map({'TRUE':1,'FALSE':0})
    if labels.isna().any():raise ValueError('Unrecognised revenue values')
    if int(labels.sum())!=1908:raise ValueError('Expected exactly 1908 positive sessions')
    for k in FEATURES:
        if frame[k].isna().any():raise ValueError('Missing model input: '+k)
    return frame,labels.astype(int)

def features(df):
    """Pure row transformation, fitted scales created on training partition only."""
    m=df.Month.map(MONTHS)
    if m.isna().any():raise ValueError('Unknown month label')
    return pd.DataFrame({
        'Administrative':np.log1p(df.Administrative.astype(float)),
        'Informational':np.log1p(df.Informational.astype(float)),
        'ProductRelated':np.log1p(df.ProductRelated.astype(float)),
        'ProductRelated_Duration':np.log1p(df.ProductRelated_Duration.astype(float)),
        'BounceRates':df.BounceRates.astype(float)*10,
        'ExitRates':df.ExitRates.astype(float)*10,
        'New_Visitor':(df.VisitorType=='New_Visitor').astype(float),
        'Other_Visitor':(df.VisitorType=='Other').astype(float),
        'Weekend':df.Weekend.astype(str).str.upper().eq('TRUE').astype(float),
        'Month_sine':np.sin(2*np.pi*m.astype(float)/12),
        'Month_cosine':np.cos(2*np.pi*m.astype(float)/12),
    },index=df.index)

def scores(y,probs,threshold):
    pred=(np.asarray(probs)>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel().tolist()
    return {'tn':tn,'fp':fp,'fn':fn,'tp':tp,
        'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
        'precision':float(precision_score(y,pred,zero_division=0)),
        'recall':float(recall_score(y,pred,zero_division=0)),
        'f1':float(f1_score(y,pred,zero_division=0)),
        'roc_auc':float(roc_auc_score(y,probs)),
        'average_precision':float(average_precision_score(y,probs))}

def choose_threshold(y,probs):
    candidates=np.round(np.linspace(.1,.8,71),4)
    return float(max(candidates,key=lambda t:(f1_score(y,np.asarray(probs)>=t,zero_division=0),-abs(t-.5))))

def decimate(points,n=40):
    a=np.asarray(points)
    inds=np.unique(np.linspace(0,len(a)-1,min(n,len(a)),dtype=int))
    return [[float(v) for v in a[i]] for i in inds]

def write_csv(path,header,rows):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)

def main():
    frame,y=load_and_validate();x=features(frame)
    # Fixed, reproducible 65/15/20 class-stratified split.
    x_train,x_hold,y_train,y_hold=train_test_split(x,y,test_size=.35,stratify=y,random_state=42)
    x_val,x_test,y_val,y_test=train_test_split(x_hold,y_hold,test_size=20/35,stratify=y_hold,random_state=42)
    scaler=StandardScaler().fit(x_train)
    train=scaler.transform(x_train);val=scaler.transform(x_val);test=scaler.transform(x_test)
    candidates={
        'Logistic regression':LogisticRegression(max_iter=1500,random_state=42),
        'Decision tree':DecisionTreeClassifier(max_depth=5,min_samples_leaf=35,random_state=42),
        'Random forest':RandomForestClassifier(n_estimators=160,max_depth=11,min_samples_leaf=12,n_jobs=-1,random_state=42),
        'Majority baseline':DummyClassifier(strategy='prior')
    }
    evaluated={};fitted={}
    for name,model in candidates.items():
        model.fit(train,y_train)
        pval=model.predict_proba(val)[:,1]
        threshold=.5 if name=='Majority baseline' else choose_threshold(y_val,pval)
        evaluated[name]={'threshold':threshold,'validation':scores(y_val,pval,threshold),
                         'test':scores(y_test,model.predict_proba(test)[:,1],threshold)}
        fitted[name]=model
    # Choose on validation, not on test performance.
    selection=max((name for name in evaluated if name!='Majority baseline'), key=lambda k:evaluated[k]['validation']['f1'])
    # Browser deliberately exports the logistic model; never mislabel it as another model.
    logistic=fitted['Logistic regression'];lt=evaluated['Logistic regression'];
    preds=logistic.predict_proba(test)[:,1]
    fpr,tpr,_=roc_curve(y_test,preds);precision,recall,_=precision_recall_curve(y_test,preds)
    old=json.loads((METRICS/'reference_metrics.json').read_text(encoding='utf-8'))
    old['reference_model'].update({
        'name':'Logistic regression — scikit-learn','engine':'scikit-learn LogisticRegression; fit on training split',
        'seed':42,'train_n':len(y_train),'validation_n':len(y_val),'test_n':len(y_test),
        'operating_threshold':lt['threshold'],'test_metrics':lt['test'], 'validation_metrics':lt['validation'],
        'means':scaler.mean_.tolist(),'stds':scaler.scale_.tolist(),
        'intercept':float(logistic.intercept_[0]),'coefs':logistic.coef_[0].tolist(),
        'roc_points_decimated':decimate(list(zip(fpr,tpr))),
        'pr_points_decimated':decimate(list(zip(recall[::-1],precision[::-1]))),
        'baseline_test':evaluated['Majority baseline']['test']
    })
    old['reference_model']['method_note']='Scikit-learn 65/15/20 stratified train/validation/test split; threshold selected only on validation.'
    old['model_comparison']=evaluated
    old['selected_model_by_validation_f1']=selection
    old['status']='Regenerated from local original UCI CSV using scikit-learn; browser prediction uses exported LogisticRegression.'
    METRICS.mkdir(exist_ok=True,parents=True);ASSETS.mkdir(exist_ok=True,parents=True);TABLES.mkdir(exist_ok=True,parents=True)
    (METRICS/'reference_metrics.json').write_text(json.dumps(old,indent=2),encoding='utf-8')
    (ASSETS/'model_data.js').write_text('/* Generated by src/train_models.py. */\nwindow.PURCHASEINTENT_DATA = '+json.dumps(old,separators=(',',':'))+';\n',encoding='utf-8')
    write_csv(TABLES/'model_comparison.csv',['model','threshold','validation_f1','test_f1','test_precision','test_recall','test_accuracy','test_roc_auc','test_average_precision'],[[n,round(e['threshold'],4),e['validation']['f1'],e['test']['f1'],e['test']['precision'],e['test']['recall'],e['test']['accuracy'],e['test']['roc_auc'],e['test']['average_precision']] for n,e in evaluated.items()])
    cm=lt['test'];write_csv(TABLES/'confusion_matrix.csv',['actual','predicted_no_purchase','predicted_purchase'],[['No purchase',cm['tn'],cm['fp']],['Purchase',cm['fn'],cm['tp']]])
    write_csv(TABLES/'model_metrics.csv',['model','accuracy','precision','recall','f1','balanced_accuracy','roc_auc','threshold'],[[n,e['test']['accuracy'],e['test']['precision'],e['test']['recall'],e['test']['f1'],e['test']['balanced_accuracy'],e['test']['roc_auc'],e['threshold']] for n,e in evaluated.items()])
    from render_figures import render
    render()
    print('Models evaluated (holdout; decision selected on validation):')
    for n,e in evaluated.items():print(f"{n:<21} F1={e['test']['f1']:.3f}  ROC-AUC={e['test']['roc_auc']:.3f}  threshold={e['threshold']:.2f}")
    print('Best validation F1:',selection,'; browser inference: Logistic regression')

if __name__=='__main__':main()
