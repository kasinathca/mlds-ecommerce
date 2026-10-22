"""Leakage-controlled model selection and evidence export for PurchaseIntent.

The exact reference split is preserved. Candidate pipelines are tuned only on
training folds, thresholds are selected on validation, and test labels are used
once for final reporting. PageValues is excluded from the primary experiment.
"""
from __future__ import annotations

import json, math, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,make_scorer)
from sklearn.model_selection import GridSearchCV, StratifiedKFold,cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/online_shoppers_intention.csv'
RESULTS=ROOT/'REPORT_INPUTS/results'; DATASET=ROOT/'REPORT_INPUTS/dataset'
METHODOLOGY=ROOT/'REPORT_INPUTS/methodology'; INTERPRETATIONS=ROOT/'REPORT_INPUTS/interpretations'
VERIFICATION=ROOT/'REPORT_INPUTS/verification'; ASSETS=ROOT/'site/assets'; MODELS=ROOT/'models'
SEED=20261022
BASE_NUMERIC=['Administrative','Administrative_Duration','Informational','Informational_Duration',
 'ProductRelated','ProductRelated_Duration','BounceRates','ExitRates','SpecialDay']
CATEGORICAL=['Month','OperatingSystems','Browser','Region','TrafficType','VisitorType','Weekend']
ENGINEERED=['TotalPages','TotalDuration','AvgAdministrativeDuration','AvgInformationalDuration',
 'AvgProductDuration','ProductPageShare','ProductEngagementIntensity']
NUMERIC=BASE_NUMERIC+ENGINEERED; SOURCE_COLUMNS=BASE_NUMERIC+CATEGORICAL

def load_and_validate():
    if not RAW.exists(): raise FileNotFoundError(f'{RAW} is missing. Run: python src/fetch_data.py')
    frame=pd.read_csv(RAW)
    expected=['Administrative','Administrative_Duration','Informational','Informational_Duration',
      'ProductRelated','ProductRelated_Duration','BounceRates','ExitRates','PageValues','SpecialDay',
      'Month','OperatingSystems','Browser','Region','TrafficType','VisitorType','Weekend','Revenue']
    if list(frame.columns)!=expected or len(frame)!=12330: raise ValueError('Unexpected UCI schema or record count')
    y=frame.Revenue.astype(str).str.upper().str.strip().map({'TRUE':1,'FALSE':0})
    if y.isna().any() or y.value_counts().to_dict()!={0:10422,1:1908}: raise ValueError('Unexpected labels')
    return frame,y.astype(int)

def safe_divide(a,b): return np.divide(a,b,out=np.zeros(len(a),dtype=float),where=np.asarray(b)!=0)

def features(frame,include_page_values=False):
    """Row-local feature engineering; no fitted statistics or target access."""
    out=frame[SOURCE_COLUMNS].copy(); out['Weekend']=out.Weekend.astype(str).str.upper()
    for name in ['OperatingSystems','Browser','Region','TrafficType']: out[name]=out[name].astype(str)
    out['TotalPages']=frame.Administrative+frame.Informational+frame.ProductRelated
    out['TotalDuration']=frame.Administrative_Duration+frame.Informational_Duration+frame.ProductRelated_Duration
    out['AvgAdministrativeDuration']=safe_divide(frame.Administrative_Duration,frame.Administrative)
    out['AvgInformationalDuration']=safe_divide(frame.Informational_Duration,frame.Informational)
    out['AvgProductDuration']=safe_divide(frame.ProductRelated_Duration,frame.ProductRelated)
    out['ProductPageShare']=safe_divide(frame.ProductRelated,out.TotalPages)
    out['ProductEngagementIntensity']=np.log1p(frame.ProductRelated)*np.log1p(frame.ProductRelated_Duration)
    if include_page_values: out['PageValues']=frame.PageValues.astype(float)
    return out

def js_lcg_split(y):
    """Reproduce src/reference_model.mjs indices exactly."""
    state=SEED
    def rand():
        nonlocal state
        state=(1664525*state+1013904223)&0xFFFFFFFF
        return state/4294967296
    groups=[np.flatnonzero(y.to_numpy()==label).tolist() for label in (0,1)]
    for group in groups:
        for i in range(len(group)-1,0,-1):
            j=math.floor(rand()*(i+1)); group[i],group[j]=group[j],group[i]
    train=[]; val=[]; test=[]
    for group in groups:
        n65,n80=math.floor(len(group)*.65),math.floor(len(group)*.8)
        train+=group[:n65]; val+=group[n65:n80]; test+=group[n80:]
    return np.asarray(train),np.asarray(val),np.asarray(test)

def preprocessor(numeric,scale):
    steps=[('imputer',SimpleImputer(strategy='median'))]
    if scale: steps.append(('scale',StandardScaler()))
    return ColumnTransformer([('numeric',Pipeline(steps),numeric),('categorical',Pipeline([
      ('imputer',SimpleImputer(strategy='most_frequent')),
      ('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CATEGORICAL)],
      verbose_feature_names_out=False)

def candidates(numeric):
    return {
      'Logistic Regression':(Pipeline([('preprocess',preprocessor(numeric,True)),('model',LogisticRegression(max_iter=2500,random_state=SEED))]),
        {'model__C':[.1,1.,10.],'model__class_weight':[None,'balanced']}),
      'Decision Tree':(Pipeline([('preprocess',preprocessor(numeric,False)),('model',DecisionTreeClassifier(random_state=SEED))]),
        {'model__max_depth':[4,7,10],'model__min_samples_leaf':[20,50],'model__class_weight':[None,'balanced']}),
      'Random Forest':(Pipeline([('preprocess',preprocessor(numeric,False)),('model',RandomForestClassifier(n_estimators=240,n_jobs=-1,random_state=SEED))]),
        {'model__max_depth':[8,12,None],'model__min_samples_leaf':[5,15],'model__max_features':['sqrt'],'model__class_weight':[None,'balanced_subsample']}),
      'HistGradientBoosting':(Pipeline([('preprocess',preprocessor(numeric,False)),('model',HistGradientBoostingClassifier(random_state=SEED,early_stopping=True))]),
        {'model__learning_rate':[.05,.1],'model__max_iter':[120,220],'model__max_leaf_nodes':[15,31],'model__l2_regularization':[0.,1.]})}

def metrics(y,p,t):
    pred=np.asarray(p)>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
      'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),
      'f1':float(f1_score(y,pred,zero_division=0)),'roc_auc':float(roc_auc_score(y,p)),
      'average_precision':float(average_precision_score(y,p)),'brier_score':float(brier_score_loss(y,p)),
      'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def threshold_table(y,p):
    rows=[]
    for t in np.round(np.arange(.05,.751,.01),2):
        pred=p>=t; rows.append({'threshold':t,'precision':precision_score(y,pred,zero_division=0),
          'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0)})
    return pd.DataFrame(rows)

def choose_threshold(y,p):
    row=threshold_table(y,p).sort_values(['f1','precision','threshold'],ascending=[False,False,False]).iloc[0]
    return float(row.threshold)

def max_threshold_f1(y,p):
    return float(threshold_table(pd.Series(y),np.asarray(p)).f1.max())

def curve_points(y,p):
    fpr,tpr,_=roc_curve(y,p); precision,recall,_=precision_recall_curve(y,p)
    return np.column_stack([fpr,tpr]).tolist(),np.column_stack([recall[::-1],precision[::-1]]).tolist()

def jsonable_params(params): return {k.replace('model__',''):v for k,v in params.items()}

def export_forest(pipeline,threshold):
    prep=pipeline.named_steps['preprocess']; forest=pipeline.named_steps['model']; trees=[]
    for estimator in forest.estimators_:
        tree=estimator.tree_; trees.append({'left':tree.children_left.tolist(),'right':tree.children_right.tolist(),
          'feature':tree.feature.tolist(),'threshold':[round(float(v),10) for v in tree.threshold],
          'positive':[round(float(v[0][1]/max(v[0].sum(),1)),12) for v in tree.value]})
    encoder=prep.named_transformers_['categorical'].named_steps['onehot']
    return {'type':'random_forest','threshold':threshold,'numeric_features':NUMERIC,
      'categorical_features':CATEGORICAL,'categories':[list(map(str,v)) for v in encoder.categories_],
      'feature_names':prep.get_feature_names_out().tolist(),'trees':trees}

def export_hist_gradient_boosting(pipeline,threshold):
    """Faithful compact export of sklearn's fitted binary HistGB trees."""
    prep=pipeline.named_steps['preprocess']; model=pipeline.named_steps['model']; trees=[]
    for stage in model._predictors:
        nodes=stage[0].nodes
        trees.append({'left':nodes['left'].astype(int).tolist(),'right':nodes['right'].astype(int).tolist(),
          'feature':nodes['feature_idx'].astype(int).tolist(),
          'threshold':[round(float(v),12) for v in nodes['num_threshold']],
          'missing_left':nodes['missing_go_to_left'].astype(int).tolist(),
          'leaf':nodes['is_leaf'].astype(int).tolist(),
          'value':[round(float(v),14) for v in nodes['value']]})
    encoder=prep.named_transformers_['categorical'].named_steps['onehot']
    return {'type':'hist_gradient_boosting','threshold':threshold,
      'baseline':float(model._baseline_prediction[0,0]),'numeric_features':NUMERIC,
      'categorical_features':CATEGORICAL,'categories':[list(map(str,v)) for v in encoder.categories_],
      'feature_names':prep.get_feature_names_out().tolist(),'trees':trees}

def decimate(points,n=120):
    if len(points)<=n: return points
    indexes=np.unique(np.linspace(0,len(points)-1,n,dtype=int))
    return [points[i] for i in indexes]

def write_json(path,value): path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(value,indent=2),encoding='utf-8')

def main():
    for d in (RESULTS,DATASET,METHODOLOGY,INTERPRETATIONS,VERIFICATION,ASSETS,MODELS): d.mkdir(parents=True,exist_ok=True)
    frame,y=load_and_validate(); x=features(frame); train_i,val_i,test_i=js_lcg_split(y)
    xtr,xv,xt=x.iloc[train_i],x.iloc[val_i],x.iloc[test_i]; ytr,yv,yt=y.iloc[train_i],y.iloc[val_i],y.iloc[test_i]
    cv=StratifiedKFold(n_splits=4,shuffle=True,random_state=SEED)
    evaluated={}; fitted={}; val_probs={}; test_probs={}
    dummy=Pipeline([('preprocess',preprocessor(NUMERIC,False)),('model',DummyClassifier(strategy='prior'))]).fit(xtr,ytr)
    pv,pt=dummy.predict_proba(xv)[:,1],dummy.predict_proba(xt)[:,1]
    evaluated['DummyClassifier']={'threshold':.5,'hyperparameters':{'strategy':'prior'},'cv_f1_mean':0.,'cv_f1_std':0.,'cv_average_precision_mean':float(ytr.mean()),'cv_average_precision_std':0.,
      'validation':metrics(yv,pv,.5),'test':metrics(yt,pt,.5)}; val_probs['DummyClassifier']=pv; test_probs['DummyClassifier']=pt
    for name,(pipeline,grid) in candidates(NUMERIC).items():
        print('Tuning',name,'...',flush=True)
        search=GridSearchCV(pipeline,grid,scoring=make_scorer(max_threshold_f1,response_method='predict_proba'),cv=cv,n_jobs=-1,refit=True).fit(xtr,ytr)
        model=search.best_estimator_; pv=model.predict_proba(xv)[:,1]; pt=model.predict_proba(xt)[:,1]; threshold=choose_threshold(yv,pv)
        oof=cross_val_predict(model,xtr,ytr,cv=cv,n_jobs=-1,method='predict_proba')[:,1]; oof_threshold=choose_threshold(ytr,oof)
        fold_f1=[]; fold_ap=[]
        for _,fold in cv.split(xtr,ytr):
            fold_f1.append(f1_score(ytr.iloc[fold],oof[fold]>=oof_threshold,zero_division=0)); fold_ap.append(average_precision_score(ytr.iloc[fold],oof[fold]))
        evaluated[name]={'threshold':threshold,'hyperparameters':jsonable_params(search.best_params_),
          'cv_f1_mean':float(np.mean(fold_f1)),'cv_f1_std':float(np.std(fold_f1)),
          'cv_average_precision_mean':float(np.mean(fold_ap)),'cv_average_precision_std':float(np.std(fold_ap)),'cv_oof_threshold':oof_threshold,
          'validation':metrics(yv,pv,threshold),'test':metrics(yt,pt,threshold)}
        fitted[name]=model; val_probs[name]=pv; test_probs[name]=pt
    ranked=sorted(fitted,key=lambda n:evaluated[n]['validation']['f1'],reverse=True); best=ranked[0]
    if evaluated[best]['validation']['f1']-evaluated['Random Forest']['validation']['f1']<=.01: best='Random Forest'
    selected=fitted[best]; selected_threshold=evaluated[best]['threshold']; selected_val=val_probs[best]; selected_test=test_probs[best]
    # Separate potentially leaky PageValues ablation, never eligible for model selection.
    xl=features(frame,True); nl=NUMERIC+['PageValues']; hp=evaluated['HistGradientBoosting']['hyperparameters']
    ablation=Pipeline([('preprocess',preprocessor(nl,False)),('model',HistGradientBoostingClassifier(**hp,random_state=SEED,early_stopping=True))]).fit(xl.iloc[train_i],ytr)
    apv,apt=ablation.predict_proba(xl.iloc[val_i])[:,1],ablation.predict_proba(xl.iloc[test_i])[:,1]; ath=choose_threshold(yv,apv)
    evaluated['PageValues ablation (not selectable)']={'threshold':ath,'hyperparameters':hp,'cv_f1_mean':None,'cv_f1_std':None,'cv_average_precision_mean':None,'cv_average_precision_std':None,
      'validation':metrics(yv,apv,ath),'test':metrics(yt,apt,ath)}
    threshold_table(yv,selected_val).to_csv(RESULTS/'threshold_analysis.csv',index=False)
    imp=permutation_importance(selected,xv,yv,scoring='average_precision',n_repeats=8,random_state=SEED,n_jobs=-1)
    pd.DataFrame({'feature':xv.columns,'importance_mean':imp.importances_mean,'importance_std':imp.importances_std}).sort_values('importance_mean',ascending=False).to_csv(RESULTS/'feature_importance.csv',index=False)
    rows=[]; cvrows=[]
    for name,result in evaluated.items():
        row={'model':name,'threshold':result['threshold'],'validation_f1':result['validation']['f1'],**{f'test_{k}':v for k,v in result['test'].items()}}
        rows.append(row); cvrows.append({'model':name,'cv_f1_mean':result['cv_f1_mean'],'cv_f1_std':result['cv_f1_std'],'cv_average_precision_mean':result['cv_average_precision_mean'],'cv_average_precision_std':result['cv_average_precision_std']})
    pd.DataFrame(rows).to_csv(RESULTS/'model_comparison.csv',index=False); pd.DataFrame(cvrows).to_csv(RESULTS/'cross_validation_results.csv',index=False)
    cm=evaluated[best]['test']; pd.DataFrame([[cm['tn'],cm['fp']],[cm['fn'],cm['tp']]],index=['actual_no_purchase','actual_purchase'],columns=['predicted_no_purchase','predicted_purchase']).to_csv(RESULTS/'confusion_matrix.csv')
    pd.DataFrame([{'class':'no_purchase','support':int((yt==0).sum()),'precision':cm['tn']/(cm['tn']+cm['fn']),'recall':cm['tn']/(cm['tn']+cm['fp'])},
      {'class':'purchase','support':int((yt==1).sum()),'precision':cm['precision'],'recall':cm['recall']}]).to_csv(RESULTS/'classification_report.csv',index=False)
    pred=selected_test>=selected_threshold; err=frame.iloc[test_i][['VisitorType','ProductRelated','ProductRelated_Duration','BounceRates','ExitRates']].copy()
    err['actual']=yt.to_numpy(); err['predicted']=pred.astype(int); err['error_type']=np.select([(err.actual==1)&(err.predicted==0),(err.actual==0)&(err.predicted==1)],['false_negative','false_positive'],default='correct')
    err.groupby(['VisitorType','error_type']).agg(sessions=('actual','size'),mean_product_pages=('ProductRelated','mean'),mean_product_duration=('ProductRelated_Duration','mean'),mean_bounce_rate=('BounceRates','mean'),mean_exit_rate=('ExitRates','mean')).reset_index().to_csv(RESULTS/'error_analysis.csv',index=False)
    curves={}
    for name,p in test_probs.items():
        roc,pr=curve_points(yt,p); curves[name]={'roc':decimate(roc),'pr':decimate(pr)}
    frac,mean=calibration_curve(yt,selected_test,n_bins=10,strategy='quantile'); calibration={'mean_predicted':mean.tolist(),'fraction_positive':frac.tolist()}
    baseline=json.loads((ROOT/'REPORT_INPUTS/metrics/reference_metrics.json').read_text(encoding='utf-8'))
    # Recompute sklearn Average Precision for the frozen custom-logistic baseline.
    month_codes={m:i for i,m in enumerate(['Jan','Feb','Mar','Apr','May','June','Jul','Aug','Sep','Oct','Nov','Dec'],1)}
    month=frame.Month.map(month_codes).to_numpy()
    bx=np.column_stack([np.log1p(frame.Administrative),np.log1p(frame.Informational),np.log1p(frame.ProductRelated),
      np.log1p(frame.ProductRelated_Duration),frame.BounceRates*10,frame.ExitRates*10,
      (frame.VisitorType=='New_Visitor').astype(float),(frame.VisitorType=='Other').astype(float),
      frame.Weekend.astype(str).str.upper().eq('TRUE').astype(float),np.sin(2*np.pi*month/12),np.cos(2*np.pi*month/12)])
    bm=baseline['reference_model']; bz=bm['intercept']+((bx[test_i]-np.asarray(bm['means']))/np.asarray(bm['stds']))@np.asarray(bm['coefs'])
    bp=1/(1+np.exp(-bz)); bm['test_metrics']['average_precision']=float(average_precision_score(y.iloc[test_i],bp))
    write_json(RESULTS/'baseline_metrics.json',bm)
    split={'seed':SEED,'strategy':'exact deterministic class-stratified split preserved from reference_model.mjs','train_n':len(train_i),'validation_n':len(val_i),'test_n':len(test_i),'train_positive':int(ytr.sum()),'validation_positive':int(yv.sum()),'test_positive':int(yt.sum())}
    final={'dataset':{'records':len(frame),'source_features':17,'target':'Revenue','positive':int(y.sum()),'negative':int((1-y).sum()),'exact_duplicates':int(frame.duplicated().sum()),'sha256':'b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9'},
      'split':split,'selected_model':best,'selection_rule':'highest validation F1; prefer Random Forest if within 0.01 for faithful offline inference',
      'feature_set':{'numeric':NUMERIC,'categorical':CATEGORICAL,'excluded':['PageValues','Revenue']},'models':evaluated,'curves':curves,'calibration':calibration}
    write_json(RESULTS/'final_metrics.json',final)
    with (MODELS/'selected_model.pkl').open('wb') as f: pickle.dump(selected,f)
    with (MODELS/'decision_tree.pkl').open('wb') as f: pickle.dump(fitted['Decision Tree'],f)
    if best=='Random Forest': browser_model=export_forest(selected,selected_threshold)
    elif best=='HistGradientBoosting': browser_model=export_hist_gradient_boosting(selected,selected_threshold)
    else: raise RuntimeError(f'Selected {best}; no faithful browser exporter is implemented')
    payload={'project':'PurchaseIntent','source_records':12330,'purchase_sessions':1908,'nonpurchase_sessions':10422,
      'month_counts':baseline['month_counts'],'visitor_counts':baseline['visitor_counts'],'product_page_bins':baseline['product_page_bins'],
      'baseline_model':baseline['reference_model'],'reference_model':{'name':best,'engine':'scikit-learn '+selected.named_steps['model'].__class__.__name__,'train_n':len(train_i),'validation_n':len(val_i),'test_n':len(test_i),'operating_threshold':selected_threshold,'test_metrics':evaluated[best]['test'],'validation_metrics':evaluated[best]['validation'],'method_note':'Primary model excludes PageValues. Hyperparameters and threshold selected without test labels.'},
      'model_comparison':evaluated,'selected_model_by_validation_f1':best,'browser_model':browser_model,'curves':curves,'calibration':calibration,'status':'Final reproducible experiment; browser inference faithfully traverses the exported selected model.'}
    (ASSETS/'model_data.js').write_text('/* Generated by src/train_models.py; do not edit metrics manually. */\nwindow.PURCHASEINTENT_DATA = '+json.dumps(payload,separators=(',',':'))+';\n',encoding='utf-8')
    from render_figures import render
    render(); print(json.dumps({'selected':best,'threshold':selected_threshold,'test':evaluated[best]['test']},indent=2))

if __name__=='__main__': main()
