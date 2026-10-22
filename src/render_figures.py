"""Generate publication-ready figures from canonical experiment outputs."""
from __future__ import annotations
import json,pickle,os,time
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch
from sklearn.tree import plot_tree

ROOT=Path(__file__).resolve().parents[1]; REPORT=ROOT/'REPORT_INPUTS'
EDA=REPORT/'figures/eda'; CLASS=REPORT/'figures/classification'; COMP=REPORT/'figures/model_comparison'; DIAG=REPORT/'figures/technical_diagrams'
for d in (EDA,CLASS,COMP,DIAG): d.mkdir(parents=True,exist_ok=True)
NAVY='#17466f'; BLUE='#2b6897'; TEAL='#227e72'; RED='#b05e52'; GOLD='#aa7020'; MUTED='#536d81'; GRID='#dbe4ec'; PALE='#f3f7fa'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.titlesize':13,'axes.labelsize':10,
 'axes.edgecolor':GRID,'text.color':'#1b3249','axes.labelcolor':'#334e62','xtick.color':MUTED,'ytick.color':MUTED,
 'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
plt.rcParams['svg.hashsalt']='PurchaseIntent-2026'

def save(fig,directory,name):
    settings={'png':{'dpi':300,'metadata':{'Software':'PurchaseIntent'}},
      'svg':{'metadata':{'Date':None,'Creator':'PurchaseIntent'}},
      'pdf':{'metadata':{'CreationDate':None,'ModDate':None,'Creator':'PurchaseIntent'}}}
    for ext,extra in settings.items():
        target=directory/f'{name}.{ext}'; temporary=directory/f'.{name}.generating.{ext}'
        fig.savefig(temporary,format=ext,bbox_inches='tight',pad_inches=.2,**extra)
        for attempt in range(6):
            try: os.replace(temporary,target); break
            except OSError:
                if attempt==5: raise
                time.sleep(.05*(attempt+1))
    plt.close(fig)
def grid(ax,axis='y'): ax.grid(axis=axis,color=GRID,alpha=.75); ax.set_axisbelow(True)
def title(ax,text,subtitle=''):
    ax.set_title(text,loc='left',weight='bold',pad=14)
    if subtitle: ax.text(0,1.01,subtitle,transform=ax.transAxes,color=MUTED,fontsize=8.5,va='bottom')
def flow(name,heading,blocks,subtitles):
    fig,ax=plt.subplots(figsize=(13,2.7)); ax.set_xlim(0,13);ax.set_ylim(0,2.7);ax.axis('off'); ax.text(.25,2.38,heading,fontsize=14,weight='bold',color=NAVY)
    width=(12.5-(len(blocks)-1)*.3)/len(blocks)
    for i,(label,sub) in enumerate(zip(blocks,subtitles)):
        x=.25+i*(width+.3); ax.add_patch(FancyBboxPatch((x,.55),width,1.15,boxstyle='round,pad=.06,rounding_size=.04',fc=PALE,ec='#a7c3d8'))
        ax.text(x+width/2,1.25,label,ha='center',weight='bold',color=NAVY,fontsize=9.5); ax.text(x+width/2,.91,sub,ha='center',color=MUTED,fontsize=7.8)
        if i<len(blocks)-1: ax.add_patch(FancyArrowPatch((x+width+.04,1.12),(x+width+.25,1.12),arrowstyle='-|>',mutation_scale=11,color=BLUE))
    save(fig,DIAG,name)

def render():
    F=json.loads((REPORT/'results/final_metrics.json').read_text(encoding='utf-8'))
    base=json.loads((REPORT/'results/baseline_metrics.json').read_text(encoding='utf-8'))
    df=pd.read_csv(ROOT/'data/raw/online_shoppers_intention.csv'); comp=pd.read_csv(REPORT/'results/model_comparison.csv')
    cv=pd.read_csv(REPORT/'results/cross_validation_results.csv'); threshold=pd.read_csv(REPORT/'results/threshold_analysis.csv')
    importance=pd.read_csv(REPORT/'results/feature_importance.csv'); errors=pd.read_csv(REPORT/'results/error_analysis.csv')
    selected=F['selected_model']; selected_row=comp[comp.model==selected].iloc[0]
    # 01 class distribution
    fig,ax=plt.subplots(figsize=(7.6,4.6)); vals=[F['dataset']['negative'],F['dataset']['positive']]; bars=ax.bar(['No purchase','Purchase'],vals,color=[BLUE,TEAL],width=.5)
    for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+180,f'{v:,} ({v/len(df):.1%})',ha='center',weight='bold')
    ax.set_ylabel('Sessions');title(ax,'Class distribution','Full UCI dataset, n = 12,330');grid(ax);save(fig,EDA,'01_class_distribution')
    # 02 correlation
    numeric=df.select_dtypes(include='number').drop(columns=['PageValues']); corr=numeric.corr()
    fig,ax=plt.subplots(figsize=(10,8)); im=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1);ax.set_xticks(range(len(corr)),corr.columns,rotation=60,ha='right',fontsize=7);ax.set_yticks(range(len(corr)),corr.columns,fontsize=7)
    title(ax,'Feature correlation heatmap','Full dataset; PageValues excluded from the primary feature set');fig.colorbar(im,ax=ax,shrink=.76,label='Pearson correlation');save(fig,EDA,'02_correlation_heatmap')
    # 03 final confusion
    m=F['models'][selected]['test']; mat=np.array([[m['tn'],m['fp']],[m['fn'],m['tp']]])
    fig,ax=plt.subplots(figsize=(6,5.2));ax.imshow(mat,cmap='Blues',vmin=0,vmax=mat.max()*1.2)
    for (i,j),v in np.ndenumerate(mat): ax.text(j,i,f'{v:,}',ha='center',va='center',fontsize=20,weight='bold')
    ax.set_xticks([0,1],['No purchase','Purchase']);ax.set_yticks([0,1],['No purchase','Purchase']);ax.set_xlabel('Predicted');ax.set_ylabel('Actual');title(ax,f'{selected} confusion matrix',f'Frozen test set, threshold = {F["models"][selected]["threshold"]:.2f}, n = {len(df)*0+F["split"]["test_n"]:.0f}');save(fig,CLASS,'03_final_confusion_matrix')
    # 04 confusion comparison
    main=comp[~comp.model.str.contains('PageValues') & (comp.model!='DummyClassifier')]
    fig,axes=plt.subplots(1,len(main),figsize=(14,3.6))
    for ax,(_,r) in zip(axes,main.iterrows()):
        a=np.array([[r.test_tn,r.test_fp],[r.test_fn,r.test_tp]],dtype=int);ax.imshow(a,cmap='Blues',vmin=0,vmax=2100)
        for (i,j),v in np.ndenumerate(a):ax.text(j,i,str(v),ha='center',va='center',fontsize=11,weight='bold')
        ax.set_xticks([0,1],['N','P']);ax.set_yticks([0,1],['N','P']);ax.set_title(r.model,fontsize=9,weight='bold')
    fig.suptitle('Confusion matrices across primary candidate models — frozen test set',weight='bold');save(fig,CLASS,'04_confusion_matrix_comparison')
    # 05/06 curves
    for curve,key,xlab,ylab,ref,name in [('roc','roc','False positive rate','True positive rate','diagonal','05_roc_curves'),('pr','pr','Recall','Precision','prevalence','06_precision_recall_curves')]:
        fig,ax=plt.subplots(figsize=(7.4,5.6))
        for model,points in F['curves'].items():
            if model=='DummyClassifier': continue
            p=np.asarray(points[key]); metric=F['models'][model]['test']['roc_auc' if key=='roc' else 'average_precision']
            ax.plot(p[:,0],p[:,1],lw=2,label=f'{model} ({metric:.3f})')
        if ref=='diagonal': ax.plot([0,1],[0,1],'--',color='#9baaba',label='Random ranking')
        else: ax.axhline(F['dataset']['positive']/F['dataset']['records'],ls='--',color='#9baaba',label='Class prevalence')
        ax.set(xlim=(0,1),ylim=(0,1),xlabel=xlab,ylabel=ylab);title(ax,'ROC curves' if key=='roc' else 'Precision–recall curves','Frozen test set; legend values are ROC-AUC' if key=='roc' else 'Frozen test set; legend values are Average Precision');grid(ax,'both');ax.legend(frameon=False,fontsize=8);save(fig,CLASS,name)
    # 07 threshold
    fig,ax=plt.subplots(figsize=(8,5));ax.plot(threshold.threshold,threshold.precision,label='Precision',color=BLUE);ax.plot(threshold.threshold,threshold.recall,label='Recall',color=GOLD);ax.plot(threshold.threshold,threshold.f1,label='F1',color=TEAL,lw=2.5);ax.axvline(F['models'][selected]['threshold'],ls='--',color=RED,label='Selected threshold');ax.set(xlabel='Decision threshold',ylabel='Validation score',ylim=(0,1));title(ax,f'{selected}: threshold trade-off','Validation partition only; test labels were not used');grid(ax);ax.legend(frameon=False);save(fig,CLASS,'07_threshold_analysis')
    # 08 model comparison
    shown=comp[~comp.model.str.contains('PageValues')]; metrics=['test_f1','test_precision','test_recall','test_roc_auc','test_average_precision']; labels=['F1','Precision','Recall','ROC-AUC','Avg precision'];x=np.arange(len(shown));w=.15
    fig,ax=plt.subplots(figsize=(11,5.4))
    for i,(metric,label) in enumerate(zip(metrics,labels)):ax.bar(x+(i-2)*w,shown[metric],w,label=label)
    ax.set_xticks(x,shown.model,rotation=15,ha='right');ax.set_ylim(0,1);title(ax,'Primary model evaluation comparison','Frozen test set; PageValues ablation excluded');grid(ax);ax.legend(ncol=5,frameon=False,fontsize=8);save(fig,COMP,'08_model_evaluation_comparison')
    # 09 feature importance
    top=importance.head(12).iloc[::-1];fig,ax=plt.subplots(figsize=(8,5.4));ax.barh(top.feature,top.importance_mean,xerr=top.importance_std,color=BLUE,ecolor=MUTED);ax.set_xlabel('Decrease in validation Average Precision after permutation');title(ax,f'{selected} permutation feature importance','Validation partition, 8 repeats; higher values indicate greater predictive contribution');grid(ax,'x');save(fig,CLASS,'09_feature_importance')
    # 10 decision tree
    with (ROOT/'models/decision_tree.pkl').open('rb') as h: tree_pipe=pickle.load(h)
    names=tree_pipe.named_steps['preprocess'].get_feature_names_out();tree=tree_pipe.named_steps['model'];fig,ax=plt.subplots(figsize=(18,9));plot_tree(tree,feature_names=names,class_names=['No purchase','Purchase'],max_depth=3,filled=True,rounded=False,fontsize=6,ax=ax);title(ax,'Decision Tree candidate — first four levels','Training partition; visualization is truncated for readability');save(fig,CLASS,'10_decision_tree_visualisation')
    # 11 calibration
    cal=F['calibration'];fig,ax=plt.subplots(figsize=(6.5,5.4));ax.plot([0,1],[0,1],'--',color='#9baaba',label='Perfect calibration');ax.plot(cal['mean_predicted'],cal['fraction_positive'],'o-',color=BLUE,label=selected);ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted score',ylabel='Observed purchase fraction');title(ax,'Reliability diagram',f'Frozen test set; Brier score = {m["brier_score"]:.3f}. Scores are not presented as calibrated probabilities.');grid(ax,'both');ax.legend(frameon=False);save(fig,CLASS,'11_probability_calibration')
    # 12 CV
    cvmain=cv[cv.cv_f1_mean.notna() & ~cv.model.str.contains('PageValues') & (cv.model!='DummyClassifier')];fig,ax=plt.subplots(figsize=(8,4.8));ax.bar(cvmain.model,cvmain.cv_f1_mean,yerr=cvmain.cv_f1_std,color=[BLUE,TEAL,GOLD,RED],capsize=4);ax.set_ylim(0,.55);ax.tick_params(axis='x',rotation=15);title(ax,'Cross-validation F1 comparison','Four stratified folds on the training partition; error bars show ±1 SD');grid(ax);save(fig,COMP,'12_cross_validation_comparison')
    # 13 error analysis
    pivot=errors.pivot(index='VisitorType',columns='error_type',values='sessions').fillna(0);cols=[c for c in ['false_positive','false_negative'] if c in pivot];fig,ax=plt.subplots(figsize=(8,4.8));pivot[cols].plot(kind='bar',ax=ax,color=[RED,GOLD]);ax.set_ylabel('Test sessions');ax.tick_params(axis='x',rotation=0);title(ax,'Prediction errors by visitor type','Frozen test set; aggregate counts, not individual narratives');grid(ax);ax.legend([c.replace('_',' ').title() for c in cols],frameon=False);save(fig,CLASS,'13_prediction_error_analysis')
    # 14 visitor conversion
    visitor=pd.crosstab(df.VisitorType,df.Revenue.astype(str).str.upper()).rename(columns={'TRUE':'Purchase','FALSE':'No purchase'});rate=visitor.Purchase/visitor.sum(axis=1);fig,ax=plt.subplots(figsize=(7.6,4.6));bars=ax.bar(rate.index,rate.values,color=TEAL);[ax.text(b.get_x()+b.get_width()/2,v+.006,f'{v:.1%}',ha='center',weight='bold') for b,v in zip(bars,rate)];ax.set_ylim(0,max(rate)*1.22);ax.set_ylabel('Observed purchase rate');title(ax,'Purchase distribution by visitor type','Full UCI dataset; descriptive association only');grid(ax);save(fig,EDA,'14_visitor_type_conversion')
    # 15 ablation
    abl=comp[comp.model.isin([selected,'PageValues ablation (not selectable)'])];fig,ax=plt.subplots(figsize=(7,4.6));bars=ax.bar(['Primary: no PageValues','Ablation: with PageValues'],abl.test_f1,color=[BLUE,RED]);[ax.text(b.get_x()+b.get_width()/2,v+.015,f'{v:.3f}',ha='center',weight='bold') for b,v in zip(bars,abl.test_f1)];ax.set_ylim(0,.8);ax.set_ylabel('Test F1');title(ax,'PageValues leakage-risk ablation','Same frozen test rows; ablation is not eligible for deployment');grid(ax);save(fig,COMP,'15_pagevalues_ablation')
    # Technical diagrams
    flow('16_system_architecture','System architecture',['UCI CSV','Python experiment','Evidence package','Offline website'],['validated source','pipelines + tests','tables + figures','HTML / CSS / JS'])
    flow('17_preprocessing_workflow','Dataset preprocessing workflow',['Validate schema','Row-local features','Fold preprocessing','One-hot + impute','Classifier'],['12,330 × 18','safe divisions','train statistics only','inside pipeline','no PageValues'])
    flow('18_training_testing_pipeline','Training and testing pipeline',['Frozen split','CV search','Validation threshold','Fix model rule','One test evaluation'],['65 / 15 / 20','training only','maximise F1','before test','final evidence'])
    flow('19_cross_validation_workflow','Stratified cross-validation workflow',['Training set','Fold 1–4','Fit preprocessing','Score F1','Select settings'],['8,014 rows','class-preserving','within each fold','mean ± SD','refit training'])
    flow('20_model_selection_flow','Model comparison and selection',['Dummy + Logistic','Tree + Forest','HistGradientBoosting','Validation F1','Selected model'],['reference points','nonlinear candidates','bounded grid','stability rule','Random Forest'])
    flow('21_browser_inference_flow','Offline browser inference',['Validated form','Engineer features','One-hot encode','Traverse 240 trees','Average score + rule'],['all model inputs','same equations','stored categories','exported nodes','0.39 threshold'])
    flow('22_confusion_matrix_interpretation','Confusion matrix interpretation',['Actual negative','Actual positive','Predicted negative','Predicted positive'],['TN or FP','FN or TP','correct TN / missed FN','false alarm FP / detected TP'])
    print('Generated',len(list((REPORT/'figures').rglob('*.png'))),'figures in PNG/SVG/PDF')

if __name__=='__main__': render()
