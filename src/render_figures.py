"""Make report-ready, data-backed figures, diagrams and CSVs without a report."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'REPORT_INPUTS';FIG=EVIDENCE/'figures';FIG.mkdir(parents=True,exist_ok=True)
M=json.loads((EVIDENCE/'metrics/reference_metrics.json').read_text(encoding='utf-8'))
NAVY='#17466f';BLUE='#2b6897';TEAL='#227e72';MUTED='#536d81';GRID='#dbe4ec';RED='#b05e52';BG='#ffffff'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':13,'axes.labelsize':10,'axes.edgecolor':GRID,'text.color':'#1b3249','axes.labelcolor':'#334e62','xtick.color':MUTED,'ytick.color':MUTED,'figure.facecolor':BG,'axes.facecolor':BG,'savefig.facecolor':BG,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    fig.savefig(FIG/name,dpi=190,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)

def annotate(ax):ax.grid(axis='y',alpha=.7,color=GRID);ax.set_axisbelow(True)

def render():
    fig,ax=plt.subplots(figsize=(7.8,4.6));vals=[M['nonpurchase_sessions'],M['purchase_sessions']]
    bars=ax.bar(['No purchase','Purchase'],vals,color=[BLUE,TEAL],width=.48)
    for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+180,f'{v:,}  ({v/M["source_records"]:.1%})',ha='center',fontsize=10,weight='bold')
    ax.set_ylim(0,11900);ax.set_ylabel('Recorded sessions');ax.set_title('Class distribution in the UCI dataset',loc='left',weight='bold');annotate(ax);save(fig,'01_class_distribution.png')
    months=list(M['month_counts']);stats=[M['month_counts'][k] for k in months];rates=[100*v['purchases']/v['sessions'] for v in stats]
    fig,ax=plt.subplots(figsize=(9,4.8));bars=ax.bar(months,rates,color=BLUE,width=.65)
    for b,v in zip(bars,rates):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.5,f'{v:.1f}%',fontsize=8,ha='center')
    ax.set_ylim(0,max(rates)*1.22);ax.set_ylabel('Observed purchase rate (%)');ax.set_title('Monthly session purchase rates',loc='left',weight='bold');annotate(ax);save(fig,'02_monthly_purchase_rates.png')
    labels=[v['label'] for v in M['product_page_bins']];r=[100*v['purchases']/v['sessions'] for v in M['product_page_bins']]
    fig,ax=plt.subplots(figsize=(9,4.8));ax.plot(range(len(labels)),r,color=BLUE,lw=2,marker='o',ms=6)
    ax.set_xticks(range(len(labels)),labels);ax.set_ylim(0,max(r)*1.18);ax.set_xlabel('Number of product pages visited (groups)');ax.set_ylabel('Observed purchase rate (%)');ax.set_title('Purchase outcomes by product-page count',loc='left',weight='bold');annotate(ax);save(fig,'03_product_pages_grouped_rates.png')
    t=M['reference_model']['test_metrics'];mat=np.array([[t['tn'],t['fp']],[t['fn'],t['tp']]])
    fig,ax=plt.subplots(figsize=(6.2,5.3));ax.imshow(mat,cmap='Blues',vmin=0,vmax=int(mat.max())*1.25)
    for (i,j),v in np.ndenumerate(mat):ax.text(j,i,f'{int(v):,}',ha='center',va='center',color='#15324c',fontsize=21,weight='bold')
    ax.set_xticks([0,1],['No purchase','Purchase']);ax.set_yticks([0,1],['No purchase','Purchase']);ax.set_xlabel('Predicted class');ax.set_ylabel('Actual class');ax.set_title('Held-out test confusion matrix',loc='left',pad=19,weight='bold');save(fig,'04_confusion_matrix.png')
    fig,ax=plt.subplots(figsize=(6.7,5.3));x,y=np.array(M['reference_model']['roc_points_decimated']).T
    ax.plot(x,y,color=BLUE,lw=2.4,label=f'Logistic baseline (AUC {t["roc_auc"]:.3f})');ax.plot([0,1],[0,1],color='#adbac5',linestyle='--',label='Random ranking')
    ax.set_xlabel('False positive rate');ax.set_ylabel('True positive rate');ax.set_title('Holdout ROC curve (display points decimated)',loc='left',weight='bold');ax.legend(loc='lower right',frameon=False);ax.grid(color=GRID,alpha=.55);save(fig,'05_roc_curve.png')
    fig,ax=plt.subplots(figsize=(6.7,5.3));x,y=np.array(M['reference_model']['pr_points_decimated']).T
    ax.plot(x,y,color=TEAL,lw=2.4,label='Logistic baseline');ax.axhline(M['purchase_sessions']/M['source_records'],color='#adbac5',ls='--',label='Class prevalence')
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_xlabel('Recall');ax.set_ylabel('Precision');ax.set_title('Holdout precision–recall curve (display points decimated)',loc='left',weight='bold');ax.legend(loc='upper right',frameon=False);ax.grid(color=GRID,alpha=.55);save(fig,'06_precision_recall_curve.png')
    models=M.get('model_comparison')
    if models:
        names=list(models);values=[models[n]['test']['f1'] for n in names]
        fig,ax=plt.subplots(figsize=(8,4.7));bars=ax.barh(names[::-1],values[::-1],color=BLUE)
        for b,v in zip(bars,values[::-1]):ax.text(v+.007,b.get_y()+b.get_height()/2,f'{v:.3f}',va='center',fontsize=9)
        ax.set_xlim(0,max(values)*1.32);ax.set_xlabel('F1-score on the held-out test set');ax.set_title('Model comparison by test-set F1',loc='left',weight='bold');save(fig,'07_model_comparison.png')
    # Simple, sparse flow diagrams, with explicit sizes and no crossing lines.
    pipeline=[('UCI dataset','12,330 sessions'),('Validate & select','No PageValues'),('Stratified split','65 / 15 / 20'),('Fit classifier','Train only'),('Tune threshold','Validation only'),('Evaluate & export','Untouched test')]
    fig,ax=plt.subplots(figsize=(12.8,2.45));ax.set_xlim(-.2,12.9);ax.set_ylim(0,2.2);ax.axis('off')
    xloc=[.10,2.28,4.46,6.64,8.82,11.0];width=1.78
    for i,((title,sub),x) in enumerate(zip(pipeline,xloc)):
        rect=FancyBboxPatch((x,.54),width,1.08,boxstyle='round,pad=0.09,rounding_size=.06',facecolor='#f3f7fa',edgecolor='#a7c3d8',linewidth=1)
        ax.add_patch(rect);ax.text(x+width/2,1.21,title,ha='center',va='center',fontsize=10,weight='bold',color=NAVY);ax.text(x+width/2,.91,sub,ha='center',va='center',fontsize=8.3,color=MUTED)
        if i<len(pipeline)-1:ax.add_patch(FancyArrowPatch((x+width+.12,1.07),(xloc[i+1]-.13,1.07),arrowstyle='-|>',mutation_scale=11,lw=1.2,color=BLUE))
    ax.text(.1,2.02,'Reproducible classification evaluation workflow',fontsize=14,weight='bold',color=NAVY)
    save(fig,'08_model_pipeline.png')
    fig,ax=plt.subplots(figsize=(10.9,3.1));ax.set_xlim(0,10.9);ax.set_ylim(0,3);ax.axis('off')
    blocks=[(.25,'Source CSV','Original UCI records'),(3.78,'Python training','Models + evidence'),(7.32,'Offline website','HTML / CSS / JS')]
    for x,title,sub in blocks:
        ax.add_patch(FancyBboxPatch((x,.74),3.0,1.26,boxstyle='round,pad=0.09,rounding_size=.05',facecolor='#f4f8fb',edgecolor='#a9c7d9'))
        ax.text(x+1.5,1.53,title,ha='center',fontsize=12,weight='bold',color=NAVY)
        ax.text(x+1.5,1.17,sub,ha='center',fontsize=9,color=MUTED)
    for x1,x2 in [(3.32,3.7),(6.85,7.24)]:ax.add_patch(FancyArrowPatch((x1,1.35),(x2,1.35),arrowstyle='-|>',color=BLUE,mutation_scale=15,lw=1.6))
    ax.text(.25,2.58,'PurchaseIntent — static-first system architecture',fontsize=14,color=NAVY,weight='bold')
    save(fig,'09_system_architecture.png')
    print('Exported',len(list(FIG.glob('*.png'))),'figures to',FIG)
if __name__=='__main__':render()
