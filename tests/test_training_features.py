import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pandas as pd
import pytest
from train_models import features,metrics,choose_threshold,js_lcg_split

def test_features_exclude_pagevalues_and_handle_categories():
 frame=pd.DataFrame([{'Administrative':2,'Administrative_Duration':30,'Informational':1,'Informational_Duration':10,'ProductRelated':15,'ProductRelated_Duration':250.0,'BounceRates':.03,'ExitRates':.05,'SpecialDay':0,'OperatingSystems':2,'Browser':2,'Region':1,'TrafficType':2,'VisitorType':'New_Visitor','Weekend':'TRUE','Month':'Nov','PageValues':9999,'Revenue':'TRUE'}]);x=features(frame)
 assert x.shape==(1,23)
 assert 'PageValues' not in x.columns
 assert x.iloc[0]['VisitorType']=='New_Visitor'
 assert x.iloc[0]['Weekend']=='TRUE'
 assert x.iloc[0]['TotalPages']==18
 assert x.notna().all().all()

def test_validation_metrics_against_confusion_counts():
 out=metrics([0,0,1,1],[.1,.6,.7,.2],.5)
 assert (out['tn'],out['fp'],out['fn'],out['tp'])==(1,1,1,1)
 assert out['precision']==pytest.approx(.5)
 assert out['recall']==pytest.approx(.5)
 assert out['f1']==pytest.approx(.5)

def test_threshold_has_valid_range():
 t=choose_threshold(pd.Series([0,0,1,1]),pd.Series([.05,.3,.5,.8]).to_numpy()); assert .05<=t<=.75

def test_reference_split_sizes_and_class_counts():
 y=pd.Series([0]*10422+[1]*1908)
 train,val,test=js_lcg_split(y)
 assert (len(train),len(val),len(test))==(8014,1849,2467)
 assert (int(y.iloc[train].sum()),int(y.iloc[val].sum()),int(y.iloc[test].sum()))==(1240,286,382)
