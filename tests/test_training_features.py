import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pandas as pd
import pytest
from train_models import features,scores,choose_threshold

def test_features_exclude_pagevalues_and_handle_categories():
 frame=pd.DataFrame([{'Administrative':2,'Informational':1,'ProductRelated':15,'ProductRelated_Duration':250.0,'BounceRates':.03,'ExitRates':.05,'VisitorType':'New_Visitor','Weekend':'TRUE','Month':'Nov','PageValues':9999,'Revenue':'TRUE'}]);x=features(frame)
 assert x.shape==(1,11)
 assert 'PageValues' not in x.columns
 assert x.iloc[0]['New_Visitor']==1
 assert x.iloc[0]['Weekend']==1
 assert x.notna().all().all()

def test_validation_metrics_against_confusion_counts():
 out=scores([0,0,1,1],[.1,.6,.7,.2],.5)
 assert (out['tn'],out['fp'],out['fn'],out['tp'])==(1,1,1,1)
 assert out['precision']==pytest.approx(.5)
 assert out['recall']==pytest.approx(.5)
 assert out['f1']==pytest.approx(.5)

def test_threshold_has_valid_range():
 t=choose_threshold([0,0,1,1],[.05,.3,.5,.8]); assert .1<=t<=.8
