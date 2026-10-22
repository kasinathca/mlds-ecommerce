import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from train_models import features

def payload():
    text=(ROOT/'site/assets/model_data.js').read_text(encoding='utf-8')
    return json.loads(re.search(r'window\.PURCHASEINTENT_DATA = (.*);\s*$',text,re.S).group(1))

def exported_probability(model,x):
    if model['type']=='random_forest':
        values=[]
        for tree in model['trees']:
            i=0
            while tree['left'][i]!=-1:
                i=tree['left'][i] if x[tree['feature'][i]]<=tree['threshold'][i] else tree['right'][i]
            values.append(tree['positive'][i])
        return float(np.mean(values))
    score=model['baseline']
    for tree in model['trees']:
        i=0
        while not tree['leaf'][i]:
            value=x[tree['feature'][i]]
            go_left=bool(tree['missing_left'][i]) if np.isnan(value) else value<=tree['threshold'][i]
            i=tree['left'][i] if go_left else tree['right'][i]
        score+=tree['value'][i]
    return 1/(1+np.exp(-score))

def test_exported_browser_model_matches_python():
    frame=pd.read_csv(ROOT/'data/raw/online_shoppers_intention.csv').iloc[[0,50,500,5000,12000]]
    with (ROOT/'models/selected_model.pkl').open('rb') as handle:
        pipeline=pickle.load(handle)
    transformed=pipeline.named_steps['preprocess'].transform(features(frame))
    expected=pipeline.predict_proba(features(frame))[:,1]
    model=payload()['browser_model']
    actual=np.array([exported_probability(model,row) for row in transformed])
    assert actual==pytest.approx(expected,abs=1e-11)

def test_final_metrics_match_site_payload():
    final=json.loads((ROOT/'REPORT_INPUTS/results/final_metrics.json').read_text(encoding='utf-8'))
    site=payload(); name=final['selected_model']
    assert site['reference_model']['name']==name
    assert site['reference_model']['test_metrics']==final['models'][name]['test']
    assert site['browser_model']['threshold']==final['models'][name]['threshold']
