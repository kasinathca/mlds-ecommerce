from pathlib import Path
import json,sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
D=json.loads((ROOT/'REPORT_INPUTS/metrics/reference_metrics.json').read_text(encoding='utf-8'))
F=json.loads((ROOT/'REPORT_INPUTS/results/final_metrics.json').read_text(encoding='utf-8'))

def test_uci_counts():
 assert D['source_records']==12330
 assert D['purchase_sessions']==1908
 assert D['nonpurchase_sessions']==10422
 assert sum(x['sessions'] for x in D['month_counts'].values())==12330
 assert sum(x['purchases'] for x in D['month_counts'].values())==1908
 assert sum(x['sessions'] for x in D['visitor_counts'].values())==12330
 assert sum(x['purchases'] for x in D['visitor_counts'].values())==1908
 assert sum(x['sessions'] for x in D['product_page_bins'])==12330
 assert sum(x['purchases'] for x in D['product_page_bins'])==1908

def test_holdout_evaluation_consistency():
 m=D['reference_model']; t=m['test_metrics']
 assert m['train_n']+m['validation_n']+m['test_n']==12330
 assert t['tn']+t['fp']+t['fn']+t['tp']==m['test_n']
 assert (t['tp']+t['tn'])/m['test_n']==pytest.approx(t['accuracy'])
 assert t['tp']/(t['tp']+t['fp'])==pytest.approx(t['precision'])
 assert t['tp']/(t['tp']+t['fn'])==pytest.approx(t['recall'])
 assert 2*t['precision']*t['recall']/(t['precision']+t['recall'])==pytest.approx(t['f1'])
 assert m['baseline_test']['tp']==0
 assert m['baseline_test']['f1']==0

def test_no_post_outcome_page_value_leakage():
 m=D['reference_model']
 assert 'PageValues' not in m['features']
 assert len(m['means'])==len(m['stds'])==len(m['coefs'])==11
 assert 0.0 < m['operating_threshold'] < 1.0

def test_static_app_and_figures_exist():
 assert (ROOT/'site/index.html').exists()
 assert (ROOT/'site/assets/app.js').exists()
 assert (ROOT/'site/assets/model_data.js').exists()
 assert len(list((ROOT/'REPORT_INPUTS/figures').rglob('*.png')))>=22

def test_final_model_confusion_and_leakage_controls():
 name=F['selected_model']; m=F['models'][name]['test']
 assert m['tn']+m['fp']+m['fn']+m['tp']==F['split']['test_n']==2467
 assert 'PageValues' not in F['feature_set']['numeric']
 assert 'PageValues' in F['feature_set']['excluded']
 assert F['models']['PageValues ablation (not selectable)']['test']['f1']>m['f1']
 assert m['f1']>D['reference_model']['test_metrics']['f1']

def test_original_csv_optional_but_credible_provenance():
 assert 'archive.ics.uci.edu' in D['source_url']
 assert D['license']=='CC BY 4.0'
 csv=ROOT/'data/raw/online_shoppers_intention.csv'
 if csv.exists():
  sys.path.insert(0,str(ROOT/'src'))
  from fetch_data import validate_csv_bytes
  assert validate_csv_bytes(csv.read_bytes())['rows']==12330
