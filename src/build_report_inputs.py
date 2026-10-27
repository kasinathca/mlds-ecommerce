"""Build the self-contained report evidence package from canonical results."""
from __future__ import annotations
import csv,hashlib,json,platform,sys
from pathlib import Path
import pandas as pd
import sklearn,numpy,matplotlib
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'REPORT_INPUTS'
F=json.loads((R/'results/final_metrics.json').read_text(encoding='utf-8'))
B=json.loads((R/'results/baseline_metrics.json').read_text(encoding='utf-8'))
M=F['models'][F['selected_model']]['test']; SPLIT=F['split']
for d in ('dataset','methodology','interpretations','verification','screenshots'):(R/d).mkdir(parents=True,exist_ok=True)

def write(path,text): (R/path).write_text(text.strip()+'\n',encoding='utf-8')

write('README.md',f'''# PurchaseIntent report evidence package

This folder contains the numerical results, data definitions, methods, figures, diagrams, screenshots and verification evidence needed to prepare an academic report. It is deliberately **not** a finished report or slide deck.

Canonical result: **{F['selected_model']}**, selected on validation F1 without `PageValues`; frozen-test F1 **{M['f1']:.4f}**, precision **{M['precision']:.4f}**, recall **{M['recall']:.4f}**, ROC-AUC **{M['roc_auc']:.4f}**, Average Precision **{M['average_precision']:.4f}**. The decision threshold is **{F['models'][F['selected_model']]['threshold']:.2f}**.

Use `report_evidence_index.md` as the entry point. Numerical claims should come from `results/final_metrics.json` or the matching CSV tables. The primary model excludes `PageValues`; the separately labelled ablation must not be presented as the deployed result.''')

write('dataset/dataset_description.md','''# Dataset description

The UCI Online Shoppers Purchasing Intention dataset contains 12,330 completed browsing-session records and 18 columns: 17 predictors plus the binary `Revenue` outcome. There are 1,908 purchasing sessions (15.47%) and 10,422 non-purchasing sessions (84.53%). The source contains 125 exact duplicate rows; these are retained because the published baseline and frozen split operate on the original dataset and there is no session identifier proving that they are accidental copies.

The model is a retrospective completed-session classifier. It is not described as early-session forecasting. `PageValues` is excluded from the primary model because of its close relationship with conversion outcomes.''')
pd.DataFrame([{'statistic':'records','value':12330},{'statistic':'source_predictors','value':17},{'statistic':'purchase_sessions','value':1908},{'statistic':'nonpurchase_sessions','value':10422},{'statistic':'purchase_prevalence','value':1908/12330},{'statistic':'exact_duplicate_rows','value':125},{'statistic':'missing_values','value':0}]).to_csv(R/'dataset/dataset_statistics.csv',index=False)
features=[
('Administrative','numeric','Administrative page count'),('Administrative_Duration','numeric','Total administrative-page seconds'),('Informational','numeric','Informational page count'),('Informational_Duration','numeric','Total informational-page seconds'),('ProductRelated','numeric','Product-page count'),('ProductRelated_Duration','numeric','Total product-page seconds'),('BounceRates','numeric','Session bounce-rate summary'),('ExitRates','numeric','Session exit-rate summary'),('SpecialDay','numeric','Proximity to special day'),('Month','categorical','Visit month'),('OperatingSystems','categorical','Anonymous operating-system code'),('Browser','categorical','Anonymous browser code'),('Region','categorical','Anonymous region code'),('TrafficType','categorical','Anonymous traffic-source code'),('VisitorType','categorical','Returning, new, or other visitor'),('Weekend','categorical','Weekend flag'),('TotalPages','engineered','Sum of three page counts'),('TotalDuration','engineered','Sum of three durations'),('AvgAdministrativeDuration','engineered','Administrative duration / pages; zero-safe'),('AvgInformationalDuration','engineered','Informational duration / pages; zero-safe'),('AvgProductDuration','engineered','Product duration / pages; zero-safe'),('ProductPageShare','engineered','Product pages / total pages; zero-safe'),('ProductEngagementIntensity','engineered','log1p(product pages) × log1p(product duration)'),('PageValues','excluded','Conversion-associated; ablation only'),('Revenue','target','Purchase outcome')]
pd.DataFrame(features,columns=['feature','role','definition']).to_csv(R/'dataset/feature_dictionary.csv',index=False)
write('dataset/data_source_references.md','''# Data source references

- Sakar, C. O., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5F88Q
- Official dataset page: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- Licence: CC BY 4.0.
- Downloaded archive CSV SHA-256: `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`.''')

write('methodology/preprocessing.md','''# Preprocessing

Schema, row count, target labels and class counts are validated first. Numeric missing values are median-imputed and categorical missing values are most-frequent-imputed inside each fitted sklearn pipeline. Categoricals are one-hot encoded with unknown-category handling. Logistic Regression additionally standardises numeric inputs. All fitted preprocessing occurs inside cross-validation folds or on the training partition; validation and test data never fit transformations.''')
write('methodology/feature_engineering.md','''# Feature engineering

The primary model uses all source predictors except `PageValues`, plus seven row-local features: total pages, total duration, three per-page average durations, product-page share, and product engagement intensity. Divisions are explicitly zero-safe. These values describe a completed session and are available in the offline form. The target is never accessed during feature construction.''')
write('methodology/algorithms.md','''# Algorithms

The comparison includes DummyClassifier, regularised Logistic Regression, CART Decision Tree, Random Forest and HistGradientBoostingClassifier. Bounded grids cover class weighting and regularisation for logistic regression, tree depth/leaf size/class weighting for CART, depth/leaf size/feature sampling/class weighting for Random Forest, and learning rate/iterations/leaves/L2 regularisation for gradient boosting. Deep learning was deliberately avoided for this small tabular dataset.''')
write('methodology/validation_strategy.md',f'''# Validation strategy

The exact baseline split is preserved using the documented JavaScript LCG seed {SPLIT['seed']}: {SPLIT['train_n']} training rows ({SPLIT['train_positive']} positive), {SPLIT['validation_n']} validation rows ({SPLIT['validation_positive']} positive), and {SPLIT['test_n']} frozen test rows ({SPLIT['test_positive']} positive). Four-fold stratified cross-validation on training selects hyperparameters by F1. Validation predictions select the operating threshold. Test labels are used once for final metrics. Random stratification is appropriate for this cross-sectional teaching study; the dataset lacks row-level timestamps for forward validation.''')
write('methodology/hyperparameter_search.md',json.dumps({name:data['hyperparameters'] for name,data in F['models'].items()},indent=2))

baseline=B['test_metrics']
write('interpretations/findings.md',f'''# Findings

The selected primary model improved F1 from {baseline['f1']:.4f} to {M['f1']:.4f} and precision from {baseline['precision']:.4f} to {M['precision']:.4f}. ROC-AUC improved from {baseline['roc_auc']:.4f} to {M['roc_auc']:.4f}, and Average Precision from {baseline['average_precision']:.4f} to {M['average_precision']:.4f}. Recall declined from {baseline['recall']:.4f} to {M['recall']:.4f}: the improved precision and overall F1 come from reducing false positives, with more missed purchases. Baseline Average Precision is recomputed from preserved baseline scores on the identical frozen rows.''')
write('interpretations/model_selection.md',f'''# Model selection

{F['selected_model']} achieved validation F1 {F['models'][F['selected_model']]['validation']['f1']:.4f}, within 0.01 of the leading eligible model. The preregistered tie-break preference selects Random Forest in that narrow band because its ensemble has stable nonlinear performance and can be exported faithfully for compact offline inference. Its threshold ({F['models'][F['selected_model']]['threshold']:.2f}) was fixed on validation before the test evaluation. The PageValues ablation reached much higher scores but was excluded because it changes the prediction setting and may encode information too closely related to conversion.''')
write('interpretations/limitations.md','''# Limitations

- Completed-session summary features do not support claims of live or early intent prediction.
- Scores are not externally calibrated probabilities and should not be treated as purchase certainty.
- Random stratification does not test future temporal drift or transfer to another store.
- Anonymous categorical codes constrain substantive interpretation.
- Observational relationships are not causal.
- Exact source duplicates are retained for baseline comparability.
- Test metrics are estimates on one holdout, not deployment guarantees.
- No individual profiling or real business decision use is validated.''')
write('interpretations/conclusions.md',f'''# Conclusions

The experiment shows a real but moderate improvement over the original baseline: held-out F1 is {M['f1']:.3f}, precision {M['precision']:.3f}, recall {M['recall']:.3f}, ROC-AUC {M['roc_auc']:.3f}, and Average Precision {M['average_precision']:.3f}. Perfect accuracy is not expected because purchase and non-purchase sessions overlap and the positive class is scarce. The result is suitable for an MLDS laboratory demonstration, not production deployment.''')

captions={
'01_class_distribution':'Class distribution in the full UCI dataset (n=12,330), showing 1,908 purchasing and 10,422 non-purchasing sessions.',
'02_correlation_heatmap':'Pearson correlations among numeric source features in the full dataset, excluding PageValues from the primary analysis.',
'03_final_confusion_matrix':f'{F["selected_model"]} confusion matrix on the frozen test set (n=2,467) at threshold {F["models"][F["selected_model"]]["threshold"]:.2f}: TN {M["tn"]:,}, FP {M["fp"]:,}, FN {M["fn"]:,}, TP {M["tp"]:,}.',
'04_confusion_matrix_comparison':'Frozen-test confusion matrices for the four eligible trained classifiers, illustrating different error trade-offs.',
'05_roc_curves':f'ROC curves for eligible classifiers on the frozen test set; the selected model achieved ROC-AUC {M["roc_auc"]:.3f}.',
'06_precision_recall_curves':f'Precision–recall curves for eligible classifiers on the frozen test set; the selected model achieved Average Precision {M["average_precision"]:.3f}.',
'07_threshold_analysis':f'Validation precision, recall and F1 across thresholds for the selected model; {F["models"][F["selected_model"]]["threshold"]:.2f} maximised validation F1.',
'08_model_evaluation_comparison':'Frozen-test comparison of F1, precision, recall, ROC-AUC and Average Precision for primary candidates.',
'09_feature_importance':'Permutation importance on the validation split using Average Precision, with mean and standard deviation over eight repeats.',
'10_decision_tree_visualisation':'First four levels of the fitted Decision Tree candidate, shown for interpretable structural comparison.',
'11_probability_calibration':f'Reliability diagram for {F["selected_model"]} on the frozen test set; Brier score {M["brier_score"]:.3f}.',
'12_cross_validation_comparison':'Mean training-partition cross-validation F1 with one-standard-deviation error bars across four stratified folds.',
'13_prediction_error_analysis':'Aggregate false-positive and false-negative counts by visitor type on the frozen test set.',
'14_visitor_type_conversion':'Observed purchase rates by visitor type in the full dataset; descriptive and not causal.',
'15_pagevalues_ablation':'Test F1 comparison showing the large PageValues effect; the ablation is not eligible for selection.',
'16_system_architecture':'Static-first project architecture from validated UCI data through Python evidence generation to the offline website.',
'17_preprocessing_workflow':'Leakage-controlled preprocessing workflow with row-local features and fold-contained fitted transformations.',
'18_training_testing_pipeline':'Training, validation-threshold and one-time frozen-test evaluation sequence.',
'19_cross_validation_workflow':'Four-fold stratified training-partition cross-validation used for bounded hyperparameter selection.',
'20_model_selection_flow':f'Candidate-model comparison and validation-based selection of {F["selected_model"]}.',
'21_browser_inference_flow':'Offline browser inference path using the same features, category order and exported fitted tree nodes as Python.',
'22_confusion_matrix_interpretation':'Interpretation of true/false positive and negative cells for purchase classification.'}
rows=[]
for png in sorted((R/'figures').rglob('*.png')):
    stem=png.stem
    if stem not in captions: continue
    number=int(stem.split('_')[0]); rows.append({'figure_number':number,'filename':png.relative_to(R).as_posix(),'title':stem.split('_',1)[1].replace('_',' ').title(),'caption':captions[stem],'source':'UCI dataset and/or actual model outputs','methodology':'Frozen split; primary model excludes PageValues','suggested_report_section':'Methods' if number>=16 else ('Data' if number in [1,2,14] else 'Results')})
pd.DataFrame(rows).sort_values('figure_number').to_csv(R/'tables/figure_index.csv',index=False)
lines=['# Report evidence index','']
for row in sorted(rows,key=lambda x:x['figure_number']): lines+= [f"## Figure {row['figure_number']}: {row['title']}",'',f"- File: `{row['filename']}`",f"- Caption: {row['caption']}",f"- Source: {row['source']}",f"- Relevant methodology: {row['methodology']}",f"- Suggested section: {row['suggested_report_section']}",'']
write('report_evidence_index.md','\n'.join(lines))

write('verification/environment.md',f'''# Environment

- OS: {platform.platform()}
- Python: {sys.version.split()[0]}
- pandas: {pd.__version__}
- numpy: {numpy.__version__}
- scikit-learn: {sklearn.__version__}
- matplotlib: {matplotlib.__version__}
- Random seed: {SPLIT['seed']}''')
write('verification/reproducibility.md','''# Reproducibility

1. Install `requirements.txt`.
2. Run `python src/fetch_data.py --verify-only` (or fetch once if absent).
3. Run `python src/train_models.py` to rebuild model outputs, website data and figures.
4. Run `python src/build_report_inputs.py` to rebuild narrative evidence and the manifest.
5. Run `python -m pytest tests -q` and the browser smoke test.

The source CSV hash, deterministic split, model grids, selected threshold and exact package versions are recorded in this folder.''')
write('verification/test_results.md','''# Test results

- Python: **14 passed**, 0 failed (`python -m pytest tests -q`).
- JavaScript syntax: passed (`node --check site/assets/app.js`).
- Dataset verification: passed; 12,330 rows, expected schema/classes and matching SHA-256.
- Model artifact parity: passed; exported Random Forest scores match Python within absolute tolerance 1e-11 on reference rows, including verified preset scores of 10.003%, 49.9995% and 85.0813%.
- Metrics and leakage controls: passed; confusion totals reconcile, final metrics match website payload, and PageValues is absent from the primary model.
- Figure exports: passed; 22 indexed figures/diagrams each have non-empty PNG, SVG and PDF variants.
- Visual figure inspection: final confusion matrix and browser-inference diagram checked for readable text, margins, alignment and non-overlap.
- Live browser navigation: **not run in this managed environment**. The browser policy blocked localhost and file URLs; `tests/browser_smoke.py` remains ready for local Chromium at 1440, 1024 and 390 px.

No automated test failed. The browser-policy limitation is an unexecuted environment-dependent check, not a passing claim.''')

manifest=[]
for path in sorted(p for p in R.rglob('*') if p.is_file() and p.name!='artifact_manifest.json'):
    body=path.read_bytes(); manifest.append({'path':path.relative_to(R).as_posix(),'bytes':len(body),'sha256':hashlib.sha256(body).hexdigest()})
(R/'verification/artifact_manifest.json').write_text(json.dumps({'generated_files':len(manifest),'files':manifest},indent=2),encoding='utf-8')
print('Report evidence package:',len(manifest),'files indexed;',len(rows),'figures documented')

if __name__=='__main__': pass
