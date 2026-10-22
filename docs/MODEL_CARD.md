# Model card — final primary classifier

**Model:** RandomForestClassifier (scikit-learn)

**Task:** Retrospective classification of completed sessions by `Revenue` outcome.

**Source:** UCI dataset 468, 12,330 rows, 1,908 positives, CC BY 4.0.

**Primary constraint:** `PageValues` is excluded.

## Features and preprocessing

The model uses 16 source fields plus seven row-local engineered fields: total pages, total duration, three zero-safe average durations, product-page share and product-engagement intensity. Numeric missing values are median-imputed; categorical values are most-frequent-imputed and one-hot encoded inside the sklearn pipeline. All fitted preprocessing is learned from training data only.

## Validation and parameters

The exact original deterministic split is retained: train 8,014 (1,240 positive), validation 1,849 (286 positive), test 2,467 (382 positive), seed 20261022. A bounded four-fold stratified training search selected 240 trees, unrestricted depth, minimum leaf size 5, square-root feature sampling and balanced-subsample class weighting. Validation F1 selected threshold 0.39. The test set was not used for fitting, parameter search, threshold choice or model selection. Random Forest was selected because its validation F1 was within 0.01 of the leading candidate and it permits a compact, faithful offline export.

## Frozen-test results

| Metric | Value |
|---|---:|
| Accuracy | 0.7463 |
| Balanced accuracy | 0.6842 |
| Precision | 0.3252 |
| Recall | 0.5942 |
| F1 | 0.4204 |
| ROC-AUC | 0.7821 |
| Average Precision | 0.3795 |
| Brier score | 0.1329 |

Confusion counts: TN 1,614; FP 471; FN 155; TP 227. Compared with the frozen original logistic baseline, F1 rises from 0.3724 and precision from 0.2578, while recall falls from 0.6702. The selected score is not claimed to be a calibrated probability.

## Browser inference

The offline website contains a faithful export of all fitted tree nodes, preprocessing category order and threshold. Automated parity tests compare exported-model scores with Python to absolute tolerance `1e-11` on reference rows.

## Limitations

Completed-session inputs do not support claims of live intent forecasting. Random stratification cannot demonstrate temporal generalisation. Anonymous category codes limit interpretation. Observational relationships are not causal. The model is educational and not validated for customer targeting or other production use.
