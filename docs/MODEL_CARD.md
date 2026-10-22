# Model card — initial independent reference baseline

**Name:** Logistic regression, batch gradient descent.  
**Task:** Retrospective binary classification of shopping sessions by Revenue outcome.  
**Source:** UCI 468; 12,330 original records; CC BY 4.0; mirror blob e3e38a0ef9ecab0283427afa759ab58283e17efd.  
**Class prevalence:** Purchase 1,908 (15.47%); no purchase 10,422 (84.53%).

## Input signals

Administrative visits; informational visits; product-page visits; product-page total duration; bounce rate; exit rate; categorical visitor category (new, returning, other); weekend; month cyclical encoding. Uses 11 transformed numeric features derived from nine original columns. Counts and duration log1p-transformed; rates multiplied by 10; each transformed field standardised using training-partition mean and SD. Does **not** use PageValues.

## Split and training

Seed 20261022, shuffle separately within each class with a specified linear congruential generator; 65/15/20 approximate class-stratified split (8,014 / 1,849 / 2,467). Train 1,200 batch-gradient steps on unweighted logistic loss with regularisation. Select decision threshold over 0.15..0.65 using validation F1; best = 0.17. Hold out test entirely from training and threshold selection. Exact algorithm is `src/reference_model.mjs`, not an sklearn training claim.

## Test results

| TN | FP | FN | TP |
|---:|---:|---:|---:|
| 1,348 | 737 | 126 | 256 |

Accuracy .6502; balanced accuracy .6583; precision .2578; recall .6702; F1 .3724; ROC-AUC .7347. Always-negative baseline accuracy .8452, recall 0, F1 0. Caution: ROC/PR chart displayed points are decimated for visualisation; the ROC-AUC is based on the full test scores.

## Appropriate use and limitations

Useful for teaching train/validation/test, imbalance, threshold choice, logistic transformations and confusion-matrix interpretation. Not a live purchase predictor or a tool for real decisions; summary features may only become fully observed after a session. Model scores are not externally calibrated. The dataset is one-year observational data without per-row dates; generalisation to new shops, new years or demographic groups is unverified.
