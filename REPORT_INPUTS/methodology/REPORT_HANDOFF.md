# Evidence package for an academic project report

This directory deliberately contains **report inputs**, not a report. The contents are suitable for upload alongside the project ZIP to generate an IEEE or departmental report later.

## Scientific provenance

Original work: C. Sakar and Y. Kastro, *Online Shoppers Purchasing Intention Dataset* (2018), UCI ML Repository, DOI: 10.24432/C5F88Q. Original dataset CC BY 4.0, 12,330 sessions (1,908 purchases, 10,422 nonpurchases).

Initial reference model was evaluated directly on the publicly mirrored original CSV via GitHub blob SHA e3e38a0ef9ecab0283427afa759ab58283e17efd. Complete reproducible independent trainer: `src/reference_model.mjs`. Data exact counts, source features, operating-threshold rules and evaluation are in `metrics/reference_metrics.json` and `docs/MODEL_CARD.md`.

## Recommended evidence-to-report mapping

- **Dataset**: `tables/monthly_conversions.csv`, `tables/visitor_types.csv`, `figures/01_class_distribution.png`.
- **Exploratory statistics**: `figures/02_monthly_purchase_rates.png`, `figures/03_product_pages_grouped_rates.png`.
- **Architecture/methods**: `figures/08_model_pipeline.png`, `figures/09_system_architecture.png`, `docs/ENGINEERING_PLAN.md`.
- **Classification evaluation**: `tables/confusion_matrix.csv`, `tables/model_metrics.csv`, `figures/04_confusion_matrix.png`, `figures/05_roc_curve.png`, `figures/06_precision_recall_curve.png`.
- **Numeric provenance**: `metrics/reference_metrics.json`.
- **Potential expanded experiments**: `tables/model_comparison.csv` and `figures/07_model_comparison.png` only *after* `src/train_models.py` has been run successfully.

## Figure integrity notes

- Plot points in 05 and 06 are **subsampled display coordinates**; do not numerically integrate these samples to report AUC. ROC-AUC is based on all 2,467 test scores.
- No causal relationships should be inferred from grouped purchase rates or coefficient signs.
- A confusion matrix is appropriate because the task is **binary classification**, not regression.
- No separate project report has been authored.
