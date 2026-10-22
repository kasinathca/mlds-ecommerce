# PurchaseIntent — Engineering plan (final)

## Problem definition
Classify whether a **completed e-commerce browsing session** resulted in a purchase (`Revenue=True`) using the non-PageValues source predictors and seven justified engineered session features. This is a retrospective session-level classifier, not a live visitor tracking product or a model of individual financial behaviour.

## Requirements and acceptance criteria
| ID | Requirement | Acceptance evidence |
|---|---|---|
| F01 | Open the static website without internet or backend | file:// and localhost browser smoke tests |
| F02 | Explore authentic UCI dataset counts and temporal categories | sums reconcile to 12,330 records and 1,908 positives |
| F03 | Explain holdout, baseline, threshold, confusion matrix, ROC, precision and recall | evaluation outputs and tooltips |
| F04 | Run browser-side inference using exported coefficients | parity tests against reference score formula |
| F05 | Provide chart downloads and report-ready figures | REPORT_INPUTS/figures and CSVs |
| F06 | Allow keyboard focus and usable accessible tooltips | keyboard/manual browser tests |
| N01 | Consistent academic light-only Microsoft/Fluent-inspired visual hierarchy | screenshots desktop/mobile |
| N02 | No CDN, external JS, tracking, analytics or account setup | source audit and offline load |
| N03 | No fabricated ML metrics, no unproved causal claims | methodology and artifact provenance |
| N04 | Easy Codex extension path and clear source separation | Python training + report-input export |

## Decisions
1. **Static-first.** HTML, CSS and vanilla JS for UI; Python/sklearn for reproducible model training once source CSV is locally acquired.
2. **No data leakage claim.** Exclude `PageValues`, which could strongly encode transaction outcomes. Also exclude timestamp-sensitive features not required for the selected proof-of-concept.
3. **Evaluation.** Source-original data are analysed through the preserved deterministic (seed 20261022) class-stratified 65/15/20 split. Four-fold stratified CV on training selects bounded hyperparameters, validation selects the operating threshold, and final metrics come from the untouched test. As the dataset lacks per-session timestamps, this is *not* time-series/forward-chaining validation.
4. **Reference-model origin.** Base preview model is batch-gradient logistic regression independently calculated on the verified UCI CSV using a source mirror; the core coefficient-transformation recipe is embedded in `src/reference_model.mjs` for repeatability after downloading the CSV. Reference results are displayed only as a documented baseline. `src/train_models.py` is the extension pathway for scikit-learn multi-model comparisons.
5. **Inference.** The site computes the selected Random Forest score locally from a complete or hypothetical session summary using exported category order and fitted tree nodes. It does not claim to observe real people or provide a calibrated economic decision.
6. **UI.** 8 px spacing system, Segoe UI + restrained Georgia headings, white-only light theme, navy/teal semantic palettes, no gradients or decorative illustrations.
7. **Report workflow.** `REPORT_INPUTS/` is an evidence package (figures, tables, metrics, methodology), NOT a finished report.

## Architecture
`CSV (UCI CC BY 4.0) → validate → clean & transform → split train/val/test → fit/evaluate → export assets → offline HTML + JS website`

## Boundaries
- Do not claim this small study measures early-session purchase intent; its features summarize a session.
- Predicted probabilities are model outputs, not verified/calibrated real-world risks.
- Source CSV can be acquired using `python src/fetch_data.py` in a network-enabled environment. No user data are collected by the website.

## Software quality workflow
- Keep source, tests, website, and report evidence separate.
- `python -m pytest tests -q` must pass.
- Browser smoke-test overview, data filters, model charts, prediction, keyboard and tooltip interactions.
- Check screenshot sizes 1440, 1024, 390 px; check no errors, no clipped content.
- Regeneration may change model metrics: ensure UI and report-input data match the new canonical exports.
