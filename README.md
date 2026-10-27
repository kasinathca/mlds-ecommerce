# PurchaseIntent — E-commerce Purchase Intention Prediction

MDI4001 Machine Learning for Data Science laboratory project using the [UCI Online Shoppers Purchasing Intention dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset). The repository contains a reproducible sklearn experiment, an offline HTML/CSS/JavaScript website, final model artifacts, automated checks, and a report-ready evidence package. It does **not** contain a formal report or presentation.

## Final result

The primary model excludes `PageValues` and uses the original frozen 65/15/20 class-stratified split.

| Frozen-test metric | Original logistic baseline | Final Random Forest |
|---|---:|---:|
| Accuracy | 0.6502 | 0.7463 |
| Balanced accuracy | 0.6583 | 0.6842 |
| Precision | 0.2578 | 0.3252 |
| Recall | 0.6702 | 0.5942 |
| F1 | 0.3724 | 0.4204 |
| ROC-AUC | 0.7347 | 0.7821 |
| Average Precision | 0.3039 | 0.3795 |

The final threshold is **0.39**, selected on validation F1 before evaluating the 2,467-row test set. Test confusion counts are TN 1,614, FP 471, FN 155 and TP 227. Precision, F1, ROC-AUC, Average Precision and accuracy improve; recall declines because the final model removes many false positives. Baseline Average Precision was recomputed from the preserved scores on the same frozen rows.

The separate `PageValues` ablation reaches test F1 0.6830, but it is not selectable because that feature is closely associated with conversion and changes the intended prediction setting.

## Launch the offline website

On Windows, double-click `START_WEBSITE.bat`. On macOS/Linux, run `./START_WEBSITE.sh`. The site has no CDN, account, database, analytics or remote model API.

If direct `file://` script loading is restricted, run:

```bash
python -m http.server 8050 -d site
```

Then open `http://localhost:8050`.

The Prediction Lab uses the actual selected Random Forest. Its 240 fitted trees, category order and decision threshold are exported to `site/assets/model_data.js`; inference runs locally in JavaScript. Three compact presets provide verified low-, moderate- and high-intent examples without auto-submitting the form. The displayed value is an uncalibrated model score, not purchase certainty.

## Reproduce everything

```bash
python -m pip install -r requirements.txt
python src/fetch_data.py --verify-only
python src/train_models.py
python src/build_report_inputs.py
python -m pytest tests -q
```

If the CSV is absent, run `python src/fetch_data.py` once. The validated source SHA-256 is `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`.

To regenerate figures only after training:

```bash
python src/render_figures.py
```

Run `python tests/browser_smoke.py` in an environment with Playwright and Chromium to execute the desktop/tablet/mobile interaction suite and refresh screenshots.

## Repository map

```text
data/raw/                         Original validated UCI CSV
models/                           Reproducible fitted sklearn artifacts
src/train_models.py               Split, CV search, thresholding, evaluation and export
src/render_figures.py             22 data-backed figures/diagrams in PNG/SVG/PDF
src/build_report_inputs.py        Evidence documentation and manifest generator
site/                              Five-section offline website
tests/                             Data, metric, artifact parity and browser checks
REPORT_INPUTS/                     Report-ready evidence, not a report
docs/                              Engineering, model, design and QA documentation
```

## Scientific boundaries

- This is retrospective completed-session classification, not verified early-session forecasting.
- All fitted preprocessing is inside training folds or fitted on the training partition.
- Hyperparameters use four-fold stratified CV; the operating threshold uses validation only.
- Test labels are used once for final reporting.
- Observational patterns are not causal.
- The dataset has no row-level dates for temporal drift testing.
- Scores are not externally calibrated probabilities and the system is not validated for deployment or individual profiling.

Dataset citation: Sakar, C. O., & Kastro, Y. (2018), DOI [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q), CC BY 4.0.
