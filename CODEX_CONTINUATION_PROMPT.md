# CODEX IMPLEMENTATION PROMPT — PurchaseIntent MLDS finalisation

You are a senior Python machine-learning engineer, accessibility-focused front-end engineer, data quality reviewer and academic reproducibility auditor. Your job is to **complete and improve an existing working foundation**. Do not replace it with a framework, a Jupyter-first workflow or a generic generated dashboard.

## Project handoff

The extracted project root contains:

- `README.md` — exact launch/retraining instructions and known limitations.
- `docs/ENGINEERING_PLAN.md` — approved scope, requirements and acceptance criteria.
- `docs/DESIGN_SYSTEM.md` — white-only Microsoft Fluent-inspired styling, type, space and colour system.
- `docs/MODEL_CARD.md` — scientifically transparent initial reference classifier.
- `docs/QA_RESULTS.md` — passed tests and explicit pending browser checks.
- `site/index.html`, `site/assets/style.css`, `site/assets/app.js`, `site/assets/model_data.js` — offline web application.
- `src/fetch_data.py`, `src/reference_model.mjs`, `src/train_models.py`, `src/render_figures.py`, `src/build_reference_assets.py` — source acquisition, reference evaluation, sklearn comparison and output generators.
- `tests/` — source/metric/unit and Playwright smoke tests.
- `REPORT_INPUTS/` — authentic source summary CSVs, metrics JSON, ready-made figures and academic methodology notes. This is **not a report**.

**Fundamental requirement:** NO project report or PowerPoint needs to be created. Instead, enrich `REPORT_INPUTS/` to make it sufficient for the user to upload to ChatGPT later for a high-quality academic report. Keep the report-evidence package rigorous, complete, self-contained and with matching figures and metrics.

## Goals in priority order

1. Preserve the working offline static website and all baseline code; understand it before modifying anything.
2. Download/validate and include the original UCI CSV (CC BY 4.0, with attribution), and reproduce the initial reference figures/model scores.
3. Implement robust scikit-learn supervised classification comparisons with meaningful, defensible validation, tune for minority-class performance, and produce authentic, consistent results.
4. Expand model charts/diagrams and dataset analysis while preserving visual simplicity and scientific correctness.
5. Refine all website pages and tooltips at desktop/tablet/mobile dimensions until UX is polished and unobstructed.
6. Build a complete, well-organised `REPORT_INPUTS` folder with **every table, plot, metric, feature definition and hyperparameter needed for a report and presentation**.
7. Run automated tests, independent metric cross-checks, browser QA and offline-launch verification.
8. If an authorised GitHub repo is supplied in the Codex environment, commit and push safely. Do not assume that the separate `airconnect` repository is the correct target for this new e-commerce project. Otherwise, deliver a ZIP and clear `git init`/push instructions.

### Scope: deliberately simple

This is a small, two-day-scale undergraduate MLDS lab project. Do **not** use React, Next.js, cloud services, Firebase, Docker, authentication, a REST API or a real-time model server. Keep Python for offline training and native HTML/CSS/JS for presentation. The website must launch locally without network or Python installation after assets have been built.

---

## PHASE 1 — Full audit and baseline preservation

1. Inspect each file and run `python -m pytest -q tests` plus `node --check site/assets/app.js`.
2. Check chart/inference data fields and source of truth in `REPORT_INPUTS/metrics/reference_metrics.json`.
3. Read `docs/QA_RESULTS.md` and reproduce pending browser checks. Chromium was blocked by environment policy when this ZIP was first built; verify in your current environment rather than treating that as a coding failure.
4. Record initial test results and commit baseline before refactoring, if source control is available.
5. Note existing figures and ensure no numeric value is hardcoded inconsistently in HTML or report evidence. Remove obsolete figures or explicitly archive them when replacing a model.
6. Create `docs/FINALISATION_PLAN.md` with finite tasks, owners (Codex), dependencies, measurable acceptance criteria and risks. Update after implementing.

Do not overengineer planning documents; implement the actual work promptly.

---

## PHASE 2 — Data acquisition, validation and provenance

**Canonical source:**
https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

Dataset DOI: https://doi.org/10.24432/C5F88Q. CC BY 4.0. Source 12,330 sessions, 18 columns including the label, 1,908 positive and 10,422 negative class observations.

Run:

```bash
python src/fetch_data.py
# use only if official source unavailable:
python src/fetch_data.py --mirror
```

If all network sources are blocked, state the blocker and use a user-provided verified CSV. **Never silently manufacture observations.**

Validate:

- Exact source headers and target distribution.
- Missing values, duplicates and duplicate-feature rows; explain any exact duplicate handling rather than automatically dropping legitimately repeated-looking sessions.
- Numerical ranges and unusual values.
- Type conversion for `Weekend` and `Revenue`.
- Month categories and visitor classes.
- Train/test distribution of purchase labels.
- Original-source hash, dataset retrieval time, source URI, creator citation and attribution.

Protect source data immutability: preserve original CSV in `data/raw/`, produce derived, reproducible feature tables in `data/processed/`. Document preprocessing choices and excluded columns in `REPORT_INPUTS/methodology/data_preparation.md`.

### Scientific label and scope

`Revenue=True` means the **recorded session ended in a transaction**. The website describes **retrospective completed-session classification**. It MUST NOT claim that full-session aggregates are already known at session start, or that this is validated real-time early-session conversion prediction.

The initial model excluded `PageValues` because it can encode information closely linked to the conversion outcome. Continue using a restricted no-PageValues feature set as the **primary** study. If you add a full-feature ablation including `PageValues`, label it strictly as a potentially optimistic, retrospective comparison, not as a valid early-session predictor. Explain other page/session aggregates' availability limitations honestly.

---

## PHASE 3 — Reliable ML training and comparison

Implement the primary binary classification experiment with at least:

1. `DummyClassifier` (majority or prior baseline).
2. Logistic Regression.
3. Decision Tree / CART classifier.
4. Random Forest classifier.

Optional SVM, Gradient Boosting or AdaBoost may be added **only** if useful and if they remain easy to teach and explain; do not include models merely for quantity. Do not add neural networks without a meaningful justification.

### Split methodology

- Keep a genuine untouched stratified test set, roughly 20%.
- Use only training (and/or stratified cross-validation folds within training) for preprocessing and hyperparameter tuning.
- Use a validation set or out-of-fold predictions to choose decision thresholds.
- Do not optimise decision threshold on final test labels.
- When using `Pipeline` and `ColumnTransformer`, fit all scalers, encoders and imputers only on training folds.
- Use a deterministic random seed for reproducibility.
- Acknowledge that the source dataset has no usable individual timestamps for chronological future-period validation; do not pretend to have performed forward-chaining evaluation.
- Use stratified K-fold cross-validation for model choice and report both cross-validation variability and final untouched-test results.

### Features

Start with existing input set (no PageValues):

- Administrative visits
- Informational visits
- Product-related visits
- Product-related total duration
- Bounce rate
- Exit rate
- Visitor type
- Weekend
- Month / seasonality

Document transforms and feature availability. `log1p` can help skewed nonnegative counts and duration. One-hot encode categories or document exact cyclic month encoding; no target encoding fitted on the test set. Optionally consider the other original source attributes after checking whether they genuinely improve defensible generalisation.

### Tuning

Use limited, reproducible grid/random search with `StratifiedKFold` and a fixed search budget. Compare:

- Logistic: regularisation `C`, class weights, max iterations.
- CART: depth, leaf size, pruning parameter.
- Random Forest: number of trees, depth, leaf size, max features and class weights.

Attempt legitimate performance improvements using validation data. Do not overfit the final test set. If the baseline beats a complex model, preserve that finding and explain it.

### Evaluation metrics

For EVERY classifier calculate on the SAME test observations:

- Confusion matrix: TP, TN, FP, FN.
- Accuracy and balanced accuracy.
- Precision, recall, F1 for the positive purchase class.
- ROC-AUC and Average Precision / PR-AUC approximation with explicit conventions.
- Sensitivity/TPR and specificity/TNR where helpful.
- Cross-validation mean and standard deviation.
- Test support counts and operating threshold.

Emphasise positive-class F1/recall and PR-AUC because purchases are about 15.5% of sessions. Compare results with a majority-class DummyClassifier, not accuracy in isolation.

If probability calibration is claimed, actually calculate Brier score/reliability diagrams and fit any calibrator without leaking held-out data. Otherwise refer to outputs as **model scores** or uncalibrated probability estimates.

### Interpretability

- Logistic coefficient direction on standardised features, with no causal claims.
- CART diagram, bounded readable depth; do not plot an unreadable full tree.
- Random Forest permutation importance on a validation/held-out analysis set, explaining that it is predictive association, not causality.
- Optional threshold tradeoff comparison and a simple feature-ablation study (no PageValues vs including PageValues with leakage caveat).

No fabricated 99–100% scores. Preserve all failed experiments in a concise `REPORT_INPUTS/methodology/experiment_log.csv` when relevant.

---

## PHASE 4 — Authentic graphs and technical diagrams

Retain the eight existing reference figures in `REPORT_INPUTS/figures/` where consistent and add:

**EDA**

- Target-class distribution with counts and percentages.
- Conversion-rate distribution by month and visitor category.
- Product-page count and duration distributions, appropriately binned.
- Numerical correlation heatmap (avoid claiming causation).
- Dataset feature summary: min, median, max, missing counts and standard deviations.

**Classification**

- Proper confusion matrix for EACH key model (label actual/predicted).
- ROC curve comparison on common axes.
- Precision–recall curve comparison on common axes, with positive prevalence baseline.
- Precision, recall, F1 and ROC-AUC comparison charts (correct labels/units).
- Decision threshold versus precision/recall/F1 plot, threshold chosen on validation only.
- Feature coefficient/importance plots with appropriate interpretation.
- Simple CART decision tree diagram (bounded depth).
- Cross-validation model-comparison plot including dispersion or per-fold points.
- Calibration/reliability plot only if scores are meant to be treated as probabilities, with the relevant method documented.

**Technical methodology diagrams**

- Source-data validation and preprocessing architecture.
- Train/CV/validation/test workflow.
- Leakage control and where the scaler/encoder is fitted.
- Model comparison and final model selection.
- Model export to native offline JS prediction form.

Diagrams must be **academic grade**: clean vector/PNG export, exact aligned boxes, readable sizes, no text overlapping arrows, no clipped captions, correct flow. Use Times New Roman or consistent technical font on report figures where practical. Use a restrained white/navy/blue/teal palette. Generate PNG at 180–220 DPI and SVG/PDF vector copies when practical.

All figures MUST derive from actual computation or explicit architecture metadata. Label every axis, unit, dataset, split and abbreviation. Do not write "predicted purchase percentages" on descriptive observed group rates.

---

## PHASE 5 — Website UI/UX finalisation

**Absolutely no dark mode.** The entire project remains a white/light, academic, Microsoft Fluent-inspired website with Google Material-inspired usability and accessibility principles.

**Never** rewrite as React, introduce a design framework, a dashboard template, flashy gradients, decorative 3D illustrations, enormous rounded cards or generic AI-looking visuals.

### Design constraints

- Fonts: Segoe UI for UI and data; a small number of restrained Georgia/Times New Roman academic-style headings. Suitable fallback fonts.
- Colors: white/light gray canvas, navy blue titles, muted steel blue series, limited accessible green positive accents; consistent neutral borders.
- Spacing: 8-pixel base scale with 4/8/12/16/24/32/40/48px rhythm, layout max width ~1280px.
- Font hierarchy: ~30–40px page title, ~18–24px headings, 13–15px body, minimum 11–12px labels, restrained weights 400/600/700.
- Buttons/inputs: clear labels, same alignment, same heights, no unnecessary shadows, sufficient targets.
- Data density: don't crowd the landing page. Keep complex ML graphs in ML Analysis as tabs/subsections, with concise tooltips and plain-English explanation.
- Responsive: 1440px, 1024px, 768px, 390px and 360px. No horizontal viewport overflow, clipped legends or collapsed form controls.
- Accessibility: keyboard nav, visible focus ring, meaningful headings, aria-labels, text alternatives to charts, contrast targets consistent with WCAG 2.2 AA, reduced motion.

### Information architecture

Preserve five primary sections:

1. Overview
2. Dataset Explorer
3. ML Analysis
4. Prediction Lab
5. Methodology

Sub-tabs for ML Analysis (such as Model comparison, Confusion matrices, Curves, Interpretation) are permitted; avoid adding extra top-level navigation items.

### Tooltips

Every interactive control or visualised datum must provide informative tooltip/help on mouse hover and keyboard focus, with reliable touch support where appropriate:

- Main navigation and tabs.
- Every chart bar, line marker, plotted point, confusion-matrix cell, feature-importance bar.
- Every metric acronym, info icon, filter, select input, numeric field, download and reset button.
- Prediction threshold and positive-class definitions.

Tooltip positioning must avoid covering critical input labels or overflowing viewport. Ensure Escape dismisses tooltips. Avoid inaccessible hover-only interactions.

### Prediction form correctness

The prediction form currently computes Logistic Regression using exported means, SDs and coefficients. Preserve that functionality, while ensuring exported coefficients come from the final correctly evaluated fitted logistic model.

- Compare predictions calculated in Python against the browser's output across at least 20 holdout-like inputs, tolerances e.g. absolute error < 1e-6.
- If the winning selected model is Random Forest, do not label a logistic-only browser model as Random Forest. Either explicitly retain Logistic as demo model while showing best model separately, or implement faithful browser-side export for the selected model if it remains simple and efficient.
- Validate all form ranges. Reject invalid or missing inputs clearly; no crashes.
- When displaying scores, avoid overconfident commercial or causal claims.
- Show which features are missing from the simple form (if defaults are used) and where default values come from.

### Offline requirement

- No CDN JS/CSS/fonts, web API, user analytics, auth or runtime backend.
- Static `site/index.html` must render when launched locally; support `python -m http.server` fallback.
- Build data as versioned local JS/JSON exports.
- Ensure all file paths are relative and safe.

---

## PHASE 6 — Build a complete `REPORT_INPUTS` evidence pack

**Do not create a project report or presentation.** This folder must contain the complete evidence needed for the user to upload it in ChatGPT later and request a report.

Required structure (refine if beneficial):

```text
REPORT_INPUTS/
  README.md
  figures/
    EDA charts (PNG, optional SVG/PDF)
    model comparison plots
    confusion matrix
    ROC and PR curves
    interpretation figures
    architecture / pipeline diagrams
  tables/
    data summary + descriptive stats (CSV)
    class-distribution tables
    train-validation-test split breakdown
    hyperparameter comparison
    cross-validation results
    test results for all models
    confusion matrix counts by model
    feature coefficients/importances
    threshold selection tradeoffs
  metrics/
    canonical_results.json
    model_metadata.json
    data_source_manifest.json
  methodology/
    problem_statement.md
    dataset_citation.md
    preprocessing.md
    feature_dictionary.md
    algorithms_and_hyperparameters.md
    validation_protocol.md
    experimental_findings.md
    known_limitations.md
    experiment_log.csv
  screenshots/
    overview_desktop.png
    dataset_desktop.png
    models_desktop.png
    prediction_desktop.png
    mobile_overview.png
    ...
```

Each figure should have a one-line description, input table/data provenance and a method of regeneration. Export source references with URLs/DOIs and licence details. Every result in HTML must match `canonical_results.json`. Do not leave obsolete contradictory artifacts in this folder.

Include thoughtful explanations of **why** minority-class metrics matter, false-positive/false-negative tradeoffs, feature availability limitations, data imbalance, threshold choice, model errors and non-causal interpretation.

No invented citations, affiliations, team member names, test accuracy or photographs.

---

## PHASE 7 — End-to-end verification and performance

Run a real QA pass, not just a code build:

**Data QA**: exact source counts, dataset hash, headers, ranges, missingness, duplicate warnings, feature types, data-split leakage checks, cross-check against raw data.

**ML QA**: no preprocessing fit on test; cross-validation inside training partition; threshold selected outside final test; regenerate all metric values from saved `y_true`, `y_pred` and probabilities; confusion totals correct; ROC/PR positive class correct; binary label meanings consistent; model parity checks browser-vs-Python.

**Website QA**: no console errors, all charts load, all navigation links, all hover/focus/touch tooltips, all form validation, accessibility on keyboard, data-filter controls, CSV exports, no broken assets, no horizontal overflow, no dark appearance, check high-contrast colour ratios.

**Visual QA**: render and inspect actual desktop/tablet/mobile screenshots. Verify that chart legends, metrics, notes, boxes and academic figures do not overlap or clip.

**Offline QA**: disable network in browser, reopen site, verify prediction and all charts still work; check Windows batch launcher and `python -m http.server` fallback.

**Reproducibility QA**: run fetch/validation/training/export steps from a clean environment; compare output against checked-in results within tolerance; no reliance on notebook state or manual results editing.

Create a final `docs/FINAL_QA.md` with exact commands, test counts, environment and any unresolved blockers.

---

## PHASE 8 — Delivery, versioning and optional GitHub

- Keep Python source modular, type-hinted where useful, and commented only where it improves clarity.
- Add a GitHub Actions test workflow only if lightweight and warranted.
- Create a clean final ZIP. Exclude `.venv`, temporary files, secrets, Playwright browser caches, duplicate images and irrelevant local artifacts.
- Update README with two commands for users: how to open website and how to re-train model.
- Document what changed compared with baseline and why.
- If a GitHub remote for *PurchaseIntent* is configured with legitimate push access, commit the original baseline then final improvements to that remote; otherwise do not push to the unrelated AirConnect repository and do not force-push anywhere.

**Finish with:**

1. Repository or ZIP path and run instructions.
2. Dataset source, checksum, verified sample counts and feature set.
3. Model comparison table including validation and held-out metrics.
4. Exact selected model and why it was chosen.
5. Confusion matrix TP/TN/FP/FN, F1, precision, recall, ROC-AUC, Average Precision.
6. List of newly generated charts and diagrams.
7. List of all key `REPORT_INPUTS` deliverables for upload to ChatGPT.
8. Tests passed/failed/skipped and desktop/mobile screenshot verification.
9. Known scientific limitations and work not completed.

**Execution policy:** Proceed through audit, dataset acquisition, models, UI, report inputs, tests and packaging with independent judgment. Do not pause after simply writing a plan. Do not invent metrics or claim unsupported model accuracy improvements. Keep the entire system readable and teachable as a small MLDS laboratory project.
