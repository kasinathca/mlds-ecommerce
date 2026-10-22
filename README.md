# PurchaseIntent — e-commerce conversion and machine learning (MLDS Lab)

**Course:** MDI4001 — Machine Learning for Data Science  
**Deliverable:** A white-only Microsoft Fluent-inspired academic website, a trained reference model, a reproducible ML pipeline, QA tests, and a report-evidence folder. **No project report has been written.**

## Launch in 15 seconds

On Windows: extract the ZIP, open this folder, and double-click **`START_WEBSITE.bat`**. It opens `site/index.html` in your browser. There is **no server, database, account, CDN, or internet requirement for the website**.

If file-based script loading is blocked by your browser's security policy, run from the project root:

```bash
python -m http.server 8050 -d site
```

Then open `http://localhost:8050`. This fallback does not require ML dependencies.

## Five website sections

1. **Overview:** UCI source counts, observed monthly conversion, class imbalance and research question.
2. **Dataset explorer:** Explore conversion rates by month, visitor class and product-page count; download grouped CSV.
3. **ML analysis:** Genuine held-out classifier results, confusion matrix, ROC and PR curves, majority baseline comparison.
4. **Prediction lab:** Interactive offline what-if session classification using a stored, fitted logistic equation.
5. **Methodology:** Data source, experimental split, leakage precaution and limitations.

Every interactive form control, navigation control, chart datapoint, matrix cell and metric-help item has a contextual tooltip on hover/focus. The entire website uses a white/light academic theme; there is no dark mode.

## Verified source and actual initial model evaluation

Source: **Online Shoppers Purchasing Intention**, UCI ML Repository (dataset 468), DOI [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q), **CC BY 4.0**. Its published original 12,330 sessions contain 1,908 purchase sessions and 10,422 no-purchase sessions. Reference model training and evaluation were computed from the public original CSV mirrored at `Bhavya-Chellapandian/online-shoppers-purchasing-intention-dataset`, blob SHA `e3e38a0ef9ecab0283427afa759ab58283e17efd`.

The initial evaluation uses deterministic independent JS batch-gradient logistic regression (not scikit-learn); see `src/reference_model.mjs`. The reference test set contains 2,467 sessions, untouched during training or validation threshold selection. At validation-selected threshold **0.17**, test metrics are:

| Test metric | Value |
|---|---:|
| Precision | 0.2578 |
| Recall | 0.6702 |
| F1 | 0.3724 |
| ROC-AUC | 0.7347 |
| Balanced accuracy | 0.6583 |
| Accuracy | 0.6502 |
| True positives | 256 |
| False positives | 737 |
| True negatives | 1,348 |
| False negatives | 126 |

The always-no-purchase classifier has approximately 84.5% accuracy but zero recall and F1. **This is a realistic baseline, not an optimised final model.** The included training script supports further model comparisons. The displayed probability is a model output, **not externally calibrated**.

## Reproducibility and expanding ML analysis

The original CSV is not bundled; see `data/raw/README.md` for the reason and source. With access to the internet once, install dependencies and retrieve the CSV:

```bash
python -m pip install -r requirements.txt
python src/fetch_data.py
# if the official source cannot be fetched:
python src/fetch_data.py --mirror
python src/train_models.py
python -m pytest tests -q
```

Or download `online_shoppers_intention.csv` yourself from UCI into `data/raw/`, then run training. A compact independent Node reference trainer also permits numeric verification with the original data:

```bash
node src/reference_model.mjs data/raw/online_shoppers_intention.csv
```

`src/train_models.py` trains logistic regression, CART, Random Forest and a majority baseline on a new fixed stratified split. It selects thresholds on validation and writes model comparison tables plus updated scikit-learn logistic weights for the offline form. **Those regenerated results will differ from the initial independent reference run** because training engines and random splits differ. Do not mix their metrics in the report.

## Directory structure

```text
PurchaseIntent_Lab/
  START_WEBSITE.bat        Double-click in Windows
  site/
    index.html             Plain semantic HTML
    assets/style.css       Light academic Fluent-inspired design tokens
    assets/app.js          Native JS navigation, charts, tooltips and scoring
    assets/model_data.js   Generated authentic model/EDA results
  src/
    fetch_data.py          Get & validate original UCI CSV
    reference_model.mjs    Reproduce initial JS reference evaluation
    train_models.py        sklearn logistic / CART / forest comparison
    build_reference_assets.py   Reference evidence export
    render_figures.py      Report-ready figures
  tests/                    Python unit tests + browser-smoke script
  docs/                     Plan, visual design, methodology & QA
  data/raw/                 Original CSV acquisition instructions
  REPORT_INPUTS/
    figures/                PNG charts and vector-style diagrams
    metrics/                Exact exported JSON outputs
    tables/                 CSV summary and confusion matrix tables
    methodology/            Citation, assumptions, figure descriptions
  CODEX_CONTINUATION_PROMPT.md
```

## Limitations that must be preserved

- The output is a **completed session classification** (not reliable real-time early purchase forecasting).
- Features intentionally **exclude `PageValues`**, a conversion-related analytical measure that could strongly encode the target.
- No per-session timestamp exists for chronological drift testing; class-stratified random split is justified for this *cross-sectional* study but not as evidence of forward generalisation.
- Differences in observational conversion rates are **not causal**.
- First version shows a **single genuine classifier**; confusion matrix, ROC and PR apply to classification. Do not fabricate clustering or regression plots merely to cover more syllabus topics.
- This educational model is not validated for deployment, business decisions or individual profiling.

## Report handoff

Use the contents of `REPORT_INPUTS/` when asking ChatGPT to create the formal academic report. Include the current folder rather than screenshots alone: its tables and methodology establish metric provenance. Any future retraining must regenerate that folder and keep the website values consistent.

## Licence and design acknowledgements

- UCI dataset: Sakar & Kastro (2018), **CC BY 4.0**, DOI 10.24432/C5F88Q.
- Interface: independently authored, influenced by Microsoft Fluent 2 typography, layout and spacing principles; uses Google Material usability and accessibility guidance without copying brand logos.
