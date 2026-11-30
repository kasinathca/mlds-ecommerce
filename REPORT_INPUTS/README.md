# REPORT_INPUTS — scientifically verified project evidence

This folder is for use when drafting the eventual MLDS **project report**. It contains **no finished report**.

## Contents

- `figures/` — 8 academic PNG charts and technical diagrams based on original UCI descriptive statistics and held-out reference model results.
- `tables/` — source count breakdowns, test confusion matrix and baseline metric table.
- `metrics/reference_metrics.json` — canonical initial dataset and reference logistic model values; training seed, split sizes, threshold, coefficients, means/SDs, and ROC/PR decimated display values.
- `methodology/REPORT_HANDOFF.md` — mapping of figures/tables to report sections, UCI DOI, source provenance, limits and references.
- `screenshots/` — screenshots of the actual rendered website (Chromium in-memory HTML/CSS/JS injection, not networked test).

After training new scikit-learn models, regenerate figures and metrics and update this folder. Do not mix initial independent-reference metrics with newly trained scikit-learn outcomes.

### No invented results

All initial session counts reflect the UCI dataset; reference model test metrics were calculated from the verified public CSV, and exact test confusion counts reconcile to n=2,467. Figures 05 and 06 show visually sampled points; the reported ROC-AUC comes from the full set of test predictions, not integration of the simplified display curve.
