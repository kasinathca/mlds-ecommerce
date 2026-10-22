# PurchaseIntent report evidence package

This folder contains the numerical results, data definitions, methods, figures, diagrams, screenshots and verification evidence needed to prepare an academic report. It is deliberately **not** a finished report or slide deck.

Canonical result: **Random Forest**, selected on validation F1 without `PageValues`; frozen-test F1 **0.4204**, precision **0.3252**, recall **0.5942**, ROC-AUC **0.7821**, Average Precision **0.3795**. The decision threshold is **0.39**.

Use `report_evidence_index.md` as the entry point. Numerical claims should come from `results/final_metrics.json` or the matching CSV tables. The primary model excludes `PageValues`; the separately labelled ablation must not be presented as the deployed result.
