# PurchaseIntent continuation handoff

This repository is finalised. Preserve its static HTML/CSS/JavaScript architecture and scientific boundaries.

Canonical facts:

- Source: UCI Online Shoppers Purchasing Intention, 12,330 sessions, 1,908 purchases.
- Frozen split: 8,014 train / 1,849 validation / 2,467 test, seed 20261022.
- Primary model: RandomForestClassifier without `PageValues`.
- Hyperparameters: 240 trees, unrestricted depth, minimum leaf size 5, square-root feature sampling, balanced-subsample class weighting.
- Validation-selected threshold: 0.39.
- Test: precision 0.3252, recall 0.5942, F1 0.4204, ROC-AUC 0.7821, Average Precision 0.3795.
- Browser inference uses the actual exported selected model and must retain Python parity.
- The PageValues experiment is an ablation only and must never silently become the primary model.

Regenerate in this order:

```bash
python src/fetch_data.py --verify-only
python src/train_models.py
python src/build_report_inputs.py
python -m pytest tests -q
python tests/browser_smoke.py
```

After any model change, update the website, `docs/MODEL_CARD.md`, all result tables, captions, the evidence manifest, parity tests and browser screenshots together. Do not claim live/early prediction, causal effects, calibrated probability or deployment readiness.
