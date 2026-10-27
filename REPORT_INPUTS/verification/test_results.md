# Test results

- Python: **14 passed**, 0 failed (`python -m pytest tests -q`).
- JavaScript syntax: passed (`node --check site/assets/app.js`).
- Dataset verification: passed; 12,330 rows, expected schema/classes and matching SHA-256.
- Model artifact parity: passed; exported Random Forest scores match Python within absolute tolerance 1e-11 on reference rows, including verified preset scores of 10.003%, 49.9995% and 85.0813%.
- Metrics and leakage controls: passed; confusion totals reconcile, final metrics match website payload, and PageValues is absent from the primary model.
- Figure exports: passed; 22 indexed figures/diagrams each have non-empty PNG, SVG and PDF variants.
- Visual figure inspection: final confusion matrix and browser-inference diagram checked for readable text, margins, alignment and non-overlap.
- Live browser navigation: **not run in this managed environment**. The browser policy blocked localhost and file URLs; `tests/browser_smoke.py` remains ready for local Chromium at 1440, 1024 and 390 px.

No automated test failed. The browser-policy limitation is an unexecuted environment-dependent check, not a passing claim.
