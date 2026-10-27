# QA verification summary

## Passed automated checks

- Dataset: exact 18-column schema, 12,330 rows, 1,908 positive labels, SHA-256 recorded.
- Split: exact preserved 8,014 / 1,849 / 2,467 partition and class counts.
- Leakage controls: `PageValues` absent from the primary feature set; ablation separately labelled and non-selectable.
- Metrics: confusion counts sum to 2,467 and precision/recall/F1 arithmetic reconciles.
- Reproducibility: four-fold stratified CV, fixed seed and validation-only threshold recorded.
- Model artifact: exported Random Forest predictions match Python within `1e-11` on reference rows.
- Static assets: JavaScript syntax passes; canonical website metrics equal final JSON metrics.
- Figures: 22 distinct figures/diagrams generated from actual data or outputs, each in PNG (300 DPI), SVG and PDF; all files are non-empty and indexed.
- Python test suite: 14 passed, including validation and exact-score checks for the three form presets.

## Browser QA limitation

The Codex browser security policy blocked both localhost (`ERR_CONNECTION_TIMED_OUT`) and `file://` navigation. That restriction was not bypassed. `tests/browser_smoke.py` is updated for the final model and checks five sections, charts, the comparison table, prediction changes, CSV download, keyboard tooltip behaviour, JavaScript errors and horizontal overflow at 1440×900, 1024×768 and 390×844. It must be run in a normal local Playwright/Chromium environment to refresh final screenshots.

The existing screenshot files are retained as foundation layout evidence and are not represented as final-model browser captures. This is the only pending environment-dependent acceptance check.
