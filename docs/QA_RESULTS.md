# QA verification summary

## Automated checks completed

- **Python unit tests:** 8 passed (`python -m pytest tests -q`).
- **JavaScript syntax:** `node --check site/assets/app.js` and `node --check src/reference_model.mjs` passed.
- **Source-derived count reconciliation:** monthly, visitor-category, and product-page groupings each sum to 12,330 sessions and 1,908 purchases.
- **Confusion matrix audit:** TN 1,348 + FP 737 + FN 126 + TP 256 = 2,467 test sessions; recomputed precision, recall, accuracy and F1 match exported metrics.
- **Report figure generation:** 8 PNG figures generated and model pipeline diagram inspected for overlapping arrows, labels and boxes.
- **Browser interaction checks:** Chromium/Playwright tests on 1440px desktop, 1024px tablet, and 390px mobile — 5 screens, data filter, CSV download, confusion counts, ROC/PR tab, live prediction change, keyboard tooltip, escape-to-dismiss, no page errors, no horizontal viewport overflow — passed **when the exact HTML, CSS and JS bytes were injected into a blank browser page**. Captured screenshots are in `REPORT_INPUTS/screenshots/`.

## Environment limitations / pending final checks

1. Chromium navigation to both `file://` and localhost HTTP routes was denied by this container policy (`net::ERR_BLOCKED_BY_ADMINISTRATOR`); therefore **literal double-click Windows launcher and localhost-server navigation could not be browser-tested here**. The in-memory injection method does exercise the actual website HTML, CSS and JS together, without rewriting its contents. Codex should rerun the browser QA using normal URL navigation on the user's machine or an unrestricted environment.
2. Raw UCI CSV was readable and analysed through the public GitHub source connector but could not be downloaded as a file into this container. The exact reference algorithm and its resulting model parameters/metrics are included. To reproduce externally, obtain the original CSV with `python src/fetch_data.py`, or manually download it from UCI, then run `node src/reference_model.mjs ...` and/or `python src/train_models.py`.
3. Website model results are generated; new sklearn model comparisons are not claimed until `src/train_models.py` is executed on the full CSV.

## User/Codex acceptance checklist

- Launch `START_WEBSITE.bat` on Windows and confirm the browser loads all five pages locally.
- Download UCI CSV and rerun independent baseline; cross-check reference confusion counts.
- Execute `src/train_models.py` to produce actual logistic/CART/Random Forest comparison tables and update final UI/figures.
- Inspect generated figures/screenshots for scientific accuracy and visual consistency.
