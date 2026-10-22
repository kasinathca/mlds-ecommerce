# Reproducibility

1. Install `requirements.txt`.
2. Run `python src/fetch_data.py --verify-only` (or fetch once if absent).
3. Run `python src/train_models.py` to rebuild model outputs, website data and figures.
4. Run `python src/build_report_inputs.py` to rebuild narrative evidence and the manifest.
5. Run `python -m pytest tests -q` and the browser smoke test.

The source CSV hash, deterministic split, model grids, selected threshold and exact package versions are recorded in this folder.
