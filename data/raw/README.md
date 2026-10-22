# Original data: intentionally fetched, not bundled

The downloadable original UCI dataset CSV is **not** included in this initial ZIP because this packaging environment could read its verified public source through a connected tool but could not download its complete raw bytes into the artifact container.

The website does NOT require a download: its authentic UCI dataset summaries and evaluated reference logistic-regression coefficients are already included in `site/assets/model_data.js`.

To reproduce or extend model training on your machine, run:

```bash
python src/fetch_data.py
# if the official zip download is unavailable:
python src/fetch_data.py --mirror
python src/train_models.py
```

Or manually download `online_shoppers_intention.csv` from:
https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
and save it next to this README.

`fetch_data.py` checks exact headers, 12,330 rows, 1,908 purchases, and 10,422 non-purchases before retaining the file. Dataset licence: CC BY 4.0. Citation: Sakar & Kastro (2018), https://doi.org/10.24432/C5F88Q.
