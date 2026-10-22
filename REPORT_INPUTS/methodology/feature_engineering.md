# Feature engineering

The primary model uses all source predictors except `PageValues`, plus seven row-local features: total pages, total duration, three per-page average durations, product-page share, and product engagement intensity. Divisions are explicitly zero-safe. These values describe a completed session and are available in the offline form. The target is never accessed during feature construction.
