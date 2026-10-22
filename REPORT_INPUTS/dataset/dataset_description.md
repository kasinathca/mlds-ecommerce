# Dataset description

The UCI Online Shoppers Purchasing Intention dataset contains 12,330 completed browsing-session records and 18 columns: 17 predictors plus the binary `Revenue` outcome. There are 1,908 purchasing sessions (15.47%) and 10,422 non-purchasing sessions (84.53%). The source contains 125 exact duplicate rows; these are retained because the published baseline and frozen split operate on the original dataset and there is no session identifier proving that they are accidental copies.

The model is a retrospective completed-session classifier. It is not described as early-session forecasting. `PageValues` is excluded from the primary model because of its close relationship with conversion outcomes.
