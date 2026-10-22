# Preprocessing

Schema, row count, target labels and class counts are validated first. Numeric missing values are median-imputed and categorical missing values are most-frequent-imputed inside each fitted sklearn pipeline. Categoricals are one-hot encoded with unknown-category handling. Logistic Regression additionally standardises numeric inputs. All fitted preprocessing occurs inside cross-validation folds or on the training partition; validation and test data never fit transformations.
