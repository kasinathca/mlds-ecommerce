# Validation strategy

The exact baseline split is preserved using the documented JavaScript LCG seed 20261022: 8014 training rows (1240 positive), 1849 validation rows (286 positive), and 2467 frozen test rows (382 positive). Four-fold stratified cross-validation on training selects hyperparameters by F1. Validation predictions select the operating threshold. Test labels are used once for final metrics. Random stratification is appropriate for this cross-sectional teaching study; the dataset lacks row-level timestamps for forward validation.
