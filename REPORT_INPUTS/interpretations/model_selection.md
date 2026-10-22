# Model selection

Random Forest achieved validation F1 0.4434, within 0.01 of the leading eligible model. The preregistered tie-break preference selects Random Forest in that narrow band because its ensemble has stable nonlinear performance and can be exported faithfully for compact offline inference. Its threshold (0.39) was fixed on validation before the test evaluation. The PageValues ablation reached much higher scores but was excluded because it changes the prediction setting and may encode information too closely related to conversion.
