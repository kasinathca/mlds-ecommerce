# Findings

The selected primary model improved F1 from 0.3724 to 0.4204 and precision from 0.2578 to 0.3252. ROC-AUC improved from 0.7347 to 0.7821. Recall declined from 0.6702 to 0.5942: the improved precision and overall F1 come from reducing false positives, with more missed purchases. Average Precision for the selected model is 0.3795; the original custom baseline reported a trapezoidal PR-AUC approximation rather than sklearn Average Precision, so that specific delta should be described cautiously.
