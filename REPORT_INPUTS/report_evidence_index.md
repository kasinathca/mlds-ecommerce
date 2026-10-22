# Report evidence index

## Figure 1: Class Distribution

- File: `figures/eda/01_class_distribution.png`
- Caption: Class distribution in the full UCI dataset (n=12,330), showing 1,908 purchasing and 10,422 non-purchasing sessions.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Data

## Figure 2: Correlation Heatmap

- File: `figures/eda/02_correlation_heatmap.png`
- Caption: Pearson correlations among numeric source features in the full dataset, excluding PageValues from the primary analysis.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Data

## Figure 3: Final Confusion Matrix

- File: `figures/classification/03_final_confusion_matrix.png`
- Caption: Random Forest confusion matrix on the frozen test set (n=2,467) at threshold 0.39: TN 1,614, FP 471, FN 155, TP 227.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Results

## Figure 4: Confusion Matrix Comparison

- File: `figures/classification/04_confusion_matrix_comparison.png`
- Caption: Frozen-test confusion matrices for the four eligible trained classifiers, illustrating different error trade-offs.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Results

## Figure 5: Roc Curves

- File: `figures/classification/05_roc_curves.png`
- Caption: ROC curves for eligible classifiers on the frozen test set; the selected model achieved ROC-AUC 0.782.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Results

## Figure 6: Precision Recall Curves

- File: `figures/classification/06_precision_recall_curves.png`
- Caption: Precision–recall curves for eligible classifiers on the frozen test set; the selected model achieved Average Precision 0.379.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Results

## Figure 7: Threshold Analysis

- File: `figures/classification/07_threshold_analysis.png`
- Caption: Validation precision, recall and F1 across thresholds for the selected model; 0.39 maximised validation F1.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Results

## Figure 8: Model Evaluation Comparison

- File: `figures/model_comparison/08_model_evaluation_comparison.png`
- Caption: Frozen-test comparison of F1, precision, recall, ROC-AUC and Average Precision for primary candidates.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Results

## Figure 9: Feature Importance

- File: `figures/classification/09_feature_importance.png`
- Caption: Permutation importance on the validation split using Average Precision, with mean and standard deviation over eight repeats.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Results

## Figure 10: Decision Tree Visualisation

- File: `figures/classification/10_decision_tree_visualisation.png`
- Caption: First four levels of the fitted Decision Tree candidate, shown for interpretable structural comparison.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Results

## Figure 11: Probability Calibration

- File: `figures/classification/11_probability_calibration.png`
- Caption: Reliability diagram for Random Forest on the frozen test set; Brier score 0.133.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Results

## Figure 12: Cross Validation Comparison

- File: `figures/model_comparison/12_cross_validation_comparison.png`
- Caption: Mean training-partition cross-validation F1 with one-standard-deviation error bars across four stratified folds.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Results

## Figure 13: Prediction Error Analysis

- File: `figures/classification/13_prediction_error_analysis.png`
- Caption: Aggregate false-positive and false-negative counts by visitor type on the frozen test set.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Results

## Figure 14: Visitor Type Conversion

- File: `figures/eda/14_visitor_type_conversion.png`
- Caption: Observed purchase rates by visitor type in the full dataset; descriptive and not causal.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Data

## Figure 15: Pagevalues Ablation

- File: `figures/model_comparison/15_pagevalues_ablation.png`
- Caption: Test F1 comparison showing the large PageValues effect; the ablation is not eligible for selection.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Results

## Figure 16: System Architecture

- File: `figures/technical_diagrams/16_system_architecture.png`
- Caption: Static-first project architecture from validated UCI data through Python evidence generation to the offline website.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Methods

## Figure 17: Preprocessing Workflow

- File: `figures/technical_diagrams/17_preprocessing_workflow.png`
- Caption: Leakage-controlled preprocessing workflow with row-local features and fold-contained fitted transformations.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Methods

## Figure 18: Training Testing Pipeline

- File: `figures/technical_diagrams/18_training_testing_pipeline.png`
- Caption: Training, validation-threshold and one-time frozen-test evaluation sequence.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Methods

## Figure 19: Cross Validation Workflow

- File: `figures/technical_diagrams/19_cross_validation_workflow.png`
- Caption: Four-fold stratified training-partition cross-validation used for bounded hyperparameter selection.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Methods

## Figure 20: Model Selection Flow

- File: `figures/technical_diagrams/20_model_selection_flow.png`
- Caption: Candidate-model comparison and validation-based selection of Random Forest.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Methods

## Figure 21: Browser Inference Flow

- File: `figures/technical_diagrams/21_browser_inference_flow.png`
- Caption: Offline browser inference path using the same features, category order and exported fitted tree nodes as Python.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Methods

## Figure 22: Confusion Matrix Interpretation

- File: `figures/technical_diagrams/22_confusion_matrix_interpretation.png`
- Caption: Interpretation of true/false positive and negative cells for purchase classification.
- Source: UCI dataset and/or actual model outputs
- Relevant methodology: Frozen split; primary model excludes PageValues
- Suggested section: Methods
