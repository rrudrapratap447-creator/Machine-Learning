Indian Liver Patient Classification (Practice Project)
A beginner machine-learning project using the Indian Liver Patient Dataset (ILPD) to practice data preprocessing, binary classification, model evaluation, and the trade-off between overall accuracy and recall for class 2.

Educational use only. This model is a practice exercise and is not validated for medical use, diagnosis, screening, or treatment decisions.

Project goal
Predict the is_patient label (values 1 and 2) from the other columns in the CSV. The target is treated as a classification label, not as a continuous number.

The dataset has 583 rows and 11 columns. In the uploaded file, is_patient is the target and alkphos has 4 missing values. The class counts are 416 rows labeled 1 and 167 labeled 2.

Workflow
The current logistic-regression workflow uses:

A stratified 80/20 train/test split (random_state=42).
Median imputation for missing alkphos values, fitted as part of the training pipeline.
One-hot encoding for gender.
Standardization for age, sgpt, and sgot.
Box–Cox power transformations for tot_bilirubin, direct_bilirubin, tot_proteins, albumin, ag_ratio, and imputed alkphos.
Logistic regression, with hyperparameters compared using stratified 5-fold cross-validation.
The selected settings when optimizing cross-validation accuracy were C=10 and class_weight=None. Box–Cox requires positive values; check this requirement if applying the workflow to a different dataset.

Results from the current experiment
Cross-validation model search
The table below reports mean scores over the training-set folds. The highest mean accuracy among the tested settings was obtained with unweighted logistic regression at C=10.

C	class_weight	Mean CV accuracy	Balanced accuracy	Macro F1	Class 2 recall
10	None	0.7338	0.6212	0.6287	0.3598
0.01	balanced	0.6695	0.7053	0.6526	0.7892
0.1	balanced	0.6738	0.6991	0.6535	0.7587
The best setting depends on the metric. Unweighted logistic regression gave the highest mean CV accuracy in this search. Balanced class weights gave substantially higher class 2 recall, but lower accuracy. These scores are from cross-validation and should not be mistaken for test-set scores.

Held-out test result for C=10, class_weight=None
Confusion matrix, with rows as actual labels and columns as predicted labels in order [1, 2]:

text

[[70, 13],
 [25,  9]]
Measure	Result
Accuracy	0.6752 (67.52%)
Class 2 precision	0.41
Class 2 recall	0.26
Class 2 F1	0.32
Macro F1	0.55
There were 34 actual class 2 examples in the test set. The model correctly identified 9 of them and missed 25. It predicted class 2 for 22 examples, of which 9 were correct.

Always predicting the majority class (1) would have achieved 83/117 = 70.94% accuracy on this particular test split, while identifying no class 2 examples. Thus, the current model is below that simple baseline on test accuracy, though it identifies some class 2 cases. The selected model's mean CV accuracy was 73.38%, so the difference between CV and test performance should be treated as a generalization warning, not ignored.

Understanding the metrics
Accuracy = correct predictions / all predictions. It gives each row equal weight and can favor the majority class.
Class 2 recall = correctly predicted class 2 rows / all actual class 2 rows. Higher recall means fewer actual class 2 cases are missed.
Class 2 precision = correctly predicted class 2 rows / all rows predicted as class 2. Lower precision means more false class 2 predictions.
F1 combines precision and recall. Macro F1 averages the F1 scores of classes 1 and 2 equally.
Balanced accuracy averages recall across the classes, so it is less dominated by the more common class.
Changing the model for different priorities
Prioritize overall accuracy
Compare settings by cross-validation accuracy; in the current search, C=10, class_weight=None ranked highest.
Compare against a majority-class baseline.
Do not infer that a higher cross-validation score guarantees higher accuracy on unseen data.
Prioritize finding more class 2 cases
class_weight="balanced" gave higher class 2 recall in the reported CV results, with lower accuracy.
Logistic regression's default decision rule uses the most likely class (equivalent to a 0.5 threshold for a two-class probability comparison). Lowering the threshold for class 2 generally predicts class 2 more often, which can increase recall but may reduce precision and accuracy.
Select class weights or a threshold using training-set cross-validation or validation data. Do not tune them against the final test set.
For example, after fitting a binary logistic-regression pipeline, the class 2 probability and a custom threshold can be used like this:

Python

import numpy as np

class2_idx = list(model.classes_).index(2)
prob_class2 = model.predict_proba(X_valid)[:, class2_idx]
threshold = 0.50  # choose using validation data, not the final test set
predictions = np.where(prob_class2 >= threshold, 2, 1)
Running the project
Put Indian Liver Patient Dataset (ILPD).csv where the notebook expects it, or update the CSV path in the notebook.

Install the packages used by the notebook:

Bash

pip install numpy pandas matplotlib seaborn scikit-learn
The OneHotEncoder(sparse_output=...) argument requires scikit-learn 1.2 or newer.

Run the notebook cells in order. Keep preprocessing inside the scikit-learn pipeline so imputers, transformers, and scalers are fitted on training data only.

Limitations and reproducibility notes
The dataset is small, so a single test split can produce a noisy estimate. Report the split and random seed with any result.
The test set has already been inspected during experimentation. Avoid using it to select further model settings; use cross-validation on the training data for comparisons. For a final generalization estimate, use a fresh holdout or an appropriate nested/repeated cross-validation design.
The dataset contains 13 exact duplicate rows. Identical records appearing in both train and test can make evaluation optimistic; consider accounting for duplicates when creating an evaluation split.
Outlier removal, capping, transformations, class weights, and probability thresholds can all change the metrics. Compare alternatives on the same validation strategy and document the trade-offs.
Check the dataset's source and usage terms before redistributing the CSV with this repository.
