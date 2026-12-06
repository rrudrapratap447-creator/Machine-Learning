# Disease Prediction from Symptoms (Random Forest)

An educational machine learning project that predicts a disease (`prognosis`) from 132 binary symptom features using a Random Forest classifier.

> **Disclaimer:** This project is for learning purposes only. It is not a medical tool and must not be used for diagnosis or treatment decisions.

## Dataset

- `Training.csv`: 4,920 rows, 132 symptom columns (0/1), and the `prognosis` target with 41 diseases.
- `Testing.csv`: 42 rows with the same columns.
- Source: <add dataset name and link, for example the Kaggle page>
- License: <add license>

## Preprocessing

1. Dropped the empty `Unnamed: 133` column. It was entirely NaN.
2. Dropped 4,616 duplicate rows, which left 304 unique rows. Without this, identical rows could appear in both training and validation folds and inflate scores.
3. No encoding or scaling was needed. The features are already binary, and Random Forest accepts string labels and does not depend on feature scale.

## Model

- `RandomForestClassifier(n_estimators=100, random_state=42)`
- Trained on the 304 deduplicated rows.

## Evaluation

| Check | Result |
|---|---|
| 5-fold stratified cross-validation (training) | accuracy 1.0 in every fold |
| Test set (`Testing.csv`, 42 rows) | accuracy 1.0 |
| Sanity check with shuffled labels | about 0.023 (chance level for 41 classes is about 0.024) |

The shuffled-label check confirms the model learns real patterns and that the pipeline doesn't leak information.

## Limitations

- The dataset is very clean and likely synthetic. Real patient data is noisy, and symptoms overlap across diseases. Results here will probably not carry over.
- The test set has only 42 rows, so it gives limited evidence.
- Perfect scores show that this dataset is easy to separate. They are not proof of clinical usefulness.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook <your_notebook_name>.ipynb
```

Update the file paths in the notebook if you are not using Google Colab.

## Requirements

- Python 3.x
- pandas
- numpy
- scikit-learn

## Possible improvements

- Plot feature importances and check whether they make sense.
- Stress test with missing symptoms.
- Save the model with `joblib` and add a prediction function that takes symptom names.
- Build a small Streamlit or Gradio app.

## Author

Rudra Pratap Singh, B.Tech student in Robotics and AI, SMVDU
