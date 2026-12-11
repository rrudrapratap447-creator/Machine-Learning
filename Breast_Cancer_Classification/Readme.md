# Breast Cancer Classification Using PCA and Machine Learning

## Project Overview

This project focuses on predicting whether a breast tumour is **Benign (B)** or **Malignant (M)** using the Breast Cancer Wisconsin (Diagnostic) dataset.

The project uses Principal Component Analysis (PCA) for dimensionality reduction and compares the performance of three machine learning classification algorithms:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree Classifier

The primary objective is to reduce the dimensionality of the dataset while retaining important information and evaluating how different classification algorithms perform on the reduced dataset.

## Dataset

**Dataset:** Breast Cancer Wisconsin (Diagnostic) Dataset

The dataset contains 569 observations and 30 numerical features describing characteristics of cell nuclei obtained from digitized images of breast mass samples.

### Target Variable

The target variable is `diagnosis`, which has two classes:

| Class | Description | Encoded Value |
|---|---|---|
| B | Benign (Non-cancerous) | 0 |
| M | Malignant (Cancerous) | 1 |

### Features

The dataset contains 10 fundamental measurements, each represented through three statistical forms:

| Feature Type | Description |
|---|---|
| Mean | Average value of the measurement |
| SE | Standard error of the measurement |
| Worst | Mean of the three largest measurements |

The 10 fundamental measurements are:

1. Radius
2. Texture
3. Perimeter
4. Area
5. Smoothness
6. Compactness
7. Concavity
8. Concave Points
9. Symmetry
10. Fractal Dimension

This results in 30 numerical input features.

## Technologies and Libraries

The project is implemented using Python and the following libraries:

- **Pandas:** Data loading and manipulation.
- **NumPy:** Numerical computations.
- **Matplotlib:** Data visualization.
- **Seaborn:** Statistical visualization.
- **Scikit-learn:** Data preprocessing, PCA, model training and evaluation.
- **Plotly:** Interactive 3D visualization.

## Project Workflow

### 1. Data Loading and Exploration

Loaded the dataset using Pandas and explored sample observations to understand its structure.

### 2. Data Cleaning

Removed unnecessary columns:

- `id`: Unique identifier of each observation.
- `Unnamed: 32`: Empty column.

### 3. Train-Test Split

Split the dataset into training and testing sets:

- Training data: 80%
- Testing data: 20%

Used `random_state=42` to ensure reproducibility.

### 4. Feature Scaling

Applied StandardScaler to standardize the numerical features.

Standardization transforms features using:

\[
Z = \frac{X-\mu}{\sigma}
\]

This ensures that features with different numerical scales do not disproportionately influence PCA and distance-based algorithms.

### 5. Label Encoding

Converted the categorical target variable into numerical values:

- Benign (B) → 0
- Malignant (M) → 1

### 6. Principal Component Analysis (PCA)

Applied PCA to reduce the original 30-dimensional feature space to 10 principal components.

PCA transforms the original correlated features into new uncorrelated components while maximizing the retained variance.

The cumulative explained variance was calculated using:

```python
np.cumsum(pca.explained_variance_ratio_)
```

This helps understand how much of the original dataset's variance is retained by the selected principal components.

### 7. Model Training

Trained and evaluated three classification algorithms:

| Algorithm | Configuration |
|---|---|
| Logistic Regression | Default parameters |
| K-Nearest Neighbors | n_neighbors = 5 |
| Decision Tree | Default parameters |

All three models were trained using the PCA-transformed training data.

### 8. Model Evaluation

Used the following evaluation metrics:

- **Accuracy Score:** Measures the overall proportion of correct predictions.
- **Confusion Matrix:** Shows correct and incorrect classifications.
- **Classification Report:** Provides precision, recall and F1-score.
- **ROC-AUC Score:** Measures the model's ability to distinguish between the two classes.

### 9. 3D PCA Visualization

Applied PCA again to reduce the already reduced feature space to three dimensions.

Used Plotly Express to create an interactive 3D scatter plot of the training observations.

The visualization helps explore how benign and malignant samples are distributed in the reduced feature space.

## Machine Learning Concepts Implemented

This project provides practical implementation of:

- Supervised Learning
- Binary Classification
- Feature Scaling and Standardization
- Label Encoding
- Dimensionality Reduction
- Principal Component Analysis
- Eigenvalues and Eigenvectors (underlying PCA mathematics)
- Logistic Regression
- K-Nearest Neighbors
- Decision Trees
- Model Evaluation
- 3D Data Visualization

## Project Structure

```text
Breast-Cancer-Classification/
│
├── data.csv
├── breast_cancer_classification.ipynb
└── README.md
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/your-username/your-repository-name.git
```

2. Navigate to the project directory:

```bash
cd your-repository-name
```

3. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn plotly
```

4. Place `data.csv` in the appropriate location.

5. Open the Jupyter Notebook or upload it to Google Colab and execute the cells.

## Learning Outcomes

Through this project, I explored how PCA can be used to reduce the dimensionality of a dataset and how different machine learning algorithms perform on transformed data.

I also gained practical experience in:

- Understanding and preprocessing real-world datasets.
- Analyzing relationships between features and target variables.
- Applying mathematical concepts behind PCA.
- Comparing different classification algorithms.
- Evaluating models using multiple performance metrics.
- Visualizing high-dimensional data using PCA.

## Future Improvements

- Compare model performance with and without PCA.
- Experiment with different numbers of principal components.
- Visualize explained variance and cumulative explained variance.
- Perform hyperparameter tuning.
- Add cross-validation for more reliable model evaluation.
- Analyze feature importance and model interpretability.

---

**Disclaimer:** This project is developed for educational and machine learning practice purposes. It is not intended for clinical diagnosis or medical decision-making.
