# Toxicity-Data-Analysis-and-Modeling


# Toxicity Prediction using Molecular Descriptors

This project implements a machine learning pipeline to classify chemical compounds as **Toxic** or **NonToxic** based on high-dimensional molecular descriptors.

## 1. Data Loading and Basic EDA

The process begins by loading the dataset and performing an initial inspection of the target classes to understand the balance of the data.

```python
import pandas as pd

df = pd.read_csv('data.csv')

# Visual inspection
print(df.shape)
print(df['Class'].value_counts())

```

**Result:**
The dataset contains **171 samples** and **1,204 descriptor columns**. The classes are imbalanced, with 115 samples labeled as `NonToxic` and 56 as `Toxic`.

## 2. Preprocessing

Given the high dimensionality, the data undergoes a two-step cleaning process before modeling:

* **Target Encoding:** The `Class` column is converted into numeric values ($0$ for NonToxic, $1$ for Toxic) using `LabelEncoder`.
* **Constant Feature Removal:** A `VarianceThreshold` is applied to remove features that have the same value for every sample (zero variance).
* **Redundancy Filter:** To prevent multicollinearity, the code calculates a correlation matrix and removes one of every pair of features with a correlation coefficient $> 0.9$.

```python
from sklearn.feature_selection import VarianceThreshold

# Remove constant features
selector = VarianceThreshold(0)
X_reduced = selector.fit_transform(X)

# Remove highly correlated features
corr_matrix = X_reduced_df.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [column for column in upper.columns if any(upper[column] > 0.9)]
X_filtered = X_reduced_df.drop(to_drop, axis=1)

```

## 3. Feature Selection

To handle the "p >> n" problem (more features than samples), the pipeline uses an embedded selection method. A `RandomForestClassifier` is trained on the filtered features to calculate **Gini Importance**.

The top **20 features** are selected for the final model. This significantly reduces the risk of overfitting and focuses the model on the most physically relevant molecular descriptors.

## 4. Model Architecture

The final classifier is a **Random Forest Classifier** with the following configuration:

* `n_estimators=100`: To provide a robust ensemble.
* `random_state=42`: To ensure reproducible results.
* The model is trained only on the subset of 20 features identified in the previous step.

## 5. Cross-Validation

To provide a reliable estimate of performance on this small dataset, we use **Stratified 5-Fold Cross-Validation**. This ensures that each fold maintains the original ratio of Toxic to NonToxic samples.

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(rf_model, X_final, y, cv=skf)

print(f"Mean CV Accuracy: {cv_scores.mean():.4f}")

```

**Result:** The model achieves a mean cross-validation accuracy of approximately **66%**.

## 6. Evaluation and Visualizations

The pipeline generates several visualizations to interpret the model's performance and decision-making:

* **Confusion Matrix:** Generated via `cross_val_predict`, this shows the exact number of True Positives, True Negatives, False Positives (over-prediction of toxicity), and False Negatives (missed toxic compounds).
* **Correlation Heatmap:** Visualizes the relationship between the top 15 selected features to ensure they are providing independent information.
* **Feature Importance Bar Chart:** Ranks the molecular descriptors (e.g., `MATS3v`, `nHBint10`) by their predictive power.
* **Distribution Boxplots:** Compares how the values of the most important descriptors differ between Toxic and NonToxic chemicals.

## 7. Inspecting Selected Features

The selected features are extracted to allow researchers to map the abstract descriptors back to chemical properties (like hydrogen bonding or topological surface area).

```python
# Identify the most significant descriptors
importances = rf_selector.feature_importances_
indices = np.argsort(importances)[::-1]
top_features = X_no_corr.columns[indices[:20]]

print("Top Predictors:", top_features.tolist())

```

This ensures the model remains a "gray-box" rather than a "black-box," allowing for chemical validation of the results.
