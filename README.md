# Supervised Machine Learning Benchmarks: Classification & Regression

A Python implementation benchmarking classical supervised learning algorithms across two canonical datasets:
1. **Multi-Class Classification (`Wine` Dataset):** Comparing Logistic Regression and Decision Tree classifiers with feature scaling, confusion matrices, and 2D decision boundary visualizations.
2. **Regularized Regression (`California Housing` Dataset):** Predicting median house values with engineered interaction features, missing-value imputation, multicollinearity diagnostics (VIF), and hyperparameter-tuned OLS, Ridge ($L_2$), and Lasso ($L_1$) models.

---

## Project Structure

```text
├── wine_classification.py        # Multi-class classification pipeline & visualizations
├── housing_regression.py         # Feature engineering, VIF check & regularized regression
├── output_plots/                 # Auto-generated plots for Wine classification
│   ├── 1_wine_pairplot.png
│   ├── 2_confusion_matrices.png
│   └── 3_decision_boundaries.png
├── california_housing_plots/     # Auto-generated plots for California Housing regression
│   ├── 1_correlation_heatmap.png
│   ├── 2_predicted_vs_actual.png
│   ├── 3_residual_distributions.png
│   └── 4_coefficient_comparison.png
└── README.md

```markdown
# Supervised Machine Learning Benchmarks: Classification & Regression

A Python implementation benchmarking classical supervised learning algorithms across two canonical datasets:
1. **Multi-Class Classification (`Wine` Dataset):** Comparing Logistic Regression and Decision Tree classifiers with feature scaling, confusion matrices, and 2D decision boundary visualizations.
2. **Regularized Regression (`California Housing` Dataset):** Predicting median house values with engineered interaction features, missing-value imputation, multicollinearity diagnostics (VIF), and hyperparameter-tuned OLS, Ridge ($L_2$), and Lasso ($L_1$) models.

---

## Project Structure

```text
├── wine_classification.py        # Multi-class classification pipeline & visualizations
├── housing_regression.py         # Feature engineering, VIF check & regularized regression
├── output_plots/                 # Auto-generated plots for Wine classification
│   ├── 1_wine_pairplot.png
│   ├── 2_confusion_matrices.png
│   └── 3_decision_boundaries.png
├── california_housing_plots/     # Auto-generated plots for California Housing regression
│   ├── 1_correlation_heatmap.png
│   ├── 2_predicted_vs_actual.png
│   ├── 3_residual_distributions.png
│   └── 4_coefficient_comparison.png
└── README.md

```

---

## Prerequisites & Installation

Ensure you have **Python 3.8+** installed, then install the required dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn statsmodels

```

---

## 1. Classification Pipeline (`Wine` Dataset)

### Overview

Demonstrates how feature scaling impacts linear versus tree-based classifiers on chemical attributes spanning vastly different scales (e.g., `proline` vs. `nonflavanoid_phenols`).

### Methodology

* **Data Split:** Stratified 80/20 train-test split (`random_state=42`) to preserve cultivar class proportions.
* **Preprocessing:** `StandardScaler()` fit strictly on training data to prevent data leakage.
* **Models Benchmarked:**
* `LogisticRegression(max_iter=1000)`
* `DecisionTreeClassifier(max_depth=4)`


* **Evaluation Metrics:** Accuracy, Macro Precision, Macro Recall, and Macro F1-Score.

### Expected Results

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| --- | --- | --- | --- | --- |
| **Logistic Regression** | 97.22% | 0.9744 | 0.9762 | 0.9743 |
| **Decision Tree** | 94.44% | 0.9524 | 0.9425 | 0.9450 |

---

## 2. Regression Pipeline (`California Housing` Dataset)

### Overview

Predicts median house values (`MedHouseVal`, in units of $100,000) while addressing missing data, categorical encoding, and severe multicollinearity introduced by engineered interaction terms.

### Methodology

* **Feature Engineering:**
* `RoomsPerHousehold` = $\text{AveRooms} \times \text{AveOccup}$
* `BedroomsPerRoom` = $\frac{\text{AveBedrms}}{\text{AveRooms}}$
* `IncomePerOccupant` = $\frac{\text{MedInc}}{\text{AveOccup}}$
* `Income_x_Rooms` = $\text{MedInc} \times \text{AveRooms}$
* `Region_Category`: Binned latitude bands (`Southern_CA`, `Central_CA`, `Northern_CA`) encoded via `OneHotEncoder(drop="first")`.


* **Multicollinearity Diagnostics:** Computes Variance Inflation Factor (VIF) across continuous predictors prior to modeling.
* **Leak-Free Preprocessing (`ColumnTransformer`):**
* **Numerical Pipeline:** `SimpleImputer(strategy="median")` $\rightarrow$ `StandardScaler()`
* **Categorical Pipeline:** `SimpleImputer(strategy="most_frequent")` $\rightarrow$ `OneHotEncoder(drop="first")`


* **Hyperparameter Tuning:** 5-fold `GridSearchCV` across 50 logarithmically spaced $\alpha \in [10^{-4}, 10^{3}]$ values optimizing negative RMSE.
* **Evaluation Metrics:** Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), and $R^2$ Score.

---

## Usage

Run either script directly from the terminal. Output folders (`output_plots/` and `california_housing_plots/`) are created automatically with 300 DPI PNG figures:

```bash
python wine_classification.py
python housing_regression.py

```

---

## Key Technical Takeaways

* **Data Leakage Prevention:** All imputers, scalers, and encoders are encapsulated within scikit-learn `Pipeline` and `ColumnTransformer` objects so statistics are learned strictly inside training folds.
* **Scaling Sensitivity:** Gradient-based `LogisticRegression`, `Ridge`, and `Lasso` require standardized features for unbiased regularization penalties, whereas `DecisionTreeClassifier` splits orthogonally on single-feature thresholds.
* **Regularization Trade-offs:** Under high multicollinearity, $L_2$ regularization (**Ridge**) stabilizes coefficient variance across correlated terms, while $L_1$ regularization (**Lasso**) drives redundant interaction weights to zero for embedded feature selection.

```

```
