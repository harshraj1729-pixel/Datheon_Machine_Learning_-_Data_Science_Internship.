import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_california_housing
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ---------------------------------------------------------
# 0. Setup Output Directory & Visual Style
# ---------------------------------------------------------
OUTPUT_DIR = "california_housing_plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------
# 1. Load California Housing Dataset & Engineer Features
# ---------------------------------------------------------
housing = fetch_california_housing(as_frame=True)
df = housing.frame.copy()

# Engineer domain-specific ratio & interaction features
df["RoomsPerHousehold"] = df["AveRooms"] / df["AveOccup"]
df["BedroomsPerRoom"] = df["AveBedrms"] / df["AveRooms"]
df["IncomePerOccupant"] = df["MedInc"] / df["AveOccup"]
df["Income_x_Rooms"] = df["MedInc"] * df["AveRooms"]

# Create categorical attribute (Regional Latitude bands)
df["Region_Category"] = pd.cut(
    df["Latitude"],
    bins=[32.0, 34.5, 37.5, 42.5],
    labels=["Southern_CA", "Central_CA", "Northern_CA"],
)

# Introduce synthetic missing values (~2%) to demonstrate imputation
rng = np.random.default_rng(42)
missing_mask_num = rng.random(df.shape[0]) < 0.02
missing_mask_cat = rng.random(df.shape[0]) < 0.01
df.loc[missing_mask_num, "AveBedrms"] = np.nan
df.loc[missing_mask_cat, "Region_Category"] = np.nan

print(f"Dataset Shape: {df.shape}")
print(f"Missing Values Before Imputation:\n{df.isnull().sum()[df.isnull().sum() > 0]}\n")

# ---------------------------------------------------------
# 2. Exploratory Correlation Heatmap & Multicollinearity (VIF)
# ---------------------------------------------------------
numeric_cols = (
    df.select_dtypes(include=[np.number])
    .drop(columns=["MedHouseVal"])
    .columns.tolist()
)
categorical_cols = ["Region_Category"]

# Plot and save Correlation Heatmap
plt.figure(figsize=(12, 9))
corr_matrix = df[numeric_cols + ["MedHouseVal"]].corr()
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5,
)
plt.title("California Housing Feature & Target Correlation Heatmap")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "1_correlation_heatmap.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close()

# Compute Variance Inflation Factor (VIF) to check multicollinearity
vif_data = df[numeric_cols].dropna()
vif_scaled = StandardScaler().fit_transform(vif_data)
vif_df = pd.DataFrame({
    "Feature": numeric_cols,
    "VIF": [
        variance_inflation_factor(vif_scaled, i)
        for i in range(vif_scaled.shape[1])
    ],
}).sort_values(by="VIF", ascending=False)

print("=== Variance Inflation Factor (VIF) Analysis ===")
print(vif_df.to_string(index=False))
print()

# ---------------------------------------------------------
# 3. Train/Test Split & Preprocessing Pipeline
# ---------------------------------------------------------
X = df.drop(columns=["MedHouseVal"])
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Numerical pipeline: Median imputation -> Standard scaling
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Categorical pipeline: Most-frequent imputation -> One-Hot Encoding
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, categorical_cols),
])

# ---------------------------------------------------------
# 4. Fit OLS, Ridge (L2), and Lasso (L1) via GridSearchCV
# ---------------------------------------------------------
alpha_grid = {"regressor__alpha": np.logspace(-4, 3, 50)}

models = {
    "OLS (Linear Regression)": Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ]),
    "Ridge (L2)": GridSearchCV(
        Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", Ridge(random_state=42)),
        ]),
        param_grid=alpha_grid,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    ),
    "Lasso (L1)": GridSearchCV(
        Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", Lasso(max_iter=10000, random_state=42)),
        ]),
        param_grid=alpha_grid,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    ),
}

results = []
predictions = {}
residuals = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    predictions[name] = y_pred
    residuals[name] = y_test - y_pred

    best_alpha = (
        f"{model.best_params_['regressor__alpha']:.5f}"
        if hasattr(model, "best_params_")
        else "N/A"
    )

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "Best Alpha": best_alpha,
        "RMSE": rmse,
        "MAE": mae,
        "R2 Score": r2,
    })

benchmark_df = pd.DataFrame(results)
print("=== Regression Model Benchmark Results ===")
print(benchmark_df.to_string(index=False))

# Compare learned coefficients across OLS, Ridge, and Lasso
ols_pipe = models["OLS (Linear Regression)"]
ridge_pipe = models["Ridge (L2)"].best_estimator_
lasso_pipe = models["Lasso (L1)"].best_estimator_

feature_names = ols_pipe.named_steps["preprocessor"].get_feature_names_out()
coef_comparison = pd.DataFrame({
    "Feature": feature_names,
    "OLS_Coef": ols_pipe.named_steps["regressor"].coef_,
    "Ridge_Coef": ridge_pipe.named_steps["regressor"].coef_,
    "Lasso_Coef": lasso_pipe.named_steps["regressor"].coef_,
})

print("\n=== Coefficient Comparison (OLS vs Ridge vs Lasso) ===")
print(coef_comparison.to_string(index=False))

# ---------------------------------------------------------
# 5A. Plot & Save Predicted vs Actual Values
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

for ax, (name, y_pred) in zip(axes, predictions.items()):
    ax.scatter(y_test, y_pred, alpha=0.3, s=15, color="teal")
    ax.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        "r--",
        lw=2,
        label="Perfect Prediction",
    )
    ax.set_title(f"{name}\nPredicted vs. Actual")
    ax.set_xlabel("Actual Median House Value ($100k)")
    ax.set_ylabel("Predicted Median House Value ($100k)")
    ax.legend()

plt.tight_layout()
fig.savefig(
    os.path.join(OUTPUT_DIR, "2_predicted_vs_actual.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

# ---------------------------------------------------------
# 5B. Plot & Save Residual Distribution Curves
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

for ax, (name, res) in zip(axes, residuals.items()):
    sns.histplot(res, bins=40, kde=True, ax=ax, color="slateblue")
    ax.axvline(0, color="red", linestyle="--", lw=1.5, label="Zero Error")
    ax.set_title(f"{name}\nResidual Distribution")
    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.set_ylabel("Density / Count")
    ax.legend()

plt.tight_layout()
fig.savefig(
    os.path.join(OUTPUT_DIR, "3_residual_distributions.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

# ---------------------------------------------------------
# 5C. Plot & Save Regularization Coefficient Shrinkage Comparison
# ---------------------------------------------------------
coef_melted = coef_comparison.melt(
    id_vars="Feature", var_name="Model", value_name="Coefficient"
)
plt.figure(figsize=(14, 6))
sns.barplot(data=coef_melted, x="Feature", y="Coefficient", hue="Model")
plt.xticks(rotation=45, ha="right")
plt.axhline(0, color="black", linewidth=0.8)
plt.title("Coefficient Shrinkage & Sparsity: OLS vs. Ridge vs. Lasso")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "4_coefficient_comparison.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close()

print(f"\nAll 4 plots saved successfully in '{os.path.abspath(OUTPUT_DIR)}'")