import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------
# 0. Create Output Folder
# ---------------------------------------------------------
OUTPUT_DIR = "output_plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set visual style
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------
# 1. Load the Benchmark Dataset using Pandas
# ---------------------------------------------------------
wine = load_wine()
df = pd.DataFrame(data=wine.data, columns=wine.feature_names)
df["target"] = wine.target
df["cultivar"] = df["target"].map(lambda i: wine.target_names[i])

# ---------------------------------------------------------
# 2. Exploratory Pairplots with Seaborn
# ---------------------------------------------------------
selected_features = [
    "alcohol",
    "flavanoids",
    "color_intensity",
    "proline",
    "cultivar",
]
pairplot_fig = sns.pairplot(
    df[selected_features], hue="cultivar", palette="viridis", diag_kind="kde"
)
pairplot_fig.fig.suptitle(
    "Wine Dataset Feature Pairplot (Selected Features)", y=1.02
)
pairplot_fig.savefig(
    os.path.join(OUTPUT_DIR, "1_wine_pairplot.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close(pairplot_fig.fig)

# ---------------------------------------------------------
# 3. Train/Test Split (80/20) & Feature Scaling
# ---------------------------------------------------------
X = df[wine.feature_names]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 4. Train Logistic Regression and Decision Tree Models
# ---------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
}

results = []
predictions = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    predictions[name] = y_pred

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (Macro)": precision_score(y_test, y_pred, average="macro"),
        "Recall (Macro)": recall_score(y_test, y_pred, average="macro"),
        "F1-Score (Macro)": f1_score(y_test, y_pred, average="macro"),
    })

benchmark_df = pd.DataFrame(results)
print("=== Model Benchmark Results ===")
print(benchmark_df.to_string(index=False))

# ---------------------------------------------------------
# 5A. Save Confusion Matrix Heatmaps
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, (name, y_pred) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=wine.target_names,
        yticklabels=wine.target_names,
        ax=ax,
    )
    ax.set_title(f"{name} - Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

plt.tight_layout()
fig.savefig(
    os.path.join(OUTPUT_DIR, "2_confusion_matrices.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

# ---------------------------------------------------------
# 5B. Save Decision Boundary Visualization (2D Projection)
# ---------------------------------------------------------
feat_idx = [
    wine.feature_names.index("flavanoids"),
    wine.feature_names.index("proline"),
]
X_train_2d = X_train_scaled[:, feat_idx]
X_test_2d = X_test_scaled[:, feat_idx]

h = 0.02
x_min, x_max = X_train_2d[:, 0].min() - 0.5, X_train_2d[:, 0].max() + 0.5
y_min, y_max = X_train_2d[:, 1].min() - 0.5, X_train_2d[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, (name, _) in zip(axes, models.items()):
    clf_2d = (
        LogisticRegression(random_state=42)
        if "Logistic" in name
        else DecisionTreeClassifier(max_depth=4, random_state=42)
    )
    clf_2d.fit(X_train_2d, y_train)

    Z = clf_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")
    scatter = ax.scatter(
        X_test_2d[:, 0],
        X_test_2d[:, 1],
        c=y_test,
        cmap="viridis",
        edgecolors="k",
        s=60,
    )
    ax.set_title(f"{name} - Decision Boundary (2D)")
    ax.set_xlabel("Flavanoids (Standardized)")
    ax.set_ylabel("Proline (Standardized)")
    ax.legend(
        handles=scatter.legend_elements()[0],
        labels=list(wine.target_names),
        title="Cultivar",
    )

plt.tight_layout()
fig.savefig(
    os.path.join(OUTPUT_DIR, "3_decision_boundaries.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

print(f"\nAll visualizations saved in '{os.path.abspath(OUTPUT_DIR)}'")