from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
#1)Loading the data from the CSV file
base_dir = Path(__file__).parent
csv_path = base_dir / "winequality-red-2.csv"
df = pd.read_csv(csv_path, sep=";", quoting=3)
df.columns = df.columns.str.replace('"', "", regex=False).str.strip()
X = df.drop("quality", axis=1)
y = df["quality"]
fig_dir = base_dir / "figures"
fig_dir.mkdir(exist_ok=True)
#2)Exploratory Data Analysis 
print(f"Dataset shape: {df.shape}")
print(f"Missing values: {df.isnull().sum().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")
print("\nClass distribution:\n", y.value_counts().sort_index())
print("\nSummary statistics:\n", df.describe().round(3))
#Class distribution plot
fig, ax = plt.subplots(figsize=(6, 4))
counts = y.value_counts().sort_index()
ax.bar(counts.index.astype(str), counts.values, color="#722F37")
for idx, val in enumerate(counts.values):
    ax.text(idx, val + 12, str(val), ha="center", fontsize=9)
ax.set_title("Red Wine Quality Class Distribution")
ax.set_xlabel("Quality Score")
ax.set_ylabel("Number of Samples")
ax.set_ylim(0, counts.max() * 1.12)
plt.tight_layout()
plt.savefig(fig_dir / "class_distribution.png", dpi=300)
plt.close(fig)
#heat map
fig, ax = plt.subplots(figsize=(9, 7))
corr = df.corr()
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(corr.columns, fontsize=8)
for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig(fig_dir / "correlation_heatmap.png", dpi=300)
plt.close(fig)
#3)Data training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# 5-fold Stratified Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "Logistic Regression": (
        Pipeline([
            ("scaler", StandardScaler()), 
            ("clf", LogisticRegression(
                solver="lbfgs",                 
                max_iter=1000,
                random_state=42,
            )),
        ]),
        {
            "clf__C": [0.01, 0.1, 1, 10, 100],   
            "clf__class_weight": [None, "balanced"],
        },
    ),
    "KNN": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(
                metric="minkowski",
            )),
        ]),
        {
            "clf__n_neighbors": [3, 5, 7, 11, 15, 21],
            "clf__weights": ["uniform", "distance"],  
            "clf__p": [1, 2],                         
        },
    ),
    "Random Forest": (
        RandomForestClassifier(
            criterion="gini",
            max_features="sqrt",
            bootstrap=True,   
            random_state=42,
        ),
        {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5],
            "class_weight": [None, "balanced"],
        },
    ),
}
#4
results = []
best_estimators = {}
predictions = {}

for name, (estimator, param_grid) in models.items():
    grid = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    best_estimators[name] = best_model
    predictions[name] = y_pred

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    results.append({
        "Model": name,
        "Best Params": grid.best_params_,
        "CV Macro F1": round(grid.best_score_, 4),
        "Test Accuracy": round(acc, 4),
        "Test Macro F1": round(f1_macro, 4),
        "Test Weighted F1": round(f1_weighted, 4),
    })

    print(f"\n{name}")
    print("Best Params:", grid.best_params_)
    print(classification_report(y_test, y_pred, zero_division=0))

results_df = pd.DataFrame(results)
print("\nSummary Comparison")
print(results_df.to_string(index=False))
# Plot 3: Side-by-Side Confusion Matrices
labels = sorted(y.unique())
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, y_pred) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name)
plt.tight_layout()
plt.savefig(fig_dir / "confusion_matrices.png", dpi=300)
plt.close(fig)

# Plot 4: Random Forest Feature Importances (Gini Importance)
rf_model = best_estimators["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.5))
importances.plot(kind="barh", ax=ax, color="#2E5A88")
ax.set_title("Random Forest Feature Importances (Gini Impurity Decrease)")
ax.set_xlabel("Mean Decrease in Impurity")
plt.tight_layout()
plt.savefig(fig_dir / "rf_feature_importances.png", dpi=300)
plt.close(fig)

print(f"\nSaved all 4 figures to: {fig_dir.resolve()}")