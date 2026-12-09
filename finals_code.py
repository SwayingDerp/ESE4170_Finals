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