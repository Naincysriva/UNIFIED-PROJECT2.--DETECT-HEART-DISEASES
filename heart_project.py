# heart_project.py
# VS Code ke liye full project

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)

# ================== STEP 1: Load dataset ==================
DATA_PATH = "dataset.csv"  # same folder me ho
df = pd.read_csv(DATA_PATH)
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print("Target balance:\n", df['target'].value_counts())

# ================== STEP 2: Feature sets ==================
target_col = 'target'
numeric_cols = ['age', 'resting bp s', 'cholesterol', 'max heart rate', 'oldpeak']
binary_cols = ['sex', 'fasting blood sugar', 'exercise angina']
nominal_cols = ['chest pain type', 'resting ecg', 'ST slope']
feature_cols = numeric_cols + binary_cols + nominal_cols

X = df[feature_cols]
y = df[target_col].astype(int)

# ================== STEP 3: Split ==================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ================== STEP 4: Preprocessing ==================
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

binary_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent'))
])

nominal_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_cols),
    ('bin', binary_transformer, binary_cols),
    ('nom', nominal_transformer, nominal_cols)
])

# ================== STEP 5: Models ==================
pipelines = {
    'LogisticRegression': Pipeline([
        ('pre', preprocessor),
        ('clf', LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42))
    ]),
    'RandomForest': Pipeline([
        ('pre', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=42, n_jobs=-1))
    ])
}

# ================== STEP 6: Cross-validation ==================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ['accuracy','precision','recall','f1','roc_auc']

cv_results = {}
for name, pipe in pipelines.items():
    res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    summary = {m: np.mean(res[f'test_{m}']) for m in scoring}
    cv_results[name] = summary
    print(f"\n{name} CV Results:", summary)

# ================== STEP 7: Best model ==================
best_model_name = max(cv_results, key=lambda m: cv_results[m]['roc_auc'])
print("\nBest model by ROC-AUC:", best_model_name)

best_pipe = pipelines[best_model_name]
best_pipe.fit(X_train, y_train)

# ================== STEP 8: Evaluation ==================
y_pred = best_pipe.predict(X_test)
y_proba = best_pipe.predict_proba(X_test)[:,1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print("\n--- Test Results ---")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"F1: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("plots/confusion_matrix.png")
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.plot(fpr, tpr, label=f"{best_model_name} (AUC={roc_auc:.2f})")
plt.plot([0,1],[0,1],'--',color='gray')
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Curve")
plt.legend()
plt.savefig("plots/roc_curve.png")
plt.show()

# ================== STEP 9: Save model ==================
os.makedirs("models", exist_ok=True)
joblib.dump(best_pipe, "models/best_heart_model.joblib")
print("Model saved to models/best_heart_model.joblib")
