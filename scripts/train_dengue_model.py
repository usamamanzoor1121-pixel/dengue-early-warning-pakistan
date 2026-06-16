"""
Script 5: Train dengue outbreak classifier
Compares province-only baseline vs province+climate model
Target: binary outbreak (dengue_total > 0) in a given province-week
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

OUTPUT_DIR = "figures"
MODEL_DIR = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv("data/processed/merged_features.csv")
df["week_start"] = pd.to_datetime(df["week_start"])

# Target
df["outbreak"] = (df["dengue_total"] > 0).astype(int)
print(f"Outbreak rate: {df['outbreak'].mean():.3f}")

# Cyclical month encoding
df["month_sin"] = np.sin(2*np.pi*df["month"]/12)
df["month_cos"] = np.cos(2*np.pi*df["month"]/12)

# One-hot province
province_dummies = pd.get_dummies(df["province"], prefix="prov", drop_first=True)

CLIMATE_COLS = ["temp_lag1_2","humidity_lag1_2","precip_lag1_2",
                "temp_lag2_4","humidity_lag2_4","precip_lag2_4"]

X_province_only = province_dummies.copy()
X_province_climate = pd.concat([province_dummies, df[["month_sin","month_cos"]+CLIMATE_COLS]], axis=1)
y = df["outbreak"]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── Compare models ──────────────────────────────────────────────────────────────

print("\n" + "="*55)
print("MODEL COMPARISON (5-fold CV, stratified)")
print("="*55)

majority_baseline = max(y.mean(), 1-y.mean())
print(f"Majority class baseline accuracy: {majority_baseline:.3f}")

for name, X in [("Province only", X_province_only),
                 ("Province + Climate", X_province_climate)]:
    model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                           eval_metric="logloss", random_state=42)
    acc_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    f1_scores = cross_val_score(model, X, y, cv=cv, scoring="f1")
    auc_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    print(f"\n{name} (n_features={X.shape[1]}):")
    print(f"  Accuracy: {acc_scores.mean():.3f} +/- {acc_scores.std():.3f}")
    print(f"  F1:       {f1_scores.mean():.3f} +/- {f1_scores.std():.3f}")
    print(f"  ROC-AUC:  {auc_scores.mean():.3f} +/- {auc_scores.std():.3f}")

# ── Fit final model on full data for interpretation ──────────────────────────────

final_model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                             eval_metric="logloss", random_state=42)
final_model.fit(X_province_climate, y)

# Feature importance
feat_imp = pd.DataFrame({
    "feature": X_province_climate.columns,
    "importance": final_model.feature_importances_
}).sort_values("importance", ascending=False)

print("\n" + "="*55)
print("FEATURE IMPORTANCE (full model)")
print("="*55)
print(feat_imp.to_string(index=False))

# SHAP
explainer = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_province_climate)

plt.figure(figsize=(9,7))
shap.summary_plot(shap_values, X_province_climate, show=False, max_display=15)
plt.title("SHAP Summary - Dengue Outbreak Risk Model")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/dengue_shap.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {OUTPUT_DIR}/dengue_shap.png")

# Save model and feature columns
import joblib
joblib.dump(final_model, f"{MODEL_DIR}/dengue_model.pkl")
joblib.dump(list(X_province_climate.columns), f"{MODEL_DIR}/feature_columns.pkl")
print(f"Saved model to {MODEL_DIR}/dengue_model.pkl")
