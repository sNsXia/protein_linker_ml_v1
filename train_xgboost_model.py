import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# =====================================================================
# CONFIGURATION
# =====================================================================
DATA_MATRIX_FILE = "data/06.04.2026/ml_training_matrix_2026-06-04_04-42-11.csv"
MODEL_SAVE_PATH = "xgboost_linker_model.pkl"

print("=" * 60)
print("PHASE 2.1: XGBOOST LINKER CLASSIFIER (GRADIENT BOOSTING)")
print("=" * 60 + "\n")

# =====================================================================
# 1. LOAD AND PREPARE DATA
# =====================================================================
print(f"Loading data from: {DATA_MATRIX_FILE}...")
df = pd.read_csv(DATA_MATRIX_FILE)

y = df['Label']
X = df.drop(columns=['Sequence', 'Label'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

print(f"Total sequences: {len(df)}")
print(f"Training on {len(X_train)} sequences...")
print(f"Testing on {len(X_test)} unseen sequences...\n")

# =====================================================================
# 2. TRAIN THE AI (XGBOOST)
# =====================================================================
print("Initializing XGBoost Engine...")
# We use a slower learning rate with more trees to carefully find complex patterns
xgb_model = XGBClassifier(
    n_estimators=300,        # Number of sequential trees
    learning_rate=0.05,      # How aggressively it corrects past mistakes
    max_depth=6,             # Maximum depth of biological rules per tree
    random_state=42,
    n_jobs=-1,               # Use all CPU cores
    eval_metric='logloss'    # Standard metric for binary classification
)

print("Training the model... (Optimizing gradient descent)")
xgb_model.fit(X_train, y_train)

joblib.dump(xgb_model, MODEL_SAVE_PATH)
print(f"Model saved to: {MODEL_SAVE_PATH}\n")

# =====================================================================
# 3. TEST THE AI
# =====================================================================
print("Predicting the hidden 20% test set...")
y_pred = xgb_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("=" * 40)
print(f"FINAL EXAM ACCURACY: {accuracy * 100:.2f}%")
print("=" * 40)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["AHA-1 (Tether)", "Gasdermin (Latch)"]))

# =====================================================================
# 4. DISCOVERY: FEATURE IMPORTANCE
# =====================================================================
print("\nCalculating Feature Importance...")
# XGBoost calculates importance slightly differently than Random Forest
importances = xgb_model.feature_importances_
feature_names = X.columns

feature_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_df = feature_df.sort_values(by='Importance', ascending=False)

print("\nTop 15 Most Important Biological Rules (XGBoost):")
print(feature_df.head(15).to_string(index=False))

# Plot the Top 20 Features
plt.figure(figsize=(12, 8))
sns.barplot(x='Importance', y='Feature', data=feature_df.head(20), palette='magma', hue='Feature', legend=False)
plt.title('Top 20 Features (XGBoost) - Autoinhibitory Latch vs. Flexible Tether', fontsize=14)
plt.xlabel('Relative Importance (Gain)', fontsize=12)
plt.ylabel('Biological / ESM Feature', fontsize=12)
plt.tight_layout()

plot_path = "xgboost_feature_importance.png"
plt.savefig(plot_path)
print(f"\nXGBoost Feature Importance Graph saved as: {plot_path}")
plt.show()