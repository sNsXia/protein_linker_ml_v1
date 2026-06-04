import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# =====================================================================
# CONFIGURATION
# =====================================================================
# IMPORTANT: Update this to match the exact name of the CSV you just generated
DATA_MATRIX_FILE = "data/06.04.2026/ml_training_matrix_2026-06-04_04-42-11.csv" 
MODEL_SAVE_PATH = "random_forest_linker_model_v1.pkl"
randon_state = 0
print("=" * 60)
print("PHASE 2: RANDOM FOREST LINKER CLASSIFIER")
print("=" * 60 + "\n")

# =====================================================================
# 1. LOAD AND PREPARE DATA
# =====================================================================
print(f"Loading data from: {DATA_MATRIX_FILE}...")
df = pd.read_csv(DATA_MATRIX_FILE)
print(f"Random State : {randon_state}")
# Separate the 'answer key' (y) from the math/features (X)
y = df['Label']

# Drop the 'Sequence' (since it's a string, not math) and the 'Label' column
X = df.drop(columns=['Sequence', 'Label'])

# Split the data: 80% for studying (training), 20% for the final exam (testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=randon_state, stratify=y)

print(f"Total sequences: {len(df)}")
print(f"Training on {len(X_train)} sequences...")
print(f"Testing on {len(X_test)} unseen sequences...\n")

# =====================================================================
# 2. TRAIN THE AI (RANDOM FOREST)
# =====================================================================
print("Initializing Random Forest Engine (100 Trees)...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=randon_state, n_jobs=-1)

print("Training the model... (Finding the mathematical boundaries)")
rf_model.fit(X_train, y_train)

# Save the trained brain so you don't have to retrain it later
joblib.dump(rf_model, MODEL_SAVE_PATH)
print(f"Model saved to: {MODEL_SAVE_PATH}\n")

# =====================================================================
# 3. TEST THE AI (THE FINAL EXAM)
# =====================================================================
print("Predicting the hidden 20% test set...")
y_pred = rf_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("=" * 40)
print(f"FINAL EXAM ACCURACY: {accuracy * 100:.2f}%")
print("=" * 40)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["AHA-1", "Gasdermin"]))

# =====================================================================
# 4. DISCOVERY: FEATURE IMPORTANCE
# =====================================================================
print("\nCalculating Feature Importance (How did the AI know?)...")
importances = rf_model.feature_importances_
feature_names = X.columns

# Create a DataFrame to sort the most important features
feature_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_df = feature_df.sort_values(by='Importance', ascending=False)

print("\nTop 15 Most Important Biological Rules:")
print(feature_df.head(15).to_string(index=False))

# Plot the Top 20 Features
plt.figure(figsize=(12, 8))
sns.barplot(x='Importance', y='Feature', data=feature_df.head(20), palette='viridis', hue='Feature', legend=False)
plt.title('Top 20 Features Driving Gasdermin-linker  vs. AHA-linker', fontsize=14)
plt.xlabel('Relative Importance (Gini Importance)', fontsize=12)
plt.ylabel('Biological / ESM Feature', fontsize=12)
plt.tight_layout()

# Save the plot
plot_path = "feature_importance_plot.png"
plt.savefig(plot_path)
print(f"\nFeature Importance Graph saved as: {plot_path}")
plt.show()