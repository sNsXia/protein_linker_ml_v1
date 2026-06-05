import pandas as pd
import joblib
import torch
from transformers import AutoTokenizer, EsmModel

# 1. Import your extraction functions from your previous script!
# (Note: This assumes your extract_biological_features.py has those functions defined)
from extract_biological_features import extract_manual_features, extract_esm_embedding

# ==========================================================
# CONFIGURATION
# ==========================================================
MODEL_PATH = "random_forest_linker_model_v1.pkl"
# Enter the new, unseen sequence you want to test here:
NEW_SEQUENCE = "PRQDFLTDVGKT" # INPUT: Change sequence here

print("=" * 50)
print("LINKER PREDICTION ENGINE")
print("=" * 50)

# ==========================================================
# STEP 1: LOAD THE BRAIN
# ==========================================================
print("Loading trained Random Forest model...")
rf_model = joblib.load(MODEL_PATH)

# ==========================================================
# STEP 2: TRANSLATE THE BIOLOGY TO MATH
# ==========================================================
print(f"\nAnalyzing sequence: {NEW_SEQUENCE}")
print("1. Extracting biophysical features (Biopython)...")
manual_feats = extract_manual_features(NEW_SEQUENCE)

print("2. Extracting evolutionary geometry (ESM-2)...")
esm_vector = extract_esm_embedding(NEW_SEQUENCE)

# Combine them into a single dictionary
combined_features = {**manual_feats}
for i, val in enumerate(esm_vector):
    combined_features[f"ESM_{i}"] = val

# Convert to a 1-row Pandas DataFrame (The exact format the model expects)
# It is crucial that the columns are in the EXACT same order as the training CSV
feature_df = pd.DataFrame([combined_features])

# ==========================================================
# STEP 3: PREDICT
# ==========================================================
print("\nAsking the AI...")
prediction = rf_model.predict(feature_df)[0]
probability = rf_model.predict_proba(feature_df)[0]

# Interpret the output (1 = Gasdermin Latch, 0 = AHA-1 Tether)
if prediction == 1:
    class_name = "Gasdermin-like"
    confidence = probability[1] * 100
else:
    class_name = "AHA-1-like"
    confidence = probability[0] * 100

print("-" * 50)
print(f"PREDICTION: {class_name}")
print(f"CONFIDENCE: {confidence:.2f}%")
print("-" * 50)