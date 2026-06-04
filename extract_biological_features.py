import os
import torch
import numpy as np
import pandas as pd
from datetime import datetime
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from transformers import AutoTokenizer, EsmModel

# =====================================================================
# CONFIGURATION & ROUTING
# =====================================================================
now = datetime.now()
current_time = now.strftime("%Y-%m-%d_%H-%M-%S")
save_dir = os.path.join("data", now.strftime("%m.%d.%Y"))
os.makedirs(save_dir, exist_ok=True)

print("=" * 60)
print(f"RUN TIME: {current_time}")
print("BIOLOGICAL FEATURE EXTRACTION ENGINE (WITH ESM-2 FACTOR X)")
print("=" * 60 + "\n")

# UPDATED TO MATCH YOUR EXACT DIRECTORY
CLASS_1_CSV = "linkers_dataset_final_PF04598_2026-05-28_09-36-04.csv"  # Gasdermin (Positive)
CLASS_0_CSV = "linkers_dataset_final_AHA1_2026-05-28_19-01-34.csv"  # AHA-1 (Negative)

OUTPUT_MATRIX_CSV = os.path.join(save_dir, f"ml_training_matrix_{current_time}.csv")

# =====================================================================
# FACTOR X: INITIALIZE META ESM-2 MODEL
# ======ker===============================================================
print("Loading Meta ESM-2 Evolutionary Model (Factor X)...")
MODEL_NAME = "facebook/esm2_t6_8M_UR50D"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = EsmModel.from_pretrained(MODEL_NAME)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()
print(f"ESM-2 successfully loaded onto: {device}\n")


# =====================================================================
# FEATURE EXTRACTION FUNCTIONS
# =====================================================================
def extract_manual_features(seq):
    seq = str(seq).upper().replace("X", "").replace("-", "")
    if len(seq) < 2: return None

    analysis = ProteinAnalysis(seq)
    features = {
        "Length": len(seq),
        "MW": analysis.molecular_weight(),
        "pI": analysis.isoelectric_point(),
        "GRAVY": analysis.gravy(),
    }

    aac = analysis.amino_acids_percent
    for aa, percentage in aac.items():
        features[f"Percent_{aa}"] = percentage

    return features


def extract_esm_embedding(seq):
    seq = str(seq).upper()
    with torch.no_grad():
        inputs = tokenizer(seq, return_tensors="pt", padding=False, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)
        hidden_states = outputs.last_hidden_state
        mean_embedding = torch.mean(hidden_states, dim=1).squeeze().cpu().numpy()
    return mean_embedding


# =====================================================================
# MAIN PIPELINE EXECUTION
# =====================================================================
if __name__ == "__main__":
    print("Step 1: Gathering sequence pools...")

    df1 = pd.read_csv(CLASS_1_CSV)
    df0 = pd.read_csv(CLASS_0_CSV)

    df1 = df1[df1['Extraction_Method'] != "Failed / Insufficient Data"].copy()
    df0 = df0[df0['Extraction_Method'] != "Failed / Insufficient Data"].copy()

    df1['Label'] = 1  # Autoinhibitory Latch
    df0['Label'] = 0  # Structural Tether

    combined_raw = pd.concat([df1[['Linker_Seq', 'Label']], df0[['Linker_Seq', 'Label']]], ignore_index=True)
    print(
        f"Total structured sequences ready for math conversion: {len(combined_raw)} (Class 1: {len(df1)}, Class 0: {len(df0)})")

    print("\nStep 2: Processing multi-track biological vectors...")
    final_rows = []

    for idx, row in combined_raw.iterrows():
        seq = row['Linker_Seq']
        label = row['Label']

        if idx % 50 == 0 and idx > 0:
            print(f" -> Converted {idx}/{len(combined_raw)} sequences...")

        manual_feats = extract_manual_features(seq)
        if manual_feats == None: continue

        esm_vector = extract_esm_embedding(seq)

        row_data = {"Sequence": seq, "Label": label}
        row_data.update(manual_feats)
        for i, val in enumerate(esm_vector):
            row_data[f"ESM_{i}"] = val

        final_rows.append(row_data)

    print("\nStep 3: Compiling master mathematical matrix...")
    matrix_df = pd.DataFrame(final_rows)
    matrix_df.to_csv(OUTPUT_MATRIX_CSV, index=False)

    print("=" * 60)
    print(f"Master Machine Learning training file cleanly saved to:\n👉 {OUTPUT_MATRIX_CSV}")