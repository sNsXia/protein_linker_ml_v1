import pandas as pd
import random
import os
from datetime import datetime

# =====================================================================
# CONFIGURATION
# =====================================================================
now = datetime.now()
current_time = now.strftime("%Y-%m-%d_%H-%M-%S")
save_dir = os.path.join("data", now.strftime("%m.%d.%Y"))
os.makedirs(save_dir, exist_ok=True)

print("=" * 60)
print("SEQUENCE SCRAMBLER: ML Baseline Generator")
print("=" * 60 + "\n")

# UPDATE THIS: Point to either your final Class 1 (GSDM) or Class 0 (AHA-1) CSV
INPUT_CSV = os.path.join("linkers_dataset_final_PF04598_2026-05-28_09-36-04.csv")

OUTPUT_RAW = os.path.join(save_dir, f"1col_raw_linkers_{current_time}.csv")
OUTPUT_SCRAMBLED = os.path.join(save_dir, f"1col_scrambled_linkers_{current_time}.csv")


def scramble_sequence(seq):
    """
    Takes a string sequence, breaks it into a list of characters,
    randomly shuffles them in place, and stitches them back together.
    """
    if pd.isna(seq):
        return seq

    seq_list = list(str(seq))
    random.shuffle(seq_list)  # In-place Fisher-Yates shuffle
    return "".join(seq_list)


# =====================================================================
# MAIN EXECUTION
# =====================================================================
if __name__ == "__main__":
    print(f"Loading dataset: {INPUT_CSV}...")
    try:
        df = pd.read_csv(INPUT_CSV)
    except FileNotFoundError:
        print(f"CRITICAL ERROR: Could not find {INPUT_CSV}. Please check the filename.")
        exit()

    if 'Linker_Seq' not in df.columns:
        print("CRITICAL ERROR: 'Linker_Seq' column not found in the target CSV.")
        exit()

    # 1. Extract the raw linkers and drop any missing/failed rows
    print("Extracting raw sequences...")
    raw_linkers = df['Linker_Seq'].dropna().reset_index(drop=True)

    # 2. Apply the random scrambling function
    print("Applying random disorder shuffle...")
    scrambled_linkers = raw_linkers.apply(scramble_sequence)

    # 3. Export as strictly 1-column CSVs (no index, just the sequences)
    raw_linkers.to_csv(OUTPUT_RAW, index=False, header=['Sequence'])
    scrambled_linkers.to_csv(OUTPUT_SCRAMBLED, index=False, header=['Sequence'])

    print("\n" + "=" * 50)
    print("SCRAMBLING COMPLETE")
    print("=" * 50)
    print(f"Total Sequences Processed: {len(raw_linkers)}")
    print(f"1-Col Raw Linkers saved to:       {OUTPUT_RAW}")
    print(f"1-Col Scrambled Linkers saved to: {OUTPUT_SCRAMBLED}")