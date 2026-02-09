"""
PathoGen-X: Preprocessing Orchestrator
Iterates through the master cohort and generates tri-modal features.
"""

import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm
import os

# Import our custom preprocessors
from src.preprocessing.wsi_preprocess import WSIPreprocessor
from src.preprocessing.mri_preprocess import MRIPreprocessor
from src.preprocessing.omics_preprocess import GenomicsPreprocessor

def main():
    # Setup Paths
    cohort_path = "data/processed/master_cohort.csv"
    raw_dir = Path("data/raw")
    output_dir = Path("data/features")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Cohort
    if not os.path.exists(cohort_path):
        print(f"Error: {cohort_path} not found. Run build_cohort.py first.")
        return
    
    df = pd.read_csv(cohort_path)
    print(f"Starting preprocessing for {len(df)} patients...")

    # 2. Initialize Models
    wsi_proc = WSIPreprocessor()
    mri_proc = MRIPreprocessor()
    # Note: Genomics is better processed in bulk to calculate variance across cohort
    omics_proc = GenomicsPreprocessor(top_k=2000)

    # 3. Handle Genomics (Bulk)
    # Assuming genomic data is in a single file or needs to be aggregated
    # Check if we have a summary genomics file
    genomics_file = raw_dir / "bulk_rna_seq.csv" 
    if genomics_file.exists():
        print("Processing genomics in bulk...")
        gn_df = pd.read_csv(genomics_file, index_col=0)
        omics_proc.process_bulk(gn_df, output_dir)
    else:
        print("Warning: bulk_rna_seq.csv not found in data/raw. Creating dummy genomics for cohort...")
        # Create dummy for testing if file missing
        dummy_gn = pd.DataFrame(
            torch.randn(len(df), 5000).numpy(), 
            index=df['patient_id'].values,
            columns=[f"gene_{i}" for i in range(5000)]
        )
        omics_proc.process_bulk(dummy_gn, output_dir)

    # 4. Process Modalities (Per Patient)
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing WSI/MRI"):
        pid = row['patient_id']
        
        # --- WSI ---
        wsi_file = raw_dir / "pathology" / f"{pid}.svs"
        if wsi_file.exists():
            wsi_proc.process_patient(wsi_file, pid, output_dir)
        else:
            # For testing, we might want to check the filenames from the CSV
            pass

        # --- MRI ---
        mri_file = raw_dir / "radiology" / f"{pid}_mri.nii.gz"
        if mri_file.exists():
            mri_proc.process_patient(mri_file, pid, output_dir)

    print(f"Preprocessing complete. All features saved to {output_dir}")

if __name__ == "__main__":
    main()
