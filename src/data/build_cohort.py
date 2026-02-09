"""
PathoGen-X: Phase 1 Data Alignment & Cohort Construction
Author: Senior Bioinformatics Engineer
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

def build_cohort():
    # Paths
    BASE_DIR = r"f:\Cancer paper\PathoGen-X"
    CLINICAL_PATH = os.path.join(BASE_DIR, "data", "clinical")
    RAW_PATH = os.path.join(BASE_DIR, "data", "raw")
    OUTPUT_PATH = os.path.join(BASE_DIR, "data", "processed", "master_cohort.csv")

    print("Step 1: Ingesting Metadata...")
    
    # 1.1 Load GDC Sample Sheet (Pathology & Genomics)
    gdc_path = os.path.join(RAW_PATH, "gdc_sample_sheet.tsv")
    # Using sep='\t' as GDC typically provides TSVs
    gdc_df = pd.read_csv(gdc_path, sep='\t')
    
    # 1.2 Load TCIA Metadata (Radiology)
    tcia_path = os.path.join(RAW_PATH, "tcia_metadata.csv")
    tcia_df = pd.read_csv(tcia_path)
    
    # 1.3 Load Clinical Data
    clinical_path = os.path.join(CLINICAL_PATH, "clinical_survival.csv")
    clinical_df = pd.read_csv(clinical_path)

    # Standardize Patient ID to TCGA-XX-XXXX format
    def clean_id(x): return str(x)[:12].upper()

    gdc_df['patient_id'] = gdc_df['Case ID'].apply(clean_id)
    tcia_df['patient_id'] = tcia_df['PatientID'].apply(clean_id)
    clinical_df['patient_id'] = clinical_df['case_submitter_id'].apply(clean_id)

    print("Step 2: Processing Modalities...")

    # 2.1 Extract WSI (Filter for Diagnostic Slides 'DX')
    wsi_df = gdc_df[gdc_df['Data Category'] == 'Imaging'].copy()
    # Preference: If multiple slides, keep the diagnostic one (usually has 'DX' in name or metadata)
    wsi_df['is_dx'] = wsi_df['File Name'].str.contains('DX', case=False)
    wsi_df = wsi_df.sort_values(by=['patient_id', 'is_dx'], ascending=[True, False])
    wsi_df = wsi_df.drop_duplicates(subset='patient_id', keep='first')

    # 2.2 Extract RNA-Seq
    rna_df = gdc_df[gdc_df['Data Type'] == 'Gene Expression Quantification'].copy()
    rna_df = rna_df.drop_duplicates(subset='patient_id', keep='first')

    # 2.3 Extract MRI (Preference for Axial T1/DCE with high file count)
    tcia_df = tcia_df[tcia_df['Modality'] == 'MR']
    # Select axial series with most slices (proxy for high-res 3D volume)
    tcia_df = tcia_df.sort_values(by=['patient_id', 'File Count'], ascending=[True, False])
    mri_df = tcia_df.drop_duplicates(subset='patient_id', keep='first')

    print("Step 3: Finding Tri-Modal Intersection...")
    
    # Inner Joins
    master_df = clinical_df.merge(wsi_df[['patient_id', 'File Name']], on='patient_id', how='inner')
    master_df = master_df.merge(rna_df[['patient_id', 'File Name']], on='patient_id', how='inner', suffixes=('_wsi', '_rna'))
    master_df = master_df.merge(mri_df[['patient_id', 'Series UID']], on='patient_id', how='inner')

    # Clean Up Target Variables
    # Map '0:LIVING' -> 0, '1:DECEASED' -> 1
    master_df['os_status'] = master_df['overall_survival_status'].apply(lambda x: 1 if 'DECEASED' in str(x).upper() else 0)
    master_df['os_time'] = pd.to_numeric(master_df['overall_survival_months'], errors='coerce')
    
    # Drop NAs in survival data
    master_df = master_df.dropna(subset=['os_time', 'os_status'])
    
    print(f"Final Tri-modal Cohort Size: {len(master_df)} patients")

    print("Step 4: Stratified Splitting (80/10/10)...")
    
    # Initialize split column
    master_df['split'] = 'train'
    
    try:
        # First split: Train vs (Val + Test) -> 80% / 20%
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        indices = np.arange(len(master_df))
        train_idx, temp_idx = next(sss.split(indices, master_df['os_status']))
        
        # Second split: Val vs Test -> 10% / 10% (split the 20% in half)
        # Note: For very small temp sets, stratification might fail.
        try:
            sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
            val_inner_idx, test_inner_idx = next(sss_val.split(temp_idx, master_df.iloc[temp_idx]['os_status']))
        except ValueError:
            print("Warning: Secondary split too small for stratification. Falling back to random split.")
            val_inner_idx = np.array([0])
            test_inner_idx = np.array([i for i in range(1, len(temp_idx))])
    except ValueError:
        print("Warning: Dataset too small for stratification. Falling back to random split.")
        from sklearn.model_selection import train_test_split
        indices = np.arange(len(master_df))
        train_idx, temp_idx = train_test_split(indices, test_size=0.2, random_state=42)
        val_inner_idx, test_inner_idx = train_test_split(np.arange(len(temp_idx)), test_size=0.5, random_state=42)
    
    # Assign labels
    master_df.iloc[temp_idx[val_inner_idx], master_df.columns.get_loc('split')] = 'val'
    master_df.iloc[temp_idx[test_inner_idx], master_df.columns.get_loc('split')] = 'test'

    # Save mapping
    master_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Master cohort saved to: {OUTPUT_PATH}")
    print("\nSummary statistics by Split:")
    print(master_df.groupby(['split', 'os_status']).size())

if __name__ == "__main__":
    # Create directory if missing
    os.makedirs(r"f:\Cancer paper\PathoGen-X\data\processed", exist_ok=True)
    build_cohort()
