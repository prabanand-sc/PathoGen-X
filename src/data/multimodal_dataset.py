"""
PathoGen-X: Multimodal Dataset Class
Loads pathology, radiology, and genomics features for survival analysis.
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
from pathlib import Path
import os

class MultimodalDataset(Dataset):
    def __init__(self, cohort_csv, features_dir, split='train'):
        self.df = pd.read_csv(cohort_csv)
        self.features_dir = Path(features_dir)
        
        # Filter by split
        if split in ['train', 'val', 'test']:
            self.df = self.df[self.df['split'] == split].reset_index(drop=True)
        
        print(f"Loaded {len(self.df)} patients for {split} split.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pid = row['patient_id']
        
        # 1. Load Labels (Survival Status & Time)
        status = torch.tensor(row['os_status'], dtype=torch.float32)
        time = torch.tensor(row['os_time'], dtype=torch.float32)
        
        # 2. Load Features
        # Note: We handle missing modalities by returning zero tensors if needed
        # but the master_cohort should ideally have all if using 'inner' merge.
        
        # Genomics (Patients x 2000)
        omics_path = self.features_dir / f"{pid}_omics.pt"
        if omics_path.exists():
            feat_omics = torch.load(omics_path)
        else:
            feat_omics = torch.zeros(2000)
            
        # Pathology (N_patches x 1024 or 768)
        # For simplicity, we might use global average pooling or just the first patch for now
        # or handle MIL in the model.
        wsi_path = self.features_dir / f"{pid}_wsi.pt"
        if wsi_path.exists():
            feat_wsi = torch.load(wsi_path)
        else:
            # Dummy WSI features if missing
            feat_wsi = torch.zeros(1, 1024) 
            
        # Radiology (1 x 512)
        mri_path = self.features_dir / f"{pid}_mri.pt"
        if mri_path.exists():
            feat_mri = torch.load(mri_path)
        else:
            feat_mri = torch.zeros(512)

        return {
            'patient_id': pid,
            'omics': feat_omics,
            'wsi': feat_wsi,
            'mri': feat_mri,
            'label_status': status,
            'label_time': time
        }

if __name__ == "__main__":
    # Test loading
    ds = MultimodalDataset("data/processed/master_cohort.csv", "data/features", split='train')
    if len(ds) > 0:
        sample = ds[0]
        print(f"Sample Patient: {sample['patient_id']}")
        print(f"Omics Shape: {sample['omics'].shape}")
        print(f"WSI Shape: {sample['wsi'].shape}")
        print(f"MRI Shape: {sample['mri'].shape}")
