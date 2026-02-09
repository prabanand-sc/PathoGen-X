"""
PathoGen-X: Genomics Preprocessing
Normalization and Variance-based Feature Selection for RNA-Seq data.
"""

import pandas as pd
import numpy as np
import torch
from pathlib import Path
from sklearn.preprocessing import StandardScaler

class GenomicsPreprocessor:
    def __init__(self, top_k=2000):
        self.top_k = top_k
        self.scaler = StandardScaler()
        self.selected_genes = None

    def process_bulk(self, genomics_df, output_dir):
        """
        Expects a DF with Gene names as index and Patient IDs as columns.
        Or Patient IDs as index and Gene names as columns.
        Standard GDC: Genes (Rows) x Patients (Cols)
        """
        # 1. Transpose if necessary (we want Patients x Genes)
        if genomics_df.shape[0] > genomics_df.shape[1]:
            genomics_df = genomics_df.T
        
        # 2. Log2 Transformation
        # Using log2(x + 1) to handle zeros
        data = np.log2(genomics_df + 1.0)
        
        # 3. Feature Selection: High Variance Genes
        if self.selected_genes is None:
            variances = data.var(axis=0)
            self.selected_genes = variances.sort_values(ascending=False).head(self.top_k).index.tolist()
        
        data_selected = data[self.selected_genes]
        
        # 4. Normalization (Z-score)
        data_normalized = self.scaler.fit_transform(data_selected)
        
        # 5. Save per patient
        patient_ids = genomics_df.index.tolist()
        for i, pid in enumerate(patient_ids):
            patient_feat = torch.from_numpy(data_normalized[i]).float()
            save_path = Path(output_dir) / f"{pid}_omics.pt"
            torch.save(patient_feat, save_path)
            
        print(f"Processed genomics for {len(patient_ids)} patients. Top {self.top_k} genes selected.")

if __name__ == "__main__":
    pass
