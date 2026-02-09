import pandas as pd
import numpy as np
import os

def generate_large_mock_dataset(n_patients=1200):
    base_dir = r"f:\Cancer paper\PathoGen-X"
    raw_dir = os.path.join(base_dir, "data", "raw")
    clinical_dir = os.path.join(base_dir, "data", "clinical")
    
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(clinical_dir, exist_ok=True)

    # 1. Generate Patient IDs
    patient_ids = [f"TCGA-{np.random.randint(10, 99)}-{np.random.randint(1000, 9999)}" for _ in range(n_patients)]
    patient_ids = list(set(patient_ids)) # Ensure unique
    n_unique = len(patient_ids)
    print(f"Generating data for {n_unique} unique patients...")

    # 2. GDC Sample Sheet (Pathology and Genomics)
    # Most patients have both, some only one
    gdc_data = []
    for i, pid in enumerate(patient_ids):
        # Pathology (90% availability)
        if np.random.random() < 0.9:
            suffix = "_DX" if np.random.random() < 0.8 else ""
            gdc_data.append({
                "File Name": f"{pid}_patho{suffix}.svs",
                "Data Category": "Imaging",
                "Data Type": "Biospecimen",
                "Sample ID": f"{pid}-01A",
                "Case ID": pid
            })
        
        # Genomics (85% availability)
        if np.random.random() < 0.85:
            gdc_data.append({
                "File Name": f"{pid}_rna.txt",
                "Data Category": "Transcriptome",
                "Data Type": "Gene Expression Quantification",
                "Sample ID": f"{pid}-01A",
                "Case ID": pid
            })

    gdc_df = pd.DataFrame(gdc_data)
    gdc_df.to_csv(os.path.join(raw_dir, "gdc_sample_sheet.tsv"), sep='\t', index=False)

    # 3. TCIA Metadata (MRI)
    # (75% availability - Radiology is often the bottleneck)
    tcia_data = []
    for pid in patient_ids:
        if np.random.random() < 0.75:
            n_series = np.random.randint(1, 4)
            for s in range(n_series):
                tcia_data.append({
                    "PatientID": pid,
                    "Series UID": f"1.3.6.1.4.1.{np.random.randint(10000, 99999)}",
                    "Modality": "MR",
                    "Series Description": "T1W_DCE_Axial" if s == 0 else "Localizer",
                    "File Count": np.random.randint(140, 180) if s == 0 else np.random.randint(5, 20)
                })
    
    tcia_df = pd.DataFrame(tcia_data)
    tcia_df.to_csv(os.path.join(raw_dir, "tcia_metadata.csv"), index=False)

    # 4. Clinical Survival Data (100% availability for this mock)
    clinical_data = []
    for pid in patient_ids:
        status = np.random.choice(["0:LIVING", "1:DECEASED"], p=[0.7, 0.3])
        months = np.random.uniform(1, 120)
        clinical_data.append({
            "case_submitter_id": pid,
            "overall_survival_status": status,
            "overall_survival_months": round(months, 1)
        })
    
    clinical_df = pd.DataFrame(clinical_data)
    clinical_df.to_csv(os.path.join(clinical_dir, "clinical_survival.csv"), index=False)
    
    print(f"Successfully generated large mock datasets in {raw_dir} and {clinical_dir}")

if __name__ == "__main__":
    generate_large_mock_dataset()
