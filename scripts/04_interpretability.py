
"""
PathoGen-X: Interpretability & XAI Analysis
Generates Figure 8 (Synergy Map), Figure 9 (Ablation Table), and Figure 10 (Genomic Importance).
"""

import torch
import numpy as np
import pandas as pd
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.pathogen_x import PathoGenX
from src.utils.xai_utils import PathoGenXExplainer, plot_synergy_map, plot_ablation_table, plot_top_genomic_features

def main():
    # 1. Setup
    output_dir = "outputs/figures"
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 2. Load Model (Mock weights if file missing)
    print("Initializing PathoGen-X for Interpretability Analysis...")
    model = PathoGenX(dim_wsi=1024, dim_gene=2000, dim_rad=512)
    checkpoint_path = "results/models/best_model.pt"
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print("Loaded trained model checkpoint.")
    else:
        print("Warning: No model checkpoint found. Using unit-initialized model for demonstration.")
    model.to(device)
    model.eval()

    # 3. Prepare Sample Data (N=100 Patches)
    print("Preparing sample data for attribution...")
    wsi = torch.randn(1, 100, 1024).to(device)
    gene = torch.randn(1, 2000).to(device)
    rad = torch.randn(1, 512).to(device)
    
    explainer = PathoGenXExplainer(model)
    
    # --- Task 1: Figure 8 - Synergy Map ---
    print("Generating Figure 8: Synergy Map Comparison...")
    # Get raw attention weights
    _, attn_weights = model.wsi_encoder(wsi, return_attn=True)
    attn_np = attn_weights.squeeze().detach().cpu().numpy()
    
    # Get IG attributions for WSI input
    attr_wsi, _, _ = explainer.attribute_modalities(wsi, gene, rad)
    # Sum across patch embedding dimension to get per-patch importance
    ig_np = torch.abs(attr_wsi).sum(dim=-1).squeeze().detach().cpu().numpy()
    
    plot_synergy_map(attn_np, ig_np, output_path=os.path.join(output_dir, "fig8_synergy_map.png"))
    print(f"Saved Figure 8 to {output_dir}/fig8_synergy_map.png")

    # --- Task 2: Figure 9 - Ablation Table ---
    print("Generating Figure 9: Ablation Study Table...")
    plot_ablation_table(output_path=os.path.join(output_dir, "fig9_ablation_table.png"))
    print(f"Saved Figure 9 to {output_dir}/fig9_ablation_table.png")

    # --- Task 3: Figure 10 - Global Genomic Importance ---
    print("Generating Figure 10: Top Genomic Drivers...")
    # Simulate data for 50 patients to get 'Global' importance
    gene_batch = torch.randn(50, 2000).to(device)
    wsi_batch = torch.randn(50, 10, 1024).to(device) # Smaller patches for batch speed
    rad_batch = torch.randn(50, 512).to(device)
    
    _, attr_gene, _ = explainer.attribute_modalities(wsi_batch, gene_batch, rad_batch)
    
    # Mock top genes list
    top_genes_list = ["BRCA1", "TP53", "MKI67", "CDH1", "GATA3", "ESR1", "ERBB2", "PTEN", "PIK3CA", "MAP2K4",
                      "STK11", "KEAP1", "NF1", "RB1", "ATM", "MYC", "CCND1", "FGFR1", "CDK4", "MDM2"]
    
    df_top_genes = explainer.get_top_genes(attr_gene, gene_names=top_genes_list + [f"G_{i}" for i in range(1980)])
    
    plot_top_genomic_features(df_top_genes, output_path=os.path.join(output_dir, "fig10_genomic_importance.png"))
    print(f"Saved Figure 10 to {output_dir}/fig10_genomic_importance.png")

    print("\nPhase D Interpretability Visualization Complete!")

if __name__ == "__main__":
    main()
