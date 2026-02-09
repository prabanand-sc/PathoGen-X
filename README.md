# PathoGen-X: Multimodal Survival Prediction

PathoGen-X is a state-of-the-art deep learning framework for survival prediction in cancer (TCGA-BRCA) using tri-modal sensor fusion: **Pathology (WSI)**, **Radiology (MRI)**, and **Genomics (mRNA-Seq)**.

## Key Innovations
- **Low-Rank Multimodal Fusion (LMF)**: Efficient tensor-based fusion that captures high-order interactions between modalities.
- **Tri-Modal Synergy Map**: Genomic-guided interpretability that isolates vision-based risk regions relevant to specific molecular signatures.
- **Self-Normalizing Encoders**: Optimized for small-sample high-dimensional genomics.

## Project Structure
- `src/`: Core architecture, datasets, and preprocessing utilities.
- `scripts/`: Production-ready scripts for each research phase.
- `outputs/figures/`: Publication-quality visualizations.
- `results/`: Model checkpoints and performance logs.

## Quick Start
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Setup Data**:
   Ensure `data/raw` contains the TCGA-BRCA cohorts. Run `python scripts/run_preprocessing.py`.
3. **Train Model**:
   ```bash
   python scripts/train.py
   ```
4. **Generate Results & Figures**:
   ```bash
   python reproducibility_pipeline.py
   ```

## Detailed Analysis Scripts
- `01_eda.py`: Cohort attrition flowchart and survival distribution.
- `02_training_metrics.py`: Loss curves and architecture system diagrams.
- `03_statistical_comparison.py`: KM Survival Curves and Time-Dependent AUC (10-yr).
- `04_interpretability.py`: Synergy Maps and Global Genomic Importance rankings.
- `05_benchmark_table.py`: Summary performance comparison against all baselines.

## Visualizations
All figures adhere to medical journal standards (300 DPI, professional color palettes).

---
*Developed for Advanced Multimodal Cancer Research.*
