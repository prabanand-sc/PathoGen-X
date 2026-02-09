"""
PathoGen-X: WSI Patching & Feature Extraction
Uses a Foundation Model (UNI/ViT) to encode spatial pathology patches.
"""

import os
import torch
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
try:
    import openslide
except ImportError:
    # Fallback for environments where openslide binary isn't linked
    openslide = None

class WSIPreprocessor:
    def __init__(self, model_name='vit_large_patch16_224', device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        print(f"Initializing WSI Encoder on {device}...")
        
        # Load Model (Placeholder for UNI foundation model)
        import timm
        try:
            # Note: UNI usually requires huggingface login. Defaulting to timm ViT-L
            self.model = timm.create_model(model_name, pretrained=True, num_classes=0)
        except:
            self.model = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0)
            
        self.model.to(self.device)
        self.model.eval()

    def otsu_filter(self, patch):
        """Filter patches based on tissue coverage using Otsu thresholding."""
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        # Apply Otsu
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Calculate percentage of tissue (black area in inverse threshold)
        tissue_pct = np.count_nonzero(thresh) / (patch.shape[0] * patch.shape[1])
        return tissue_pct > 0.5

    @torch.no_grad()
    def process_patient(self, wsi_path, patient_id, output_dir, patch_size=16):
        if openslide is None:
            raise ImportError("OpenSlide is not installed or configured.")
            
        wsi = openslide.OpenSlide(str(wsi_path))
        
        # Determine 20x Magnification level
        # Standard TCGA WSIs are usually 40x (level 0). We want 20x.
        level = 0
        if 'openslide.objective-power' in wsi.properties:
            power = int(wsi.properties['openslide.objective-power'])
            if power == 40:
                level = 1 # Assuming level 1 is 2x downsampled
        
        width, height = wsi.level_dimensions[level]
        features = []

        # Grid Patching
        for y in range(0, height, patch_size):
            for x in range(0, width, patch_size):
                # Read patch at 20x (level coordinates need to be Level 0)
                # scale factor depends on level
                scale = int(wsi.level_downsamples[level])
                patch = wsi.read_region((x*scale, y*scale), level, (patch_size, patch_size)).convert('RGB')
                patch_np = np.array(patch)

                # Filter Background
                if self.otsu_filter(patch_np):
                    # Resize to 224 for ViT input
                    img_input = cv2.resize(patch_np, (224, 224), interpolation=cv2.INTER_CUBIC)
                    img_input = torch.from_numpy(img_input).permute(2,0,1).float() / 255.0
                    features.append(img_input)

        if not features:
            print(f"Warning: No valid tissue patches found for {patient_id}")
            return None

        # Batch Feature Extraction
        features_stack = torch.stack(features)
        all_feats = []
        batch_size = 32
        for i in range(0, len(features_stack), batch_size):
            batch = features_stack[i:i+batch_size].to(self.device)
            out = self.model(batch) # Expected (B, 1024) or (B, 768)
            all_feats.append(out.cpu())
        
        final_tensor = torch.cat(all_feats, dim=0)
        
        save_path = Path(output_dir) / f"{patient_id}_wsi.pt"
        torch.save(final_tensor, save_path)
        return save_path

if __name__ == "__main__":
    # Test Logic
    pass
