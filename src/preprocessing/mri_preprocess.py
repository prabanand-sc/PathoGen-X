"""
PathoGen-X: Radiology Preprocessing
Standardizes 3D MRI volumes and extracts global features via ResNet-18 3D.
"""

import torch
import monai
from monai.transforms import (
    Compose, LoadImage, EnsureChannelFirst, 
    Orientation, Spacing, ScaleIntensity, 
    Resize, CenterSpatialCrop
)
from monai.networks.nets import ResNet
from pathlib import Path

class MRIPreprocessor:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        
        # 1. Define Transformation Pipeline
        self.transform = Compose([
            LoadImage(image_only=True),
            EnsureChannelFirst(),
            Orientation(axcodes="RAS"),
            Spacing(pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
            ScaleIntensity(),
            CenterSpatialCrop(roi_size=(160, 160, 160)), # Focus on tumor region
            Resize(spatial_size=(96, 96, 96))
        ])

        # 2. Load 3D ResNet-18 (MedicalNet Backbone)
        # Using 1 input channel (MRI) and getting flatten features
        self.model = ResNet(
            block="basic",
            layers=[2, 2, 2, 2], # ResNet18
            block_inplanes=[64, 128, 256, 512],
            n_input_channels=1,
            num_classes=512, # We will use the layer before pooling or set classes to feature dim
            feed_forward=False # Return flattened vector
        )
        self.model.to(self.device).eval()

    @torch.no_grad()
    def process_patient(self, mri_path, patient_id, output_dir):
        try:
            # Transform
            vol = self.transform(str(mri_path)) # (1, 96, 96, 96)
            vol = vol.unsqueeze(0).to(self.device) # Add batch dim

            # Extract Features
            # Note: Monai ResNet returns global pooled features if num_classes is defined
            features = self.model(vol).cpu() # (1, 512)
            
            save_path = Path(output_dir) / f"{patient_id}_mri.pt"
            torch.save(features.squeeze(0), save_path)
            return save_path
        except Exception as e:
            print(f"Error processing MRI for {patient_id}: {e}")
            return None

if __name__ == "__main__":
    pass
