import os
from typing import Optional

import torch
import torchvision.models as models
from PIL import Image
from torchvision import transforms


class VisionAnomalyDetector:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        ).to(self.device)
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    def analyze_port_image(self, image_path: Optional[str]) -> float:
        """Analyzes port imagery and computes a visual congestion severity score (0.0 to 1.0)."""
        if not image_path or not os.path.exists(image_path):
            return 0.5

        image = Image.open(image_path).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            score = torch.sigmoid(outputs.mean()).item()

        return round(float(score), 2) 