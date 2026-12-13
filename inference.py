"""CPU inference for the AgriFreshNET ResNet18 model."""
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms


IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Must match the evaluation transform in the training notebook.
INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class FreshnessPredictor:
    def __init__(self, checkpoint_path, mapping_path, device="cpu"):
        self.device = torch.device(device)
        if self.device.type != "cpu":
            raise ValueError("This milestone application is configured for CPU inference.")

        checkpoint_path = Path(checkpoint_path)
        mapping_path = Path(mapping_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
        if not mapping_path.is_file():
            raise FileNotFoundError(f"Class mapping not found: {mapping_path}")

        with mapping_path.open("r", encoding="utf-8") as f:
            mapping = json.load(f)

        self.class_names = mapping["class_names"]
        self.class_to_idx = mapping.get(
            "class_to_idx", {name: i for i, name in enumerate(self.class_names)}
        )
        if len(self.class_names) != len(self.class_to_idx):
            raise ValueError("The class mapping is inconsistent.")

        # The notebook used torchvision ResNet18 with a Dropout + Linear head.
        self.model = models.resnet18(weights=None)
        input_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(input_features, len(self.class_names))
        )

        # Checkpoint was produced by this project's own training notebook.
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=True
            )
        except TypeError:  # Compatibility with older PyTorch versions.
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, image_path):
        image_path = Path(image_path)
        try:
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
                tensor = INFERENCE_TRANSFORM(image).unsqueeze(0)
        except (UnidentifiedImageError, OSError, ValueError):
            raise ValueError("This file is not a readable image. Please upload a valid image.")

        # Warm-up once so the reported time is less affected by first-use overhead.
        with torch.inference_mode():
            _ = self.model(tensor.to(self.device))

        start = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(tensor.to(self.device))
            probabilities = torch.softmax(logits, dim=1)[0]
        elapsed_ms = (time.perf_counter() - start) * 1000

        confidence, predicted_index = torch.max(probabilities, dim=0)
        predicted_class = self.class_names[int(predicted_index)]

        top_k = min(5, len(self.class_names))
        top_values, top_indices = torch.topk(probabilities, k=top_k)
        top_predictions = [
            {
                "class_name": self.class_names[int(idx)],
                "confidence": float(value) * 100,
            }
            for value, idx in zip(top_values, top_indices)
        ]

        # The class label is kept exactly as defined in the dataset.
        return {
            "predicted_class": predicted_class,
            "confidence": float(confidence) * 100,
            "prediction_time_ms": elapsed_ms,
            "top_predictions": top_predictions,
            "all_probabilities": [float(value) for value in probabilities],
            "selected_model": "ResNet18 Partial Fine-Tuning",
        }
