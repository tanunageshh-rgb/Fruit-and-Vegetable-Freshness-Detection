# Run in the original Colab notebook after loading the selected checkpoint.
# Set IMAGE_PATHS to three fixed images (preferably from the held-out test set).
import torch
from PIL import Image
from torchvision import transforms, models
import torch.nn as nn
import json

IMAGE_PATHS = [
    "/content/parity_1.jpg",
    "/content/parity_2.jpg",
    "/content/parity_3.jpg",
]

with open("milestone2_class_mapping.json", "r") as f:
    mapping = json.load(f)
class_names = mapping["class_names"]

model = models.resnet18(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, len(class_names)))
ckpt = torch.load("best_resnet_partial_finetuning.pth", map_location="cpu", weights_only=True)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

for image_path in IMAGE_PATHS:
    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0]
    idx = int(probs.argmax())
    print(image_path, "|", class_names[idx], "|", f"{float(probs[idx]):.6f}")
    print("Full probability vector:", [round(float(p), 6) for p in probs])
