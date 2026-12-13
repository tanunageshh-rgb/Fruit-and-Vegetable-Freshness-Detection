# Run locally from the project root. Use the exact same three image files as Colab.
from pathlib import Path
import sys
from inference import FreshnessPredictor

if len(sys.argv) != 4:
    raise SystemExit("Usage: python PARITY_CHECK_APP.py parity_1.jpg parity_2.jpg parity_3.jpg")

base = Path(__file__).resolve().parent
predictor = FreshnessPredictor(
    base / "artifacts" / "best_resnet_partial_finetuning.pth",
    base / "artifacts" / "milestone2_class_mapping.json",
)
for image_path in sys.argv[1:]:
    result = predictor.predict(image_path)
    print("\\nIMAGE:", image_path)
    print("Predicted class:", result["predicted_class"])
    print("Predicted class probability:", round(result["confidence"] / 100, 6))
    print("Full probability vector:", [round(p, 6) for p in result["all_probabilities"]])
