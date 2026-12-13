"""Repeat CPU inference timing outside Flask for a reproducible timing record."""
from pathlib import Path
import statistics
import sys
from inference import FreshnessPredictor

if len(sys.argv) != 2:
    raise SystemExit("Usage: python CPU_TEST.py path/to/image.jpg")

base = Path(__file__).resolve().parent
predictor = FreshnessPredictor(
    base / "artifacts" / "best_resnet_partial_finetuning.pth",
    base / "artifacts" / "milestone2_class_mapping.json",
)
image_path = Path(sys.argv[1])
times = []
for i in range(6):  # first call warms the model; next five are measured
    result = predictor.predict(image_path)
    if i > 0:
        times.append(result["prediction_time_ms"])
print("Predicted class:", result["predicted_class"])
print("Confidence:", round(result["confidence"], 2), "%")
print("Five measured forward-pass times (ms):", [round(x, 2) for x in times])
print("Mean CPU forward-pass time (ms):", round(statistics.mean(times), 2))
