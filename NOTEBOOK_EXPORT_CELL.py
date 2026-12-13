# Run this AFTER the final export cell in your Milestone 2 Colab notebook.
from google.colab import files
from pathlib import Path

required_files = [
    Path("best_resnet_partial_finetuning.pth"),
    Path("milestone2_class_mapping.json"),
]
for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(f"Missing required export: {file_path}")
    print(f"{file_path.name}: {file_path.stat().st_size:,} bytes")

files.download(str(required_files[0]))
files.download(str(required_files[1]))
