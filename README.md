# AgriFreshNET Fruit and Vegetable Freshness Classifier

A local Flask application that runs the selected PyTorch ResNet18 model on the CPU.

## Model used

The supplied Milestone 2 notebook selected **ResNet18 Partial Fine-Tuning** using validation Macro F1. Its validation comparison reported accuracy `0.986780` and Macro F1 `0.986733`. These are validation results from the notebook, not independent test results and not a guarantee of real-world performance.

The notebook has 24 dataset classes. The application uses the exact class labels exported in `milestone2_class_mapping.json`.

## 1. Export the two required model files from Google Colab

Run all notebook cells through the final export cell. Then run this additional cell:

```python
from google.colab import files
from pathlib import Path

required = [
    Path("best_resnet_partial_finetuning.pth"),
    Path("milestone2_class_mapping.json")
]

for path in required:
    if not path.exists():
        raise FileNotFoundError(f"Missing export file: {path}")
    print(path.name, path.stat().st_size, "bytes")

files.download(str(required[0]))
files.download(str(required[1]))
```

Move the two downloaded files into this project's `artifacts/` folder. Their names must be exactly:

- `artifacts/best_resnet_partial_finetuning.pth`
- `artifacts/milestone2_class_mapping.json`

Do not rename the class labels or change their order.

## 2. Create a Python environment

macOS:

```bash
cd Fruit_Freshness_Detection_Milestone3
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PyTorch installation fails on your Mac, follow the official PyTorch installation selector for macOS, install `torch` and `torchvision`, then run `pip install Flask Pillow`.

## 3. Run the application

```bash
python app.py
```

Open this address in your browser:

```text
http://127.0.0.1:5000
```

Choose a JPG, JPEG, PNG, WEBP or BMP image and click **Analyse freshness**.

Press `Control+C` in Terminal to stop the server.

## 4. Application design

Browser upload -> Flask route (`app.py`) -> inference module (`inference.py`) -> ResNet18 model and exported checkpoint -> prediction and confidence returned to the browser.

- `app.py`: upload validation, Flask route, result rendering and error messages.
- `inference.py`: checkpoint loading, image preprocessing and PyTorch CPU inference.
- `templates/index.html`: upload form and prediction result.
- `static/style.css`: page styling and responsive layout.
- `artifacts/`: selected checkpoint and class mapping.

## 5. Testing evidence to collect for Milestone 3

### A. Parity check (three images)

Use three images from the held-out validation or test data. For each image, calculate the complete probability vector in the notebook and in the application using the same checkpoint and preprocessing. Compare the probability for every class, or at minimum the predicted class and its probability. Record the maximum absolute probability difference and show agreement to 2–3 decimal places.

The application and notebook must both use:
- RGB conversion;
- `Resize((224, 224))`;
- `ToTensor()`;
- ImageNet mean `[0.485, 0.456, 0.406]`;
- ImageNet standard deviation `[0.229, 0.224, 0.225]`;
- `softmax(logits, dim=1)`.

Do not claim parity until you have run and recorded the comparison.

### B. Three unseen inputs

Choose at least three images that were not in AgriFreshNET and were not used for training, validation or testing. Record the source/description, predicted class and confidence. These are qualitative examples, not verified accuracy measurements unless you also know the true labels.

### C. Invalid input

Try uploading a PDF or TXT file. Capture the visible unsupported-file message. Also test an empty submission if possible. The app should display a message rather than crash.

### D. CPU prediction time

The result page reports the model forward-pass time in milliseconds after a warm-up pass. Record your Mac model, Python/PyTorch version, and the displayed time. For a more stable measurement, repeat a single image prediction five times and report the mean. State clearly that the time is for your laptop CPU.

### E. Screenshots

Capture:
1. The upload page before selecting an image.
2. A successful prediction showing the uploaded image, predicted class and confidence.
3. An invalid-file error message.
4. Your parity-check table or terminal output.

## 6. Suggested parity table

| Image | Notebook predicted class | App predicted class | Notebook probability | App probability | Match |
|---|---|---|---:|---:|---|
| parity_1.jpg | Fill after testing | Fill after testing | Fill | Fill | Fill |
| parity_2.jpg | Fill after testing | Fill after testing | Fill | Fill | Fill |
| parity_3.jpg | Fill after testing | Fill after testing | Fill | Fill | Fill |

Do not fill this table with invented results.

## 7. Limitations

This is an educational image-classification prototype. It predicts one of the dataset's 24 labels. Confidence is a model probability, not a calibrated measure of certainty. It cannot determine food safety, detect all forms of spoilage, or guarantee that produce is safe to eat. Results may be affected by lighting, camera angle, image quality, produce variety and domain differences between the dataset and real-world images.

## 8. GitHub

Before pushing:
- Keep the `.pth` checkpoint out of Git if it is large or you do not have permission to redistribute the dataset-derived model.
- If you keep the checkpoint outside GitHub, explain in this README how the marker can obtain it or reproduce the export.
- Do not upload the full AgriFreshNET dataset.
- Include your source code, README, requirements file and screenshots.
- Add your own measured test results and screenshots before submitting.

  
## Model Files

The trained model and class mapping are stored in Google Drive.

[Download Project Artifacts](https://drive.google.com/drive/folders/1ug2whnbf0MwJ94XHmeKER74mI6-2GwpJ?usp=sharing)

Download both files and place them inside the `artifacts` folder before running the application.


Typical Git commands:

```bash
git init
git add app.py inference.py templates static requirements.txt README.md .gitignore
git commit -m "Build Flask fruit freshness classification application"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the URL of your own GitHub repository.
