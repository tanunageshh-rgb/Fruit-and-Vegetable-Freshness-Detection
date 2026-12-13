# Milestone 3 PDF report guide (3–5 pages)

Replace every bracketed instruction with your own implementation details and measured evidence. Do not submit invented results.

## Page 1 – Project and model export

**Project:** Deep Learning-Based Fruit and Vegetable Freshness Classification Using AgriFreshNET

Explain that Milestone 2 selected ResNet18 Partial Fine-Tuning using validation Macro F1. The notebook reported validation accuracy 0.986780 and validation Macro F1 0.986733. Clarify that these are validation results, not final test-set results.

List exported artefacts:
- `best_resnet_partial_finetuning.pth` – trained model state dictionary and training metadata.
- `milestone2_class_mapping.json` – ordered class names, class-to-index mapping and selected model name.

Insert a screenshot of the export cell and files.

## Page 2 – Application design and interface

Insert your own architecture diagram:

Browser -> Flask route (`app.py`) -> inference module (`inference.py`) -> ResNet18 checkpoint -> prediction response -> browser.

Explain each component and the image preprocessing: RGB, 224 × 224 resize, tensor conversion and ImageNet normalisation.

Insert screenshots of the upload screen and a successful result showing predicted class and confidence.

## Page 3 – Testing evidence

### Parity check

Insert your measured three-image comparison table. Explain that the same image, checkpoint, class ordering, preprocessing and softmax calculation were used in both environments. State the observed difference and whether the predictions match.

### Unseen inputs

List at least three external images that were not part of the dataset. Include the image/source description, predicted class and confidence. State that these are qualitative demonstrations, not a verified accuracy evaluation.

## Page 4 – Invalid input and CPU timing

Describe the invalid file tested (for example, PDF) and insert a screenshot of the error message.

State the laptop model, CPU, software versions, number of timing repetitions, and measured prediction time. The app's displayed value is the model forward-pass time after warm-up; describe your exact timing method.

## Page 5 – How to run and limitations

Include the exact commands from README:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then state the local URL: `http://127.0.0.1:5000`.

Discuss limitations: dataset-to-real-world domain shift, image quality, confidence not necessarily calibrated, one predicted dataset class only, and not a food-safety tool. Add the GitHub repository URL.

If you need only 3–4 pages, combine the testing and limitation sections while retaining all required evidence.
