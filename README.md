# AgriFreshNET – Live Fruit and Vegetable Freshness Detection System

## 1. Project Overview

AgriFreshNET is a deep learning-based web application developed to identify fruits and vegetables and classify their freshness conditions using a live camera.

The system uses a trained ResNet18 deep learning model developed with PyTorch and integrated into a Flask web application.

Users can open the website, enable their device camera, and show a fruit or vegetable to the camera. The captured image is processed by the trained model, which predicts the corresponding produce category and freshness condition.

The application displays the prediction and its confidence score through a user-friendly web interface.

The project is designed as an educational prototype demonstrating how deep learning models can be deployed in a practical web-based application.

## 2. Project Objectives

The main objectives of this project are:

- To develop a deep learning model for fruit and vegetable freshness classification.
- To integrate the trained ResNet18 model into a Flask web application.
- To implement live camera functionality for capturing produce images.
- To classify supported fruits and vegetables into their dataset freshness categories.
- To display prediction results and confidence scores.
- To demonstrate the deployment of a trained deep learning model outside the original Jupyter Notebook environment.
- To evaluate the application through practical testing.

## 3. Dataset Description

The project uses the AgriFreshNET Freshness and Shelf-Life dataset.

The dataset contains eight produce categories:

| No. | Produce category | Type |
|---|---|---|
| 1 | Banana | Fruit |
| 2 | Bitter melon | Vegetable |
| 3 | Cucumber | Vegetable |
| 4 | Orange | Fruit |
| 5 | Papaya | Fruit |
| 6 | Tomato | Fruit |
| 7 | Eggplant (Aubergine) | Vegetable |
| 8 | Pineapple | Fruit |

The exported class mapping contains 24 dataset classes representing freshness categories for the supported produce.

The application uses the exact class labels exported from the Milestone 2 notebook.

## 4. Deep Learning Model

### Selected Model: ResNet18 Partial Fine-Tuning

The project uses ResNet18 with partial fine-tuning.

The model was selected based on its validation Macro F1 performance during the Milestone 2 model comparison.

**Recorded validation performance:**

- Validation Accuracy: 0.986780
- Validation Macro F1: 0.986733

These values represent validation performance from the notebook. They should not be interpreted as independent real-world testing accuracy.

### Model Export Files

The trained model and class mapping are:

- `best_resnet_partial_finetuning.pth`
- `milestone2_class_mapping.json`

Both files are required for the application to load the model and produce predictions.

## 5. Main Application Features

### Live Camera Detection

The website provides a live camera interface that allows users to show supported fruits and vegetables to their device camera.

The captured camera image is sent to the Flask backend for prediction.

### Freshness Classification

The trained model predicts a freshness-related class from the 24 classes represented in the dataset.

### Prediction Confidence

The application displays the model's confidence score alongside the predicted class.

The confidence score represents the model's output probability and is not a guarantee of prediction correctness.

### Web-Based Interface

The application provides a browser-based interface developed using Flask, HTML, CSS and JavaScript.

### Local CPU Inference

The trained PyTorch model runs locally on the computer's CPU without requiring an online prediction service.

## 6. Application Screenshots

The following section demonstrates the live camera application.

Replace the image filenames below with your actual screenshots.

### 6.1 Website Homepage

![AgriFreshNET Homepage](<img width="1470" height="956" alt="Screenshot 2026-12-14 at 9 52 44 AM" src="https://github.com/user-attachments/assets/a4e14983-688f-45ef-a98e-92b2e9bb70c6" />
g)

### 6.2 Live Camera Interface

![Live Camera Interface](<img width="504" height="317" alt="image" src="https://github.com/user-attachments/assets/abc13fb2-bf75-4fc5-962a-d3a9f24e3bee" />
)

### 6.3 Fresh Produce Prediction 1

![Fresh Produce Prediction](<img width="2940" height="1912" alt="Image 16-12-26 at 12 02 AM" src="https://github.com/user-attachments/assets/7859beef-4f1d-4411-89f7-012ccfdf3fff" />

)

### 6.4 Fresh Produce Prediction 2

![Rotten Produce Prediction](<img width="504" height="328" alt="image" src="https://github.com/user-attachments/assets/dc002352-2aed-4d24-bfdf-a2a6e2f8b5ee" />
)

## 7. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| Torchvision | Image preprocessing and model utilities |
| ResNet18 | Image classification model |
| Flask | Web application backend |
| HTML | Web page structure |
| CSS | Website styling |
| JavaScript | Browser camera functionality and interactions |
| Pillow | Image processing |

## 8. Application Architecture

The application follows this workflow:

1. The user opens the AgriFreshNET website in a browser.
2. The user allows camera permission.
3. The browser accesses the device camera.
4. A camera frame is captured and sent to the Flask backend.
5. The Flask application processes the incoming image.
6. The inference module loads and uses the trained ResNet18 model.
7. The model predicts one of the supported dataset classes.
8. The application returns the predicted class and confidence score.
9. The website displays the result to the user.

**Application workflow:**

Browser camera → JavaScript camera capture → Flask application → Inference module → ResNet18 model → Prediction result → Browser display.

## 9. Project Structure

The project is organised as follows:

```text
Fruit_Freshness_Detection/
│
├── app.py
├── inference.py
├── requirements.txt
├── README.md
│
├── artifacts/
│   ├── best_resnet_partial_finetuning.pth
│   └── milestone2_class_mapping.json
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   └── script.js
│
└── screenshots/
    ├── homepage.png
    ├── live_camera.png
    ├── fresh_prediction.png
    └── rotten_prediction.png
```

The filenames and structure should match the actual files in the submitted repository.

## 10. Model Files and Google Drive

The trained PyTorch model and class mapping file are stored in Google Drive because the model checkpoint is too large for a normal GitHub browser upload.

**Download the required model files here:**

[Download AgriFreshNET Model Files](https://drive.google.com/drive/folders/1ug2whnbf0MwJ94XHmeKER74mI6-2GwpJ?usp=sharing)

Download both files and place them inside the `artifacts/` folder.

The required filenames are:

1. `best_resnet_partial_finetuning.pth`
2. `milestone2_class_mapping.json`

Both files must be present before running the application.

## 11. Installation and Setup

### Step 1: Clone the GitHub repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd YOUR_PROJECT_FOLDER
```

### Step 2: Create a virtual environment

For macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install the required packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Download the model files

Download both files from the Google Drive link in Section 10.

Place them inside the `artifacts/` folder.

### Step 5: Start the Flask application

```bash
python3 app.py
```

### Step 6: Open the website

Open your browser and visit:

http://127.0.0.1:5000

Allow camera access when the browser requests permission.

The live camera interface can then be used to capture and classify supported fruits and vegetables.

To stop the application, press `Control + C` in the VS Code terminal.

## 12. Testing and Evaluation

The application should be evaluated through the following tests as part of Milestone 3.

### 12.1 Notebook-to-Application Parity Testing

Three identical images should be tested using the original notebook and the deployed web application.

The predicted classes and probabilities should be compared using the same trained checkpoint, class mapping and image preprocessing.

### 12.2 Unseen Image Testing

At least three images that were not included in the model's training, validation or testing data should be used to evaluate its behaviour on independent images.

The predicted classes and confidence scores should be recorded.

### 12.3 Invalid Input Testing

The application should be tested with invalid or unsupported inputs to verify that appropriate error messages are displayed.

### 12.4 CPU Inference Time

The model's prediction time should be measured on the local computer CPU.

The actual testing results, screenshots and measurements should be documented in the Milestone 3 report.

## 13. Limitations

AgriFreshNET is an educational image-classification prototype.

The model can classify images into the 24 classes represented in its training data. It is not a general-purpose object detector and does not recognise every possible fruit, vegetable or object.

Unsupported objects may still receive one of the known class predictions.

Prediction confidence does not guarantee correctness. Results may be affected by lighting conditions, camera angle, image quality, background and differences between training images and real-world produce.

The application must not be used to determine whether food is safe to eat.

## 14. Future Improvements

Possible future improvements include:

- Expanding the dataset with additional fruit and vegetable categories.
- Improving performance on real-world camera images.
- Adding more robust handling of unsupported objects.
- Improving the user interface and prediction display.
- Evaluating the model on a larger independent dataset.

## 15. Conclusion

AgriFreshNET demonstrates the deployment of a deep learning-based fruit and vegetable freshness classification model into a live camera web application.

By integrating a ResNet18 model with PyTorch and Flask, the project provides an interactive
