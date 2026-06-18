# AI-Generated Image Detection Using Computer Vision and Image Forensics

## Overview

This project detects whether an image is a real photograph or an AI-generated image using handcrafted image-forensics features and classical machine learning.

The system extracts a set of forensic indicators from images, including texture, frequency-domain, wavelet, noise, edge, sharpness, and intensity-based features. These features are then used by machine learning models to classify images as either real or AI-generated.

The final deployed model is an XGBoost classifier trained on a balanced dataset containing 1,000 images.

## Dataset

The dataset contains:

* 1,000 images
* 500 real images
* 500 AI-generated images

After preprocessing and feature extraction, each image is represented by 45 engineered forensic features.

## Feature Engineering

The following feature groups are extracted:

| Feature Group                          | Count |
| -------------------------------------- | ----- |
| Sharpness                              | 1     |
| Local Binary Patterns (LBP)            | 10    |
| Gray-Level Co-occurrence Matrix (GLCM) | 6     |
| FFT Frequency Features                 | 3     |
| Wavelet Features                       | 16    |
| Noise Residual Features                | 3     |
| Edge Features                          | 1     |
| Intensity Statistics                   | 5     |
| Total                                  | 45    |

## Model Development

The following models were trained and evaluated:

* Logistic Regression
* Random Forest
* XGBoost

### Final Model Performance

| Metric    | Value  |
| --------- | ------ |
| Accuracy  | 0.8200 |
| Precision | 0.8265 |
| Recall    | 0.8100 |
| F1 Score  | 0.8182 |
| ROC-AUC   | 0.8920 |

The XGBoost model achieved the best overall performance and was selected as the final model.

## Project Structure

```text
ai-image-detector/

data/
├── raw/
├── interim/
├── processed/
└── splits/

models/
├── logistic_regression.joblib
├── random_forest.joblib
└── xgboost.joblib

reports/
├── feature_matrix_report.md
├── train_test_split_report.md
├── model_training_report.md
├── model_evaluation_report.md
└── figures/

src/
├── api/
├── features/
├── preprocessing/
├── train_models.py
├── evaluate_models.py
└── predict_single_image.py

uploads/
```

## Running a Single Prediction

Activate the virtual environment:

```bash
aidvenv\Scripts\activate
```

Run:

```bash
python src/predict_single_image.py path/to/image.jpg
```

Expected output:

```text
Prediction: ai
Confidence: 0.91
```

or

```text
Prediction: real
Confidence: 0.87
```

## Running the API

Start the FastAPI server:

```bash
uvicorn src.api.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

Use the `/predict` endpoint to upload an image and receive a prediction.

Example response:

```json
{
  "prediction": "ai",
  "confidence": 0.91
}
```

## Dependencies

Main libraries used in the project:

* Python
* FastAPI
* XGBoost
* Scikit-Learn
* NumPy
* Pandas
* OpenCV
* Pillow
* Scikit-Image
* PyWavelets
* Joblib

Install dependencies:

```bash
pip install -r requirements.txt
```

## Notes

This project uses handcrafted forensic features rather than deep neural network image embeddings. The goal is to build an interpretable image-forensics pipeline and demonstrate a complete machine learning workflow from data preparation through deployment.

The reported evaluation metrics are based on a held-out test set and should not be interpreted as guarantees of performance on all image sources or future generative models.
