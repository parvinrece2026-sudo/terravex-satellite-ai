---
license: mit
tags:
- satellite-imagery
- land-cover-classification
- computer-vision
- eurosat
- svm
---

# TERRAVEX AI

## Satellite Image Land-Cover Classification

TERRAVEX AI is an experimental satellite image classification project that identifies land-cover categories from RGB satellite images.

## Problem

Understanding land-cover patterns from satellite imagery can support environmental monitoring, land-use analysis and geographic research.

## Model

The selected model is a Support Vector Machine (SVM) classifier using engineered image features.

Feature extraction includes:

- RGB colour histograms.
- Spatial colour averages.
- Spatial colour standard deviations.

Images are resized to 32 x 32 RGB pixels before feature extraction.

## Dataset

EuroSAT (`cm93/eurosat`)

- Total images: 27,000
- Training images: 21,600
- Validation images: 2,700
- Test images: 2,700
- Number of classes: 10

## Supported Classes

1. Forest
2. River
3. Highway
4. AnnualCrop
5. SeaLake
6. HerbaceousVegetation
7. Industrial
8. Residential
9. PermanentCrop
10. Pasture

## Experimental Results

Final untouched test split:

| **Metric** | **Result** |
| ---------- | ---------- |
| Accuracy   | 81.81%     |
| Macro F1   | 0.8102     |

Validation results:

| **Metric** | **Result** |
| ---------- | ---------- |
| Accuracy   | 83.85%     |
| Macro F1   | 0.8320     |

## Limitations

- Highway classification is the weakest category.
- The model was evaluated on EuroSAT imagery.
- Performance on Indian satellite imagery has not been independently validated.
- This is a classical machine-learning model, not a fine-tuned neural network.
- Predictions should not be treated as authoritative geographic information.

## Setup and Installation

### Requirements

- Python 3.10 or later
- Git

### Clone the Repository

```bash
git clone https://github.com/parvinrece2026-sudo/terravex-satellite-ai.git
cd terravex-satellite-ai
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage

Run the prediction script from the project root:

```powershell
python .\scripts\predict.py path\to\satellite_image.jpg
```

## Project Structure

- `models/`: Trained model artifacts.
- `scripts/`: Training, evaluation and prediction scripts.
- `results/`: Experimental metrics.
- `docs/`: Project documentation.

## Reproducibility

The training and evaluation scripts are maintained in the project repository. The selected model is saved as a Joblib artifact.

## License

MIT

## Desktop Application Demo

TERRAVEX AI includes a local desktop interface built with Python Tkinter.

### Launch the Application

Run from the project root:

```powershell
python .\scripts\terravex_app.py
```

### How to Use

1. Click **Choose Satellite Image**.
2. Select a satellite image.
3. Click **Predict Land Cover**.
4. View the predicted land-cover category.

### Manual Demo Report

See [DEMO_TEST_REPORT.md](https://github.com/parvinrece2026-sudo/terravex-satellite-ai/blob/main/docs/DEMO_TEST_REPORT.md) for selected image predictions and observed results.
