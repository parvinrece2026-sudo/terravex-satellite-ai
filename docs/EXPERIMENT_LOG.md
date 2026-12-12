# TERRAVEX AI - Experiment Log

## Dataset
- Name: EuroSAT
- Total images: 27,000
- Training: 21,600
- Validation: 2,700
- Test: 2,700
- Classes: 10

## Experiment comparison

| Experiment | Model | Test Accuracy | Test Macro F1 |
|---|---|---:|---:|
| 001 | SGD | 32.96% | 0.2839 |
| 002 | Scaled SGD | 31.59% | 0.3327 |
| 003 | SVM with colour histograms and spatial features | 81.81% | 0.8102 |

## Selected model
Experiment 003

- Test accuracy: 81.81%
- Test macro F1: 0.8102
- Validation accuracy: 83.85%
- Validation macro F1: 0.8320
- Model: models/terravex_experiment003_svm.joblib

## Limitations
- Highway is the weakest test category (F1: 0.578).
- Results are measured on EuroSAT imagery.
- Performance on Indian satellite imagery has not been independently established.
- The selected model is a classical SVM, not a fine-tuned deep-learning model.

## Evaluation policy
The test split is reserved for final evaluation.
Do not use it for further model tuning.
