# TERRAVEX AI - Manual Demo Test Report

## Project
Satellite Image Land-Cover Classification

## Model
Experiment 003 - SVM with RGB histograms and spatial colour features.

## Dataset
EuroSAT - cm93/eurosat

## Manual Demo Results

| Actual Class | Predicted Class | Result |
|---|---|---|
| SeaLake | SeaLake | Correct |
| Forest | Forest | Correct |
| Residential | Residential | Correct |
| Highway | Industrial | Incorrect |
| AnnualCrop | Pasture | Incorrect |
| River | River | Correct |
| Industrial | Highway | Incorrect |
| PermanentCrop | PermanentCrop | Correct |
| Pasture | Pasture | Correct |

## Manual Demo Summary
- Correct: 6
- Incorrect: 3
- Tested examples: 9
- Observed accuracy: 66.67%
- Not yet manually tested: HerbaceousVegetation

## Official Evaluation
- Validation accuracy: 83.85%
- Test accuracy: 81.81%
- Test macro F1-score: 0.8102

## Limitations
The manual demo uses selected examples from the EuroSAT test split.
Its accuracy is not an independent evaluation.
Highway and Industrial were confused in these examples.
The model has not been validated on Indian satellite imagery.
This is a classical machine-learning SVM model, not a deep-learning model.
