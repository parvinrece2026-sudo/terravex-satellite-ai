import numpy as np
import joblib
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix

print("TERRAVEX AI - EXPERIMENT 003 CLASS-WISE EVALUATION")

ds = load_dataset("cm93/eurosat", split="validation")

def extract_features(image):
    image = image.convert("RGB").resize((32, 32))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    features = []

    for channel in range(3):
        hist, _ = np.histogram(
            arr[:, :, channel], bins=32, range=(0, 1), density=True
        )
        features.extend(hist)

    for row in range(4):
        for col in range(4):
            patch = arr[row*8:(row+1)*8, col*8:(col+1)*8]
            features.extend(patch.mean(axis=(0, 1)))
            features.extend(patch.std(axis=(0, 1)))

    return np.asarray(features, dtype=np.float32)

X = np.stack([extract_features(item["image"]) for item in ds])
y = np.asarray(ds["label"])

model = joblib.load("models/terravex_experiment003_svm.joblib")
pred = model.predict(X)

print("\nCLASS-WISE RESULTS")
print(classification_report(
    y, pred,
    target_names=ds.features["label"].names,
    digits=3,
    zero_division=0
))

print("CONFUSION MATRIX")
print(confusion_matrix(y, pred))
