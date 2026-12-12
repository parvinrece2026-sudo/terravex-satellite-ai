import numpy as np
import joblib
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
import json

print("TERRAVEX AI - FINAL TEST EVALUATION")

ds = load_dataset("cm93/eurosat", split="test")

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

print("Extracting test features...")
X_test = np.stack([extract_features(item["image"]) for item in ds])
y_test = np.asarray(ds["label"])

model = joblib.load("models/terravex_experiment003_svm.joblib")
pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)
macro_f1 = f1_score(y_test, pred, average="macro")

print("\nFINAL TEST RESULTS")
print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Macro F1: {macro_f1:.4f}")

print("\nCLASS-WISE REPORT")
print(classification_report(
    y_test, pred,
    target_names=ds.features["label"].names,
    digits=3,
    zero_division=0
))

with open("results/experiment003_test_metrics.json", "w") as f:
    json.dump({
        "experiment": "003",
        "split": "test",
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "test_samples": len(y_test)
    }, f, indent=4)

print("\nSaved: results/experiment003_test_metrics.json")
