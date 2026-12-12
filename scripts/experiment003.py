import numpy as np
from datasets import load_dataset
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
import joblib
import json
from pathlib import Path

print("TERRAVEX AI - EXPERIMENT 003")
print("Loading EuroSAT dataset...")

train = load_dataset("cm93/eurosat", split="train")
val = load_dataset("cm93/eurosat", split="validation")

def extract_features(image):
    image = image.convert("RGB").resize((32, 32))
    arr = np.asarray(image, dtype=np.float32) / 255.0

    features = []

    # RGB colour histograms
    for channel in range(3):
        hist, _ = np.histogram(
            arr[:, :, channel], bins=32, range=(0, 1), density=True
        )
        features.extend(hist)

    # Spatial colour averages
    for row in range(4):
        for col in range(4):
            patch = arr[
                row * 8:(row + 1) * 8,
                col * 8:(col + 1) * 8
            ]
            features.extend(patch.mean(axis=(0, 1)))
            features.extend(patch.std(axis=(0, 1)))

    return np.asarray(features, dtype=np.float32)

print("Extracting training features...")
X_train = np.stack([extract_features(x["image"]) for x in train])
y_train = np.asarray(train["label"])

print("Extracting validation features...")
X_val = np.stack([extract_features(x["image"]) for x in val])
y_val = np.asarray(val["label"])

print("Training SVM...")
model = make_pipeline(
    StandardScaler(),
    SVC(C=3, kernel="rbf", gamma="scale", class_weight="balanced")
)

model.fit(X_train, y_train)
pred = model.predict(X_val)

accuracy = accuracy_score(y_val, pred)
macro_f1 = f1_score(y_val, pred, average="macro")

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

joblib.dump(model, "models/terravex_experiment003_svm.joblib")

metrics = {
    "experiment": "003",
    "model": "SVM with colour histograms and spatial features",
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "training_samples": len(y_train),
    "validation_samples": len(y_val)
}

with open("results/experiment003_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nEXPERIMENT 003 RESULTS")
print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Macro F1: {macro_f1:.4f}")
print("Model saved: models/terravex_experiment003_svm.joblib")
print("Metrics saved: results/experiment003_metrics.json")
