import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib

def extract_features(dataset, name):
    print(f"Preparing {name}: {len(dataset)} images...", flush=True)
    features = []
    labels = []

    for item in dataset:
        image = item["image"].convert("RGB").resize((16, 16))
        array = np.asarray(image, dtype=np.float32).reshape(-1) / 255.0
        features.append(array)
        labels.append(item["label"])

    return np.stack(features), np.asarray(labels)

print("TERRAVEX AI - BASELINE EXPERIMENT", flush=True)

train = load_dataset("cm93/eurosat", split="train")
validation = load_dataset("cm93/eurosat", split="validation")

X_train, y_train = extract_features(train, "training")
X_val, y_val = extract_features(validation, "validation")

print("Training baseline classifier...", flush=True)

model = SGDClassifier(
    loss="log_loss",
    max_iter=30,
    tol=0.001,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_val)

accuracy = accuracy_score(y_val, predictions)
macro_f1 = f1_score(y_val, predictions, average="macro")

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

joblib.dump(model, "models/baseline_sgd.joblib")

metrics = {
    "model": "SGDClassifier",
    "input": "16x16 RGB",
    "training_images": len(y_train),
    "validation_images": len(y_val),
    "validation_accuracy": float(accuracy),
    "validation_macro_f1": float(macro_f1),
    "random_state": 42
}

with open("results/baseline_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nBASELINE RESULTS")
print("Validation accuracy:", round(accuracy * 100, 2), "%")
print("Validation macro F1:", round(macro_f1, 4))
print("Model saved: models/baseline_sgd.joblib")
print("Metrics saved: results/baseline_metrics.json")
