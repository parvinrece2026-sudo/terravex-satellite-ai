import json
from pathlib import Path

import numpy as np
import joblib
from datasets import load_dataset
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score

def extract(dataset):
    X, y = [], []
    for item in dataset:
        image = item["image"].convert("RGB").resize((16, 16))
        X.append(np.asarray(image, dtype=np.float32).reshape(-1) / 255.0)
        y.append(item["label"])
    return np.stack(X), np.asarray(y)

print("TERRAVEX AI - BASELINE EXPERIMENT 002")

train = load_dataset("cm93/eurosat", split="train")
validation = load_dataset("cm93/eurosat", split="validation")

print("Extracting training features...")
X_train, y_train = extract(train)
print("Extracting validation features...")
X_val, y_val = extract(validation)

model = make_pipeline(
    StandardScaler(),
    SGDClassifier(
        loss="log_loss",
        max_iter=300,
        tol=0.001,
        early_stopping=True,
        n_iter_no_change=8,
        random_state=42,
        n_jobs=-1
    )
)

print("Training improved classifier...")
model.fit(X_train, y_train)

predictions = model.predict(X_val)
accuracy = accuracy_score(y_val, predictions)
macro_f1 = f1_score(y_val, predictions, average="macro")

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

joblib.dump(model, "models/baseline_sgd_v2.joblib")

metrics = {
    "experiment": "002",
    "model": "StandardScaler + SGDClassifier",
    "validation_accuracy": float(accuracy),
    "validation_macro_f1": float(macro_f1),
    "training_images": len(y_train),
    "validation_images": len(y_val),
    "random_state": 42
}

with open("results/baseline_v2_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nEXPERIMENT 002 RESULTS")
print("Validation accuracy:", round(accuracy * 100, 2), "%")
print("Validation macro F1:", round(macro_f1, 4))
print("Model saved: models/baseline_sgd_v2.joblib")
print("Metrics saved: results/baseline_v2_metrics.json")
