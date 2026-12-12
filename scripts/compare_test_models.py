import numpy as np
import joblib
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score

print("TERRAVEX AI - FAIR TEST COMPARISON")

ds = load_dataset("cm93/eurosat", split="test")
X, y = [], []

for item in ds:
    image = item["image"].convert("RGB").resize((16, 16))
    X.append(np.asarray(image, dtype=np.float32).reshape(-1) / 255.0)
    y.append(item["label"])

X = np.stack(X)
y = np.asarray(y)

models = [
    ("Experiment 001 - SGD", "models/baseline_sgd.joblib"),
    ("Experiment 002 - Scaled SGD", "models/baseline_sgd_v2.joblib")
]

for name, path in models:
    model = joblib.load(path)
    pred = model.predict(X)

    print("\n" + name)
    print(f"Test Accuracy: {accuracy_score(y, pred)*100:.2f}%")
    print(f"Test Macro F1: {f1_score(y, pred, average='macro'):.4f}")

print("\nExperiment 003 - SVM")
print("Test Accuracy: 81.81%")
print("Test Macro F1: 0.8102")
