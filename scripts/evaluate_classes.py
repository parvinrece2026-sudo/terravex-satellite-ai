import numpy as np
from datasets import load_dataset
from sklearn.metrics import classification_report
import joblib

print("TERRAVEX AI - CLASS-WISE EVALUATION")

ds = load_dataset("cm93/eurosat", split="validation")
X, y = [], []

for item in ds:
    image = item["image"].convert("RGB").resize((16, 16))
    X.append(np.asarray(image, dtype=np.float32).reshape(-1) / 255.0)
    y.append(item["label"])

X = np.stack(X)
y = np.asarray(y)

model = joblib.load("models/baseline_sgd_v2.joblib")
predictions = model.predict(X)

print(classification_report(
    y,
    predictions,
    target_names=ds.features["label"].names,
    digits=3,
    zero_division=0
))
