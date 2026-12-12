import argparse
import numpy as np
import joblib
from PIL import Image
from pathlib import Path

CLASSES = [
    "Forest",
    "River",
    "Highway",
    "AnnualCrop",
    "SeaLake",
    "HerbaceousVegetation",
    "Industrial",
    "Residential",
    "PermanentCrop",
    "Pasture"
]

MODEL_PATH = Path("models/terravex_experiment003_svm.joblib")

def extract_features(image):
    image = image.convert("RGB").resize((32, 32))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    features = []

    for channel in range(3):
        hist, _ = np.histogram(
            arr[:, :, channel],
            bins=32,
            range=(0, 1),
            density=True
        )
        features.extend(hist)

    for row in range(4):
        for col in range(4):
            patch = arr[
                row * 8:(row + 1) * 8,
                col * 8:(col + 1) * 8
            ]
            features.extend(patch.mean(axis=(0, 1)))
            features.extend(patch.std(axis=(0, 1)))

    return np.asarray(features, dtype=np.float32).reshape(1, -1)

def main():
    parser = argparse.ArgumentParser(
        description="TERRAVEX AI satellite image classifier"
    )
    parser.add_argument("image", help="Path to a satellite image")
    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    with Image.open(image_path) as image:
        features = extract_features(image)

    prediction = int(model.predict(features)[0])

    print("\nTERRAVEX AI PREDICTION")
    print("----------------------")
    print(f"Image: {image_path.name}")
    print(f"Predicted land-cover class: {CLASSES[prediction]}")
    print("----------------------")
    print("Model: Experiment 003 SVM")

if __name__ == "__main__":
    main()
