import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from pathlib import Path
import joblib
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import extract_features, CLASSES, MODEL_PATH

class TerraVexApp:
    def __init__(self, root):
        self.root = root
        self.root.title("TERRAVEX AI - Satellite Image Classifier")
        self.root.geometry("750x650")
        self.root.configure(bg="#101827")
        self.image_path = None
        self.photo = None

        tk.Label(
            root, text="TERRAVEX AI",
            font=("Arial", 26, "bold"),
            fg="#55D6BE", bg="#101827"
        ).pack(pady=(20, 5))

        tk.Label(
            root, text="Satellite Image Land-Cover Classification",
            font=("Arial", 12),
            fg="white", bg="#101827"
        ).pack(pady=5)

        self.preview = tk.Label(
            root, text="Upload a satellite image to begin",
            font=("Arial", 13), fg="#CBD5E1",
            bg="#1E293B", width=55, height=15
        )
        self.preview.pack(pady=20)

        tk.Button(
            root, text="Choose Satellite Image",
            command=self.choose_image,
            font=("Arial", 12, "bold"),
            bg="#2563EB", fg="white",
            padx=20, pady=10
        ).pack(pady=8)

        tk.Button(
            root, text="Predict Land Cover",
            command=self.predict,
            font=("Arial", 12, "bold"),
            bg="#059669", fg="white",
            padx=20, pady=10
        ).pack(pady=8)

        self.result = tk.Label(
            root, text="Prediction will appear here",
            font=("Arial", 17, "bold"),
            fg="#55D6BE", bg="#101827"
        )
        self.result.pack(pady=18)

        tk.Label(
            root, text="Model: Experiment 003 SVM | Dataset: EuroSAT",
            font=("Arial", 9), fg="#94A3B8", bg="#101827"
        ).pack(side="bottom", pady=15)

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Choose a satellite image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not path:
            return

        try:
            with Image.open(path) as img:
                img.verify()
            self.image_path = Path(path)

            with Image.open(path) as img:
                img = img.convert("RGB")
                img.thumbnail((480, 300))
                self.photo = ImageTk.PhotoImage(img)

            self.preview.configure(image=self.photo, text="")
            self.result.configure(text="Image selected. Click Predict.")
        except Exception as exc:
            self.image_path = None
            messagebox.showerror("Image error", str(exc))

    def predict(self):
        if self.image_path is None:
            messagebox.showwarning("Choose an image", "Please upload an image first.")
            return

        try:
            if not MODEL_PATH.is_file():
                raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

            model = joblib.load(MODEL_PATH)

            with Image.open(self.image_path) as img:
                features = extract_features(img)

            prediction = int(model.predict(features)[0])
            self.result.configure(
                text=f"Predicted Land Cover: {CLASSES[prediction]}"
            )
        except Exception as exc:
            messagebox.showerror("Prediction error", str(exc))

if __name__ == "__main__":
    root = tk.Tk()
    app = TerraVexApp(root)
    root.mainloop()
