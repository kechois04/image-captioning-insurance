"""
Flask backend for Damage Classification UI
Charge un modèle ResNet18 (.pth) et expose :
  POST /predict  → retourne la classe + probabilités
  GET  /         → sert l'interface web
"""

import io
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from pathlib import Path

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
CLASSES      = ["cracks", "humidity", "peeling_spalling"]
MODEL_PATH   = "resnet18_damage.pth"   # ← Mettre ici le .pth exporté depuis Colab
IMG_SIZE     = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

LABELS_FR = {
    "cracks":           "Fissures",
    "humidity":         "Humidité / Moisissures",
    "peeling_spalling": "Écaillage / Décollement",
}

LABELS_DESC = {
    "cracks":           "Des fissures structurelles ont été détectées sur la surface.",
    "humidity":         "Des traces d'humidité ou de moisissures ont été détectées.",
    "peeling_spalling": "Un écaillage ou décollement de la peinture a été détecté.",
}

LABELS_COLOR = {
    "cracks":           "#ef4444",
    "humidity":         "#3b82f6",
    "peeling_spalling": "#f59e0b",
}

LABELS_ICON = {
    "cracks":           "🔴",
    "humidity":         "💧",
    "peeling_spalling": "🟡",
}

# ─────────────────────────────────────────
# DEVICE & TRANSFORMS
# ─────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device: {DEVICE}")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# ─────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────
def build_resnet18(num_classes: int):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes),
    )
    return model


model = None

def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        print(f"[WARN] Model file '{MODEL_PATH}' not found. Using random weights (demo mode).")
        model = build_resnet18(len(CLASSES))
    else:
        print(f"[INFO] Loading model from '{MODEL_PATH}'...")
        model = build_resnet18(len(CLASSES))
        state = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state)
        print("[INFO] Model loaded successfully.")

    model.to(DEVICE)
    model.eval()


# ─────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────
app = Flask(__name__, static_folder=".", static_url_path="")


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Cannot open image: {str(e)}"}), 400

    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = model(tensor)
        probs = F.softmax(out, dim=1)[0].cpu().numpy()

    pred_idx   = int(probs.argmax())
    pred_class = CLASSES[pred_idx]
    confidence = float(probs[pred_idx])

    results = [
        {
            "class":      cls,
            "label_fr":   LABELS_FR[cls],
            "probability": round(float(probs[i]) * 100, 1),
            "color":      LABELS_COLOR[cls],
        }
        for i, cls in enumerate(CLASSES)
    ]
    results.sort(key=lambda x: x["probability"], reverse=True)

    return jsonify({
        "prediction":  pred_class,
        "label_fr":    LABELS_FR[pred_class],
        "description": LABELS_DESC[pred_class],
        "confidence":  round(confidence * 100, 1),
        "color":       LABELS_COLOR[pred_class],
        "icon":        LABELS_ICON[pred_class],
        "all_classes": results,
    })


@app.route("/status")
def status():
    return jsonify({
        "model_loaded": model is not None,
        "model_file":   MODEL_PATH,
        "model_exists": os.path.exists(MODEL_PATH),
        "device":       str(DEVICE),
        "classes":      CLASSES,
    })


if __name__ == "__main__":
    load_model()
    print("[INFO] Server starting at http://localhost:5000")
    app.run(debug=False, host="0.0.0.0", port=5000)
