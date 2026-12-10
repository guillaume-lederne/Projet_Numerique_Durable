"""Site AutoScan AI. Lancement depuis la racine du projet : python app/app.py
puis ouvrir http://127.0.0.1:5000
"""
import io
import json
import os
import sys
import time

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from predict import Predictor  # noqa: E402

app = Flask(__name__)
app.json.sort_keys = False  # garde les probabilités triées de la plus forte à la plus faible
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 Mo max par image
predictor = Predictor()


def load_metrics():
    path = os.path.join(ROOT, "results", "metrics.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


N_PARAMS = sum(p.numel() for p in predictor.model.parameters())
IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "img")
IMG_FILES = [f for f in os.listdir(IMG_DIR) if f.endswith(".webp")] if os.path.isdir(IMG_DIR) else []
IMG_KB = round(sum(os.path.getsize(os.path.join(IMG_DIR, f)) for f in IMG_FILES) / 1024)


@app.route("/")
def index():
    metrics = load_metrics()
    weakest = None
    if metrics.get("per_class"):
        name, stats = min(metrics["per_class"].items(), key=lambda kv: kv[1]["f1"])
        weakest = {"name": name, **stats}
    return render_template(
        "index.html",
        metrics=metrics,
        weakest=weakest,
        img_kb=IMG_KB,
        img_count=len(IMG_FILES),
        classes=list(dict.fromkeys(predictor.classes_fr.get(c, c) for c in predictor.classes)),
        n_params=f"{N_PARAMS:,}".replace(",", " "),
        arch=predictor.arch,
        image_size=predictor.image_size,
        static_site=app.config.get("STATIC_SITE"),  # renseigné par build_static.py uniquement
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify({"erreur": "Image trop lourde : 10 Mo maximum."}), 413


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API d'inférence : POST multipart avec le champ 'image'. Renvoie du JSON."""
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"erreur": "Aucune image envoyée (champ 'image')."}), 400
    try:
        img = Image.open(io.BytesIO(file.read()))
        img.load()
    except (UnidentifiedImageError, OSError):
        return jsonify({"erreur": "Fichier illisible : envoyez une image JPG ou PNG."}), 400
    t0 = time.perf_counter()
    result = predictor.predict(img)
    result["temps_inference_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
