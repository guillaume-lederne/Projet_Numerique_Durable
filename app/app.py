"""Site AutoScan AI (local). Lancement depuis la racine du projet : python app/app.py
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


@app.route("/")
def index():
    return render_template("index.html", metrics=load_metrics())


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
