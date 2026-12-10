"""Construit la version statique du site dans docs/ (hébergée par GitHub Pages).

Le modèle est exporté en ONNX et tourne directement dans le navigateur du visiteur
(onnxruntime-web) : pas de serveur Python, et l'image ne quitte pas l'appareil.
Lancement depuis la racine du projet : python build_static.py
"""
import json
import os
import shutil
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "docs")
sys.path.insert(0, os.path.join(ROOT, "app"))
import app as site  # noqa: E402


def export_onnx(path):
    pred = site.predictor
    size = pred.image_size
    x = torch.randn(1, 3, size, size)
    torch.onnx.export(pred.model, (x,), path, input_names=["image"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    # Vérifie que l'ONNX donne les mêmes sorties que PyTorch
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = pred.model(x).numpy()
    out = sess.run(None, {"image": x.numpy()})[0]
    diff = float(np.abs(out - ref).max())
    print(f"ONNX exporté : {os.path.getsize(path) / 1e6:.1f} Mo, écart max avec PyTorch = {diff:.2e}")
    assert diff < 1e-3, "l'export ONNX ne correspond pas au modèle PyTorch"


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    shutil.copytree(os.path.join(ROOT, "app", "static"), os.path.join(OUT, "static"))
    export_onnx(os.path.join(OUT, "model.onnx"))

    pred = site.predictor
    model_info = {
        "classes": [pred.classes_fr.get(c, c) for c in pred.classes],
        "image_size": pred.image_size,
    }
    site.app.config["STATIC_SITE"] = json.dumps(model_info, ensure_ascii=False)
    html = site.app.test_client().get("/").get_data(as_text=True)
    # Chemins relatifs : le site est servi sous /<nom-du-dépôt>/ par GitHub Pages
    html = html.replace('"/static/', '"static/').replace('href="/"', 'href="./"')
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    open(os.path.join(OUT, ".nojekyll"), "w").close()
    print(f"Site statique écrit dans {OUT}")


if __name__ == "__main__":
    main()
