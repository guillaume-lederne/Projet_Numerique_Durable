"""Prédiction sur une image. Utilisé par le site et en ligne de commande :
python src/predict.py chemin/vers/image.jpg
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ROOT, eval_transform, load_config, open_rgb  # noqa: E402
from model import build_model  # noqa: E402


class Predictor:
    def __init__(self, model_path=None):
        cfg = load_config()
        self.classes_fr = cfg["classes_fr"]
        ckpt = torch.load(model_path or os.path.join(ROOT, cfg["model_path"]), map_location="cpu")
        self.classes = ckpt["classes"]
        self.arch = ckpt.get("arch", "cnn")
        self.model = build_model(self.arch, len(self.classes), ckpt["dropout"], pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.image_size = ckpt["image_size"]
        self.transform = eval_transform(self.image_size)

    @torch.no_grad()
    def predict(self, image):
        """image : chemin, fichier ouvert ou objet PIL. Renvoie la classe et les probabilités."""
        img = image if hasattr(image, "convert") else open_rgb(image)
        x = self.transform(img.convert("RGB")).unsqueeze(0)
        probs = torch.softmax(self.model(x), dim=1)[0].tolist()
        ranking = sorted(zip(self.classes, probs), key=lambda t: t[1], reverse=True)
        best, p = ranking[0]
        return {
            "classe": best,
            "classe_fr": self.classes_fr.get(best, best),
            "confiance": round(p, 4),
            "probabilites": {self.classes_fr.get(c, c): round(v, 4) for c, v in ranking},
        }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage : python src/predict.py image.jpg")
    pred = Predictor()
    for path in sys.argv[1:]:
        r = pred.predict(path)
        print(f"{path} -> {r['classe_fr']} ({r['confiance']:.1%})  {r['probabilites']}")
