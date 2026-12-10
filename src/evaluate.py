"""Évaluation du modèle sauvegardé sur le jeu de test (jamais vu pendant l'entraînement).
Lancement : python src/evaluate.py
Produit : results/metrics.json, results/classification_report.txt,
          results/confusion_matrix.png, results/training_curves.png, results/test_predictions.csv
"""
import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ROOT, VehicleDataset, eval_transform, load_config  # noqa: E402
from predict import Predictor  # noqa: E402


def main():
    cfg = load_config()
    if cfg.get("num_threads"):
        torch.set_num_threads(cfg["num_threads"])
    res = os.path.join(ROOT, "results")
    pred = Predictor()
    classes = pred.classes
    fr = [cfg["classes_fr"][c] for c in classes]
    ds = VehicleDataset(cfg, "test", eval_transform(cfg["image_size"]))

    n = len(classes)
    cm = np.zeros((n, n), dtype=int)
    rows = []
    t0 = time.perf_counter()
    for item in ds.items:
        r = pred.predict(os.path.join(ROOT, item["path"]))
        cm[classes.index(item["label"]), classes.index(r["classe"])] += 1
        rows.append([item["path"], cfg["classes_fr"][item["label"]], r["classe_fr"], r["confiance"]])
    per_img_ms = (time.perf_counter() - t0) / len(ds.items) * 1000

    acc = np.trace(cm) / cm.sum()
    report, per_class = [], {}
    report.append(f"{'classe':<12}{'précision':>10}{'rappel':>10}{'f1':>8}{'n':>5}")
    for i, c in enumerate(fr):
        p = cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rc = cm[i, i] / cm[i, :].sum()
        f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        per_class[c] = {"precision": round(p, 3), "recall": round(rc, 3), "f1": round(f1, 3),
                        "support": int(cm[i, :].sum())}
        report.append(f"{c:<12}{p:>10.3f}{rc:>10.3f}{f1:>8.3f}{cm[i, :].sum():>5}")
    report.append(f"\nExactitude (accuracy) test : {acc:.3f} sur {cm.sum()} images")
    report.append(f"Temps moyen d'inférence CPU (chargement image compris) : {per_img_ms:.1f} ms/image")
    print("\n".join(report))
    with open(os.path.join(res, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")

    hist_path = os.path.join(res, "history.json")
    hist = json.load(open(hist_path)) if os.path.exists(hist_path) else {}
    with open(os.path.join(res, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"test_accuracy": round(float(acc), 4), "per_class": per_class,
                   "confusion_matrix": cm.tolist(), "labels": fr,
                   "inference_ms_per_image_cpu": round(per_img_ms, 1),
                   "best_val_acc": hist.get("best_val_acc"),
                   "best_epoch": hist.get("best_epoch"),
                   "stopped_epoch": hist.get("stopped_epoch"),
                   "max_epochs": hist.get("max_epochs"),
                   "training_time_s": hist.get("training_time_s")}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(res, "test_predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "vrai", "predit", "confiance"])
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n), fr)
    ax.set_yticks(range(n), fr)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(f"Matrice de confusion (test, accuracy {acc:.0%})")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(res, "confusion_matrix.png"), dpi=150)

    if hist.get("history"):
        h = hist["history"]
        ep = [e["epoch"] for e in h]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(ep, [e["train_loss"] for e in h], label="train")
        axes[0].plot(ep, [e["val_loss"] for e in h], label="validation")
        axes[0].set_title("Perte")
        axes[1].plot(ep, [e["train_acc"] for e in h], label="train")
        axes[1].plot(ep, [e["val_acc"] for e in h], label="validation")
        axes[1].set_title("Exactitude")
        for a in axes:
            a.set_xlabel("Époque")
            a.legend()
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(res, "training_curves.png"), dpi=150)


if __name__ == "__main__":
    main()