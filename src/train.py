"""Entraînement du CNN AutoScan AI.
Lancement depuis la racine du projet : python src/train.py
"""
import json
import os
import random
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ROOT, VehicleDataset, eval_transform, load_config, train_transform  # noqa: E402
from model import build_model, count_parameters  # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    # Couches gelées (modèle pré-entraîné) : on fige aussi leurs statistiques de normalisation
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    return loss_sum / total, correct / total


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    if cfg.get("num_threads"):  # 0 = tous les cœurs disponibles
        torch.set_num_threads(cfg["num_threads"])
    # GPU NVIDIA utilisé automatiquement s'il est disponible (PyTorch CUDA installé), sinon CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Calcul sur : {device} ({torch.get_num_threads()} threads CPU)")
    size = cfg["image_size"]

    train_ds = VehicleDataset(cfg, "train", train_transform(size))
    val_ds = VehicleDataset(cfg, "val", eval_transform(size))
    g = torch.Generator().manual_seed(cfg["seed"])
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=g)
    val_dl = DataLoader(val_ds, batch_size=cfg["batch_size"])
    print(f"Images : train={len(train_ds)} val={len(val_ds)}")

    arch = cfg.get("arch", "cnn")
    model = build_model(arch, len(cfg["classes"]), cfg["dropout"]).to(device)
    print(f"Modèle : {arch} - paramètres : {count_parameters(model, False):,} "
          f"dont entraînables : {count_parameters(model):,}")
    # Pondération des classes (inverse de leur fréquence) pour compenser le déséquilibre
    counts = Counter(item["label"] for item in train_ds.items)
    print("Images d'entraînement par classe :", dict(counts))
    weights = torch.tensor([len(train_ds) / (len(cfg["classes"]) * counts[c]) for c in cfg["classes"]],
                           dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    if hasattr(model, "features") and hasattr(model, "classifier") and arch != "cnn":
        feat_params = [p for p in model.features.parameters() if p.requires_grad]
        head_params = [p for p in model.classifier.parameters() if p.requires_grad]
        param_groups = [
            {"params": feat_params, "lr": cfg["learning_rate"] * 0.3},
            {"params": head_params, "lr": cfg["learning_rate"]},
        ]
    else:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg["learning_rate"]}]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    history, best_acc, best_loss = [], 0.0, float("inf")
    patience = cfg.get("early_stopping_patience", 0)
    no_improve = 0
    best_epoch = 0
    model_path = os.path.join(ROOT, cfg["model_path"])
    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, criterion, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        improved_loss = va_loss < best_loss - 5e-4
        if va_acc > best_acc or (va_acc == best_acc and va_loss <= best_loss):
            best_acc = va_acc
            best_epoch = epoch
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "classes": cfg["classes"],
                        "arch": arch, "image_size": size, "dropout": cfg["dropout"], "epoch": epoch}, model_path)
        if improved_loss:
            best_loss = va_loss
            no_improve = 0
        else:
            no_improve += 1
        print(f"Époque {epoch:02d}/{cfg['epochs']}  train {tr_loss:.3f}/{tr_acc:.2%}  val {va_loss:.3f}/{va_acc:.2%}")
        if patience and no_improve >= patience:
            print(f"Arrêt anticipé (early stopping) à l'époque {epoch}/{cfg['epochs']} "
                  f"(meilleur modèle conservé : époque {best_epoch}, val {best_acc:.2%})")
            break

    duration = time.time() - t0
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "history.json"), "w") as f:
        json.dump({"history": history, "best_val_acc": best_acc, "best_epoch": best_epoch,
                   "stopped_epoch": len(history), "max_epochs": cfg["epochs"],
                   "training_time_s": round(duration, 1)}, f, indent=2)
    print(f"Meilleure précision validation : {best_acc:.2%}  -  durée {duration:.0f} s")
    print(f"Modèle sauvegardé : {model_path}")


if __name__ == "__main__":
    main()