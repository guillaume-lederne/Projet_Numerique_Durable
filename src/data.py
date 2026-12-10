"""Chargement des données, découpage reproductible et transformations."""
import csv
import json
import os
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTS = (".jpg", ".jpeg", ".png")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_config():
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def make_split(cfg, out_csv=None):
    """Découpage stratifié 70/15/15 avec graine fixe, enregistré dans le CSV indiqué par la config
    (data/splits_kaggle.csv par défaut). S'il existe déjà, on le réutilise tel quel."""
    out_csv = out_csv or os.path.join(ROOT, cfg.get("splits_csv", "data/splits_kaggle.csv"))
    if os.path.exists(out_csv):
        return out_csv
    rng = random.Random(cfg["seed"])
    rows = []
    for label in cfg["classes"]:
        folder = os.path.join(ROOT, cfg["data_dir"], label)
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(EXTS))
        rng.shuffle(files)
        n = len(files)
        n_train = round(n * cfg["split"]["train"])
        n_val = round(n * cfg["split"]["val"])
        for i, f in enumerate(files):
            part = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            rows.append((os.path.join(cfg["data_dir"], label, f), label, part))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split"])
        w.writerows(rows)
    return out_csv


def eval_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def train_transform(size):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def open_rgb(path):
    img = Image.open(path)
    if img.mode in ("P", "RGBA", "LA"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        return bg
    return img.convert("RGB")


class VehicleDataset(Dataset):
    def __init__(self, cfg, split, transform):
        csv_path = make_split(cfg)
        self.classes = cfg["classes"]
        with open(csv_path, encoding="utf-8") as f:
            self.items = [r for r in csv.DictReader(f) if r["split"] == split]
        self.transform = transform
        # Cache mémoire : chaque photo est décodée et réduite une seule fois (gain de temps CPU)
        self.cache = {}
        self.cache_size = int(cfg["image_size"] * 1.25)

    def _load(self, path):
        if path not in self.cache:
            img = open_rgb(os.path.join(ROOT, path))
            img.thumbnail((self.cache_size, self.cache_size))
            self.cache[path] = img
        return self.cache[path]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        img = self._load(r["path"])
        return self.transform(img), self.classes.index(r["label"])