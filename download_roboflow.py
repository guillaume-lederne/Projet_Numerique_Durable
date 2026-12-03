"""Télécharge un jeu de données de classification Roboflow et le prépare pour AutoScan AI.

1. pip install roboflow
2. Renseigner WORKSPACE (voir l'URL du projet sur roboflow.com) et la clé API dans
   la variable d'environnement ROBOFLOW_API_KEY (ne pas l'écrire dans le code) :
      Windows (PowerShell) : $env:ROBOFLOW_API_KEY="votre_cle"
      macOS / Linux        : export ROBOFLOW_API_KEY="votre_cle"
3. Depuis la racine du projet : python data/download_roboflow.py
4. Puis : python src/train.py  et  python src/evaluate.py
"""
import json
import os
import shutil

from roboflow import Roboflow

WORKSPACE = "VOTRE_WORKSPACE"          # ex. l'identifiant dans https://app.roboflow.com/<workspace>/...
PROJECT = "classification-of-vehicles"  # partie avant le "/" dans model_id
VERSION = 9                             # partie après le "/" dans model_id

def find_root():
    """Trouve la racine du projet (dossier contenant config.json), où que soit placé ce script."""
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (here, os.path.dirname(here), os.path.join(here, "autoscan_ai")):
        if os.path.exists(os.path.join(cand, "config.json")):
            return cand
    raise SystemExit("config.json introuvable : placez ce script dans le dossier autoscan_ai "
                     "(ou dans autoscan_ai/data).")


ROOT = find_root()
DEST = os.path.join(ROOT, "data", "Dataset_roboflow")
EXTS = (".jpg", ".jpeg", ".png")



rf = Roboflow(api_key=os.environ["1ssHg8tH3ssRqCjg1P7A"])
dataset = rf.workspace(WORKSPACE).project(PROJECT).version(VERSION).download(
    "folder", location=os.path.join(ROOT, "data", "roboflow_export"), overwrite=True)

# Roboflow fournit train/valid/test/<classe>/ : on regroupe tout en data/Dataset_roboflow/<classe>/
# car notre code refait son propre découpage 70/15/15 reproductible (graine fixe).
if os.path.exists(DEST):
    shutil.rmtree(DEST)
for split in ("train", "valid", "test"):
    split_dir = os.path.join(dataset.location, split)
    if not os.path.isdir(split_dir):
        continue
    for cls in os.listdir(split_dir):
        src_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(src_dir):
            continue
        out = os.path.join(DEST, cls)
        os.makedirs(out, exist_ok=True)
        for f in os.listdir(src_dir):
            if f.lower().endswith(EXTS):
                shutil.copy(os.path.join(src_dir, f), os.path.join(out, f"{split}_{f}"))

classes = sorted(os.listdir(DEST))
counts = {c: len(os.listdir(os.path.join(DEST, c))) for c in classes}
print("Classes et nombre d'images :", counts)

# Mise à jour de la configuration : nouveau dossier, nouvelles classes, nouveau découpage
cfg_path = os.path.join(ROOT, "config.json")
with open(cfg_path, encoding="utf-8") as f:
    cfg = json.load(f)
cfg["data_dir"] = "data/Dataset_roboflow"
cfg["classes"] = classes
cfg["classes_fr"] = {c: cfg.get("classes_fr", {}).get(c, c) for c in classes}  # à traduire à la main si besoin
with open(cfg_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
split_csv = os.path.join(ROOT, "data", "splits.csv")
if os.path.exists(split_csv):
    os.remove(split_csv)  # sera recréé au prochain entraînement
print("config.json mis à jour. Lancez maintenant : python src/train.py")