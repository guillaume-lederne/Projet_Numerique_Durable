"""(Re)télécharge le jeu de données depuis Kaggle et le place dans data/Dataset.
Inutile si le dossier data/Dataset est déjà fourni dans l'archive.
Lancement depuis la racine du projet : python data/download_data.py
"""
import os
import shutil

import kagglehub

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Dataset")

path = kagglehub.dataset_download("kaggleashwin/vehicle-type-recognition")
src = os.path.join(path, "Dataset")
if os.path.exists(DEST):
    shutil.rmtree(DEST)
shutil.copytree(src, DEST)
# Harmonisation du nom de dossier (la source utilise "motorcycle" en minuscules)
if os.path.isdir(os.path.join(DEST, "motorcycle")):
    os.rename(os.path.join(DEST, "motorcycle"), os.path.join(DEST, "Motorcycle"))
print("Données copiées dans", DEST, "->", sorted(os.listdir(DEST)))
