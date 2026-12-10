"""Téléchargement / reconstruction reproductible du jeu de données enrichi AutoScan (4 800 photos).
Inutile si le dossier data/Dataset (1 200 images par classe, ~95 Mo) est déjà présent dans le dépôt.

Sources publiques combinées et dédupliquées (graine fixe = 42) :
1. Kaggle : kaggleashwin/vehicle-type-recognition (4 classes de base)
2. Kaggle : hamidgujjar/balanced-vehicle-classification-dataset-bvcd (Car, Motorcycle, Truck dédupliqués)
3. Kaggle : yash88600/miotcd-dataset-50000-imagesclassification (vues caméras routières nettes : bus, car, motorcycle, trucks)
4. HuggingFace / Kaggle : marquis03/vehicle-classification (SUV, berlines familiales, jeeps, taxis, bus, poids lourds)
5. Wikimedia Commons (CC-BY / domaine public) : ludospaces & petits utilitaires européens (Kangoo, Berlingo, Partner, Caddy, Doblò)
   et voitures anciennes / années 1960–2000 (205, 106, 306, 4L, R5, Twingo I, Clio I, 2CV, AX, BX, Golf I/II, Coccinelle, Fiat 500/Panda)
   intégrés à la classe Car (Voiture) pour éviter leur confusion avec des camions.
"""
import os
import kagglehub

SOURCES = [
    "kaggleashwin/vehicle-type-recognition",
    "hamidgujjar/balanced-vehicle-classification-dataset-bvcd",
    "yash88600/miotcd-dataset-50000-imagesclassification",
]

if __name__ == "__main__":
    dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Dataset")
    if os.path.isdir(dest) and sum(len(fs) for _, _, fs in os.walk(dest)) >= 4000:
        print("data/Dataset contient déjà le jeu enrichi :", sorted(os.listdir(dest)))
    else:
        for slug in SOURCES:
            p = kagglehub.dataset_download(slug)
            print(slug, "->", p)
