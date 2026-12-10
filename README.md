# AutoScan AI — Reconnaissance sobre du type de véhicule

Projet EFREI (`TI516B – Numérique Durable`, 2026–2027).  
AutoScan reconnaît la catégorie d'un véhicule sur une photo (**Bus**, **Voiture**, **Moto**, **Camion**) avec un réseau léger (**MobileNetV3-Small**) tournant uniquement sur **CPU**, sans carte graphique, dimensionné pour **10 000 000 de clients par an** (1 prédiction par client).

## Démarrage rapide (en local)

```bash
pip install -r requirements.txt
python app/app.py
```

Puis ouvrir **http://127.0.0.1:5000** dans le navigateur.

## Reproduire l'entraînement et l'évaluation

```bash
python src/train.py                  # entraîne MobileNetV3-Small (avec arrêt anticipé) -> models/autoscan_mobilenet.pt
python src/evaluate.py               # évalue sur les 60 photos de test -> results/metrics.json & confusion_matrix.png
python src/predict.py image.jpg      # prédiction en ligne de commande sur une photo
```

- **Jeu de données enrichi (4 800 photos, 1 200 par classe, ~90 Mo)** : fusion dédupliquée des jeux publics Kaggle ([`kaggleashwin/vehicle-type-recognition`](https://www.kaggle.com/datasets/kaggleashwin/vehicle-type-recognition), `BVCD`, `MIO-TCD`, `Marquis03`) complétée par des photos libres (Wikimedia Commons) de **ludospaces/petits utilitaires européens** (Kangoo, Berlingo, Partner, Caddy, Doblò) et de **voitures anciennes** (205, 4L, R5, Twingo 1, Clio 1, 2CV, Golf 1/2…) dans la classe `Car` afin d'éliminer les confusions de gabarit avec les camions. Découpage stratifié 70/15/15 reproductible dans `data/splits_kaggle.csv` (`seed = 42`, 3 360 train / 720 val / 720 test).

## Déploiement sur le NAS Synology DS923+ (Docker)

Suite à l'audit croisé, l'API est conteneurisée pour tourner directement sur le NAS déjà allumé 24h/24 (sans serveur dédié) :

```bash
docker compose up -d --build
```

## Optimisations appliquées suite à l'audit croisé

1. **Dépôt & reproductibilité** : ajout de ce `README.md`, livraison explicite du modèle `models/autoscan_mobilenet.pt` et de `data/splits_kaggle.csv`, suppression des fichiers résiduels d'essais antérieurs (`download_roboflow.py`, `data/splits.csv`).
2. **Modèle d'IA (`src/train.py`, `config.json`)** : conservation de **MobileNetV3-Small** pré-entraîné (**93,3 %** d'accuracy test contre 78,3 % pour le premier CNN maison, **12× moins d'énergie** à l'entraînement) et ajout d'un **arrêt anticipé (`early_stopping_patience = 5`)** qui coupe automatiquement les époques inutiles dès stabilisation de la validation (−40 % de temps et d'énergie d'entraînement).
3. **Site web (`app/templates/index.html`)** : maintien du score **EcoIndex A (89/100)** (~175 Ko, 0 framework JS, 0 police externe) et ajout du **redimensionnement de l'image en `224 × 224 px` directement dans le navigateur** (`<canvas>` WebP) avant envoi à `/api/predict` (~12–15 Ko envoyés au lieu de ~414 Ko en moyenne, soit **~4 To de transfert réseau évités par an** sur 10 M de prédictions).
4. **Infrastructure (`Dockerfile`, `docker-compose.yml`, `infra/infrastructure_autoscan.xlsx`)** : ajout des puissances électriques dans le tableur et mutualisation de l'API dans un conteneur Docker sur le **NAS Synology DS923+** à la place du serveur dédié Dell PowerEdge R360 (occupé à seulement ~1,3 % d'un cœur), permettant d'économiser **988 kWh/an (−49 % sur tout le parc)**, **130 € HT/an**, **51 kg CO₂e/an** d'usage, ainsi que **2 775 € TTC** d'achat et **~300 kg CO₂e** de fabrication.
