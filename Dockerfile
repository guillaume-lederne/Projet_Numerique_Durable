# Conteneur léger CPU pour héberger l'API AutoScan directement sur le NAS Synology DS923+
# (Recommandation de l'audit croisé : supprime le serveur dédié Dell R360, -988 kWh/an / -49 %)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch torchvision pillow numpy flask

COPY config.json .
COPY models/autoscan_mobilenet.pt models/autoscan_mobilenet.pt
COPY results/metrics.json results/metrics.json
COPY src/ src/
COPY app/ app/

EXPOSE 5000
CMD ["python", "app/app.py"]
