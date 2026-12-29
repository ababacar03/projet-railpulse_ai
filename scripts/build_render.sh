#!/usr/bin/env bash
# Commande de build du service Render, à exécuter depuis la racine du dépôt.
set -euo pipefail

cd "$(dirname "$0")/.."
export RAILPULSE_TRAIN_JOBS="${RAILPULSE_TRAIN_JOBS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

python -m pip install -r requirements.txt
python scripts/train_comparative_models.py \
    --dataset data/raw/sncf_dataset_master_rich_volume_10000plus_processed.csv
python scripts/smoke_test_model.py
python manage.py collectstatic --noinput
python manage.py check
