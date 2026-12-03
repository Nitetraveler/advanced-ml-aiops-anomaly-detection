# Reproducibility guide

Author: Tariq Hussain

## Prerequisites

Ubuntu 24.04, Python 3.12, Docker Engine, Git, curl and jq.
Recommended: 2 CPU cores, 8 GiB RAM and 30 GiB disk.

## Installation

    git clone https://github.com/Nitetraveler/advanced-ml-aiops-anomaly-detection.git ~/aiops-lab
    cd ~/aiops-lab
    sudo apt-get install -y python3.12-venv git curl jq
    bash tools/install_dependencies.sh
    bash tools/restore_datasets.sh
    source env.sh

The original validator expects the ~/aiops-lab location.

## Experiment tracking

    mkdir -p mlflow
    sudo docker run -d --name mlflow \
      -p 127.0.0.1:5000:5000 \
      -v "$LAB_HOME/mlflow:/mlflow" \
      ghcr.io/mlflow/mlflow:v2.16.2 \
      mlflow server --host 0.0.0.0 --port 5000 \
      --backend-store-uri sqlite:////mlflow/mlflow.db \
      --artifacts-destination /mlflow/artifacts

## Training and evaluation

    python src/eda.py
    python src/train_baseline.py
    python src/tune.py
    python src/explain.py
    python src/autoencoder.py
    python src/logs_clf.py
    python src/logs_leakage_audit.py
    python src/challenge.py

The submitted snapshot includes the original threshold sensitivity
experiments and their execution evidence.

## Serving

In a separate activated terminal:

    mlflow models serve \
      -m "models:/machine-temp-anomaly@champion" \
      -h 127.0.0.1 -p 5001 --env-manager local

## Integrity

Before regenerating artifacts:

    sha256sum -c evidence/SHA256SUMS

The manifest verifies the submitted snapshot.
Retraining creates new experiment identifiers and artifacts.

Only deserialize trusted model files.

## Data provenance

NAB: https://github.com/numenta/NAB
Loghub: https://github.com/logpai/loghub

Pinned upstream revisions are recorded in restore_datasets.sh.
Raw datasets are excluded. Review upstream licensing terms
before redistribution or commercial use.
