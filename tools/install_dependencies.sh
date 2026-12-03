#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install pip==24.2

python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    'torch==2.4.1+cpu'

python -m pip install -r requirements.lock
python -m pip check
