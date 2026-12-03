#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/loghub

NAB="ea702d75cc2258d9d7dd35ca8e5e2539d71f3140"
BGL="dd61d0952749ee7963bde24220d1be5ede023033"

if [ ! -d data/NAB/.git ]; then
    git clone --filter=blob:none --sparse --no-checkout \
        https://github.com/numenta/NAB.git data/NAB
fi

git -C data/NAB sparse-checkout set data/realKnownCause labels
git -C data/NAB checkout "$NAB"

curl -fsSL --retry 3 \
    "https://raw.githubusercontent.com/logpai/loghub/${BGL}/BGL/BGL_2k.log_structured.csv" \
    -o data/loghub/BGL_2k.log_structured.csv

sha256sum -c evidence/dataset-SHA256SUMS
