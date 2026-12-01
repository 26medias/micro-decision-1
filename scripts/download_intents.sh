#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/banking77 data/clinc150
for split in train test; do
  curl -fLsS --retry 3 "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/$split.csv" -o "data/banking77/$split.csv"
done
curl -fLsS --retry 3 https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json -o data/clinc150/full.json
