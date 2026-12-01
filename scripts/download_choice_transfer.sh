#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p data/choice-transfer
cd data/choice-transfer
base=https://huggingface.co/datasets
bfcl="$base/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
curl -fsSL --retry 3 "$bfcl/BFCL_v3_multiple.json" -o bfcl.json
curl -fsSL --retry 3 "$bfcl/possible_answer/BFCL_v3_multiple.json" -o bfcl-labels.json
curl -fsSL --retry 3 "$base/aps/super_glue/resolve/3de24cf8022e94f4ee4b9d55a6f539891524d646/copa/validation-00000-of-00001.parquet" -o copa.parquet
curl -fsSL --retry 3 "$base/allenai/openbookqa/resolve/388097ea7776314e93a529163e0fea805b8a6454/additional/test-00000-of-00001.parquet" -o openbook.parquet
curl -fsSL --retry 3 "$base/tau/commonsense_qa/resolve/94630fe30dad47192a8546eb75f094926d47e155/data/validation-00000-of-00001.parquet" -o csqa.parquet
sha256sum -c ../../benchmarks/choice-transfer/data.sha256
