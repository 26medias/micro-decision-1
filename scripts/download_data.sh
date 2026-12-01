#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
revision=c67699e13d0ae25e35b77165a4b6b079bedc8aba
release=release-v2-redistributable
url="https://huggingface.co/datasets/ZefanCai/Open-Jev/resolve/$revision"
destination="$root/data/open-jev/$release"
mkdir -p "$destination"
temporary=$(mktemp -d "$destination/.download.XXXXXXXX")
trap 'rm -rf -- "$temporary"' EXIT

for document in README.md THIRD_PARTY_NOTICES.md; do
    curl --fail --silent --show-error --location --retry 3 "$url/$document" -o "$temporary/$document"
done
for split in train validation calibration test ood; do
    file="$split.jsonl.gz"
    curl --fail --silent --show-error --location --retry 3 "$url/raw/$release/$file" -o "$temporary/$file"
    gzip -t "$temporary/$file"
done

for file in "$temporary"/*; do
    mv -- "$file" "$destination/"
done
