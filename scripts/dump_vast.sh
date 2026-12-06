#!/usr/bin/env bash
# dump_vast.sh — Package checkpoints, ONNX exports, samples, and logs into a tar.gz on Vast.ai.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

OUT="$ROOT/dump_$(date +%Y%m%d_%H%M).tar.gz"
FILES=()
for pattern in "*.pth" "*.onnx" "*.png" "logs/*.log"; do
    for f in $pattern; do
        [ -e "$f" ] && FILES+=("$f")
    done
done

if [ ${#FILES[@]} -eq 0 ]; then
    echo "No checkpoints, ONNX files, samples, or logs found to dump."
    exit 0
fi

tar -czf "$OUT" "${FILES[@]}"
echo "DUMP OK: $OUT"
ls -lh "$OUT"
