#!/usr/bin/env bash
# scripts/quickstart_hf_rv64.sh — Install dependencies, fetch the latest ONNX &
# checkpoint from Hugging Face (webtvmedianet/wwebtvmedia), test the RV64IM
# emulator, and run PyTorch + ONNX inference checks.
#
# Usage:
#   ./scripts/quickstart_hf_rv64.sh
#   ./scripts/quickstart_hf_rv64.sh --skip-download
#   HF_REPO=webtvmedianet/wwebtvmedia ./scripts/quickstart_hf_rv64.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

HF_REPO="${HF_REPO:-webtvmedianet/wwebtvmedia}"
SKIP_DOWNLOAD=0
for arg in "$@"; do
    case "$arg" in
        --skip-download) SKIP_DOWNLOAD=1 ;;
        -h|--help)
            echo "Usage: $0 [--skip-download]"
            echo "  HF_REPO=$HF_REPO"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

echo "=== 1/4 Installing / verifying Python environment ==="
if [ ! -d ".venv" ]; then
    ./setup.sh
fi
PY="$ROOT/.venv/bin/python"
if ! "$PY" -c "import onnxruntime, torch" >/dev/null 2>&1; then
    "$ROOT/.venv/bin/pip" install -r requirements.txt -q
fi

if [ "$SKIP_DOWNLOAD" -eq 0 ]; then
    echo "=== 2/4 Downloading latest ONNX & checkpoint from Hugging Face ($HF_REPO) ==="
    if command -v hf >/dev/null 2>&1; then
        hf download "$HF_REPO" wwebtvmedia_code_generator.onnx --local-dir "$ROOT"
        hf download "$HF_REPO" code_checkpoint.pth --local-dir "$ROOT"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$HF_REPO" wwebtvmedia_code_generator.onnx --local-dir "$ROOT"
        huggingface-cli download "$HF_REPO" code_checkpoint.pth --local-dir "$ROOT"
    else
        "$ROOT/.venv/bin/pip" install -q huggingface_hub
        "$PY" -c "
from huggingface_hub import hf_hub_download
for fname in ('wwebtvmedia_code_generator.onnx', 'code_checkpoint.pth'):
    hf_hub_download(repo_id='$HF_REPO', filename=fname, local_dir='$ROOT')
"
    fi
else
    echo "=== 2/4 Skipping Hugging Face download (--skip-download) ==="
fi

echo "=== 3/4 Running RV64IM emulator self-test ==="
"$PY" riscv_emu.py test

echo "=== 4/4 Running inference, ONNX parity, and binary execution tests ==="
"$PY" scripts/test_inference_and_binary.py --ckpt "$ROOT/code_checkpoint.pth"
"$PY" main.py generate-riscv --ckpt "$ROOT/code_checkpoint.pth" --prompt "rv64: gcd of a and b" --a0 48 --a1 18 --best-of 3
"$PY" main.py inspect-riscv --ckpt "$ROOT/code_checkpoint.pth" --prompt "rv64: gcd of a and b" --a0 48 --a1 18 --trace-limit 12

echo "All install, Hugging Face ONNX/checkpoint, emulator, and inference checks passed!"
