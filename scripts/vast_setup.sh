#!/usr/bin/env bash
# vast_setup.sh — Automated dependency installation for Vast.ai PyTorch containers.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

echo "Installing system dependencies..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git tmux rsync gcc-riscv64-unknown-elf binutils-riscv64-unknown-elf qemu-user gcc-riscv64-linux-gnu || \
    apt-get install -y -qq git tmux rsync gcc-riscv64-unknown-elf binutils-riscv64-unknown-elf qemu-user

echo "Installing Python dependencies (reusing container PyTorch if present)..."
python3 -m pip install --upgrade pip -q
python3 -m pip install -r requirements.txt -q

mkdir -p logs data
chmod +x scripts/vast_setup.sh scripts/vast_start.sh scripts/dump_vast.sh

echo "Setup complete in $ROOT."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
