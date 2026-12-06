#!/usr/bin/env bash
# vast_start.sh — Launch wwebtvmedia training in a detached tmux session on Vast.ai.
#
# Usage:
#   ./scripts/vast_start.sh image [--vae-epochs 15 --drift-epochs 30]
#   ./scripts/vast_start.sh code  [--data data/code_pairs.jsonl --epochs 100]
#   ./scripts/vast_start.sh both
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

MODE="${1:-image}"
shift || true
EXTRA_ARGS="$*"

SESSION="wwebtv_train"
mkdir -p logs
LOG_FILE="$ROOT/logs/train.log"

tmux kill-session -t "$SESSION" 2>/dev/null || true

case "$MODE" in
    image)
        CMD="python3 -u main.py train-image $EXTRA_ARGS"
        ;;
    code)
        CMD="python3 -u main.py train-code $EXTRA_ARGS"
        ;;
    riscv)
        CMD="python3 -u generate_riscv_dataset.py --limit 200 --scale 1000 --workers 8 --out data/riscv_binary_pairs.jsonl && python3 -u main.py train-code --data data/riscv_binary_pairs.jsonl --epochs 200 --rl-epochs 5 $EXTRA_ARGS && python3 -u riscv_emu.py test"
        ;;
    both)
        CMD="python3 -u main.py train-image && python3 -u main.py train-code"
        ;;
    *)
        echo "Unknown mode: $MODE (expected: image | code | riscv | both)" >&2
        exit 1
        ;;
esac

echo "Launching '$CMD' in tmux session '$SESSION'..."
tmux new-session -d -s "$SESSION" "cd '$ROOT' && { $CMD; } 2>&1 | tee -a '$LOG_FILE'"

echo "Training started!"
echo "  Attach logs : tmux attach -t $SESSION"
echo "  Tail log    : tail -f $LOG_FILE"
