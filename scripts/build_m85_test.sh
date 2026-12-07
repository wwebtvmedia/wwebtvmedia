#!/usr/bin/env bash
set -euo pipefail

# Build bare-metal Cortex-M85 test ELF & raw binary (requires arm-none-eabi-gcc >= 13)
CC="${ARM_GCC:-arm-none-eabi-gcc}"
OBJCOPY="${ARM_OBJCOPY:-arm-none-eabi-objcopy}"

if ! command -v "$CC" >/dev/null 2>&1; then
    echo "Error: $CC not found. Install arm-none-eabi-gcc (>= 13 for -mcpu=cortex-m85)." >&2
    exit 1
fi

OUT_DIR="${1:-build_m85}"
mkdir -p "$OUT_DIR"

"$CC" \
    -mcpu=cortex-m85 \
    -mthumb \
    -O2 \
    -ffreestanding \
    -nostdlib \
    -Wall -Wextra \
    -T tests/m85_baremetal/linker_m85.ld \
    tests/m85_baremetal/test_m85.c \
    -o "$OUT_DIR/test_m85.elf"

"$OBJCOPY" -O binary "$OUT_DIR/test_m85.elf" "$OUT_DIR/test_m85.bin"
echo "Built $OUT_DIR/test_m85.elf and $OUT_DIR/test_m85.bin"
