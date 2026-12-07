---
language:
  - en
  - code
license: mit
library_name: pytorch
tags:
  - cortex-m85
  - armv8.1-m
  - thumb2
  - binary-generation
  - onnx
  - flow-matching
  - vae
  - differentiable-svg
pipeline_tag: text-generation
---

# wwebtvmedia (`cortexm85` branch)

**wwebtvmedia** (`cortexm85` branch) targets **ARM Cortex-M85 (`ARMv8.1-M` Thumb / Thumb-2)** binary generation, emulation, and interactive testing, alongside the PyTorch/ONNX generative pipelines:

1. **ARM Cortex-M85 (`ARMv8.1-M`) Emulator & Binary Sandbox (`cortexm85_emu.py`)** — Pure-Python 16/32-bit Thumb-2 emulator (`0x1000_0000` RWX code arena, `0x2000_0000` SRAM/stack, AAPCS `r0`/`r1` arguments, `r0` return, `bx lr` / `pop {pc}` return, `SDIV`/`UDIV`/`MUL`/`MLS`, `UsageFault`/`MemManage`/`Watchdog` traps, execution trace, and opcode histogram).
2. **Local ONNX / Raw-Binary Cortex-M85 Tool Generator (`scripts/m85_local_onnx_toolgen.py`)** — Zero-PyTorch, zero-`gcc` (`onnxruntime` + `numpy`) script for synthesizing/registering Thumb-2 `.bin` tools with 2-byte halfword constraints and verifying them in `CortexM85Emulator`.
3. **Interactive Cortex-M85 Web Test Platform (`scripts/test_platform.py`)** — Zero-dependency local web UI (`http://127.0.0.1:8080`) for Thumb-2 hex emulation, multi-vector testing, ONNX prompt-to-binary generation, disassembly, register/trace inspection, and kernel benchmarking.
4. **Text-Conditioned Image Generator & Differentiable SVG Vectorizer (`main.py`, `svg_fit.py`)** — Latent Rectified Flow Matching + VAE and pure-PyTorch differentiable ellipse rasterizer.

---

## Target Architecture (`ARMv8.1-M` Cortex-M85)

| Property | Specification |
|---|---|
| **Architecture** | ARM Cortex-M85 (`ARMv8.1-M` Thumb / Thumb-2) |
| **Instruction Encoding** | Mixed **16-bit & 32-bit little-endian** halfword-aligned Thumb-2 |
| **ABI / Calling Convention** | AAPCS — arguments in `r0`, `r1`; return value in `r0` |
| **Return Sentinel** | `lr` (`r14`) initialized to `0xFFFF_FFFC \| 1`; exits via `bx lr` (`0x4770`) or `pop {..., pc}` |
| **Code Arena** | `0x1000_0000` (64 KB `RWX`), initial `PC = 0x1000_0000` |
| **SRAM / Stack** | `0x2000_0000` (64 KB `RW`), initial `SP = 0x2000_FF00` |

### Recommended Physical Cortex-M85 Targets

| Board / Target | MCU / SoC | Core | Notes |
|---|---|---|---|
| **Renesas EK-RA8D1 / EK-RA8M1** | R7FA8D1BH / R7FA8M1AH | Cortex-M85 @ 480 MHz (Helium MVE) | 2 MB Flash, 1 MB SRAM + external SDRAM; official Renesas FSP |
| **Alif Semiconductor Ensemble E7 DevKit** | AE722F80F55D5 | Dual Cortex-M55 + Cortex-M85 + Ethos-U55 | High-performance edge AI + bare-metal M85 kernel offloading |
| **ARM MPS3 FPGA / Corstone-310 FVP** | SSE-310 | Cortex-M85 + Ethos-U55 | Reference `0x1000_0000` / `0x2000_0000` memory-map target |

---

## Quickstart & Testing

```bash
# Build Cortex-M85 (prompt, bin_hex) training corpus from compiled C kernels & train
python3 generate_m85_dataset.py --scale 500 --workers 8 --out data/m85_binary_pairs.jsonl
python3 main.py train-code --data data/m85_binary_pairs.jsonl --epochs 200

# Run Cortex-M85 emulator self-test and unit tests
python3 cortexm85_emu.py test
python3 -m unittest discover -s tests -v

# Register & verify a Cortex-M85 Thumb-2 kernel (e.g. gcd(r0, r1))
python3 scripts/m85_local_onnx_toolgen.py \
    --hex 002906d090fbf1f202fb110208461146f6e77047 --name gcd_m85 --r0 48 --r1 18 --expect 6

# Start the interactive Cortex-M85 web test platform
python3 scripts/test_platform.py --host 127.0.0.1 --port 8080
```
