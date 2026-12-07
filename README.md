---
language:
  - en
  - code
license: mit
library_name: pytorch
tags:
  - riscv
  - rv64im
  - binary-generation
  - code-generation
  - reinforcement-learning
  - reinforce
  - flow-matching
  - vae
  - onnx
  - differentiable-svg
pipeline_tag: text-generation
---

# wwebtvmedia

**wwebtvmedia** is a compact, end-to-end generative AI laboratory trainable on a single GPU (or rented Vast.ai instances) featuring:

1. **Direct RISC-V 64-bit (`RV64IM`) Binary Emission + RL** — A byte-level causal Transformer (`CodeGenerator`, ~10.8M parameters) that generates raw 32-bit little-endian RISC-V machine code directly from natural-language prompts, verified in-the-loop by a built-in pure-Python `RV64IM` SoC emulator (`riscv_emu.py`) and fine-tuned with KL-anchored REINFORCE (`train-riscv-rl`).
2. **Text-Conditioned Image Generator** — A prompt-conditioned VAE + latent Rectified Flow Matching (`DriftNetwork` with EMA and RK4 ODE integration) trained on CIFAR-10 with synthetic captions, exported as a single dynamic-batch ONNX graph (`wwebtvmedia_image_generator.onnx`).
3. **Byte-Level Code Generator with KV-Cache & ONNX Export** — Autoregressive O(n) KV-cache decoding and stateful ONNX export (`wwebtvmedia_code_generator.onnx`) verified bit-exact against PyTorch greedy decoding.
4. **Differentiable SVG Vectorizer (`svg_fit.py`)** — Pure-PyTorch differentiable ellipse rasterizer optimizing vector primitives against target images or LLM-generated SVGs.

---

## Target Chip & ISA Architecture (`RV64IM`)

The binary code generator targets the **RISC-V 64-bit `RV64IM`** instruction set architecture (ISA) under the **LP64** ABI (`-march=rv64im -mabi=lp64`):

| Property | Specification |
|---|---|
| **Architecture / XLEN** | RISC-V 64-bit (`RV64I` base integer + `M` integer multiply/divide) |
| **Instruction Encoding** | Fixed-width **32-bit (4-byte) little-endian** words (no `C` compressed 16-bit instructions) |
| **ABI / Calling Convention** | `lp64` — arguments in `a0` (`x10`), `a1` (`x11`); return value in `a0` (`x10`) |
| **Return Sentinel** | `ra` (`x1`) initialized to `0xFFFF_FFFF_FFFF_FFFC`; function exits via `ret` (`jalr x0, 0(ra)`, bytes `67 80 00 00`) |
| **Supported Extensions** | `RV64I` (arithmetic, shifts, branches, `JAL`/`JALR`, `LB`/`LH`/`LW`/`LD`, `SB`/`SH`/`SW`/`SD`, `LUI`, `AUIPC`, `*W` 32-bit word ops) + `M` (`MUL`, `MULH`, `MULHSU`, `MULHU`, `DIV`, `DIVU`, `REM`, `REMU`, `MULW`, `DIVW`, `DIVUW`, `REMW`, `REMUW`) |

### Asymmetric SoC Arena Memory Map & PMP Model

`riscv_emu.py` models an asymmetric SoC worker sandbox with Physical Memory Protection (PMP) bounds and a cycle watchdog:

| Region | Base Address | Size | Permissions | Purpose |
|---|---|---|---|---|
| **Dynamic Code Arena** | `0x8010_0000` | 64 KB (`0x1_0000`) | `RWX` | Loaded generated RV64IM machine code; initial `PC = 0x8010_0000` |
| **Shared Mailbox / Stack** | `0x8100_0000` | 64 KB (`0x1_0000`) | `RW` | Worker stack (`sp` initialized at `0x8100_FF00`) and shared data |
| **Trap & Watchdog** | — | 200,000 cycles | — | Captures `mcause`, `mepc`, `mtval` (illegal instruction `mcause=2`, misaligned fetch/load/store, PMP read/write faults `mcause=5/7`) |

---

## Proposed Hardware Boards & Virtual Targets

Because `RV64IM` is a strict subset of `RV64GC` (`RV64IMAFDC`), any standard 64-bit RISC-V Linux or bare-metal core can execute the generated binaries natively (placed at an executable buffer or wrapped in an ELF/flat-binary harness).

### Recommended Development Boards

| Board | SoC / Core | ISA | RAM / Notes | Best Use Case |
|---|---|---|---|---|
| **StarFive VisionFive 2** | JH7110 (4× SiFive U74) | `RV64GC` | 4–8 GB LPDDR4 | Full Linux + `gcc`/`qemu` host & native execution of generated kernels |
| **Milk-V Duo / Duo 256M** | Sophgo CV1800B / SG2002 (XuanTie C906) | `RV64GC` | 64–256 MB | Ultra-low-cost (~$5–$10) edge SBC for asymmetric SoC worker offloading |
| **Sipeed LicheeRV Nano** | Sophgo SG2002 (XuanTie C906) | `RV64GC` | 256 MB | Compact embedded RISC-V Linux/RTOS target |
| **Kendryte K230 (CanMV-K230)** | Dual-core XuanTie C908 | `RV64GC` | 512 MB–1 GB | High-performance edge AI + RV64 worker experiments |
| **SiFive HiFive Premier P550 / Unmatched** | EIC7700X / FU740 | `RV64GC` | 8–32 GB | Workstation-class RISC-V development & benchmarking |
| **FPGA Soft-Core (VexRiscv64 / Rocket / CVA6)** | Lattice ECP5 / Xilinx Artix-7 | `RV64IM` | Configurable BRAM/DDR | Exact hardware match for pure `RV64IM` + custom `0x8010_0000` / `0x8100_0000` PMP arena |

### Virtual Targets

- **Built-in `RV64Emulator` (`riscv_emu.py`)**: Zero-dependency pure-Python RV64IM interpreter with cycle counting, PMP bounds checking, and trap reporting.
- **QEMU (`qemu-riscv64` / `qemu-system-riscv64 -machine virt`)**: Standard QEMU `virt` machine places DRAM starting at `0x8000_0000`, aligning directly with the `0x8010_0000` arena base.

> **Compatibility Note:** 32-bit RISC-V microcontrollers such as **ESP32-C3 / ESP32-C6** (`RV32IMC`) or **CH32V003** (`RV32EC`) are **not** binary-compatible with `RV64IM` output due to 32-bit `XLEN` and `RV64`-specific `*W` instructions (`ADDW`, `MULW`, etc.).

---

## Verified Examples

The examples below were executed against the trained checkpoint (`vast_outputs/code_checkpoint.pth`, epoch 193, loss `0.000375`) and verified with `riscv64-linux-gnu-objdump` and `RV64Emulator`:

### 1. Addition (`a0 + a1`)
Prompt: `"rv64: add two integers a + b"` (`a0=4, a1=5`)
- **Generated Bytes (8 B):** `3305b50067800000`
- **Disassembly:**
  ```asm
  80100000:  00b50533    add  a0, a0, a1
  80100004:  00008067    ret
  ```
- **Emulator Result:** `ok=True a0=9 cycles=2 mcause=None`

### 2. Greatest Common Divisor (`gcd(a, b)`)
Prompt: `"rv64: gcd of a and b"` (`a0=48, a1=18`)
- **Generated Bytes (32 B):** `93070500638c050013850500b3e5b70293070500e39a05fe6780000067800000`
- **Disassembly:**
  ```asm
  80100000:  00050793    mv    a5, a0
  80100004:  00058c63    beqz  a1, 0x8010001c
  80100008:  00058513    mv    a0, a1
  8010000c:  02b7e5b3    rem   a1, a5, a1
  80100010:  00050793    mv    a5, a0
  80100014:  fe059ae3    bnez  a1, 0x80100008
  80100018:  00008067    ret
  8010001c:  00008067    ret
  ```
- **Emulator Result:** `ok=True a0=6 cycles=15 mcause=None`

### 3. Fibonacci (`fib(7)`)
Prompt: `"rv64: fibonacci n"` (`a0=7`)
- **Generated Bytes (52 B):** Iterative loop using `blez`, `add`, `bne`, `ret`
- **Emulator Result:** `ok=True a0=13 cycles=41 mcause=None`

### 4. Recursive Chain-of-Thought Factorial (`6!`)
Prompt: `"rv64 cot: base n<=1 return 1; else return n * rec(n-1)"` (`a0=6`)
- **Generated Bytes (48 B):** `bge` base-case check + `mul` loop
- **Emulator Result:** `ok=True a0=720 cycles=25 mcause=None`

---

## Code Description

| File | Role & Key Components |
|---|---|
| [`main.py`](main.py) | **Core models, training, inference, RL, introspection & ONNX export.** Contains: <br>• **Image pipeline**: `TextEncoder` (2-layer transformer), `PromptConditionedVAE` (32×32 → 4×8×8 latents), `DriftNetwork` (ResFiLM + `TimeEmbedding`), `EMA`, `ONNXImageGenerator` (unrolled 20-step RK4 ODE).<br>• **Code / RISC-V pipeline**: `CausalSelfAttention` (with `past_kv` cache), `SwiGLU`, `DecoderBlock`, `CodeGenerator` (byte-level, `VOCAB_SIZE=260`, `dim=384`, `heads=8`, `layers=6`, `max_len=1024`, tied embeddings), `CodePairDataset` (loss masked to code tokens after `SEP`).<br>• **RL, Inference & Introspection**: `generate_riscv` (proactive trap-retry + `--best-of` cycle/size ranking), `introspect_riscv` / `inspect-riscv` (per-word confidence/entropy + top alternatives + execution trace), `train_riscv_rl` (GRPO group-relative RL + KL anchor + greedy guard), `ONNXCodeGenerator` + `export_code_onnx` + `generate_code_onnx`. |
| [`riscv_emu.py`](riscv_emu.py) | **RV64IM Emulator & Toolchain Wrapper.** Implements `RV64Emulator` (full RV64I + M-extension decoder/executor, 64 KB RWX arena at `0x8010_0000`, 64 KB RW mailbox/stack at `0x8100_0000`, PMP bounds, cycle watchdog, `mcause`/`mepc`/`mtval` traps, `trace` & `opcode_hist` introspection), `assemble_rv64`, `compile_c_to_rv64_bin`, `disassemble_rv64`, `run_qemu_rv64`, `run_rv64`, and `self_test()`. |
| [`generate_riscv_dataset.py`](generate_riscv_dataset.py) | **RISC-V Binary Corpus Builder.** Combines hand-verified synthetic RV64IM kernels (`build_synthetic_entries`), algorithmic/bit-manipulation/mailbox C-compiled kernels (`build_algo_and_mailbox_entries`), recursive CoT C-compiled kernels (`build_recursive_cot_entries`), parallel parameterized C-kernel scaling (`build_scaled_c_entries` via `--scale N --workers W`), LLM-synthesized C functions (`build_llm_entries`), and Hugging Face `ronantakizawa/leetcode-assembly` rows (`build_web_entries`). |
| [`generate_dataset.py`](generate_dataset.py) | **Two-Phase LLM Code Dataset Generator.** Produces `(prompt, code)` JSONL pairs using Anthropic Claude (`AnthropicProvider`) or DeepSeek (`DeepSeekProvider`) with Pydantic schemas, resume/deduplication, and `--dry-run`. |
| [`svg_fit.py`](svg_fit.py) | **Differentiable SVG Rasterizer (`DiffSVG`).** Parameterizes N colored ellipses + background, renders with soft coverage & source-over compositing in PyTorch, optimizes MSE against a target image or LLM-generated SVG, and reports `MSE` / `PSNR`. |
| [`scripts/rv64_board_runner.c`](scripts/rv64_board_runner.c) | **Native RV64IM Board Runner.** Standalone C runner (`mmap` RWX arena, `sigsetjmp` `SIGILL`/`SIGSEGV`/`SIGBUS` trap handling, `[iters]` benchmarking) for executing generated `.bin` kernels directly on RISC-V Linux SBCs. |
| [`scripts/rv64_local_onnx_toolgen.py`](scripts/rv64_local_onnx_toolgen.py) | **Local On-Board ONNX RV64IM Tool Generator.** Zero-PyTorch, zero-`gcc` (`onnxruntime` + `numpy` + `ctypes`/`mmap`) script that runs `wwebtvmedia_code_generator.onnx` directly on a RISC-V Linux board to synthesize, register, and execute new RV64IM `.bin` tools natively. |
| [`scripts/quickstart_hf_rv64.sh`](scripts/quickstart_hf_rv64.sh) | **One-Command Install & Hugging Face Verification.** Installs `.venv`/dependencies, downloads the latest `wwebtvmedia_code_generator.onnx` and `code_checkpoint.pth` from `webtvmedianet/wwebtvmedia`, runs `riscv_emu.py test`, and executes the PyTorch + ONNX inference suite. |
| [`scripts/test_inference_and_binary.py`](scripts/test_inference_and_binary.py) | **End-to-End Inference & Binary Test Runner.** Verifies raw RV64IM `.bin` execution, C-compiled mailbox kernels, trap handling, 16 trained inference kernels, and ONNX parity (supports `--bin`, `--prompt`, `--best-of`, and `--ckpt`). |
| [`scripts/test_platform.py`](scripts/test_platform.py) | **Interactive RV64IM Web Test Platform.** Zero-dependency local web UI & JSON API (`http://127.0.0.1:8080`) for prompt-to-RV64IM generation (PyTorch + ONNX KV-cache), raw hex emulation, disassembly, register/trace inspection, and 16-kernel benchmarking. |
| [`scripts/vast_manager.py`](scripts/vast_manager.py) | **Vast.ai GPU Orchestrator.** Searches/rents GPU instances, deploys the repo, launches `tmux` training (`image`, `code`, `riscv`, `both`), streams logs, and pulls artifacts into `vast_outputs/`. |
| [`tests/test_nonreg.py`](tests/test_nonreg.py) | **Non-Regression Test Suite (19 tests).** Verifies `RV64Emulator` (including 64-bit `DIV`/`REM` precision and execution tracing), recursive C compilation, dataset alignment & parallel `--scale` generation, KV-cache equivalence (`atol=1e-5`), RV64 framing constraints & checkpoint resolution, proactive retry & `--best-of` ranking, `inspect-riscv` introspection, GRPO RL, mocked LLM synthesis, and 16 trained RV64IM inference kernels. |

---

## Installation & Quickstart

```bash
git clone https://github.com/ybenyedder/wwebtvmedia.git
cd wwebtvmedia
./setup.sh                  # creates .venv, installs dependencies, configures .env
source .venv/bin/activate
```

### Run Tests, Hugging Face ONNX Quickstart & Emulator Self-Test

```bash
# One-command setup + fetch latest ONNX/checkpoint from Hugging Face + test all
./scripts/quickstart_hf_rv64.sh

# Or run individual checks locally
python3 riscv_emu.py test
python3 scripts/test_inference_and_binary.py
python3 scripts/test_inference_and_binary.py --bin kernel.bin --a0 4 --a1 5 --expect 9
python3 scripts/test_platform.py --port 8080   # interactive web UI at http://127.0.0.1:8080/
python3 -m unittest discover -s tests -v
```

### RISC-V Binary Training, RL & Inference

```bash
# 1. Build the RV64IM dataset (319 base pairs, or scale with --scale N)
python3 generate_riscv_dataset.py --limit 100 --scale 1000 --workers 8 --out data/riscv_binary_pairs.jsonl

# 2. Train CodeGenerator on raw 4-byte RV64IM instructions (optionally chain GRPO RL)
python3 main.py train-code --data data/riscv_binary_pairs.jsonl --epochs 200 --rl-epochs 5

# 3. Fine-tune with KL-anchored GRPO using RV64Emulator rewards
python3 main.py rl-riscv --data data/riscv_binary_pairs.jsonl --epochs 5 --group-size 4

# 4. Generate, rank (--best-of), and introspect RV64IM machine code
python3 main.py generate-riscv --prompt "rv64: add two integers a + b" --a0 4 --a1 5 --best-of 3
python3 main.py inspect-riscv --prompt "rv64: gcd of a and b" --a0 48 --a1 18
```

### Image Generation, Code ONNX & DiffSVG

```bash
python3 main.py train-image
python3 main.py generate-image --prompt "une photo de chat" --n 8
python3 main.py export-code-onnx
python3 main.py generate-code-onnx --prompt "écris une fonction fibonacci" --seed 0
python3 svg_fit.py --shapes 60 --steps 500
```

---

## Review & Proposed Enhancements

1. **Checkpoint Synchronization (Implemented)**: Added `--ckpt` to `generate-code`, `generate-riscv`, `rl-riscv`, and `export-code-onnx` via `_resolve_code_ckpt` (explicit `--ckpt` > `code_checkpoint.pth` > `vast_outputs/code_checkpoint.pth`).
2. **Multi-Input RL Reward (Implemented)**: `train_riscv_rl` now evaluates candidate programs across 6 test vectors `[(7, 3), (0, 0), (1, 1), (10, 4), (48, 18), (-5, 3)]` with a cycle-efficiency bonus (`<= 200` avg cycles) to prevent constant-returning shortcuts.
3. **4-Byte Alignment & Framing Constraint (Implemented)**: `_apply_rv64_constraints` enforces `(b & 0x03) == 0x03` at 4-byte instruction boundaries and blocks `PAD`/`BOS`/`SEP` and mid-word `EOS` in both `sample_binary` and `train_riscv_rl`.
4. **32-bit Word / Subword Tokenization (Future)**: Replacing byte-level tokens with 16-bit halfword or 32-bit instruction-field tokens would cut sequence length by 2×–4× and eliminate invalid opcode alignment errors.
