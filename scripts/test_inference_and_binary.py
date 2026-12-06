#!/usr/bin/env python3
"""
scripts/test_inference_and_binary.py — End-to-end test script for RV64IM
model inference (PyTorch + ONNX) and raw RV64IM binary execution.

Usage:
  .venv/bin/python scripts/test_inference_and_binary.py
  .venv/bin/python scripts/test_inference_and_binary.py --ckpt code_checkpoint.pth
  .venv/bin/python scripts/test_inference_and_binary.py --prompt "rv64: gcd of a and b" --a0 48 --a1 18 --best-of 3
  .venv/bin/python scripts/test_inference_and_binary.py --bin kernel.bin --a0 4 --a1 5 --expect 9
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main  # noqa: E402
from riscv_emu import (  # noqa: E402
    RV64Emulator,
    compile_c_to_rv64_bin,
    disassemble_rv64,
    run_rv64,
)

INFERENCE_CASES = [
    ("rv64: return constant 42", 0, 0, 42),
    ("rv64: add two integers a + b", 4, 5, 9),
    ("rv64: subtract b from a", 10, 3, 7),
    ("rv64: multiply a by b", 6, 7, 42),
    ("rv64: integer divide a by b", 20, 4, 5),
    ("rv64: modulo a % b", 23, 5, 3),
    ("rv64: max of two integers", 3, 9, 9),
    ("rv64: min of two integers", 3, 9, 3),
    ("rv64: abs value of a", -13, 0, 13),
    ("rv64: square of a", 9, 0, 81),
    ("rv64: sum 1 to n", 10, 0, 55),
    ("rv64: factorial of n", 5, 0, 120),
    ("rv64: fibonacci n", 7, 0, 13),
    ("rv64: gcd of a and b", 48, 18, 6),
    ("rv64 cot: base n<=1 return 1; else return n * rec(n-1)", 6, 0, 720),
    ("rv64 cot: base b==0 return a; else return rec(b, a%b)", 84, 30, 6),
]


def test_raw_binary(raw: bytes, a0: int, a1: int, expect: int | None = None,
                    label: str = "binary") -> bool:
    """Disassemble and execute a raw 32-bit RV64IM binary in RV64Emulator."""
    if not raw or len(raw) % 4 != 0:
        print(f"[FAIL] {label}: invalid length {len(raw)} (must be non-empty, 4-byte aligned)")
        return False

    res = run_rv64(raw, a0=a0, a1=a1, backend="python", trace=True, trace_limit=16)
    ok = res.ok and res.mcause is None and (expect is None or res.exit_a0 == expect)
    status = "PASS" if ok else "FAIL"
    exp_str = f" (expected {expect})" if expect is not None else ""
    print(f"[{status}] {label}: a0={res.exit_a0}{exp_str} | bytes={len(raw)} | cycles={res.cycles} | ops={res.opcode_hist}")
    if not ok:
        print(f"  error={res.error!r} mcause={res.mcause} mepc={res.mepc}")
        print(disassemble_rv64(raw))
    return ok


def run_binary_suite() -> bool:
    """Verify raw RV64IM binary execution, C compilation, and trap handling."""
    print("\n=== 1. Binary Execution Suite ===")
    all_ok = True

    # Hand-encoded RV64IM binaries: add (4+5=9) and 64-bit div (-((1<<60)+7) / 3)
    all_ok &= test_raw_binary(bytes.fromhex("3305b50067800000"), a0=4, a1=5, expect=9, label="raw: add a0,a0,a1; ret")

    a_big = -((1 << 60) + 7)
    all_ok &= test_raw_binary(
        bytes.fromhex("3345b50267800000"),
        a0=a_big,
        a1=3,
        expect=-(abs(a_big) // 3),
        label="raw: 64-bit div precision",
    )

    # C-compiled RV64IM kernel (mailbox + loop)
    c_src = (
        "long f(long a, long b) { volatile long *m = (volatile long *)0x81000000UL; "
        "m[0] = a; m[1] = b; return m[0] * m[0] + m[1]; }"
    )
    compiled = compile_c_to_rv64_bin(c_src, march="rv64im", opt="-O2")
    all_ok &= test_raw_binary(compiled, a0=6, a1=7, expect=43, label="gcc-rv64im: mailbox a^2+b")

    # Trap handling check (illegal instruction 0x00000000)
    emu = RV64Emulator(max_steps=100)
    trap = emu.run(b"\x00\x00\x00\x00")
    trap_ok = (not trap.ok) and (trap.mcause == 2)
    print(f"[{'PASS' if trap_ok else 'FAIL'}] raw: illegal-insn trap check (mcause={trap.mcause})")
    all_ok &= trap_ok
    return all_ok


def run_inference_suite(ckpt_path: str | None = None, best_of: int = 1) -> bool:
    """Verify trained CodeGenerator RV64IM inference across 16 benchmark kernels + ONNX."""
    print("\n=== 2. Model Inference Suite ===")
    model = main._load_code_model(ckpt_path=ckpt_path)
    passed = 0
    for prompt, a0, a1, expected in INFERENCE_CASES:
        candidates = []
        for attempt in range(max(1, best_of)):
            temp = 0.1 if attempt == 0 else min(0.6, 0.2 * attempt)
            raw = main.sample_binary(model, prompt, temperature=temp, top_k=1 if attempt == 0 else 20)
            res = run_rv64(raw, a0=a0, a1=a1, backend="python")
            if res.ok and res.mcause is None:
                candidates.append((res.cycles, len(raw), raw, res))
        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1]))
            _, _, best_raw, best_res = candidates[0]
            ok = best_res.exit_a0 == expected
            cyc, nbytes, got = best_res.cycles, len(best_raw), best_res.exit_a0
        else:
            ok, cyc, nbytes, got = False, 0, 0, None
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {prompt} (a0={a0}, a1={a1}) -> {got} (exp {expected}, {nbytes}B, {cyc} cyc)")

    print(f"Inference summary: {passed}/{len(INFERENCE_CASES)} passed")

    onnx_ok = True
    if os.path.exists(main.ONNX_CODE_PATH):
        import onnxruntime as ort

        sess = ort.InferenceSession(main.ONNX_CODE_PATH, providers=["CPUExecutionProvider"])
        prompt = "rv64: add two integers a + b"
        pt_raw = main.sample_binary(model, prompt, max_new=16, temperature=0.0, top_k=1)
        # Verify ONNX session runs and produces valid logits shape
        ids = [main.BOS] + main.text_to_ids(prompt) + [main.SEP]
        import numpy as np

        L = main.CODE_LAYERS
        H, Dh = main.CODE_HEADS, main.CODE_DIM // main.CODE_HEADS
        in_names, _ = main._code_io_names(L)
        feed = {
            "input_ids": np.array([ids], dtype=np.int64),
            "position_ids": np.arange(len(ids), dtype=np.int64)[None, :],
            "attn_mask": np.zeros((1, 1, len(ids), len(ids)), dtype=np.float32),
        }
        for name in in_names[3:]:
            feed[name] = np.zeros((1, H, 0, Dh), dtype=np.float32)
        outs = sess.run(None, feed)
        next_tok = int(np.argmax(outs[0][0, -1]))
        onnx_ok = (next_tok - main.BYTE_OFFSET) == pt_raw[0]
        print(f"[{'PASS' if onnx_ok else 'FAIL'}] ONNX first-byte parity on '{prompt}' (onnx=0x{next_tok - main.BYTE_OFFSET:02x}, pt=0x{pt_raw[0]:02x})")

    return passed == len(INFERENCE_CASES) and onnx_ok


def main_cli() -> int:
    p = argparse.ArgumentParser(description="Test RV64IM inference and raw binary execution")
    p.add_argument("--ckpt", default=None, help="Checkpoint path (default: auto-resolve)")
    p.add_argument("--bin", default=None, help="Path to a standalone raw RV64IM .bin file to test")
    p.add_argument("--prompt", default=None, help="Single custom prompt to test via introspect_riscv")
    p.add_argument("--a0", type=int, default=4, help="Register a0 input")
    p.add_argument("--a1", type=int, default=5, help="Register a1 input")
    p.add_argument("--expect", type=int, default=None, help="Expected a0 return value for --bin")
    p.add_argument("--best-of", type=int, default=1, help="Number of candidates for inference")
    args = p.parse_args()

    if args.bin:
        raw = Path(args.bin).read_bytes()
        ok = test_raw_binary(raw, a0=args.a0, a1=args.a1, expect=args.expect, label=args.bin)
        return 0 if ok else 1

    if args.prompt:
        info = main.introspect_riscv(
            args.prompt, a0=args.a0, a1=args.a1, ckpt_path=args.ckpt,
            backend="python", trace=True, trace_limit=24,
        )
        ok = info["exec"].ok and info["exec"].mcause is None and (
            args.expect is None or info["exec"].exit_a0 == args.expect
        )
        return 0 if ok else 1

    ok_bin = run_binary_suite()
    ok_inf = run_inference_suite(ckpt_path=args.ckpt, best_of=args.best_of)
    return 0 if (ok_bin and ok_inf) else 1


if __name__ == "__main__":
    raise SystemExit(main_cli())
