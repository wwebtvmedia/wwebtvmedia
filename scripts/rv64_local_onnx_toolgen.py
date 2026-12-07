#!/usr/bin/env python3
"""
scripts/rv64_local_onnx_toolgen.py — Standalone local ONNX Runtime RV64IM tool
synthesizer & executor for RISC-V (riscv64) Linux targets.

Zero PyTorch dependency: uses only numpy + onnxruntime + Python stdlib.
On a physical RISC-V Linux board (e.g., StarFive VisionFive 2, HiFive Premier
P550), it runs wwebtvmedia_code_generator.onnx locally on the RV64GC CPU to
generate new RV64IM machine-code tools (.bin), registers them in a local tool
directory, and executes the raw machine-code bytes directly in memory via
Python ctypes + mmap(RWX) (no gcc, no C, no asm; with automatic fallback to
RV64Emulator on non-RISC-V hosts).

Examples:
  # Create a new RV64IM tool from a prompt and test it
  python3 scripts/rv64_local_onnx_toolgen.py \
      --prompt "rv64: gcd of a and b" --name gcd --a0 48 --a1 18 --expect 6

  # Invoke an already-generated tool from the local registry
  python3 scripts/rv64_local_onnx_toolgen.py --run-tool gcd --a0 84 --a1 30

  # Interactive REPL on the RISC-V target
  python3 scripts/rv64_local_onnx_toolgen.py --repl
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

# Model & tokenizer constants matching main.py (no torch import required)
PAD, BOS, SEP, EOS = 0, 1, 2, 3
BYTE_OFFSET = 4
VOCAB_SIZE = 256 + BYTE_OFFSET
MAX_CODE_LEN = 1024
CODE_DIM = 384
CODE_HEADS = 8
CODE_LAYERS = 6
_INVALID_OP_IDS = np.array(
    [BYTE_OFFSET + b for b in range(256) if (b & 0x03) != 0x03], dtype=np.int64
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ONNX = ROOT / "wwebtvmedia_code_generator.onnx"
DEFAULT_TOOLS_DIR = ROOT / "rv64_tools"


def _text_to_ids(s: str) -> list[int]:
    return [b + BYTE_OFFSET for b in s.encode("utf-8")]


def _code_io_names(layers: int = CODE_LAYERS) -> list[str]:
    in_names = ["input_ids", "position_ids", "attn_mask"]
    for i in range(layers):
        in_names.extend([f"past_k_{i}", f"past_v_{i}"])
    return in_names


def _apply_rv64_constraints_np(logits: np.ndarray, byte_pos: int) -> np.ndarray:
    """Mask invalid RV64IM tokens (PAD/BOS/SEP, non-32bit opcodes, mid-word EOS)."""
    masked = logits.copy()
    masked[[PAD, BOS, SEP]] = -np.inf
    if byte_pos % 4 == 0:
        masked[_INVALID_OP_IDS] = -np.inf
    else:
        masked[EOS] = -np.inf
    return masked


def _softmax_np(x: np.ndarray) -> np.ndarray:
    finite = np.where(np.isfinite(x), x, -1e9)
    m = np.max(finite)
    e = np.exp(finite - m)
    e = np.where(np.isfinite(x), e, 0.0)
    s = np.sum(e)
    return e / s if s > 0 else np.ones_like(e) / len(e)


class LocalOnnxRV64ToolGen:
    """Local ONNX Runtime LLM that synthesizes RV64IM binary tools."""

    def __init__(self, onnx_path: Path | str = DEFAULT_ONNX, threads: int = 0) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at {self.onnx_path}. "
                "Copy wwebtvmedia_code_generator.onnx to the RISC-V target or run export-code-onnx."
            )
        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(
            str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.in_names = _code_io_names(CODE_LAYERS)
        self.head_dim = CODE_DIM // CODE_HEADS

    def generate_binary(
        self,
        prompt: str,
        max_new: int = 256,
        temperature: float = 0.0,
        top_k: int = 20,
        seed: int | None = None,
    ) -> bytes:
        rng = np.random.default_rng(seed)
        ids = [BOS] + _text_to_ids(prompt)[: MAX_CODE_LEN // 2] + [SEP]
        kv_feed = {
            name: np.zeros((1, CODE_HEADS, 0, self.head_dim), dtype=np.float32)
            for name in self.in_names[3:]
        }
        cur_ids = np.array([ids], dtype=np.int64)
        pos_start = 0
        gen_bytes: list[int] = []

        for _ in range(max_new):
            seq_len = cur_ids.shape[1]
            past_len = kv_feed[self.in_names[3]].shape[2]
            total_len = past_len + seq_len
            pos_ids = np.arange(pos_start, pos_start + seq_len, dtype=np.int64)[None, :]
            pos_start += seq_len

            if seq_len == 1:
                attn_mask = np.zeros((1, 1, 1, total_len), dtype=np.float32)
            else:
                mask = np.triu(
                    np.full((seq_len, total_len), -1e9, dtype=np.float32),
                    k=past_len + 1,
                )
                attn_mask = mask[None, None, :, :]

            feed = {
                "input_ids": cur_ids,
                "position_ids": pos_ids,
                "attn_mask": attn_mask,
                **kv_feed,
            }
            outs = self.sess.run(None, feed)
            logits = outs[0][0, -1].astype(np.float32)
            for i, name in enumerate(self.in_names[3:]):
                kv_feed[name] = outs[1 + i]

            temp = max(float(temperature), 1e-4) if temperature > 0 else 1e-4
            constrained = _apply_rv64_constraints_np(logits / temp, len(gen_bytes))
            if temperature <= 0.0 or top_k == 1:
                tok = int(np.argmax(constrained))
            else:
                if 0 < top_k < constrained.shape[0]:
                    kth = np.partition(constrained, -top_k)[-top_k]
                    constrained = np.where(constrained < kth, -np.inf, constrained)
                probs = _softmax_np(constrained)
                tok = int(rng.choice(len(probs), p=probs))

            if tok == EOS:
                break
            byte_val = tok - BYTE_OFFSET
            if 0 <= byte_val <= 255:
                gen_bytes.append(byte_val)
            cur_ids = np.array([[tok]], dtype=np.int64)

        return bytes(gen_bytes)


def _is_riscv64() -> bool:
    return platform.machine().lower() in ("riscv64", "riscv64gc")


def _exec_native_riscv64(raw: bytes, a0: int = 0, a1: int = 0) -> dict[str, Any]:
    """Execute raw RV64IM machine-code bytes directly in-process via mmap(RWX) + ctypes (no gcc)."""
    if not raw or len(raw) % 4 != 0 or len(raw) > 64 * 1024:
        return {
            "backend": "native-riscv64-mmap",
            "ok": False,
            "exit_a0": None,
            "error": f"Invalid RV64IM binary size ({len(raw)} bytes)",
        }

    libc = ctypes.CDLL(None)
    libc.mmap.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_long,
    ]
    libc.mmap.restype = ctypes.c_void_p
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int

    prot_rwx = 0x1 | 0x2 | 0x4  # PROT_READ | PROT_WRITE | PROT_EXEC
    map_priv_anon = 0x02 | 0x20  # MAP_PRIVATE | MAP_ANONYMOUS
    size = len(raw)
    addr = libc.mmap(None, size, prot_rwx, map_priv_anon, -1, 0)
    if not addr or addr == ctypes.c_void_p(-1).value:
        return {
            "backend": "native-riscv64-mmap",
            "ok": False,
            "exit_a0": None,
            "error": "mmap(RWX) failed",
        }

    try:
        ctypes.memmove(addr, raw, size)
        # Linux riscv64 __NR_riscv_flush_icache = 259
        libc.syscall.argtypes = [ctypes.c_long, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        libc.syscall.restype = ctypes.c_long
        libc.syscall(259, addr, addr + size, 0)

        fn_type = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_int64, ctypes.c_int64)
        fn = fn_type(addr)
        t0 = time.perf_counter()
        result = int(fn(int(a0), int(a1)))
        elapsed_ns = round((time.perf_counter() - t0) * 1e9, 1)
        return {
            "backend": "native-riscv64-mmap",
            "ok": True,
            "exit_a0": result,
            "elapsed_ns": elapsed_ns,
            "error": "",
        }
    finally:
        libc.munmap(addr, size)


def execute_rv64_tool(
    bin_path: Path, a0: int = 0, a1: int = 0, force_emu: bool = False
) -> dict[str, Any]:
    """Execute a generated RV64IM .bin tool natively on riscv64 (mmap+ctypes) or via RV64Emulator."""
    raw = bin_path.read_bytes()
    if not force_emu and _is_riscv64():
        return _exec_native_riscv64(raw, a0=a0, a1=a1)

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from riscv_emu import run_rv64

    res = run_rv64(raw, a0=a0, a1=a1, backend="python")
    return {
        "backend": res.backend,
        "ok": res.ok and res.mcause is None,
        "exit_a0": res.exit_a0,
        "cycles": res.cycles,
        "mcause": res.mcause,
        "error": res.error,
    }


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return slug or f"tool_{int(time.time())}"


def _load_registry(reg_path: Path) -> dict[str, Any]:
    if reg_path.exists():
        return json.loads(reg_path.read_text(encoding="utf-8"))
    return {"arch": platform.machine(), "tools": {}}


def _save_registry(reg_path: Path, data: dict[str, Any]) -> None:
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def create_and_test_tool(
    gen: LocalOnnxRV64ToolGen,
    prompt: str,
    tools_dir: Path,
    name: str | None = None,
    a0: int = 0,
    a1: int = 0,
    expect: int | None = None,
    best_of: int = 1,
    temperature: float = 0.0,
    top_k: int = 20,
    force_emu: bool = False,
) -> dict[str, Any]:
    tool_name = _slugify(name or prompt[:32])
    tools_dir.mkdir(parents=True, exist_ok=True)
    bin_path = tools_dir / f"{tool_name}.bin"

    t0 = time.perf_counter()
    best: tuple[tuple[int, int, int], bytes, dict[str, Any]] | None = None
    for attempt in range(max(1, best_of)):
        temp = temperature if attempt == 0 else min(0.6, max(0.2, 0.2 * attempt))
        tk = 1 if (attempt == 0 and temp <= 0.0) else top_k
        raw = gen.generate_binary(prompt, temperature=temp, top_k=tk, seed=attempt)
        if not raw or len(raw) % 4 != 0:
            continue
        bin_path.write_bytes(raw)
        exec_res = execute_rv64_tool(bin_path, a0=a0, a1=a1, force_emu=force_emu)
        score = (0 if exec_res["ok"] else 1, exec_res.get("cycles", 0), len(raw))
        if best is None or score < best[0]:
            best = (score, raw, exec_res)
        if exec_res["ok"] and (expect is None or exec_res["exit_a0"] == expect):
            break

    if best is None:
        raise RuntimeError("ONNX model failed to produce a valid 4-byte-aligned RV64IM binary.")

    _, best_raw, best_exec = best
    bin_path.write_bytes(best_raw)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed = best_exec["ok"] and (expect is None or best_exec["exit_a0"] == expect)

    reg_path = tools_dir / "registry.json"
    reg = _load_registry(reg_path)
    reg["tools"][tool_name] = {
        "prompt": prompt,
        "bin": str(bin_path),
        "bytes": len(best_raw),
        "hex": best_raw.hex(),
        "backend_verified": best_exec["backend"],
        "last_test": {"a0": a0, "a1": a1, "exit_a0": best_exec["exit_a0"], "passed": passed},
    }
    _save_registry(reg_path, reg)

    return {
        "tool": tool_name,
        "bin": str(bin_path),
        "bytes": len(best_raw),
        "hex": best_raw.hex(),
        "elapsed_ms": elapsed_ms,
        "passed": passed,
        "exec": best_exec,
    }


def main_cli() -> int:
    p = argparse.ArgumentParser(
        description="Local ONNX RV64IM tool generator & runner for RISC-V targets"
    )
    p.add_argument("--onnx", default=str(DEFAULT_ONNX), help="Path to wwebtvmedia_code_generator.onnx")
    p.add_argument("--tools-dir", default=str(DEFAULT_TOOLS_DIR), help="Directory for generated .bin tools")
    p.add_argument("--prompt", default=None, help="Prompt describing the new RV64IM tool to create")
    p.add_argument("--name", default=None, help="Tool name (saved as <tools-dir>/<name>.bin)")
    p.add_argument("--run-tool", default=None, help="Execute an existing tool from registry by name")
    p.add_argument("--list-tools", action="store_true", help="List tools in local registry")
    p.add_argument("--a0", type=int, default=0, help="Argument a0")
    p.add_argument("--a1", type=int, default=0, help="Argument a1")
    p.add_argument("--expect", type=int, default=None, help="Expected a0 return value")
    p.add_argument("--best-of", type=int, default=1, help="Number of candidate generations")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0=greedy)")
    p.add_argument("--top-k", type=int, default=20, help="Top-k sampling")
    p.add_argument("--threads", type=int, default=0, help="ONNX Runtime intra-op threads")
    p.add_argument("--emu", action="store_true", help="Force pure-Python RV64Emulator even on riscv64")
    p.add_argument("--repl", action="store_true", help="Interactive tool-creation REPL")
    args = p.parse_args()

    tools_dir = Path(args.tools_dir)
    reg_path = tools_dir / "registry.json"

    if args.list_tools:
        reg = _load_registry(reg_path)
        print(json.dumps(reg, indent=2))
        return 0

    if args.run_tool:
        reg = _load_registry(reg_path)
        entry = reg.get("tools", {}).get(args.run_tool)
        if not entry:
            print(f"Tool '{args.run_tool}' not found in {reg_path}", file=sys.stderr)
            return 1
        res = execute_rv64_tool(Path(entry["bin"]), a0=args.a0, a1=args.a1, force_emu=args.emu)
        print(json.dumps({"tool": args.run_tool, "a0": args.a0, "a1": args.a1, **res}, indent=2))
        return 0 if res["ok"] else 1

    gen = LocalOnnxRV64ToolGen(args.onnx, threads=args.threads)

    if args.repl:
        print(f"Loaded {args.onnx} on arch={platform.machine()} (riscv64_native={_is_riscv64()})")
        print("Enter a prompt to synthesize a new RV64IM tool (or 'quit'):")
        while True:
            try:
                line = input("rv64-toolgen> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line or line in ("quit", "exit"):
                break
            res = create_and_test_tool(
                gen, line, tools_dir, a0=args.a0, a1=args.a1, best_of=args.best_of,
                temperature=args.temperature, top_k=args.top_k, force_emu=args.emu,
            )
            print(json.dumps(res, indent=2))
        return 0

    if not args.prompt:
        p.print_help()
        return 1

    res = create_and_test_tool(
        gen,
        args.prompt,
        tools_dir,
        name=args.name,
        a0=args.a0,
        a1=args.a1,
        expect=args.expect,
        best_of=args.best_of,
        temperature=args.temperature,
        top_k=args.top_k,
        force_emu=args.emu,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main_cli())
