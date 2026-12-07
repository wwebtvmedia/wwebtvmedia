#!/usr/bin/env python3
"""
scripts/m85_local_onnx_toolgen.py — Standalone local ONNX / raw-binary tool
synthesizer & verifier for ARM Cortex-M85 (ARMv8.1-M Thumb-2).

Zero PyTorch and zero gcc dependency:
  - Uses onnxruntime + numpy to run wwebtvmedia_code_generator.onnx locally
    (or accepts raw Thumb-2 hex via --hex) with 2-byte halfword constraints.
  - Verifies and executes generated .bin tools in CortexM85Emulator
    (cortexm85_emu.py) and registers them in m85_tools/registry.json.

Examples:
  # Register & verify a Cortex-M85 Thumb-2 binary tool directly
  python3 scripts/m85_local_onnx_toolgen.py \
      --hex 002906d090fbf1f202fb110208461146f6e77047 --name gcd_m85 --r0 48 --r1 18 --expect 6

  # Run an existing tool from the local registry
  python3 scripts/m85_local_onnx_toolgen.py --run-tool gcd_m85 --r0 84 --r1 30

  # Synthesize from prompt via ONNX Runtime
  python3 scripts/m85_local_onnx_toolgen.py --prompt "m85: add r0 + r1" --name add_m85 --r0 4 --r1 5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cortexm85_emu import disassemble_m85, run_m85  # noqa: E402

PAD, BOS, SEP, EOS = 0, 1, 2, 3
BYTE_OFFSET = 4
MAX_CODE_LEN = 1024
CODE_DIM = 384
CODE_HEADS = 8
CODE_LAYERS = 6

DEFAULT_ONNX = ROOT / "wwebtvmedia_code_generator.onnx"
DEFAULT_TOOLS_DIR = ROOT / "m85_tools"


def _text_to_ids(s: str) -> list[int]:
    return [b + BYTE_OFFSET for b in s.encode("utf-8")]


def _code_io_names(layers: int = CODE_LAYERS) -> list[str]:
    in_names = ["input_ids", "position_ids", "attn_mask"]
    for i in range(layers):
        in_names.extend([f"past_k_{i}", f"past_v_{i}"])
    return in_names


def _apply_m85_constraints_np(logits: np.ndarray, byte_pos: int) -> np.ndarray:
    """Enforce Thumb-2 2-byte halfword framing (block PAD/BOS/SEP and odd-byte EOS)."""
    masked = logits.copy()
    masked[[PAD, BOS, SEP]] = -np.inf
    if byte_pos % 2 != 0:
        masked[EOS] = -np.inf
    return masked


def _softmax_np(x: np.ndarray) -> np.ndarray:
    finite = np.where(np.isfinite(x), x, -1e9)
    m = np.max(finite)
    e = np.exp(finite - m)
    e = np.where(np.isfinite(x), e, 0.0)
    s = np.sum(e)
    return e / s if s > 0 else np.ones_like(e) / len(e)


class LocalOnnxM85ToolGen:
    """Local ONNX Runtime generator with Cortex-M85 2-byte halfword framing."""

    def __init__(self, onnx_path: Path | str = DEFAULT_ONNX, threads: int = 0) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {self.onnx_path}")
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
            constrained = _apply_m85_constraints_np(logits / temp, len(gen_bytes))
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


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return slug or f"m85_tool_{int(time.time())}"


def _load_registry(reg_path: Path) -> dict[str, Any]:
    if reg_path.exists():
        return json.loads(reg_path.read_text(encoding="utf-8"))
    return {"arch": "cortex-m85", "tools": {}}


def _save_registry(reg_path: Path, data: dict[str, Any]) -> None:
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def register_and_verify_m85_tool(
    raw: bytes,
    label: str,
    tools_dir: Path,
    name: str | None = None,
    r0: int = 0,
    r1: int = 0,
    expect: int | None = None,
) -> dict[str, Any]:
    if not raw or len(raw) % 2 != 0:
        raise ValueError(f"Cortex-M85 binary must be non-empty and 2-byte aligned (got {len(raw)} bytes)")

    tool_name = _slugify(name or label[:32])
    tools_dir.mkdir(parents=True, exist_ok=True)
    bin_path = tools_dir / f"{tool_name}.bin"
    bin_path.write_bytes(raw)

    res = run_m85(raw, r0=r0, r1=r1, trace=True, trace_limit=32)
    passed = res.ok and (expect is None or res.exit_r0 == expect)

    reg_path = tools_dir / "registry.json"
    reg = _load_registry(reg_path)
    reg["tools"][tool_name] = {
        "prompt": label,
        "bin": str(bin_path),
        "bytes": len(raw),
        "hex": raw.hex(),
        "last_test": {"r0": r0, "r1": r1, "exit_r0": res.exit_r0, "passed": passed},
    }
    _save_registry(reg_path, reg)

    return {
        "tool": tool_name,
        "bin": str(bin_path),
        "bytes": len(raw),
        "hex": raw.hex(),
        "passed": passed,
        "disassembly": disassemble_m85(raw),
        "exec": {
            "backend": res.backend,
            "ok": res.ok,
            "exit_r0": res.exit_r0,
            "cycles": res.cycles,
            "fault": res.fault,
            "error": res.error,
        },
    }


def main_cli() -> int:
    p = argparse.ArgumentParser(description="Local ONNX / raw-binary Cortex-M85 tool generator & runner")
    p.add_argument("--onnx", default=str(DEFAULT_ONNX), help="Path to ONNX model")
    p.add_argument("--tools-dir", default=str(DEFAULT_TOOLS_DIR), help="Directory for generated .bin tools")
    p.add_argument("--prompt", default=None, help="Prompt to synthesize via ONNX")
    p.add_argument("--hex", default=None, help="Raw Thumb-2 hex bytes to register & execute directly")
    p.add_argument("--name", default=None, help="Tool name")
    p.add_argument("--run-tool", default=None, help="Execute an existing tool from registry by name")
    p.add_argument("--list-tools", action="store_true", help="List tools in local registry")
    p.add_argument("--r0", type=int, default=0, help="Argument r0")
    p.add_argument("--r1", type=int, default=0, help="Argument r1")
    p.add_argument("--expect", type=int, default=None, help="Expected r0 return value")
    p.add_argument("--best-of", type=int, default=1, help="Number of ONNX candidates")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p.add_argument("--top-k", type=int, default=20, help="Top-k sampling")
    args = p.parse_args()

    tools_dir = Path(args.tools_dir)
    reg_path = tools_dir / "registry.json"

    if args.list_tools:
        print(json.dumps(_load_registry(reg_path), indent=2))
        return 0

    if args.run_tool:
        reg = _load_registry(reg_path)
        entry = reg.get("tools", {}).get(args.run_tool)
        if not entry:
            print(f"Tool '{args.run_tool}' not found in {reg_path}", file=sys.stderr)
            return 1
        raw = Path(entry["bin"]).read_bytes()
        res = run_m85(raw, r0=args.r0, r1=args.r1)
        print(json.dumps({
            "tool": args.run_tool, "r0": args.r0, "r1": args.r1,
            "ok": res.ok, "exit_r0": res.exit_r0, "cycles": res.cycles, "fault": res.fault,
        }, indent=2))
        return 0 if res.ok else 1

    if args.hex:
        raw = bytes.fromhex(args.hex.replace(" ", "").replace("0x", ""))
        out = register_and_verify_m85_tool(
            raw, f"raw:{args.name or 'custom'}", tools_dir,
            name=args.name, r0=args.r0, r1=args.r1, expect=args.expect,
        )
        print(json.dumps(out, indent=2))
        return 0 if out["passed"] else 1

    if not args.prompt:
        p.print_help()
        return 1

    gen = LocalOnnxM85ToolGen(args.onnx)
    best: tuple[tuple[int, int, int], bytes] | None = None
    for attempt in range(max(1, args.best_of)):
        temp = args.temperature if attempt == 0 else min(0.6, max(0.2, 0.2 * attempt))
        tk = 1 if (attempt == 0 and temp <= 0.0) else args.top_k
        raw = gen.generate_binary(args.prompt, temperature=temp, top_k=tk, seed=attempt)
        if not raw or len(raw) % 2 != 0:
            continue
        res = run_m85(raw, r0=args.r0, r1=args.r1)
        score = (0 if res.ok else 1, res.cycles, len(raw))
        if best is None or score < best[0]:
            best = (score, raw)
        if res.ok and (args.expect is None or res.exit_r0 == args.expect):
            break

    if best is None:
        print("Failed to generate a valid 2-byte aligned Cortex-M85 binary", file=sys.stderr)
        return 1

    out = register_and_verify_m85_tool(
        best[1], args.prompt, tools_dir,
        name=args.name, r0=args.r0, r1=args.r1, expect=args.expect,
    )
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main_cli())
