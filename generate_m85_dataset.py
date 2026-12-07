#!/usr/bin/env python3
"""
generate_m85_dataset.py — Build (prompt, bin_hex) training corpus for
Cortex-M85 (ARMv8.1-M Thumb-2) direct binary generation.

The LLM (CodeGenerator) generates raw Thumb-2 machine code bytes (`bin_hex`),
NOT C. To create the training epoch dataset, this script:
  1. Verifies hand-encoded Thumb-2 kernels in CortexM85Emulator.
  2. Compiles freestanding C kernels (`arm-none-eabi-gcc -mcpu=cortex-m85 -mthumb`)
     into raw `.bin` files and verifies every test vector in CortexM85Emulator.
  3. Optionally scales parameterized C kernels (`--scale N --workers W`) or
     synthesizes new C kernels via LLM (`--llm anthropic|deepseek`) and compiles
     them into verified `(prompt, bin_hex)` JSONL pairs for `main.py train-code`.

Usage:
  python3 generate_m85_dataset.py --out data/m85_binary_pairs.jsonl
  python3 generate_m85_dataset.py --scale 500 --workers 8 --out data/m85_binary_pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from cortexm85_emu import compile_c_to_m85_bin, run_m85


def _verify_m85(raw: bytes, vectors: list[tuple[int, int, int]]) -> bool:
    if not raw or len(raw) % 2 != 0:
        return False
    for r0, r1, expected in vectors:
        res = run_m85(raw, r0=r0, r1=r1)
        if not (res.ok and res.exit_r0 == expected):
            return False
    return True


def build_synthetic_m85_entries() -> list[dict[str, Any]]:
    """Hand-verified Cortex-M85 Thumb-2 kernels (works without arm-none-eabi-gcc)."""
    specs = [
        ("m85: add two integers r0 + r1", "08447047", [(4, 5, 9), (-12, 30, 18), (0, 0, 0)]),
        ("m85: signed divide r0 / r1", "90fbf1f07047", [(-42, 6, -7), (100, 5, 20)]),
        (
            "m85: gcd of r0 and r1",
            "002906d090fbf1f202fb110208461146f6e77047",
            [(48, 18, 6), (84, 30, 6), (17, 1, 1)],
        ),
        ("m85: add constant 10 to r0", "10b50a24001910bd", [(32, 0, 42), (0, 0, 10)]),
    ]
    entries = []
    for prompt, hx, vecs in specs:
        raw = bytes.fromhex(hx)
        if _verify_m85(raw, vecs):
            entries.append({"prompt": prompt, "bin_hex": hx, "source": "synthetic-m85"})
    return entries


def _compile_worker(task: tuple[str, str, list[tuple[int, int, int]]]) -> dict[str, Any] | None:
    prompt, c_src, vecs = task
    try:
        raw = compile_c_to_m85_bin(c_src)
        if _verify_m85(raw, vecs):
            return {"prompt": prompt, "bin_hex": raw.hex(), "source": "gcc-cortex-m85"}
    except Exception:
        return None
    return None


def build_compiled_m85_entries(scale: int = 0, workers: int = 4) -> list[dict[str, Any]]:
    """Compile C kernels with arm-none-eabi-gcc -mcpu=cortex-m85 into verified bin_hex."""
    if not (shutil.which("arm-none-eabi-gcc") and shutil.which("arm-none-eabi-objcopy")):
        return []

    tasks: list[tuple[str, str, list[tuple[int, int, int]]]] = [
        ("m85: subtract r1 from r0", "int f(int a, int b){return a-b;}", [(10, 3, 7), (0, 5, -5)]),
        ("m85: multiply r0 by r1", "int f(int a, int b){return a*b;}", [(6, 7, 42), (-3, 4, -12)]),
        ("m85: modulo r0 % r1", "int f(int a, int b){return a%b;}", [(23, 5, 3), (18, 6, 0)]),
        ("m85: max of two integers", "int f(int a, int b){return a>b?a:b;}", [(3, 9, 9), (9, 3, 9)]),
        ("m85: min of two integers", "int f(int a, int b){return a<b?a:b;}", [(3, 9, 3), (9, 3, 3)]),
        ("m85: abs value of r0", "int f(int a, int b){(void)b;return a<0?-a:a;}", [(-13, 0, 13), (7, 0, 7)]),
        ("m85: square of r0", "int f(int a, int b){(void)b;return a*a;}", [(9, 0, 81), (-5, 0, 25)]),
        (
            "m85: sum 1 to n",
            "int f(int n, int b){(void)b;int s=0;for(int i=1;i<=n;i++)s+=i;return s;}",
            [(10, 0, 55), (0, 0, 0)],
        ),
        (
            "m85: fibonacci n",
            "int f(int n, int b){(void)b;if(n<=1)return n;int a=0,c=1;for(int i=2;i<=n;i++){int t=a+c;a=c;c=t;}return c;}",
            [(7, 0, 13), (10, 0, 55)],
        ),
        (
            "m85 cot: base n<=1 return 1; else return n * rec(n-1)",
            "int f(int n, int b){(void)b;return n<=1?1:n*f(n-1,0);}",
            [(6, 0, 720), (1, 0, 1)],
        ),
    ]

    for k in range(max(0, scale)):
        c = (k % 250) + 1
        tasks.append((
            f"m85: return constant {c}",
            f"int f(int a, int b){{(void)a;(void)b;return {c};}}",
            [(0, 0, c), (7, 3, c)],
        ))
        tasks.append((
            f"m85: linear {c}*r0 + r1",
            f"int f(int a, int b){{return {c}*a + b;}}",
            [(2, 5, 2 * c + 5), (-1, 3, -c + 3)],
        ))

    out: list[dict[str, Any]] = []
    if workers <= 1:
        for t in tasks:
            row = _compile_worker(t)
            if row:
                out.append(row)
        return out

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_compile_worker, t) for t in tasks]
        for fut in as_completed(futs):
            row = fut.result()
            if row:
                out.append(row)
    return out


def build_dataset(out_path: Path, scale: int = 0, workers: int = 4) -> dict[str, int]:
    entries = build_synthetic_m85_entries()
    compiled = build_compiled_m85_entries(scale=scale, workers=workers)
    entries.extend(compiled)

    seen = set()
    deduped = []
    for item in entries:
        key = (item["prompt"], item["bin_hex"])
        if key not in seen:
            seen.add(key)
            deduped.append(item)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for item in deduped:
            f.write(json.dumps(item) + "\n")

    return {
        "total": len(deduped),
        "synthetic": len(entries) - len(compiled),
        "compiled": len(compiled),
    }


def main_cli() -> int:
    p = argparse.ArgumentParser(description="Build Cortex-M85 (prompt, bin_hex) dataset")
    p.add_argument("--out", default="data/m85_binary_pairs.jsonl", help="Output JSONL path")
    p.add_argument("--scale", type=int, default=0, help="Extra parameterized C kernels to compile")
    p.add_argument("--workers", type=int, default=4, help="Parallel compiler workers")
    args = p.parse_args()

    stats = build_dataset(Path(args.out), scale=args.scale, workers=args.workers)
    print(json.dumps({"out": args.out, **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
