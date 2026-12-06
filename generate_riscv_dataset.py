#!/usr/bin/env python3
"""
generate_riscv_dataset.py — Build a (prompt, raw 32-bit RV64IM binary) JSONL dataset.

Sources:
  1. Hugging Face `ronantakizawa/leetcode-assembly` (filtered to `architecture == "riscv64"`),
     assembled via `riscv64-unknown-elf-as -march=rv64im` into raw 32-bit instruction bytes.
  2. Verified synthetic RV64IM C kernels compiled with `-fPIC -march=rv64im` and
     validated in `riscv_emu.RV64Emulator`.

Output format (compatible with `main.py train-code`):
  {"prompt": "...", "bin_hex": "<little-endian 32-bit instruction bytes in hex>"}

Usage:
  python3 generate_riscv_dataset.py --limit 200 --out data/riscv_binary_pairs.jsonl
  python3 generate_riscv_dataset.py --synthetic-only --out data/riscv_binary_pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from riscv_emu import RV64Emulator, assemble_rv64, compile_c_to_rv64_bin

HF_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=ronantakizawa/leetcode-assembly&config=default&split=train"
)

# Verified standalone RV64IM C kernels (prompt, c_source, test_args, expected_a0)
SYNTHETIC_KERNELS: List[Tuple[str, str, Tuple[int, int], int]] = [
    ("rv64: return constant 42", "long f(void) { return 42; }", (0, 0), 42),
    ("rv64: add two integers a + b", "long f(long a, long b) { return a + b; }", (7, 5), 12),
    ("rv64: subtract b from a", "long f(long a, long b) { return a - b; }", (15, 4), 11),
    ("rv64: multiply a by b", "long f(long a, long b) { return a * b; }", (6, 7), 42),
    ("rv64: integer divide a by b", "long f(long a, long b) { return b ? a / b : 0; }", (20, 4), 5),
    ("rv64: modulo a % b", "long f(long a, long b) { return b ? a % b : 0; }", (23, 5), 3),
    ("rv64: max of two integers", "long f(long a, long b) { return a > b ? a : b; }", (3, 9), 9),
    ("rv64: min of two integers", "long f(long a, long b) { return a < b ? a : b; }", (3, 9), 3),
    ("rv64: abs value of a", "long f(long a) { return a < 0 ? -a : a; }", (-13, 0), 13),
    ("rv64: square of a", "long f(long a) { return a * a; }", (9, 0), 81),
    ("rv64: sum 1 to n", "long f(long n) { long s = 0; for (long i = 1; i <= n; i++) s += i; return s; }", (10, 0), 55),
    ("rv64: factorial of n", "long f(long n) { long r = 1; for (long i = 2; i <= n; i++) r *= i; return r; }", (5, 0), 120),
    ("rv64: fibonacci n", "long f(long n) { long a=0, b=1; for (long i=0; i<n; i++) { long t=a+b; a=b; b=t; } return a; }", (7, 0), 13),
    ("rv64: bitwise xor of a and b", "long f(long a, long b) { return a ^ b; }", (0xAA, 0x0F), 0xA5),
    ("rv64: popcount of 64-bit word", "long f(unsigned long x) { long c=0; while (x) { c += x & 1; x >>= 1; } return c; }", (0b101101, 0), 4),
    ("rv64: gcd of a and b", "long f(long a, long b) { while (b) { long t = a % b; a = b; b = t; } return a; }", (48, 18), 6),
]

_DIRECTIVE_SKIP = re.compile(
    r"^\s*\.(file|ident|section|globl|type|size|align|p2align|attribute|cfi_|loc|text)\b"
)


def clean_assembly_for_raw_text(asm_text: str) -> str:
    """Strip ELF metadata directives and disable compressed RVC instructions."""
    lines = [".option norvc", ".text"]
    for line in asm_text.splitlines():
        if _DIRECTIVE_SKIP.match(line):
            continue
        # Replace symbolic PLT/external calls or keep pure local labels/instructions
        lines.append(line)
    return "\n".join(lines) + "\n"


def fetch_hf_rows(offset: int, length: int, max_retries: int = 4) -> Dict:
    url = f"{HF_ROWS_URL}&offset={offset}&length={length}"
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": "wwebtvmedia/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503, 504) and attempt < max_retries:
                retry_after = e.headers.get("Retry-After") if e.headers else None
                try:
                    wait_s = min(15.0, float(retry_after)) if retry_after else float(2 ** (attempt + 1))
                except ValueError:
                    wait_s = float(2 ** (attempt + 1))
                print(f"HF API HTTP {e.code} at offset={offset}; retrying in {wait_s:.1f}s...")
                time.sleep(wait_s)
                continue
            raise


def build_synthetic_entries() -> List[Dict]:
    emu = RV64Emulator(max_steps=50_000)
    entries = []
    for prompt, c_src, (a0, a1), expected in SYNTHETIC_KERNELS:
        raw = compile_c_to_rv64_bin(c_src, march="rv64im", opt="-O2")
        res = emu.run(raw, a0=a0, a1=a1)
        if not res.ok or res.exit_a0 != expected:
            raise RuntimeError(f"Synthetic kernel failed emulator check: {prompt} -> {res}")
        entries.append({
            "prompt": prompt,
            "bin_hex": raw.hex(),
            "source": "synthetic-rv64im",
        })
    return entries


def build_recursive_cot_entries(
    max_depth: int = 2,
    max_bytes: int = 512,
    max_entries: int = 120,
) -> List[Dict]:
    """Recursively compose verified RV64IM kernels using Chain-of-Thought prompts."""
    emu = RV64Emulator(max_steps=50_000)
    entries: List[Dict] = []
    seen_prompts = set()

    def _compile_and_verify(prompt: str, c_src: str, args: Tuple[int, int], expected: int) -> Optional[Dict]:
        if prompt in seen_prompts:
            return None
        try:
            raw = compile_c_to_rv64_bin(c_src, march="rv64im", opt="-O2")
        except Exception:
            return None
        if not raw or len(raw) > max_bytes or len(raw) % 4 != 0:
            return None
        res = emu.run(raw, a0=args[0], a1=args[1])
        if not res.ok or res.exit_a0 != expected:
            return None
        seen_prompts.add(prompt)
        return {
            "prompt": prompt,
            "bin_hex": raw.hex(),
            "source": "recursive-cot-rv64im",
        }

    # 1. Truly recursive C algorithms with explicit Chain-of-Thought decomposition
    recursive_specs: List[Tuple[str, str, Tuple[int, int], int]] = [
        (
            "rv64 cot: base n<=1 return 1; else return n * rec(n-1)",
            "long rec(long n) { return n <= 1 ? 1 : n * rec(n - 1); }\nlong f(long n) { return rec(n); }",
            (6, 0),
            720,
        ),
        (
            "rv64 cot: base n<=1 return n; else return rec(n-1) + rec(n-2)",
            "long rec(long n) { return n <= 1 ? n : rec(n - 1) + rec(n - 2); }\nlong f(long n) { return rec(n); }",
            (8, 0),
            21,
        ),
        (
            "rv64 cot: base b==0 return a; else return rec(b, a%b)",
            "long rec(long a, long b) { return b == 0 ? a : rec(b, a % b); }\nlong f(long a, long b) { return rec(a, b); }",
            (84, 30),
            6,
        ),
        (
            "rv64 cot: base n<=0 return 0; else return (n%10) + rec(n/10)",
            "long rec(long n) { return n <= 0 ? 0 : (n % 10) + rec(n / 10); }\nlong f(long n) { return rec(n); }",
            (9876, 0),
            30,
        ),
        (
            "rv64 cot: base e==0 return 1; step h=rec(b,e/2); if e%2 return b*h*h else h*h",
            "long rec(long b, long e) { if (e <= 0) return 1; long h = rec(b, e / 2); return (e & 1) ? b * h * h : h * h; }\nlong f(long b, long e) { return rec(b, e); }",
            (3, 5),
            243,
        ),
        (
            "rv64 cot: base n<=1 return 0; step if n%2==0 n=n/2 else n=3*n+1; return 1 + rec(n)",
            "long rec(long n) { if (n <= 1) return 0; return 1 + rec((n & 1) ? (3 * n + 1) : (n / 2)); }\nlong f(long n) { return rec(n); }",
            (6, 0),
            8,
        ),
        (
            "rv64 cot: base x==0 return 0; else return (x&1) + rec(x>>1)",
            "long rec(unsigned long x) { return x == 0 ? 0 : (long)(x & 1) + rec(x >> 1); }\nlong f(unsigned long x) { return rec(x); }",
            (0b1101101, 0),
            5,
        ),
        (
            "rv64 cot: base n<=0 return 0; else return n + rec(n-1)",
            "long rec(long n) { return n <= 0 ? 0 : n + rec(n - 1); }\nlong f(long n) { return rec(n); }",
            (12, 0),
            78,
        ),
        (
            "rv64 cot: base k==0||k==n return 1; else return rec(n-1,k-1)+rec(n-1,k)",
            "long rec(long n, long k) { if (k <= 0 || k >= n) return 1; return rec(n - 1, k - 1) + rec(n - 1, k); }\nlong f(long n, long k) { return rec(n, k); }",
            (6, 2),
            15,
        ),
    ]
    for prompt, c_src, args, expected in recursive_specs:
        entry = _compile_and_verify(prompt, c_src, args, expected)
        if entry:
            entries.append(entry)

    # 2. Recursive AST composition of unary/binary primitives with CoT steps
    bin_ops = [
        ("add", lambda x, y: f"({x} + {y})", lambda x, y: x + y, lambda x, y: f"{x} + {y}"),
        ("sub", lambda x, y: f"({x} - {y})", lambda x, y: x - y, lambda x, y: f"{x} - {y}"),
        ("mul", lambda x, y: f"({x} * {y})", lambda x, y: x * y, lambda x, y: f"{x} * {y}"),
        ("max", lambda x, y: f"(({x}) > ({y}) ? ({x}) : ({y}))", lambda x, y: max(x, y), lambda x, y: f"max({x}, {y})"),
        ("min", lambda x, y: f"(({x}) < ({y}) ? ({x}) : ({y}))", lambda x, y: min(x, y), lambda x, y: f"min({x}, {y})"),
        ("xor", lambda x, y: f"(({x}) ^ ({y}))", lambda x, y: x ^ y, lambda x, y: f"{x} ^ {y}"),
    ]
    un_ops = [
        ("sq", lambda x: f"(({x}) * ({x}))", lambda x: x * x, lambda x: f"{x} * {x}"),
        ("abs", lambda x: f"(({x}) < 0 ? -({x}) : ({x}))", lambda x: abs(x), lambda x: f"abs({x})"),
        ("dbl", lambda x: f"(({x}) << 1)", lambda x: x << 1, lambda x: f"2 * {x}"),
        ("inc", lambda x: f"(({x}) + 1)", lambda x: x + 1, lambda x: f"{x} + 1"),
        ("mod97", lambda x: f"(((({x}) % 97) + 97) % 97)", lambda x: x % 97, lambda x: f"{x} % 97"),
        ("clamp100", lambda x: f"(({x}) < 0 ? 0 : (({x}) > 100 ? 100 : ({x})))", lambda x: max(0, min(100, x)), lambda x: f"clamp({x}, 0, 100)"),
    ]

    a0_test, a1_test = 11, 4

    def _recurse(depth: int, var_name: str, c_lines: List[str], steps: List[str], py_val: int) -> None:
        if len(entries) >= max_entries:
            return
        if depth >= max_depth:
            c_body = "\n  ".join(c_lines + [f"return {var_name};"])
            c_src = f"long f(long a, long b) {{\n  {c_body}\n}}"
            prompt = "rv64 cot: " + "; ".join(steps) + f"; return {var_name}"
            entry = _compile_and_verify(prompt, c_src, (a0_test, a1_test), py_val)
            if entry:
                entries.append(entry)
            return

        next_var = f"t{depth}"
        for _, c_fn, py_fn, desc_fn in un_ops:
            if len(entries) >= max_entries:
                return
            new_c = c_lines + [f"long {next_var} = {c_fn(var_name)};"]
            new_steps = steps + [f"step {len(steps) + 1}: {next_var} = {desc_fn(var_name)}"]
            _recurse(depth + 1, next_var, new_c, new_steps, py_fn(py_val))

        if depth == 1:
            for _, c_fn, py_fn, desc_fn in bin_ops[:3]:
                if len(entries) >= max_entries:
                    return
                new_c = c_lines + [f"long {next_var} = {c_fn(var_name, 'b')};"]
                new_steps = steps + [f"step {len(steps) + 1}: {next_var} = {desc_fn(var_name, 'b')}"]
                _recurse(depth + 1, next_var, new_c, new_steps, py_fn(py_val, a1_test))

    for _, c_fn, py_fn, desc_fn in bin_ops:
        if len(entries) >= max_entries:
            break
        init_c = [f"long t0 = {c_fn('a', 'b')};"]
        init_steps = [f"step 1: t0 = {desc_fn('a', 'b')}"]
        _recurse(1, "t0", init_c, init_steps, py_fn(a0_test, a1_test))

    return entries[:max_entries]


def build_web_entries(limit: int, opt_filter: Optional[str], max_bytes: int) -> List[Dict]:
    entries: List[Dict] = []
    offset = 0
    page_size = 100
    seen_prompts = set()

    while len(entries) < limit:
        try:
            data = fetch_hf_rows(offset, page_size)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            print(f"Warning: stopping HF fetch at offset={offset} ({e}); keeping {len(entries)} web samples.")
            break
        rows = data.get("rows", [])
        if not rows:
            break
        offset += len(rows)

        for item in rows:
            row = item.get("row", {})
            if row.get("architecture") != "riscv64":
                continue
            if opt_filter and row.get("optimization") != opt_filter:
                continue

            title = str(row.get("problem_title", "")).strip()
            opt = str(row.get("optimization", "")).strip()
            prompt = f"rv64 {opt}: {title}"
            if prompt in seen_prompts:
                continue

            asm = clean_assembly_for_raw_text(str(row.get("assembly", "")))
            try:
                raw = assemble_rv64(asm, march="rv64im")
            except Exception:
                continue

            if not raw or len(raw) > max_bytes or len(raw) % 4 != 0:
                continue

            seen_prompts.add(prompt)
            entries.append({
                "prompt": prompt,
                "bin_hex": raw.hex(),
                "source": "hf:ronantakizawa/leetcode-assembly",
            })
            if len(entries) >= limit:
                break

        total = data.get("num_rows_total", 0)
        if offset >= total:
            break
        time.sleep(0.5)

    return entries


def main() -> int:
    p = argparse.ArgumentParser(description="Build RISC-V 32-bit binary dataset JSONL")
    p.add_argument("--out", default="data/riscv_binary_pairs.jsonl")
    p.add_argument("--limit", type=int, default=100, help="Max HF riscv64 rows to assemble")
    p.add_argument("--opt", default="-O2", help="Optimization filter (e.g. -O0, -O2, or '' for all)")
    p.add_argument("--max-bytes", type=int, default=512, help="Max binary length in bytes (must fit MAX_CODE_LEN)")
    p.add_argument("--cot-limit", type=int, default=120, help="Max recursive Chain-of-Thought kernels to generate")
    p.add_argument("--cot-depth", type=int, default=2, help="Max composition depth for recursive CoT kernels")
    p.add_argument("--synthetic-only", action="store_true", help="Only build verified synthetic RV64IM kernels")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    entries = build_synthetic_entries()
    print(f"Verified {len(entries)} synthetic RV64IM kernels in emulator.")

    if args.cot_limit > 0:
        cot_entries = build_recursive_cot_entries(
            max_depth=args.cot_depth,
            max_bytes=args.max_bytes,
            max_entries=args.cot_limit,
        )
        print(f"Verified {len(cot_entries)} recursive CoT RV64IM kernels in emulator.")
        entries.extend(cot_entries)

    if not args.synthetic_only and args.limit > 0:
        opt_filter = args.opt if args.opt else None
        web_entries = build_web_entries(args.limit, opt_filter, args.max_bytes)
        print(f"Assembled {len(web_entries)} riscv64 samples from ronantakizawa/leetcode-assembly.")
        entries.extend(web_entries)

    merged: Dict[str, Dict] = {}
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    merged[row["prompt"]] = row
    for row in entries:
        merged[row["prompt"]] = row

    final_entries = list(merged.values())
    with open(out_path, "w", encoding="utf-8") as f:
        for row in final_entries:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(final_entries)} total pairs to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
