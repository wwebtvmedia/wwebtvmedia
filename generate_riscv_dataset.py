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
import concurrent.futures
import json
import os
import random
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


LLM_REQUESTS: List[Tuple[str, str]] = [
    ("rv64 llm: count trailing zeros of a", "Write a standalone C function `long f(unsigned long a)` that returns the number of trailing zero bits in a (64 if a == 0), using only loops/bitwise ops."),
    ("rv64 llm: reverse bits of 32-bit integer a", "Write a standalone C function `long f(unsigned long a)` that reverses the lower 32 bits of a and returns the result."),
    ("rv64 llm: integer square root of a", "Write a standalone C function `long f(long a)` that returns floor(sqrt(a)) for a >= 0 (0 if a < 0)."),
    ("rv64 llm: modular exponentiation a^b mod 1000000007", "Write a standalone C function `long f(long a, long b)` that computes (a^b) % 1000000007 for b >= 0 using binary exponentiation."),
    ("rv64 llm: lcm of two positive integers a and b", "Write a standalone C function `long f(long a, long b)` that computes the least common multiple of a and b."),
    ("rv64 llm: check if a is prime (1 or 0)", "Write a standalone C function `long f(long a)` that returns 1 if a is prime and 0 otherwise."),
    ("rv64 llm: next power of two >= a", "Write a standalone C function `long f(long a)` that returns the smallest power of 2 >= a (1 if a <= 1)."),
    ("rv64 llm: gray code of a", "Write a standalone C function `long f(long a)` that returns a ^ (a >> 1)."),
    ("rv64 llm: count digits of integer a", "Write a standalone C function `long f(long a)` that returns the number of decimal digits in a (1 if a == 0)."),
    ("rv64 llm: sum of even numbers up to a", "Write a standalone C function `long f(long a)` that returns the sum of all even integers from 2 up to a."),
    ("rv64 llm: josephus problem survivor for n=a, k=b", "Write a standalone C function `long f(long a, long b)` that solves the Josephus problem iteratively for n=a people and step k=b (0-indexed)."),
    ("rv64 llm: hamming distance between a and b", "Write a standalone C function `long f(unsigned long a, unsigned long b)` that returns the Hamming distance (popcount of a ^ b)."),
]


def _load_dotenv(env_path: Path = Path(".env")) -> Dict[str, str]:
    env: Dict[str, str] = {}
    if not env_path.exists():
        return env
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _resolve_llm_config() -> Optional[Dict[str, str]]:
    """Resolve local (Ollama) or remote (OpenAI-compatible / Anthropic) LLM config."""
    dotenv = _load_dotenv()

    def _get(key: str, default: str = "") -> str:
        return os.environ.get(key) or dotenv.get(key, default)

    provider = _get("LLM_PROVIDER").lower()
    api_key = _get("LLM_API_KEY") or _get("OPENAI_API_KEY") or _get("DEEPSEEK_API_KEY") or _get("ANTHROPIC_API_KEY")
    base_url = _get("LLM_BASE_URL") or _get("OPENAI_BASE_URL")
    model = _get("LLM_MODEL")

    if api_key:
        if not provider:
            provider = "anthropic" if "anthropic" in base_url else "openai"
        if provider == "anthropic":
            return {
                "provider": "anthropic",
                "api_key": api_key,
                "base_url": (base_url or "https://api.anthropic.com").rstrip("/"),
                "model": model or "claude-3-5-sonnet-latest",
            }
        default_url = "https://api.deepseek.com/v1" if provider == "deepseek" else "https://api.openai.com/v1"
        default_model = "deepseek-coder" if provider == "deepseek" else "gpt-4o-mini"
        return {
            "provider": "openai",
            "api_key": api_key,
            "base_url": (base_url or default_url).rstrip("/"),
            "model": model or default_model,
        }

    # Fallback: check local Ollama server
    ollama_url = (_get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
    try:
        with urllib.request.urlopen(f"{ollama_url}/api/tags", timeout=1.5) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name") for m in tags.get("models", []) if m.get("name")]
        if models:
            return {
                "provider": "openai",
                "api_key": "ollama",
                "base_url": f"{ollama_url}/v1",
                "model": model or models[0],
            }
    except Exception:
        pass
    return None


def _extract_c_code(text: str) -> str:
    m = re.search(r"```(?:c|cpp)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else text).strip()


def call_llm_for_c(cfg: Dict[str, str], instruction: str) -> str:
    """Query configured local/remote LLM for a standalone C function."""
    sys_msg = (
        "Output ONLY valid standalone C code (no includes, no main, no explanation). "
        "Define `long f(...)` as the first function so it compiles with `riscv64-unknown-elf-gcc -march=rv64im -O2`."
    )
    if cfg["provider"] == "anthropic":
        payload = {
            "model": cfg["model"],
            "max_tokens": 512,
            "system": sys_msg,
            "messages": [{"role": "user", "content": instruction}],
        }
        headers = {
            "x-api-key": cfg["api_key"],
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        url = f"{cfg['base_url']}/v1/messages"
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        blocks = data.get("content", [])
        raw_txt = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))
        return _extract_c_code(raw_txt)

    payload = {
        "model": cfg["model"],
        "temperature": 0.2,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": instruction},
        ],
    }
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    url = f"{cfg['base_url']}/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return _extract_c_code(content)


def build_llm_entries(limit: int, max_bytes: int = 512) -> List[Dict]:
    """Generate C via local/remote LLM, compile to RV64IM, and verify in RV64Emulator."""
    if limit <= 0:
        return []
    cfg = _resolve_llm_config()
    if cfg is None:
        print("No local Ollama or LLM_API_KEY configured in .env; skipping LLM generation.")
        return []

    emu = RV64Emulator(max_steps=50_000)
    entries: List[Dict] = []
    for prompt, instruction in LLM_REQUESTS[:limit]:
        try:
            c_src = call_llm_for_c(cfg, instruction)
            raw = compile_c_to_rv64_bin(c_src, march="rv64im", opt="-O2")
        except Exception as e:
            print(f"LLM/compile failed for '{prompt}': {e}")
            continue
        if not raw or len(raw) > max_bytes or len(raw) % 4 != 0:
            continue
        res = emu.run(raw, a0=7, a1=3)
        if not res.ok or res.mcause is not None:
            continue
        entries.append({
            "prompt": prompt,
            "bin_hex": raw.hex(),
            "source": f"llm:{cfg['model']}",
        })
    return entries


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


def build_algo_and_mailbox_entries(max_bytes: int = 512) -> List[Dict]:
    """Compile and verify algorithmic, bit-manipulation, and mailbox-memory RV64IM C kernels."""
    specs = [
        ("rv64: popcount of a", "long f(long a) { unsigned long x = (unsigned long)a; long c = 0; while (x) { c += (x & 1UL); x >>= 1; } return c; }", 0x55, 0),
        ("rv64: is power of two", "long f(long a) { return (a > 0 && (a & (a - 1)) == 0) ? 1 : 0; }", 16, 0),
        ("rv64: count trailing zeros of a", "long f(long a) { if (a == 0) return 64; unsigned long x = (unsigned long)a; long c = 0; while ((x & 1UL) == 0) { x >>= 1; c++; } return c; }", 24, 0),
        ("rv64: parity of a", "long f(long a) { unsigned long x = (unsigned long)a; long p = 0; while (x) { p ^= (x & 1UL); x >>= 1; } return p; }", 7, 0),
        ("rv64: sign of integer a", "long f(long a) { return (a > 0) - (a < 0); }", -9, 0),
        ("rv64: absolute difference |a - b|", "long f(long a, long b) { return a >= b ? a - b : b - a; }", 3, 10),
        ("rv64: clamp a between 0 and b", "long f(long a, long b) { if (a < 0) return 0; if (a > b) return b; return a; }", 15, 10),
        ("rv64: lcm of a and b", "long f(long a, long b) { if (a == 0 || b == 0) return 0; long x = a, y = b; while (y) { long t = x % y; x = y; y = t; } return (a / x) * b; }", 12, 18),
        ("rv64: is_prime a", "long f(long a) { if (a < 2) return 0; for (long d = 2; d * d <= a; d++) { if (a % d == 0) return 0; } return 1; }", 17, 0),
        ("rv64: integer sqrt of a", "long f(long a) { if (a <= 0) return 0; long r = 0; while ((r + 1) * (r + 1) <= a) r++; return r; }", 50, 0),
        ("rv64: sum of decimal digits of a", "long f(long a) { if (a < 0) a = -a; long s = 0; while (a > 0) { s += a % 10; a /= 10; } return s; }", 1234, 0),
        ("rv64: count decimal digits of a", "long f(long a) { if (a == 0) return 1; if (a < 0) a = -a; long c = 0; while (a > 0) { c++; a /= 10; } return c; }", 9081, 0),
        ("rv64: modular power (a^b) mod 1000000007", "long f(long a, long b) { long mod = 1000000007L; long res = 1; a %= mod; while (b > 0) { if (b & 1) res = (res * a) % mod; a = (a * a) % mod; b >>= 1; } return res; }", 2, 10),
        ("rv64: triangular number n*(n+1)/2", "long f(long a) { return a <= 0 ? 0 : (a * (a + 1)) / 2; }", 10, 0),
        ("rv64: bitwise xor of a and b", "long f(long a, long b) { return a ^ b; }", 12, 10),
        ("rv64: bitwise and of a and b", "long f(long a, long b) { return a & b; }", 12, 10),
        ("rv64: bitwise or of a and b", "long f(long a, long b) { return a | b; }", 12, 10),
        ("rv64: shift left a << (b & 63)", "long f(long a, long b) { return a << (b & 63); }", 3, 4),
        ("rv64: arithmetic shift right a >> (b & 63)", "long f(long a, long b) { return a >> (b & 63); }", -32, 2),
        ("rv64: mailbox write and read sum at 0x81000000", "long f(long a, long b) { volatile long *m = (volatile long *)0x81000000UL; m[0] = a; m[1] = b; return m[0] + m[1]; }", 11, 22),
        ("rv64: mailbox array 4-element sum", "long f(long a, long b) { volatile long *m = (volatile long *)0x81000000UL; m[0] = a; m[1] = b; m[2] = a + b; m[3] = a * b; long s = 0; for (int i = 0; i < 4; i++) s += m[i]; return s; }", 3, 4),
        ("rv64: mailbox dot product of (a,b) and (b,a)", "long f(long a, long b) { volatile long *m = (volatile long *)0x81000000UL; m[0] = a; m[1] = b; m[2] = b; m[3] = a; return m[0] * m[2] + m[1] * m[3]; }", 5, 6),
    ]
    emu = RV64Emulator(max_steps=50_000)
    entries: List[Dict] = []
    for prompt, c_src, test_a0, test_a1 in specs:
        for opt in ("-O2", "-Os"):
            try:
                raw = compile_c_to_rv64_bin(c_src, march="rv64im", opt=opt)
            except Exception:
                continue
            if not raw or len(raw) > max_bytes or len(raw) % 4 != 0:
                continue
            res = emu.run(raw, a0=test_a0, a1=test_a1)
            if not res.ok or res.mcause is not None:
                continue
            p_full = prompt if opt == "-O2" else f"{prompt} ({opt})"
            entries.append({
                "prompt": p_full,
                "bin_hex": raw.hex(),
                "source": f"algo-c:{opt}",
            })
    return entries


def _compile_and_verify_spec(spec: Tuple[str, str, str, int]) -> Optional[Dict]:
    """Compile a C kernel spec and verify it across multiple RV64Emulator inputs."""
    prompt, c_src, opt, max_bytes = spec
    try:
        raw = compile_c_to_rv64_bin(c_src, march="rv64im", opt=opt)
    except Exception:
        return None
    if not raw or len(raw) > max_bytes or len(raw) % 4 != 0:
        return None
    emu = RV64Emulator(max_steps=50_000)
    for ta0, ta1 in ((7, 3), (0, 0), (12, 5)):
        res = emu.run(raw, a0=ta0, a1=ta1)
        if not res.ok or res.mcause is not None:
            return None
    return {
        "prompt": prompt,
        "bin_hex": raw.hex(),
        "source": f"scaled-c:{opt}",
    }


def build_scaled_c_entries(
    target_count: int = 1000,
    opt_levels: Tuple[str, ...] = ("-O2", "-Os", "-O1"),
    max_bytes: int = 512,
    seed: int = 42,
    workers: int = 8,
) -> List[Dict]:
    """Generate a large, emulator-verified RV64IM corpus via parameterized C templates."""
    if target_count <= 0:
        return []
    rng = random.Random(seed)
    candidates: List[Tuple[str, str, str, int]] = []
    seen_prompts = set()
    # Over-sample slightly to account for any deduplication or size-filtered binaries
    pool_size = max(target_count + 32, int(target_count * 1.25))
    attempts, max_attempts = 0, pool_size * 10

    while len(candidates) < pool_size and attempts < max_attempts:
        attempts += 1
        family = rng.randrange(4)
        opt = rng.choice(opt_levels)
        opt_tag = "" if opt == "-O2" else f" ({opt})"

        if family == 0:  # Affine / polynomial / bilinear expressions
            sub = rng.randrange(3)
            if sub == 0:
                c1, c2, c0 = rng.randint(1, 15), rng.randint(1, 15), rng.randint(-64, 64)
                prompt = f"rv64: compute {c1}*a + {c2}*b + ({c0}){opt_tag}"
                c_src = f"long f(long a, long b) {{ return {c1}L * a + {c2}L * b + ({c0}L); }}"
            elif sub == 1:
                c2, c1, c0 = rng.randint(1, 7), rng.randint(-9, 9), rng.randint(-32, 32)
                prompt = f"rv64: polynomial {c2}*a*a + ({c1})*a + ({c0}){opt_tag}"
                c_src = f"long f(long a) {{ return {c2}L * a * a + ({c1}L) * a + ({c0}L); }}"
            else:
                k1, k2 = rng.randint(-16, 16), rng.randint(-16, 16)
                prompt = f"rv64: product (a + ({k1})) * (b + ({k2})){opt_tag}"
                c_src = f"long f(long a, long b) {{ return (a + ({k1}L)) * (b + ({k2}L)); }}"

        elif family == 1:  # Bitwise / shift / mask combinations
            sub = rng.randrange(2)
            if sub == 0:
                k1 = rng.randint(1, 255)
                m2 = rng.choice([0xF, 0x1F, 0x3F, 0x7F, 0xFF])
                prompt = f"rv64: bitwise (a ^ {k1}) + (b & 0x{m2:x}){opt_tag}"
                c_src = f"long f(long a, long b) {{ return (a ^ {k1}L) + (b & 0x{m2:x}L); }}"
            else:
                s1 = rng.randint(1, 7)
                k1 = rng.randint(1, 63)
                prompt = f"rv64: shift ((unsigned long)a >> {s1}) + (b * {k1}){opt_tag}"
                c_src = f"long f(long a, long b) {{ return (long)(((unsigned long)a >> {s1}) + (unsigned long)(b * {k1}L)); }}"

        elif family == 2:  # Bounded loops & parameterized sequences
            sub = rng.randrange(2)
            if sub == 0:
                k1, k2 = rng.randint(1, 9), rng.randint(-5, 12)
                prompt = f"rv64: bounded sum i=1..clamp(a,0,32) of {k1}*i + ({k2}){opt_tag}"
                c_src = (
                    "long f(long a) { if (a <= 0) return 0; if (a > 32) a = 32; "
                    f"long s = 0; for (long i = 1; i <= a; i++) s += {k1}L * i + ({k2}L); return s; }}"
                )
            else:
                s0, s1 = rng.randint(0, 5), rng.randint(1, 7)
                prompt = f"rv64: generalized fibonacci(a) with seeds ({s0}, {s1}){opt_tag}"
                c_src = (
                    f"long f(long a) {{ if (a <= 0) return {s0}L; if (a == 1) return {s1}L; "
                    "if (a > 40) a = 40; "
                    f"long x = {s0}L, y = {s1}L; for (long i = 2; i <= a; i++) {{ long t = x + y; x = y; y = t; }} return y; }}"
                )

        else:  # Mailbox array kernels at 0x81000000
            w0, w1, w2 = rng.randint(1, 7), rng.randint(1, 7), rng.randint(1, 5)
            prompt = f"rv64: mailbox weighted sum {w0}*a + {w1}*b + {w2}*(a+b){opt_tag}"
            c_src = (
                "long f(long a, long b) { volatile long *m = (volatile long *)0x81000000UL; "
                f"m[0] = a; m[1] = b; m[2] = a + b; return {w0}L * m[0] + {w1}L * m[1] + {w2}L * m[2]; }}"
            )

        if prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        candidates.append((prompt, c_src, opt, max_bytes))

    entries: List[Dict] = []
    seen_hex = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for item in pool.map(_compile_and_verify_spec, candidates):
            if item is None:
                continue
            if item["bin_hex"] in seen_hex:
                continue
            seen_hex.add(item["bin_hex"])
            entries.append(item)
            if len(entries) >= target_count:
                break
    return entries


def main() -> int:
    p = argparse.ArgumentParser(description="Build RISC-V 32-bit binary dataset JSONL")
    p.add_argument("--out", default="data/riscv_binary_pairs.jsonl")
    p.add_argument("--limit", type=int, default=100, help="Max HF riscv64 rows to assemble")
    p.add_argument("--opt", default="-O2", help="Optimization filter (e.g. -O0, -O2, or '' for all)")
    p.add_argument("--max-bytes", type=int, default=512, help="Max binary length in bytes (must fit MAX_CODE_LEN)")
    p.add_argument("--cot-limit", type=int, default=120, help="Max recursive Chain-of-Thought kernels to generate")
    p.add_argument("--cot-depth", type=int, default=2, help="Max composition depth for recursive CoT kernels")
    p.add_argument("--llm-limit", type=int, default=0, help="Max C kernels to synthesize via local/remote LLM")
    p.add_argument("--scale", type=int, default=0, help="Generate N additional parameterized C kernels in parallel")
    p.add_argument("--workers", type=int, default=8, help="Parallel compiler workers for --scale")
    p.add_argument("--synthetic-only", action="store_true", help="Only build verified synthetic RV64IM kernels")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    entries = build_synthetic_entries()
    print(f"Verified {len(entries)} synthetic RV64IM kernels in emulator.")

    algo_entries = build_algo_and_mailbox_entries(max_bytes=args.max_bytes)
    print(f"Verified {len(algo_entries)} algorithmic/mailbox RV64IM kernels in emulator.")
    entries.extend(algo_entries)

    if args.cot_limit > 0:
        cot_entries = build_recursive_cot_entries(
            max_depth=args.cot_depth,
            max_bytes=args.max_bytes,
            max_entries=args.cot_limit,
        )
        print(f"Verified {len(cot_entries)} recursive CoT RV64IM kernels in emulator.")
        entries.extend(cot_entries)

    if args.llm_limit > 0:
        llm_entries = build_llm_entries(args.llm_limit, max_bytes=args.max_bytes)
        print(f"Compiled & verified {len(llm_entries)} LLM-generated RV64IM kernels in emulator.")
        entries.extend(llm_entries)

    if args.scale > 0:
        scaled_entries = build_scaled_c_entries(
            target_count=args.scale,
            max_bytes=args.max_bytes,
            workers=args.workers,
        )
        print(f"Compiled & verified {len(scaled_entries)} scaled RV64IM kernels in emulator.")
        entries.extend(scaled_entries)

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
