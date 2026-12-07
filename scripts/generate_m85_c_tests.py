#!/usr/bin/env python3
"""
scripts/generate_m85_c_tests.py — Generate Cortex-M85 C test kernels using an
LLM (Anthropic Claude or DeepSeek, or built-in offline templates), compile them
with `arm-none-eabi-gcc -mcpu=cortex-m85 -mthumb`, and verify in CortexM85Emulator.

Usage:
  # Offline mode (uses built-in C kernels, compiles if arm-none-eabi-gcc is installed)
  python3 scripts/generate_m85_c_tests.py --offline --out data/m85_c_tests.jsonl

  # LLM mode (uses ANTHROPIC_API_KEY or DEEPSEEK_API_KEY)
  python3 scripts/generate_m85_c_tests.py --provider anthropic --count 5 --out data/m85_c_tests.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cortexm85_emu import compile_c_to_m85_bin, run_m85  # noqa: E402

BUILTIN_M85_C_TESTS: list[dict[str, Any]] = [
    {
        "name": "m85_add",
        "prompt": "m85: add two integers r0 + r1",
        "c_code": "int test_fn(int a, int b) { return a + b; }",
        "vectors": [[4, 5, 9], [-12, 30, 18]],
    },
    {
        "name": "m85_sdiv",
        "prompt": "m85: signed integer division r0 / r1",
        "c_code": "int test_fn(int a, int b) { return b ? (a / b) : 0; }",
        "vectors": [[-42, 6, -7], [100, 5, 20]],
    },
    {
        "name": "m85_gcd",
        "prompt": "m85: greatest common divisor gcd(r0, r1)",
        "c_code": (
            "int test_fn(int a, int b) {\n"
            "    while (b != 0) {\n"
            "        int t = a % b;\n"
            "        a = b;\n"
            "        b = t;\n"
            "    }\n"
            "    return a;\n"
            "}"
        ),
        "vectors": [[48, 18, 6], [84, 30, 6]],
    },
    {
        "name": "m85_fact",
        "prompt": "m85: recursive factorial of n",
        "c_code": (
            "int test_fn(int n, int unused) {\n"
            "    (void)unused;\n"
            "    if (n <= 1) return 1;\n"
            "    return n * test_fn(n - 1, 0);\n"
            "}"
        ),
        "vectors": [[5, 0, 120], [6, 0, 720]],
    },
]

_SYSTEM_PROMPT = (
    "You are an ARM Cortex-M85 (ARMv8.1-M Thumb-2) bare-metal C test generator. "
    "Output ONLY a JSON array of objects, each with keys: "
    "'name' (snake_case), 'prompt' (short description), 'c_code' (a single freestanding C function "
    "'int test_fn(int a, int b)' with no includes or libc calls), and 'vectors' "
    "(list of [r0, r1, expected_r0] integer triples)."
)


def synthesize_c_tests_with_llm(provider_name: str, count: int) -> list[dict[str, Any]]:
    from generate_dataset import AnthropicProvider, DeepSeekProvider

    if provider_name == "anthropic":
        provider = AnthropicProvider()
    elif provider_name == "deepseek":
        provider = DeepSeekProvider()
    else:
        raise ValueError(f"Unsupported provider: {provider_name}")

    user_msg = (
        f"Generate {count} distinct freestanding Cortex-M85 C test functions "
        "(e.g., bitcount, clamp, abs_diff, power, fibonacci, saturating add)."
    )
    raw_text = provider.generate(_SYSTEM_PROMPT, user_msg)
    start = raw_text.find("[")
    end = raw_text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError(f"LLM did not return a JSON array: {raw_text[:200]}")
    return json.loads(raw_text[start : end + 1])


def compile_and_verify_cases(
    cases: list[dict[str, Any]], out_path: Path | None = None
) -> dict[str, Any]:
    has_gcc = bool(shutil.which("arm-none-eabi-gcc") and shutil.which("arm-none-eabi-objcopy"))
    results = []
    compiled_ok = 0
    verified_ok = 0

    for item in cases:
        c_code = item["c_code"]
        vectors = item.get("vectors", [])
        entry: dict[str, Any] = {
            "name": item["name"],
            "prompt": item["prompt"],
            "c_code": c_code,
            "vectors": vectors,
            "compiled": False,
            "verified": False,
            "bin_hex": None,
            "error": None,
        }
        if has_gcc:
            try:
                raw_bin = compile_c_to_m85_bin(c_code)
                entry["compiled"] = True
                entry["bin_hex"] = raw_bin.hex()
                compiled_ok += 1
                all_pass = True
                for r0, r1, exp in vectors:
                    res = run_m85(raw_bin, r0=int(r0), r1=int(r1))
                    if not (res.ok and res.exit_r0 == int(exp)):
                        all_pass = False
                        entry["error"] = f"vec ({r0},{r1}): got {res.exit_r0}, exp {exp}, fault={res.fault}"
                        break
                entry["verified"] = all_pass
                if all_pass:
                    verified_ok += 1
            except Exception as exc:
                entry["error"] = str(exc)
        else:
            entry["error"] = "arm-none-eabi-gcc not installed (C source generated only)"
        results.append(entry)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for row in results:
                f.write(json.dumps(row) + "\n")

    return {
        "has_arm_gcc": has_gcc,
        "total": len(results),
        "compiled": compiled_ok,
        "verified": verified_ok,
        "results": results,
    }


def main_cli() -> int:
    p = argparse.ArgumentParser(description="Generate & compile Cortex-M85 C tests via LLM")
    p.add_argument("--provider", choices=["anthropic", "deepseek"], default="anthropic")
    p.add_argument("--count", type=int, default=4, help="Number of LLM C tests to generate")
    p.add_argument("--offline", action="store_true", help="Use built-in C test kernels without LLM API")
    p.add_argument("--out", default="data/m85_c_tests.jsonl", help="Output JSONL path")
    args = p.parse_args()

    if args.offline:
        cases = BUILTIN_M85_C_TESTS[: max(1, args.count)]
    else:
        cases = synthesize_c_tests_with_llm(args.provider, args.count)

    summary = compile_and_verify_cases(cases, out_path=Path(args.out))
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    print(f"Wrote {summary['total']} Cortex-M85 C test cases to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
