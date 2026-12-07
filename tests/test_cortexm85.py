#!/usr/bin/env python3
"""Unit tests for ARM Cortex-M85 (ARMv8.1-M) support."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

from cortexm85_emu import CortexM85Emulator, run_m85, self_test
from generate_m85_dataset import build_dataset
from scripts.generate_m85_c_tests import (
    BUILTIN_M85_C_TESTS,
    compile_and_verify_cases,
)
from scripts.m85_local_onnx_toolgen import register_and_verify_m85_tool
from scripts.test_platform import handle_emulate


class CortexM85Tests(unittest.TestCase):
    def test_self_test(self) -> None:
        self.assertTrue(self_test())

    def test_arithmetic_and_sdiv(self) -> None:
        emu = CortexM85Emulator()
        # add r0, r0, r1; bx lr
        res = emu.run(bytes.fromhex("08447047"), r0=-12, r1=30)
        self.assertTrue(res.ok)
        self.assertEqual(res.exit_r0, 18)

        # sdiv r0, r0, r1; bx lr
        res_div = emu.run(bytes.fromhex("90fbf1f07047"), r0=-100, r1=4)
        self.assertTrue(res_div.ok)
        self.assertEqual(res_div.exit_r0, -25)

    def test_gcd_loop_and_stack(self) -> None:
        gcd_hex = "002906d090fbf1f202fb110208461146f6e77047"
        res = run_m85(bytes.fromhex(gcd_hex), r0=84, r1=30, trace=True)
        self.assertTrue(res.ok)
        self.assertEqual(res.exit_r0, 6)
        self.assertGreater(len(res.trace), 0)

        # push {r4, lr}; movs r4, #10; adds r0, r0, r4; pop {r4, pc}
        res_st = run_m85(bytes.fromhex("10b50a24001910bd"), r0=32)
        self.assertTrue(res_st.ok)
        self.assertEqual(res_st.exit_r0, 42)

    def test_m85_toolgen_registry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = register_and_verify_m85_tool(
                bytes.fromhex("08447047"),
                "m85: add r0 + r1",
                Path(tmp),
                name="add_m85",
                r0=7,
                r1=8,
                expect=15,
            )
            self.assertTrue(out["passed"])
            reg = json.loads((Path(tmp) / "registry.json").read_text(encoding="utf-8"))
            self.assertIn("add_m85", reg["tools"])

    def test_platform_emulate_m85(self) -> None:
        out = handle_emulate({
            "arch": "cortex-m85",
            "hex": "08447047",
            "a0": 11,
            "a1": 22,
            "vectors": [{"a0": 3, "a1": 4}],
        })
        self.assertEqual(out["arch"], "cortex-m85")
        self.assertTrue(out["exec"]["ok"])
        self.assertEqual(out["exec"]["exit_r0"], 33)
        self.assertEqual(out["vector_results"][0]["exit_r0"], 7)

    def test_generate_m85_c_tests_pipeline(self) -> None:
        add_case = [BUILTIN_M85_C_TESTS[0]]
        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "m85_tests.jsonl"
            with patch("scripts.generate_m85_c_tests.shutil.which", return_value="/usr/bin/arm-none-eabi-gcc"), \
                 patch("scripts.generate_m85_c_tests.compile_c_to_m85_bin", return_value=bytes.fromhex("08447047")):
                summary = compile_and_verify_cases(add_case, out_path=out_jsonl)
            self.assertTrue(summary["has_arm_gcc"])
            self.assertEqual(summary["compiled"], 1)
            self.assertEqual(summary["verified"], 1)
            self.assertTrue(out_jsonl.exists())

    def test_generate_m85_dataset_bin_hex(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "m85_pairs.jsonl"
            stats = build_dataset(out_path, scale=0, workers=1)
            self.assertGreaterEqual(stats["synthetic"], 4)
            lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
            self.assertGreaterEqual(len(lines), 4)
            for row in lines:
                self.assertIn("prompt", row)
                self.assertIn("bin_hex", row)
                self.assertEqual(len(bytes.fromhex(row["bin_hex"])) % 2, 0)


if __name__ == "__main__":
    unittest.main()
