"""Non-regression tests for RISC-V emulator, dataset, and model inference."""

import json
import os
import unittest

import torch

import main
from riscv_emu import run_rv64, self_test


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(ROOT_DIR, "data", "riscv_binary_pairs.jsonl")
CKPT_CANDIDATES = [
    os.path.join(ROOT_DIR, "vast_outputs", "code_checkpoint.pth"),
    os.path.join(ROOT_DIR, "code_checkpoint.pth"),
]


def _find_checkpoint():
    for path in CKPT_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


class TestRiscvEmulatorNonReg(unittest.TestCase):
    """Non-regression tests for the RV64IM emulator."""

    def test_self_test_passes(self):
        self.assertTrue(self_test())

    def test_known_kernels(self):
        cases = [
            ("1305a00267800000", 0, 0, 42),   # li a0, 42; ret
            ("3305b50067800000", 4, 5, 9),    # add a0, a0, a1; ret
            ("3305b54067800000", 10, 3, 7),   # sub a0, a0, a1; ret
            ("3305b50267800000", 6, 7, 42),   # mul a0, a0, a1; ret
        ]
        for hex_code, a0, a1, expected in cases:
            with self.subTest(hex_code=hex_code):
                res = run_rv64(bytes.fromhex(hex_code), a0=a0, a1=a1, backend="python")
                self.assertTrue(res.ok, msg=res.error)
                self.assertIsNone(res.mcause)
                self.assertEqual(res.exit_a0, expected)


class TestRiscvDatasetNonReg(unittest.TestCase):
    """Non-regression tests for the RISC-V binary dataset."""

    def test_dataset_entries_valid_aligned_hex(self):
        self.assertTrue(os.path.exists(DATASET_PATH))
        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        self.assertGreater(len(lines), 0)
        for idx, line in enumerate(lines):
            row = json.loads(line)
            self.assertIn("prompt", row, msg=f"Missing prompt on line {idx + 1}")
            self.assertIn("bin_hex", row, msg=f"Missing bin_hex on line {idx + 1}")
            raw = bytes.fromhex(row["bin_hex"])
            self.assertGreater(len(raw), 0)
            self.assertEqual(len(raw) % 4, 0, msg=f"Unaligned code on line {idx + 1}")


class TestCodeGeneratorNonReg(unittest.TestCase):
    """Non-regression tests for CodeGenerator forward pass and KV-cache."""

    def test_forward_and_kv_cache_match(self):
        torch.manual_seed(0)
        model = main.CodeGenerator().to("cpu").eval()
        ids = torch.tensor([[main.BOS, 65, 66, main.SEP]], dtype=torch.long)
        with torch.no_grad():
            full_logits = model(ids)
            caches = None
            step_logits = []
            for t in range(ids.size(1)):
                tok = ids[:, t : t + 1]
                logits, caches = model(tok, caches=caches, use_cache=True)
                step_logits.append(logits)
            cached_logits = torch.cat(step_logits, dim=1)
        self.assertEqual(full_logits.shape, (1, 4, main.VOCAB_SIZE))
        self.assertTrue(torch.allclose(full_logits, cached_logits, atol=1e-5))


class TestTrainedInferenceNonReg(unittest.TestCase):
    """Non-regression tests for trained checkpoint RISC-V inference."""

    CKPT_PATH = _find_checkpoint()

    @unittest.skipUnless(CKPT_PATH is not None, "No trained code_checkpoint.pth found")
    def test_trained_riscv_inference_kernels(self):
        model = main.CodeGenerator().to(main.DEVICE).eval()
        state = torch.load(self.CKPT_PATH, map_location=main.DEVICE, weights_only=True)
        model.load_state_dict(state["model_state"])

        cases = [
            ("rv64: return constant 42", 0, 0, 42),
            ("rv64: add two integers a + b", 4, 5, 9),
            ("rv64: subtract b from a", 10, 3, 7),
            ("rv64: multiply a by b", 6, 7, 42),
        ]
        for prompt, a0, a1, expected in cases:
            with self.subTest(prompt=prompt):
                raw = main.sample_binary(model, prompt, temperature=0.1, top_k=1)
                self.assertGreater(len(raw), 0)
                self.assertEqual(len(raw) % 4, 0)
                res = run_rv64(raw, a0=a0, a1=a1, backend="python")
                self.assertTrue(res.ok, msg=res.error)
                self.assertIsNone(res.mcause)
                self.assertEqual(res.exit_a0, expected)


if __name__ == "__main__":
    unittest.main()
