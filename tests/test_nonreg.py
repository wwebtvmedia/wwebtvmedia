"""Non-regression tests for RISC-V emulator, dataset, and model inference."""

import json
import os
import tempfile
import unittest
from unittest import mock

import torch

import generate_riscv_dataset
import main
from riscv_emu import RV64Emulator, compile_c_to_rv64_bin, run_rv64, self_test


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

    def test_illegal_instruction_and_step_limit(self):
        trap_res = run_rv64(b"\x00\x00\x00\x00", backend="python")
        self.assertFalse(trap_res.ok)
        self.assertEqual(trap_res.mcause, 2)

        # jal x0, 0 (infinite self-loop) -> hits max_steps
        loop_emu = RV64Emulator(max_steps=20)
        loop_res = loop_emu.run(b"\x6f\x00\x00\x00")
        self.assertFalse(loop_res.ok)

    def test_compile_recursive_c_kernels(self):
        c_src = (
            "long fib(long n) { return n <= 1 ? n : fib(n - 1) + fib(n - 2); }\n"
            "long f(long n) { return fib(n); }"
        )
        raw = compile_c_to_rv64_bin(c_src, march="rv64im", opt="-O2")
        res = run_rv64(raw, a0=9, backend="python")
        self.assertTrue(res.ok, msg=res.error)
        self.assertEqual(res.exit_a0, 34)

    def test_div_rem_64bit_precision(self):
        # div a0, a0, a1 (0x02b54533); ret (0x00008067)
        div_bin = bytes.fromhex("3345b50267800000")
        # rem a0, a0, a1 (0x02b56533); ret (0x00008067)
        rem_bin = bytes.fromhex("3365b50267800000")
        a = -((1 << 60) + 7)
        b = 3
        expected_q = -(abs(a) // b)
        expected_r = a - expected_q * b
        res_q = run_rv64(div_bin, a0=a, a1=b, backend="python")
        res_r = run_rv64(rem_bin, a0=a, a1=b, backend="python")
        self.assertTrue(res_q.ok and res_r.ok)
        self.assertEqual(res_q.exit_a0, expected_q)
        self.assertEqual(res_r.exit_a0, expected_r)

    def test_emulator_trace_and_opcode_hist(self):
        # add a0, a0, a1; ret
        raw = bytes.fromhex("3305b50067800000")
        res = run_rv64(raw, a0=4, a1=5, backend="python", trace=True, trace_limit=10)
        self.assertTrue(res.ok)
        self.assertEqual(res.exit_a0, 9)
        self.assertEqual(len(res.trace), 2)
        self.assertEqual(res.trace[0]["op"], "OP")
        self.assertEqual(res.trace[0]["a0"], 9)
        self.assertEqual(res.opcode_hist.get("OP"), 1)
        self.assertEqual(res.opcode_hist.get("JALR"), 1)


class TestRiscvLLMAndRLNonReg(unittest.TestCase):
    """Non-regression tests for LLM synthesis and REINFORCE RL fine-tuning."""

    def test_llm_synthesis_compile_and_verify_mocked(self):
        fake_cfg = {"provider": "openai", "api_key": "test", "base_url": "http://mock", "model": "mock-llm"}
        with mock.patch.object(generate_riscv_dataset, "_resolve_llm_config", return_value=fake_cfg), \
             mock.patch.object(generate_riscv_dataset, "call_llm_for_c", return_value="long f(long a, long b) { return a + b; }"):
            entries = generate_riscv_dataset.build_llm_entries(limit=1, max_bytes=512)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["source"], "llm:mock-llm")
        raw = bytes.fromhex(entries[0]["bin_hex"])
        self.assertEqual(len(raw) % 4, 0)
        res = run_rv64(raw, a0=7, a1=3, backend="python")
        self.assertTrue(res.ok)
        self.assertEqual(res.exit_a0, 10)

    def test_train_riscv_rl_single_step(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_out = os.path.join(tmpdir, "rl_test.pth")
            saved = main.train_riscv_rl(
                data_path=DATASET_PATH,
                epochs=1,
                lr=1e-5,
                max_new=16,
                max_items=2,
                temperature=0.7,
                ckpt_path=ckpt_out,
                group_size=2,
                kl_coef=0.1,
            )
            self.assertEqual(saved, ckpt_out)
            self.assertTrue(os.path.exists(ckpt_out))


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

    def test_recursive_cot_generation(self):
        entries = generate_riscv_dataset.build_recursive_cot_entries(
            max_depth=2, max_bytes=512, max_entries=12
        )
        self.assertGreaterEqual(len(entries), 9)
        for row in entries:
            self.assertTrue(row["prompt"].startswith("rv64 cot:"))
            raw = bytes.fromhex(row["bin_hex"])
            self.assertEqual(len(raw) % 4, 0)
            self.assertLessEqual(len(raw), 512)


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

    def test_proactive_generate_riscv_retries_on_trap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "dummy.pth")
            model = main.CodeGenerator().to("cpu")
            torch.save({"model_state": model.state_dict()}, ckpt)

            bad_raw = b"\x00\x00\x00\x00"
            good_raw = bytes.fromhex("1305a00267800000")
            orig_ckpt = main.CODE_CKPT
            try:
                main.CODE_CKPT = ckpt
                with mock.patch.object(main, "sample_binary", side_effect=[bad_raw, good_raw]) as m_samp:
                    out = main.generate_riscv("rv64: return constant 42", max_retries=3, backend="python")
                self.assertEqual(out, good_raw)
                self.assertEqual(m_samp.call_count, 2)
            finally:
                main.CODE_CKPT = orig_ckpt

    def test_generate_riscv_best_of_picks_faster_kernel(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "dummy.pth")
            model = main.CodeGenerator().to("cpu")
            torch.save({"model_state": model.state_dict()}, ckpt)

            # slow: addi a0, x0, 42; nop; nop; ret (4 cycles)
            slow_raw = bytes.fromhex("1305a002130000001300000067800000")
            # fast: addi a0, x0, 42; ret (2 cycles)
            fast_raw = bytes.fromhex("1305a00267800000")
            with mock.patch.object(main, "sample_binary", side_effect=[slow_raw, fast_raw]) as m_samp:
                out = main.generate_riscv(
                    "rv64: return constant 42",
                    max_retries=2,
                    best_of=2,
                    backend="python",
                    ckpt_path=ckpt,
                )
            self.assertEqual(out, fast_raw)
            self.assertEqual(m_samp.call_count, 2)

    def test_introspect_riscv_model_and_trace(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "dummy.pth")
            model = main.CodeGenerator().to("cpu")
            torch.save({"model_state": model.state_dict()}, ckpt)
            good_raw = bytes.fromhex("3305b50067800000")
            fake_stats = [
                {"pos": i, "token_id": main.BYTE_OFFSET + b, "byte": b, "prob": 0.9, "entropy": 0.2}
                for i, b in enumerate(good_raw)
            ]
            with mock.patch.object(main, "sample_binary_with_stats", return_value=(good_raw, fake_stats)):
                info = main.introspect_riscv(
                    "rv64: add two integers a + b", a0=4, a1=5,
                    ckpt_path=ckpt, backend="python", trace=True, trace_limit=8,
                )
            self.assertEqual(info["raw"], good_raw)
            self.assertAlmostEqual(info["mean_prob"], 0.9, places=5)
            self.assertEqual(info["exec"].exit_a0, 9)
            self.assertEqual(len(info["exec"].trace), 2)

    def test_scaled_c_dataset_generation(self):
        entries = generate_riscv_dataset.build_scaled_c_entries(
            target_count=12, max_bytes=512, seed=42, workers=4,
        )
        self.assertEqual(len(entries), 12)
        seen = set()
        for row in entries:
            raw = bytes.fromhex(row["bin_hex"])
            self.assertEqual(len(raw) % 4, 0)
            self.assertNotIn(row["bin_hex"], seen)
            seen.add(row["bin_hex"])
            res = run_rv64(raw, a0=5, a1=3, backend="python")
            self.assertTrue(res.ok, msg=f"{row['prompt']}: {res.error}")

    def test_constrain_rv64_enforces_4byte_opcode_framing(self):
        torch.manual_seed(0)
        model = main.CodeGenerator().to("cpu").eval()
        raw = main.sample_binary(
            model, "rv64: add two integers a + b",
            max_new=16, temperature=1.0, top_k=0,
            append_ret=True, constrain_rv64=True,
        )
        self.assertGreaterEqual(len(raw), 4)
        self.assertEqual(len(raw) % 4, 0)
        for i in range(0, len(raw), 4):
            self.assertEqual(raw[i] & 0x03, 0x03, msg=f"Invalid 32-bit opcode framing at offset {i}")

    def test_algo_and_mailbox_dataset_generation(self):
        entries = generate_riscv_dataset.build_algo_and_mailbox_entries(max_bytes=512)
        self.assertGreaterEqual(len(entries), 20)
        for row in entries[:5]:
            raw = bytes.fromhex(row["bin_hex"])
            self.assertEqual(len(raw) % 4, 0)
            res = run_rv64(raw, a0=5, a1=3, backend="python")
            self.assertTrue(res.ok, msg=f"{row['prompt']}: {res.error}")

    def test_apply_rv64_constraints_and_resolve_ckpt(self):
        logits = torch.zeros(main.VOCAB_SIZE)
        m0 = main._apply_rv64_constraints(logits, 0)
        for tok in (main.PAD, main.BOS, main.SEP):
            self.assertTrue(torch.isneginf(m0[tok]))
        self.assertTrue(torch.isfinite(m0[main.EOS]))
        self.assertTrue(torch.isfinite(m0[main.BYTE_OFFSET + 0x13]))
        self.assertTrue(torch.isneginf(m0[main.BYTE_OFFSET + 0x00]))

        m1 = main._apply_rv64_constraints(logits, 1)
        self.assertTrue(torch.isneginf(m1[main.EOS]))
        self.assertTrue(torch.isfinite(m1[main.BYTE_OFFSET + 0x00]))

        self.assertEqual(main._resolve_code_ckpt("/tmp/custom.pth"), "/tmp/custom.pth")
        orig_ckpt = main.CODE_CKPT
        try:
            main.CODE_CKPT = "/tmp/nonexistent_code_ckpt_xyz.pth"
            resolved = main._resolve_code_ckpt(None)
            expected = os.path.join("vast_outputs", "code_checkpoint.pth")
            if os.path.exists(expected):
                self.assertEqual(resolved, expected)
            else:
                self.assertEqual(resolved, main.CODE_CKPT)
        finally:
            main.CODE_CKPT = orig_ckpt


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
        for prompt, a0, a1, expected in cases:
            with self.subTest(prompt=prompt):
                raw = main.sample_binary(model, prompt, temperature=0.1, top_k=1)
                self.assertGreater(len(raw), 0)
                self.assertEqual(len(raw) % 4, 0)
                res = run_rv64(raw, a0=a0, a1=a1, backend="python")
                self.assertTrue(res.ok, msg=res.error)
                self.assertIsNone(res.mcause)
                self.assertEqual(res.exit_a0, expected)


class TestRiscvLLMAndRLNonReg(unittest.TestCase):
    """Non-regression tests for LLM synthesis and REINFORCE RL fine-tuning."""

    def test_llm_synthesis_compile_and_verify_mocked(self):
        fake_cfg = {"provider": "openai", "api_key": "test", "base_url": "http://mock", "model": "mock-llm"}
        with mock.patch.object(generate_riscv_dataset, "_resolve_llm_config", return_value=fake_cfg), \
             mock.patch.object(generate_riscv_dataset, "call_llm_for_c", return_value="long f(long a, long b) { return a + b; }"):
            entries = generate_riscv_dataset.build_llm_entries(limit=1, max_bytes=512)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["source"], "llm:mock-llm")
        raw = bytes.fromhex(entries[0]["bin_hex"])
        self.assertEqual(len(raw) % 4, 0)
        res = run_rv64(raw, a0=7, a1=3, backend="python")
        self.assertTrue(res.ok)
        self.assertEqual(res.exit_a0, 10)

    def test_train_riscv_rl_single_step(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_out = os.path.join(tmpdir, "rl_test.pth")
            saved = main.train_riscv_rl(
                data_path=DATASET_PATH,
                epochs=1,
                lr=1e-5,
                max_new=16,
                max_items=2,
                temperature=0.7,
                ckpt_path=ckpt_out,
                group_size=2,
                kl_coef=0.1,
            )
            self.assertEqual(saved, ckpt_out)
            self.assertTrue(os.path.exists(ckpt_out))


if __name__ == "__main__":
    unittest.main()
