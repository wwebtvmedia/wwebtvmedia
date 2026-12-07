#!/usr/bin/env python3
"""
scripts/test_platform.py — Interactive web test platform for wwebtvmedia RV64IM
binary generation (PyTorch + ONNX), RV64Emulator execution, and benchmarking.

Usage:
  .venv/bin/python scripts/test_platform.py
  .venv/bin/python scripts/test_platform.py --host 127.0.0.1 --port 8080
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main  # noqa: E402
from riscv_emu import RV64Emulator, disassemble_rv64, run_rv64  # noqa: E402
from scripts.test_inference_and_binary import INFERENCE_CASES  # noqa: E402

ABI_NAMES = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2",
    "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
    "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7",
    "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
]

_MODEL_LOCK = threading.Lock()
_CACHED_PT_MODEL: Any = None
_CACHED_PT_CKPT: str | None = None
_CACHED_ONNX_SESS: Any = None


def _get_pt_model(ckpt_path: str | None = None):
    global _CACHED_PT_MODEL, _CACHED_PT_CKPT
    resolved = main._resolve_code_ckpt(ckpt_path)
    with _MODEL_LOCK:
        if _CACHED_PT_MODEL is None or _CACHED_PT_CKPT != resolved:
            _CACHED_PT_MODEL = main._load_code_model(ckpt_path=resolved)
            _CACHED_PT_CKPT = resolved
        return _CACHED_PT_MODEL, resolved


def _get_onnx_session():
    global _CACHED_ONNX_SESS
    if not os.path.exists(main.ONNX_CODE_PATH):
        return None
    with _MODEL_LOCK:
        if _CACHED_ONNX_SESS is None:
            import onnxruntime as ort

            _CACHED_ONNX_SESS = ort.InferenceSession(
                main.ONNX_CODE_PATH, providers=["CPUExecutionProvider"]
            )
        return _CACHED_ONNX_SESS


def _sample_binary_onnx(
    prompt: str, max_new: int = 256, temperature: float = 0.0, top_k: int = 1
) -> bytes:
    """Autoregressive KV-cache RV64IM binary sampling via ONNX Runtime."""
    sess = _get_onnx_session()
    if sess is None:
        raise FileNotFoundError(f"ONNX model not found at {main.ONNX_CODE_PATH}")

    ids = [main.BOS] + main.text_to_ids(prompt)[: main.MAX_CODE_LEN // 2] + [main.SEP]
    L = main.CODE_LAYERS
    H = main.CODE_HEADS
    Dh = main.CODE_DIM // main.CODE_HEADS
    in_names, _ = main._code_io_names(L)

    kv_feed = {
        name: np.zeros((1, H, 0, Dh), dtype=np.float32) for name in in_names[3:]
    }
    cur_ids = np.array([ids], dtype=np.int64)
    pos_start = 0
    gen_bytes: list[int] = []

    for step in range(max_new):
        seq_len = cur_ids.shape[1]
        past_len = kv_feed[in_names[3]].shape[2]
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
        outs = sess.run(None, feed)
        logits_t = torch.from_numpy(outs[0][0, -1].astype(np.float32))
        for i, name in enumerate(in_names[3:]):
            kv_feed[name] = outs[1 + i]

        temp = max(float(temperature), 1e-4) if temperature > 0 else 1e-4
        constrained = main._apply_rv64_constraints(logits_t / temp, len(gen_bytes))
        if temperature <= 0.0 or top_k == 1:
            tok = int(torch.argmax(constrained).item())
        else:
            if top_k > 0:
                vals, _ = torch.topk(constrained, min(top_k, constrained.numel()))
                constrained = torch.where(
                    constrained < vals[-1],
                    torch.tensor(float("-inf")),
                    constrained,
                )
            probs = torch.softmax(constrained, dim=-1)
            tok = int(torch.multinomial(probs, 1).item())

        if tok == main.EOS:
            break
        byte_val = tok - main.BYTE_OFFSET
        if 0 <= byte_val <= 255:
            gen_bytes.append(byte_val)
        cur_ids = np.array([[tok]], dtype=np.int64)

    return bytes(gen_bytes)


def _format_exec_result(raw: bytes, res) -> dict[str, Any]:
    """Serialize ExecResult + disassembly for JSON API responses."""
    regs_formatted = [
        {
            "idx": i,
            "abi": ABI_NAMES[i],
            "val": res.regs[i],
            "signed": res.regs[i] - (1 << 64) if res.regs[i] >= (1 << 63) else res.regs[i],
            "hex": f"0x{res.regs[i]:016x}",
        }
        for i in range(32)
    ]
    trace_formatted = [
        {
            "cycle": row["cycle"],
            "pc": f"0x{row['pc']:08x}",
            "op": row["op"],
            "insn": f"0x{row['insn']:08x}",
            "rd": f"x{row['rd']} ({ABI_NAMES[row['rd']]})",
            "rd_val": row["rd_val"],
            "a0": row["a0"],
            "a1": row["a1"],
            "next_pc": f"0x{row['next_pc']:08x}",
        }
        for row in (res.trace or [])
    ]
    return {
        "ok": res.ok,
        "exit_a0": res.exit_a0,
        "cycles": res.cycles,
        "mcause": res.mcause,
        "mepc": f"0x{res.mepc:08x}" if res.mepc is not None else None,
        "mtval": f"0x{res.mtval:08x}" if res.mtval is not None else None,
        "error": res.error,
        "backend": res.backend,
        "opcode_hist": res.opcode_hist,
        "trace": trace_formatted,
        "regs": regs_formatted,
        "disassembly": disassemble_rv64(raw) if raw and len(raw) % 4 == 0 else "",
    }


def handle_generate(payload: dict[str, Any]) -> dict[str, Any]:
    prompt = str(payload.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Prompt must not be empty")
    a0 = int(payload.get("a0", 0))
    a1 = int(payload.get("a1", 0))
    expect = payload.get("expect")
    expect_val = int(expect) if expect not in (None, "") else None
    engine = str(payload.get("engine", "pytorch")).lower()
    temperature = float(payload.get("temperature", 0.2))
    top_k = int(payload.get("top_k", 20))
    best_of = max(1, min(16, int(payload.get("best_of", 1))))
    trace_limit = max(0, min(200, int(payload.get("trace_limit", 48))))

    t0 = time.perf_counter()
    word_stats: list[dict[str, Any]] = []
    mean_prob = None
    mean_entropy = None

    if engine == "onnx":
        candidates = []
        for attempt in range(best_of):
            temp = 0.0 if attempt == 0 and temperature <= 0.2 else max(temperature, 0.2 * attempt)
            tk = 1 if (attempt == 0 and temp == 0.0) else top_k
            raw = _sample_binary_onnx(prompt, temperature=temp, top_k=tk)
            res = run_rv64(raw, a0=a0, a1=a1, backend="python", trace=True, trace_limit=trace_limit)
            score = (0 if (res.ok and res.mcause is None) else 1, res.cycles, len(raw))
            candidates.append((score, raw, res))
        candidates.sort(key=lambda x: x[0])
        _, best_raw, best_res = candidates[0]
        model_info = "ONNX (" + os.path.basename(main.ONNX_CODE_PATH) + ")"
    else:
        model, resolved_ckpt = _get_pt_model(payload.get("ckpt"))
        candidates = []
        for attempt in range(best_of):
            temp = temperature if attempt == 0 else min(0.6, max(temperature, 0.2 * attempt))
            tk = 1 if (attempt == 0 and temp <= 0.1) else top_k
            raw, bstats = main.sample_binary_with_stats(model, prompt, temperature=temp, top_k=tk)
            res = run_rv64(raw, a0=a0, a1=a1, backend="python", trace=True, trace_limit=trace_limit)
            score = (0 if (res.ok and res.mcause is None) else 1, res.cycles, len(raw))
            candidates.append((score, raw, bstats, res))
        candidates.sort(key=lambda x: x[0])
        _, best_raw, best_stats, best_res = candidates[0]
        if best_stats:
            mean_prob = sum(s["prob"] for s in best_stats) / len(best_stats)
            mean_entropy = sum(s["entropy"] for s in best_stats) / len(best_stats)
            for off in range(0, len(best_stats), 4):
                chunk = best_stats[off : off + 4]
                word_stats.append({
                    "addr": f"0x{0x80100000 + off:08x}",
                    "hex": best_raw[off : off + 4].hex(),
                    "avg_prob": round(sum(c["prob"] for c in chunk) / len(chunk), 4),
                    "avg_entropy": round(sum(c["entropy"] for c in chunk) / len(chunk), 4),
                })
        model_info = f"PyTorch ({os.path.basename(resolved_ckpt)})"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed = None
    if expect_val is not None:
        passed = bool(best_res.ok and best_res.mcause is None and best_res.exit_a0 == expect_val)

    return {
        "prompt": prompt,
        "engine": model_info,
        "elapsed_ms": elapsed_ms,
        "hex": best_raw.hex(),
        "num_bytes": len(best_raw),
        "a0": a0,
        "a1": a1,
        "expect": expect_val,
        "passed": passed,
        "mean_prob": round(mean_prob, 4) if mean_prob is not None else None,
        "mean_entropy": round(mean_entropy, 4) if mean_entropy is not None else None,
        "word_stats": word_stats,
        "exec": _format_exec_result(best_raw, best_res),
    }


def handle_emulate(payload: dict[str, Any]) -> dict[str, Any]:
    hex_str = str(payload.get("hex", "")).replace(" ", "").replace("\n", "").replace("0x", "")
    if not hex_str:
        raise ValueError("Hex bytes must not be empty")
    raw = bytes.fromhex(hex_str)
    if len(raw) % 4 != 0:
        raise ValueError(f"Binary length must be a multiple of 4 bytes (got {len(raw)})")

    a0 = int(payload.get("a0", 0))
    a1 = int(payload.get("a1", 0))
    max_steps = max(1, min(200000, int(payload.get("max_steps", 50000))))
    trace_limit = max(0, min(200, int(payload.get("trace_limit", 64))))

    res = run_rv64(
        raw, a0=a0, a1=a1, backend="python", max_steps=max_steps, trace=True, trace_limit=trace_limit
    )
    out = {
        "hex": raw.hex(),
        "num_bytes": len(raw),
        "a0": a0,
        "a1": a1,
        "exec": _format_exec_result(raw, res),
    }

    vectors = payload.get("vectors")
    if isinstance(vectors, list) and vectors:
        vec_results = []
        for vec in vectors[:20]:
            va0 = int(vec.get("a0", 0))
            va1 = int(vec.get("a1", 0))
            vres = run_rv64(raw, a0=va0, a1=va1, backend="python", max_steps=max_steps, trace=False)
            vec_results.append({
                "a0": va0,
                "a1": va1,
                "ok": vres.ok,
                "exit_a0": vres.exit_a0,
                "cycles": vres.cycles,
                "mcause": vres.mcause,
            })
        out["vector_results"] = vec_results
    return out


def handle_benchmark(payload: dict[str, Any]) -> dict[str, Any]:
    best_of = max(1, min(8, int(payload.get("best_of", 1))))
    engine = str(payload.get("engine", "pytorch")).lower()
    t0 = time.perf_counter()
    rows = []
    passed = 0

    for prompt, a0, a1, expected in INFERENCE_CASES:
        r = handle_generate({
            "prompt": prompt,
            "a0": a0,
            "a1": a1,
            "expect": expected,
            "engine": engine,
            "temperature": 0.1,
            "top_k": 1,
            "best_of": best_of,
            "trace_limit": 0,
        })
        ok = bool(r["passed"])
        if ok:
            passed += 1
        rows.append({
            "prompt": prompt,
            "a0": a0,
            "a1": a1,
            "expected": expected,
            "got": r["exec"]["exit_a0"] if r["exec"]["ok"] else None,
            "ok": ok,
            "num_bytes": r["num_bytes"],
            "cycles": r["exec"]["cycles"],
            "elapsed_ms": r["elapsed_ms"],
            "hex": r["hex"],
            "error": r["exec"]["error"],
        })

    return {
        "engine": engine,
        "best_of": best_of,
        "passed": passed,
        "total": len(INFERENCE_CASES),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "rows": rows,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>wwebtvmedia — RV64IM Test Platform</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --red: #f85149;
    --amber: #d29922;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  header {
    padding: 16px 24px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
    background: var(--panel);
  }
  header h1 { margin: 0; font-size: 18px; font-weight: 600; }
  header .sub { color: var(--muted); font-size: 13px; }
  .tabs { display: flex; gap: 8px; padding: 14px 24px 0; border-bottom: 1px solid var(--border); background: var(--panel); }
  .tab {
    padding: 8px 16px; cursor: pointer; border: 1px solid transparent; border-bottom: none;
    border-radius: 6px 6px 0 0; color: var(--muted); background: transparent; font-size: 14px;
  }
  .tab.active { color: var(--text); background: var(--bg); border-color: var(--border); font-weight: 600; }
  main { max-width: 1200px; margin: 0 auto; padding: 20px 24px 48px; }
  .panel { display: none; }
  .panel.active { display: block; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 16px; margin-bottom: 16px;
  }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  input, select, textarea {
    width: 100%; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--bg); color: var(--text); font-size: 14px;
  }
  textarea { font-family: var(--mono); min-height: 76px; resize: vertical; }
  .btn {
    padding: 9px 16px; border-radius: 6px; border: 1px solid var(--border);
    background: #238636; color: #fff; font-weight: 600; cursor: pointer; font-size: 14px;
  }
  .btn:hover { filter: brightness(1.1); }
  .btn:disabled { opacity: 0.5; cursor: wait; }
  .btn-secondary { background: #21262d; color: var(--text); }
  .row-actions { display: flex; gap: 10px; align-items: center; margin-top: 12px; flex-wrap: wrap; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600;
  }
  .badge.ok { background: rgba(63,185,80,0.18); color: var(--green); }
  .badge.fail { background: rgba(248,81,73,0.18); color: var(--red); }
  .badge.warn { background: rgba(210,153,34,0.18); color: var(--amber); }
  pre {
    background: var(--bg); border: 1px solid var(--border); border-radius: 6px;
    padding: 12px; overflow-x: auto; font-family: var(--mono); font-size: 12.5px; margin: 6px 0 0;
  }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); font-family: var(--mono); }
  th { color: var(--muted); font-family: inherit; font-weight: 600; }
  .kv { display: flex; gap: 18px; flex-wrap: wrap; font-size: 13px; }
  .kv span b { color: var(--accent); font-family: var(--mono); }
  .split { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 820px) { .split { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>wwebtvmedia — RV64IM Interactive Test Platform</h1>
    <div class="sub">Direct RISC-V 64-bit machine code generation (PyTorch &amp; ONNX) + pure-Python RV64IM SoC emulator</div>
  </div>
  <div id="health-status" class="sub">Checking runtime...</div>
</header>

<div class="tabs">
  <button class="tab active" onclick="switchTab('gen', this)">1. Prompt &rarr; RV64IM</button>
  <button class="tab" onclick="switchTab('emu', this)">2. Raw Hex Sandbox</button>
  <button class="tab" onclick="switchTab('bench', this)">3. 16-Kernel Benchmark</button>
</div>

<main>
  <!-- TAB 1: PROMPT TO RV64IM -->
  <section id="tab-gen" class="panel active">
    <div class="card">
      <div class="grid">
        <div style="grid-column: span 2;">
          <label for="preset-select">Preset Benchmark Prompt</label>
          <select id="preset-select" onchange="applyPreset()"></select>
        </div>
        <div>
          <label for="gen-engine">Inference Engine</label>
          <select id="gen-engine">
            <option value="pytorch">PyTorch (code_checkpoint.pth)</option>
            <option value="onnx">ONNX Runtime (KV-cache)</option>
          </select>
        </div>
      </div>
      <div style="margin-top: 12px;">
        <label for="gen-prompt">Prompt</label>
        <input id="gen-prompt" type="text" value="rv64: gcd of a and b" />
      </div>
      <div class="grid" style="margin-top: 12px;">
        <div><label for="gen-a0">Register a0</label><input id="gen-a0" type="number" value="48" /></div>
        <div><label for="gen-a1">Register a1</label><input id="gen-a1" type="number" value="18" /></div>
        <div><label for="gen-expect">Expected a0 (optional)</label><input id="gen-expect" type="number" value="6" /></div>
        <div><label for="gen-bestof">Best-of N</label><input id="gen-bestof" type="number" min="1" max="16" value="1" /></div>
        <div><label for="gen-temp">Temperature</label><input id="gen-temp" type="number" step="0.05" min="0" max="2" value="0.2" /></div>
        <div><label for="gen-topk">Top-k</label><input id="gen-topk" type="number" min="1" max="260" value="20" /></div>
      </div>
      <div class="row-actions">
        <button class="btn" id="btn-gen" onclick="runGenerate()">Generate &amp; Emulate</button>
        <button class="btn btn-secondary" onclick="sendToSandbox()">Open Bytes in Sandbox</button>
      </div>
    </div>
    <div id="gen-out"></div>
  </section>

  <!-- TAB 2: RAW HEX SANDBOX -->
  <section id="tab-emu" class="panel">
    <div class="card">
      <label for="emu-hex">Raw RV64IM Little-Endian Hex Bytes (4-byte aligned)</label>
      <textarea id="emu-hex">3305b50067800000</textarea>
      <div class="grid" style="margin-top: 12px;">
        <div><label for="emu-a0">Register a0</label><input id="emu-a0" type="number" value="4" /></div>
        <div><label for="emu-a1">Register a1</label><input id="emu-a1" type="number" value="5" /></div>
        <div><label for="emu-steps">Max Cycles</label><input id="emu-steps" type="number" value="50000" /></div>
      </div>
      <div style="margin-top: 12px;">
        <label for="emu-vectors">Optional Multi-Vector Test (one "a0,a1" per line)</label>
        <textarea id="emu-vectors" style="min-height: 54px;" placeholder="4,5&#10;10,20&#10;-3,7"></textarea>
      </div>
      <div class="row-actions">
        <button class="btn" id="btn-emu" onclick="runEmulate()">Execute in RV64Emulator</button>
      </div>
    </div>
    <div id="emu-out"></div>
  </section>

  <!-- TAB 3: BENCHMARK SUITE -->
  <section id="tab-bench" class="panel">
    <div class="card">
      <div class="grid">
        <div>
          <label for="bench-engine">Engine</label>
          <select id="bench-engine">
            <option value="pytorch">PyTorch</option>
            <option value="onnx">ONNX Runtime</option>
          </select>
        </div>
        <div>
          <label for="bench-bestof">Best-of N</label>
          <input id="bench-bestof" type="number" min="1" max="8" value="1" />
        </div>
      </div>
      <div class="row-actions">
        <button class="btn" id="btn-bench" onclick="runBenchmark()">Run 16-Kernel Suite</button>
      </div>
    </div>
    <div id="bench-out"></div>
  </section>
</main>

<script>
let PRESETS = [];
let LAST_HEX = "3305b50067800000";

function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}

function switchTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

async function init() {
  try {
    const h = await (await fetch('/api/health')).json();
    document.getElementById('health-status').innerHTML =
      `PyTorch: <b>${esc(h.ckpt || 'missing')}</b> &bull; ONNX: <b>${h.onnx_available ? 'ready' : 'missing'}</b>`;
    if (!h.onnx_available) {
      document.querySelectorAll('#gen-engine option[value="onnx"], #bench-engine option[value="onnx"]')
        .forEach(o => o.disabled = true);
    }
    const p = await (await fetch('/api/presets')).json();
    PRESETS = p.presets || [];
    const sel = document.getElementById('preset-select');
    sel.innerHTML = PRESETS.map((x, i) =>
      `<option value="${i}">${esc(x.prompt)} (a0=${x.a0}, a1=${x.a1} &rarr; ${x.expect})</option>`
    ).join('');
    const gcdIdx = PRESETS.findIndex(x => x.prompt.includes('gcd'));
    if (gcdIdx >= 0) { sel.value = String(gcdIdx); applyPreset(); }
  } catch (e) {
    document.getElementById('health-status').textContent = 'Error: ' + e.message;
  }
}

function applyPreset() {
  const item = PRESETS[Number(document.getElementById('preset-select').value)];
  if (!item) return;
  document.getElementById('gen-prompt').value = item.prompt;
  document.getElementById('gen-a0').value = item.a0;
  document.getElementById('gen-a1').value = item.a1;
  document.getElementById('gen-expect').value = item.expect;
}

function sendToSandbox() {
  document.getElementById('emu-hex').value = LAST_HEX;
  document.getElementById('emu-a0').value = document.getElementById('gen-a0').value;
  document.getElementById('emu-a1').value = document.getElementById('gen-a1').value;
  switchTab('emu', document.querySelectorAll('.tab')[1]);
}

function renderExecCards(data, isGen) {
  const ex = data.exec;
  let badge = ex.ok && ex.mcause === null ? '<span class="badge ok">EXEC OK</span>' : '<span class="badge fail">TRAP / FAIL</span>';
  if (isGen && data.passed !== null) {
    badge = data.passed ? '<span class="badge ok">PASS</span>' : '<span class="badge fail">FAIL</span>';
  }
  const trapHtml = ex.mcause !== null ? `<div style="color:var(--red);margin-top:6px;">mcause=${ex.mcause} mepc=${esc(ex.mepc)} mtval=${esc(ex.mtval)} ${esc(ex.error)}</div>` : '';
  const wordRows = (data.word_stats || []).map(w =>
    `<tr><td>${esc(w.addr)}</td><td>${esc(w.hex)}</td><td>${w.avg_prob}</td><td>${w.avg_entropy}</td></tr>`
  ).join('');
  const traceRows = (ex.trace || []).map(t =>
    `<tr><td>${t.cycle}</td><td>${esc(t.pc)}</td><td>${esc(t.op)}</td><td>${esc(t.insn)}</td><td>${esc(t.rd)}=${t.rd_val}</td><td>${t.a0}</td><td>${t.a1}</td></tr>`
  ).join('');
  const regRows = (ex.regs || []).filter(r => r.val !== 0 || r.idx === 10 || r.idx === 11).map(r =>
    `<tr><td>x${r.idx} (${esc(r.abi)})</td><td>${r.signed}</td><td>${esc(r.hex)}</td></tr>`
  ).join('');

  return `
    <div class="card">
      <div class="kv">
        <span>${badge}</span>
        <span>a0 = <b>${ex.exit_a0}</b></span>
        ${data.expect !== undefined && data.expect !== null ? `<span>expected = <b>${data.expect}</b></span>` : ''}
        <span>cycles = <b>${ex.cycles}</b></span>
        <span>size = <b>${data.num_bytes} B</b></span>
        ${data.elapsed_ms !== undefined ? `<span>latency = <b>${data.elapsed_ms} ms</b></span>` : ''}
        ${data.mean_prob !== null && data.mean_prob !== undefined ? `<span>mean_prob = <b>${data.mean_prob}</b></span>` : ''}
      </div>
      ${trapHtml}
      <div style="margin-top:10px;"><label>Raw Hex</label><pre>${esc(data.hex)}</pre></div>
    </div>
    <div class="split">
      <div class="card"><label>Disassembly</label><pre>${esc(ex.disassembly || '(unavailable)')}</pre></div>
      <div class="card"><label>Non-Zero / Arg Registers</label>
        <table><thead><tr><th>Reg</th><th>Signed</th><th>Hex</th></tr></thead><tbody>${regRows}</tbody></table>
        <div style="margin-top:10px;"><label>Opcode Histogram</label><pre>${esc(JSON.stringify(ex.opcode_hist))}</pre></div>
      </div>
    </div>
    ${wordRows ? `<div class="card"><label>Per-Word Model Confidence</label><table><thead><tr><th>Addr</th><th>Word</th><th>Avg Prob</th><th>Avg Entropy</th></tr></thead><tbody>${wordRows}</tbody></table></div>` : ''}
    ${traceRows ? `<div class="card"><label>Execution Trace (first ${ex.trace.length} cycles)</label><table><thead><tr><th>Cyc</th><th>PC</th><th>Op</th><th>Insn</th><th>Writeback</th><th>a0</th><th>a1</th></tr></thead><tbody>${traceRows}</tbody></table></div>` : ''}
  `;
}

async function runGenerate() {
  const btn = document.getElementById('btn-gen');
  const out = document.getElementById('gen-out');
  btn.disabled = true;
  out.innerHTML = '<div class="card">Generating &amp; emulating...</div>';
  try {
    const res = await apiPost('/api/generate', {
      prompt: document.getElementById('gen-prompt').value,
      a0: Number(document.getElementById('gen-a0').value),
      a1: Number(document.getElementById('gen-a1').value),
      expect: document.getElementById('gen-expect').value,
      engine: document.getElementById('gen-engine').value,
      best_of: Number(document.getElementById('gen-bestof').value),
      temperature: Number(document.getElementById('gen-temp').value),
      top_k: Number(document.getElementById('gen-topk').value),
    });
    if (res.hex) LAST_HEX = res.hex;
    out.innerHTML = renderExecCards(res, true);
  } catch (e) {
    out.innerHTML = `<div class="card" style="color:var(--red);">Error: ${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false;
  }
}

async function runEmulate() {
  const btn = document.getElementById('btn-emu');
  const out = document.getElementById('emu-out');
  btn.disabled = true;
  try {
    const vecLines = document.getElementById('emu-vectors').value.trim().split('\n').filter(Boolean);
    const vectors = vecLines.map(line => {
      const [a0, a1] = line.split(',').map(s => Number(s.trim()));
      return { a0: a0 || 0, a1: a1 || 0 };
    });
    const res = await apiPost('/api/emulate', {
      hex: document.getElementById('emu-hex').value,
      a0: Number(document.getElementById('emu-a0').value),
      a1: Number(document.getElementById('emu-a1').value),
      max_steps: Number(document.getElementById('emu-steps').value),
      vectors,
    });
    let vecHtml = '';
    if (res.vector_results && res.vector_results.length) {
      const rows = res.vector_results.map(v =>
        `<tr><td>${v.a0}</td><td>${v.a1}</td><td>${v.ok ? 'OK' : 'TRAP'}</td><td>${v.exit_a0}</td><td>${v.cycles}</td></tr>`
      ).join('');
      vecHtml = `<div class="card"><label>Multi-Vector Results</label><table><thead><tr><th>a0</th><th>a1</th><th>Status</th><th>exit_a0</th><th>Cycles</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    }
    out.innerHTML = renderExecCards(res, false) + vecHtml;
  } catch (e) {
    out.innerHTML = `<div class="card" style="color:var(--red);">Error: ${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false;
  }
}

async function runBenchmark() {
  const btn = document.getElementById('btn-bench');
  const out = document.getElementById('bench-out');
  btn.disabled = true;
  out.innerHTML = '<div class="card">Running 16-kernel RV64IM benchmark...</div>';
  try {
    const res = await apiPost('/api/benchmark', {
      engine: document.getElementById('bench-engine').value,
      best_of: Number(document.getElementById('bench-bestof').value),
    });
    const rows = res.rows.map(r => `
      <tr>
        <td><span class="badge ${r.ok ? 'ok' : 'fail'}">${r.ok ? 'PASS' : 'FAIL'}</span></td>
        <td>${esc(r.prompt)}</td>
        <td>(${r.a0}, ${r.a1})</td>
        <td>${r.expected}</td>
        <td>${r.got ?? 'ERR'}</td>
        <td>${r.num_bytes} B</td>
        <td>${r.cycles}</td>
        <td>${r.elapsed_ms} ms</td>
      </tr>
    `).join('');
    out.innerHTML = `
      <div class="card">
        <div class="kv">
          <span>Passed: <b>${res.passed} / ${res.total}</b></span>
          <span>Engine: <b>${esc(res.engine)}</b></span>
          <span>Best-of: <b>${res.best_of}</b></span>
          <span>Total time: <b>${res.total_ms} ms</b></span>
        </div>
        <table><thead><tr><th>Status</th><th>Prompt</th><th>Args</th><th>Expect</th><th>Got</th><th>Size</th><th>Cycles</th><th>Time</th></tr></thead><tbody>${rows}</tbody></table>
      </div>
    `;
  } catch (e) {
    out.innerHTML = `<div class="card" style="color:var(--red);">Error: ${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false;
  }
}

init();
</script>
</body>
</html>
"""


class TestPlatformHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the interactive RV64IM test UI and JSON APIs."""

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, content: str) -> None:
        raw = content.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_html(HTML_PAGE)
            return
        if path == "/api/health":
            try:
                ckpt = main._resolve_code_ckpt(None)
            except FileNotFoundError:
                ckpt = None
            self._send_json(HTTPStatus.OK, {
                "status": "ok",
                "ckpt": os.path.basename(ckpt) if ckpt else None,
                "onnx_available": os.path.exists(main.ONNX_CODE_PATH),
            })
            return
        if path == "/api/presets":
            presets = [
                {"prompt": p, "a0": a0, "a1": a1, "expect": exp}
                for p, a0, a1, exp in INFERENCE_CASES
            ]
            self._send_json(HTTPStatus.OK, {"presets": presets})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {html.escape(path)}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            payload = self._read_json_body()
            if path == "/api/generate":
                self._send_json(HTTPStatus.OK, handle_generate(payload))
            elif path == "/api/emulate":
                self._send_json(HTTPStatus.OK, handle_emulate(payload))
            elif path == "/api/benchmark":
                self._send_json(HTTPStatus.OK, handle_benchmark(payload))
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
        except Exception as exc:
            traceback.print_exc()
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main_cli() -> int:
    parser = argparse.ArgumentParser(description="Start the wwebtvmedia RV64IM web test platform")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), TestPlatformHandler)
    print(f"wwebtvmedia RV64IM Test Platform running at http://{args.host}:{args.port}/")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
