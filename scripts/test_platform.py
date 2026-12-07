#!/usr/bin/env python3
"""
scripts/test_platform.py — Interactive web test platform for ARM Cortex-M85
(ARMv8.1-M Thumb-2) binary generation (ONNX Runtime) and CortexM85Emulator.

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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cortexm85_emu import (  # noqa: E402
    REG_NAMES as M85_REG_NAMES,
    disassemble_m85,
    run_m85,
)
from scripts.m85_local_onnx_toolgen import (  # noqa: E402
    DEFAULT_ONNX,
    LocalOnnxM85ToolGen,
)

M85_PRESETS = [
    ("Cortex-M85: add(r0, r1)", "08447047", 4, 5, 9),
    ("Cortex-M85: sdiv(r0, r1)", "90fbf1f07047", -42, 6, -7),
    ("Cortex-M85: gcd(r0, r1)", "002906d090fbf1f202fb110208461146f6e77047", 48, 18, 6),
    ("Cortex-M85: push/pop(r0 + 10)", "10b50a24001910bd", 32, 0, 42),
]

_MODEL_LOCK = threading.Lock()
_CACHED_ONNX_GEN: LocalOnnxM85ToolGen | None = None


def _get_onnx_gen() -> LocalOnnxM85ToolGen | None:
    global _CACHED_ONNX_GEN
    if not DEFAULT_ONNX.exists():
        return None
    with _MODEL_LOCK:
        if _CACHED_ONNX_GEN is None:
            _CACHED_ONNX_GEN = LocalOnnxM85ToolGen(DEFAULT_ONNX)
        return _CACHED_ONNX_GEN


def _format_m85_result(raw: bytes, res) -> dict[str, Any]:
    """Serialize M85ExecResult + disassembly for JSON API responses."""
    regs_formatted = [
        {
            "idx": i,
            "abi": M85_REG_NAMES[i],
            "val": res.regs[i],
            "signed": res.regs[i] - (1 << 32) if res.regs[i] >= (1 << 31) else res.regs[i],
            "hex": f"0x{res.regs[i]:08x}",
        }
        for i in range(len(res.regs))
    ]
    trace_formatted = [
        {
            "cycle": row["cycle"],
            "pc": f"0x{row['pc']:08x}",
            "op": row["op"],
            "insn": f"0x{row['insn']:08x}",
            "r0": row["r0"],
            "r1": row["r1"],
            "sp": f"0x{row['sp']:08x}",
            "next_pc": f"0x{row['next_pc']:08x}",
        }
        for row in (res.trace or [])
    ]
    return {
        "ok": res.ok,
        "exit_r0": res.exit_r0,
        "cycles": res.cycles,
        "fault": res.fault,
        "fault_pc": f"0x{res.fault_pc:08x}" if res.fault_pc is not None else None,
        "error": res.error,
        "backend": res.backend,
        "xpsr": f"0x{res.xpsr:08x}",
        "opcode_hist": res.opcode_hist,
        "trace": trace_formatted,
        "regs": regs_formatted,
        "disassembly": disassemble_m85(raw) if raw and len(raw) % 2 == 0 else "",
    }


def handle_generate(payload: dict[str, Any]) -> dict[str, Any]:
    prompt = str(payload.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Prompt must not be empty")
    r0 = int(payload.get("r0", 0))
    r1 = int(payload.get("r1", 0))
    expect = payload.get("expect")
    expect_val = int(expect) if expect not in (None, "") else None
    temperature = float(payload.get("temperature", 0.2))
    top_k = int(payload.get("top_k", 20))
    best_of = max(1, min(16, int(payload.get("best_of", 1))))
    trace_limit = max(0, min(200, int(payload.get("trace_limit", 48))))

    gen = _get_onnx_gen()
    if gen is None:
        raise FileNotFoundError(f"ONNX model not found at {DEFAULT_ONNX}")

    t0 = time.perf_counter()
    candidates = []
    for attempt in range(best_of):
        temp = 0.0 if attempt == 0 and temperature <= 0.2 else max(temperature, 0.2 * attempt)
        tk = 1 if (attempt == 0 and temp == 0.0) else top_k
        raw = gen.generate_binary(prompt, temperature=temp, top_k=tk, seed=attempt)
        res = run_m85(raw, r0=r0, r1=r1, trace=True, trace_limit=trace_limit)
        score = (0 if res.ok else 1, res.cycles, len(raw))
        candidates.append((score, raw, res))
    candidates.sort(key=lambda x: x[0])
    _, best_raw, best_res = candidates[0]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed = None
    if expect_val is not None:
        passed = bool(best_res.ok and best_res.exit_r0 == expect_val)

    return {
        "prompt": prompt,
        "engine": f"ONNX ({os.path.basename(DEFAULT_ONNX)})",
        "elapsed_ms": elapsed_ms,
        "hex": best_raw.hex(),
        "num_bytes": len(best_raw),
        "r0": r0,
        "r1": r1,
        "expect": expect_val,
        "passed": passed,
        "exec": _format_m85_result(best_raw, best_res),
    }


def handle_emulate(payload: dict[str, Any]) -> dict[str, Any]:
    hex_str = str(payload.get("hex", "")).replace(" ", "").replace("\n", "").replace("0x", "")
    if not hex_str:
        raise ValueError("Hex bytes must not be empty")
    raw = bytes.fromhex(hex_str)
    if len(raw) % 2 != 0:
        raise ValueError(f"Cortex-M85 Thumb binary must be 2-byte aligned (got {len(raw)})")

    r0 = int(payload.get("r0", payload.get("a0", 0)))
    r1 = int(payload.get("r1", payload.get("a1", 0)))
    max_steps = max(1, min(200000, int(payload.get("max_steps", 50000))))
    trace_limit = max(0, min(200, int(payload.get("trace_limit", 64))))

    res = run_m85(raw, r0=r0, r1=r1, max_steps=max_steps, trace=True, trace_limit=trace_limit)
    out: dict[str, Any] = {
        "arch": "cortex-m85",
        "hex": raw.hex(),
        "num_bytes": len(raw),
        "r0": r0,
        "r1": r1,
        "exec": _format_m85_result(raw, res),
    }

    vectors = payload.get("vectors")
    if isinstance(vectors, list) and vectors:
        out["vector_results"] = [
            {
                "r0": int(v.get("r0", v.get("a0", 0))),
                "r1": int(v.get("r1", v.get("a1", 0))),
                "ok": (
                    vr := run_m85(
                        raw,
                        r0=int(v.get("r0", v.get("a0", 0))),
                        r1=int(v.get("r1", v.get("a1", 0))),
                        max_steps=max_steps,
                    )
                ).ok,
                "exit_r0": vr.exit_r0,
                "cycles": vr.cycles,
                "fault": vr.fault,
            }
            for v in vectors[:20]
        ]
    return out


def handle_benchmark() -> dict[str, Any]:
    t0 = time.perf_counter()
    rows = []
    passed = 0
    for label, hex_str, r0, r1, expected in M85_PRESETS:
        raw = bytes.fromhex(hex_str)
        res = run_m85(raw, r0=r0, r1=r1)
        ok = bool(res.ok and res.exit_r0 == expected)
        if ok:
            passed += 1
        rows.append({
            "label": label,
            "r0": r0,
            "r1": r1,
            "expected": expected,
            "got": res.exit_r0 if res.ok else None,
            "ok": ok,
            "num_bytes": len(raw),
            "cycles": res.cycles,
            "hex": hex_str,
            "error": res.error,
        })
    return {
        "passed": passed,
        "total": len(M85_PRESETS),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "rows": rows,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>wwebtvmedia — ARM Cortex-M85 Test Platform</title>
<style>
  :root {
    --bg: #0d1117; --panel: #161b22; --border: #30363d; --text: #e6edf3;
    --muted: #8b949e; --accent: #58a6ff; --green: #3fb950; --red: #f85149;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; background: var(--panel); }
  header h1 { margin: 0; font-size: 18px; font-weight: 600; }
  header .sub { color: var(--muted); font-size: 13px; }
  .tabs { display: flex; gap: 8px; padding: 14px 24px 0; border-bottom: 1px solid var(--border); background: var(--panel); }
  .tab { padding: 8px 16px; cursor: pointer; border: 1px solid transparent; border-bottom: none; border-radius: 6px 6px 0 0; color: var(--muted); background: transparent; font-size: 14px; }
  .tab.active { color: var(--text); background: var(--bg); border-color: var(--border); font-weight: 600; }
  main { max-width: 1200px; margin: 0 auto; padding: 20px 24px 48px; }
  .panel { display: none; }
  .panel.active { display: block; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 16px; margin-bottom: 16px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  input, select, textarea { width: 100%; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--bg); color: var(--text); font-size: 14px; }
  textarea { font-family: var(--mono); min-height: 76px; resize: vertical; }
  .btn { padding: 9px 16px; border-radius: 6px; border: 1px solid var(--border); background: #238636; color: #fff; font-weight: 600; cursor: pointer; font-size: 14px; }
  .btn:disabled { opacity: 0.5; cursor: wait; }
  .row-actions { display: flex; gap: 10px; align-items: center; margin-top: 12px; flex-wrap: wrap; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .badge.ok { background: rgba(63,185,80,0.18); color: var(--green); }
  .badge.fail { background: rgba(248,81,73,0.18); color: var(--red); }
  pre { background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 12px; overflow-x: auto; font-family: var(--mono); font-size: 12.5px; margin: 6px 0 0; }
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
    <h1>wwebtvmedia — ARM Cortex-M85 Test Platform</h1>
    <div class="sub">ARMv8.1-M Thumb-2 Binary Sandbox &amp; ONNX Runtime Generator</div>
  </div>
  <div id="health-status" class="sub">Checking runtime...</div>
</header>

<div class="tabs">
  <button class="tab active" onclick="switchTab('emu', this)">1. Thumb-2 Sandbox</button>
  <button class="tab" onclick="switchTab('gen', this)">2. ONNX Prompt &rarr; M85</button>
  <button class="tab" onclick="switchTab('bench', this)">3. M85 Kernel Suite</button>
</div>

<main>
  <section id="tab-emu" class="panel active">
    <div class="card">
      <div class="grid" style="margin-bottom: 12px;">
        <div>
          <label for="emu-sample">Preset Cortex-M85 Kernel</label>
          <select id="emu-sample" onchange="applyPreset()"></select>
        </div>
      </div>
      <label for="emu-hex">Raw Little-Endian Thumb-2 Hex Bytes (2-byte aligned)</label>
      <textarea id="emu-hex">002906d090fbf1f202fb110208461146f6e77047</textarea>
      <div class="grid" style="margin-top: 12px;">
        <div><label for="emu-r0">Register r0</label><input id="emu-r0" type="number" value="48" /></div>
        <div><label for="emu-r1">Register r1</label><input id="emu-r1" type="number" value="18" /></div>
        <div><label for="emu-steps">Max Cycles</label><input id="emu-steps" type="number" value="50000" /></div>
      </div>
      <div style="margin-top: 12px;">
        <label for="emu-vectors">Optional Multi-Vector Test (one "r0,r1" per line)</label>
        <textarea id="emu-vectors" style="min-height: 54px;" placeholder="48,18&#10;84,30"></textarea>
      </div>
      <div class="row-actions">
        <button class="btn" id="btn-emu" onclick="runEmulate()">Execute in CortexM85Emulator</button>
      </div>
    </div>
    <div id="emu-out"></div>
  </section>

  <section id="tab-gen" class="panel">
    <div class="card">
      <label for="gen-prompt">Prompt</label>
      <input id="gen-prompt" type="text" value="m85: add r0 + r1" />
      <div class="grid" style="margin-top: 12px;">
        <div><label for="gen-r0">Register r0</label><input id="gen-r0" type="number" value="4" /></div>
        <div><label for="gen-r1">Register r1</label><input id="gen-r1" type="number" value="5" /></div>
        <div><label for="gen-expect">Expected r0 (optional)</label><input id="gen-expect" type="number" value="9" /></div>
        <div><label for="gen-bestof">Best-of N</label><input id="gen-bestof" type="number" min="1" max="16" value="1" /></div>
      </div>
      <div class="row-actions">
        <button class="btn" id="btn-gen" onclick="runGenerate()">Generate (ONNX) &amp; Emulate</button>
      </div>
    </div>
    <div id="gen-out"></div>
  </section>

  <section id="tab-bench" class="panel">
    <div class="card">
      <div class="row-actions" style="margin-top:0;">
        <button class="btn" id="btn-bench" onclick="runBenchmark()">Run Cortex-M85 Kernel Suite</button>
      </div>
    </div>
    <div id="bench-out"></div>
  </section>
</main>

<script>
let PRESETS = [];
function esc(s) { return String(s ?? "").replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function switchTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}
async function apiPost(url, body) {
  const res = await fetch(url, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}
async function init() {
  const h = await (await fetch('/api/health')).json();
  document.getElementById('health-status').innerHTML = `Target: <b>Cortex-M85</b> &bull; ONNX: <b>${h.onnx_available ? 'ready' : 'missing'}</b>`;
  const p = await (await fetch('/api/presets')).json();
  PRESETS = p.presets || [];
  const sel = document.getElementById('emu-sample');
  sel.innerHTML = PRESETS.map((x, i) => `<option value="${i}">${esc(x.label)} (r0=${x.r0}, r1=${x.r1} &rarr; ${x.expect})</option>`).join('');
  if (PRESETS.length > 2) { sel.value = "2"; applyPreset(); }
}
function applyPreset() {
  const item = PRESETS[Number(document.getElementById('emu-sample').value)];
  if (!item) return;
  document.getElementById('emu-hex').value = item.hex;
  document.getElementById('emu-r0').value = item.r0;
  document.getElementById('emu-r1').value = item.r1;
}
function renderExecCards(data) {
  const ex = data.exec;
  const badge = ex.ok ? '<span class="badge ok">EXEC OK</span>' : `<span class="badge fail">${esc(ex.fault || 'FAULT')}</span>`;
  const traceRows = (ex.trace || []).map(t => `<tr><td>${t.cycle}</td><td>${esc(t.pc)}</td><td>${esc(t.op)}</td><td>${esc(t.insn)}</td><td>${t.r0}</td><td>${t.r1}</td><td>${esc(t.sp)}</td></tr>`).join('');
  const regRows = (ex.regs || []).filter(r => r.val !== 0 || r.idx <= 1 || r.idx >= 13).map(r => `<tr><td>${esc(r.abi)}</td><td>${r.signed}</td><td>${esc(r.hex)}</td></tr>`).join('');
  return `
    <div class="card">
      <div class="kv">
        <span>${badge}</span>
        <span>r0 = <b>${ex.exit_r0}</b></span>
        <span>cycles = <b>${ex.cycles}</b></span>
        <span>size = <b>${data.num_bytes} B</b></span>
        <span>xPSR = <b>${esc(ex.xpsr)}</b></span>
      </div>
      ${ex.error ? `<div style="color:var(--red);margin-top:6px;">${esc(ex.error)}</div>` : ''}
      <div style="margin-top:10px;"><label>Raw Hex</label><pre>${esc(data.hex)}</pre></div>
    </div>
    <div class="split">
      <div class="card"><label>Disassembly</label><pre>${esc(ex.disassembly)}</pre></div>
      <div class="card"><label>Registers</label><table><thead><tr><th>Reg</th><th>Signed</th><th>Hex</th></tr></thead><tbody>${regRows}</tbody></table></div>
    </div>
    ${traceRows ? `<div class="card"><label>Execution Trace</label><table><thead><tr><th>Cyc</th><th>PC</th><th>Op</th><th>Insn</th><th>r0</th><th>r1</th><th>sp</th></tr></thead><tbody>${traceRows}</tbody></table></div>` : ''}
  `;
}
async function runEmulate() {
  const out = document.getElementById('emu-out');
  try {
    const vecLines = document.getElementById('emu-vectors').value.trim().split('\n').filter(Boolean);
    const vectors = vecLines.map(l => { const [r0, r1] = l.split(',').map(s => Number(s.trim())); return { r0: r0 || 0, r1: r1 || 0 }; });
    const res = await apiPost('/api/emulate', { hex: document.getElementById('emu-hex').value, r0: Number(document.getElementById('emu-r0').value), r1: Number(document.getElementById('emu-r1').value), max_steps: Number(document.getElementById('emu-steps').value), vectors });
    out.innerHTML = renderExecCards(res);
  } catch (e) { out.innerHTML = `<div class="card" style="color:var(--red);">Error: ${esc(e.message)}</div>`; }
}
async function runGenerate() {
  const out = document.getElementById('gen-out');
  try {
    const res = await apiPost('/api/generate', { prompt: document.getElementById('gen-prompt').value, r0: Number(document.getElementById('gen-r0').value), r1: Number(document.getElementById('gen-r1').value), expect: document.getElementById('gen-expect').value, best_of: Number(document.getElementById('gen-bestof').value) });
    out.innerHTML = renderExecCards(res);
  } catch (e) { out.innerHTML = `<div class="card" style="color:var(--red);">Error: ${esc(e.message)}</div>`; }
}
async function runBenchmark() {
  const out = document.getElementById('bench-out');
  const res = await apiPost('/api/benchmark', {});
  const rows = res.rows.map(r => `<tr><td><span class="badge ${r.ok ? 'ok' : 'fail'}">${r.ok ? 'PASS' : 'FAIL'}</span></td><td>${esc(r.label)}</td><td>(${r.r0}, ${r.r1})</td><td>${r.expected}</td><td>${r.got ?? 'ERR'}</td><td>${r.num_bytes} B</td><td>${r.cycles}</td></tr>`).join('');
  out.innerHTML = `<div class="card"><div class="kv"><span>Passed: <b>${res.passed} / ${res.total}</b></span></div><table><thead><tr><th>Status</th><th>Kernel</th><th>Args</th><th>Expect</th><th>Got</th><th>Size</th><th>Cycles</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}
init();
</script>
</body>
</html>
"""


class TestPlatformHandler(BaseHTTPRequestHandler):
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
        return json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_html(HTML_PAGE)
            return
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {
                "status": "ok",
                "target": "cortex-m85",
                "onnx_available": DEFAULT_ONNX.exists(),
            })
            return
        if path == "/api/presets":
            presets = [
                {"label": lbl, "hex": hx, "r0": r0, "r1": r1, "expect": exp}
                for lbl, hx, r0, r1, exp in M85_PRESETS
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
                self._send_json(HTTPStatus.OK, handle_benchmark())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
        except Exception as exc:
            traceback.print_exc()
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main_cli() -> int:
    parser = argparse.ArgumentParser(description="Start the wwebtvmedia Cortex-M85 web test platform")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), TestPlatformHandler)
    print(f"wwebtvmedia Cortex-M85 Test Platform running at http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
