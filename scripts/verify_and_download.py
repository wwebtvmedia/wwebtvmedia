#!/usr/bin/env python3
"""
verify_and_download.py — Verify Vast.ai training/artifacts, run functional checks,
download outputs, and validate downloaded checkpoints locally.

Usage:
  python3 scripts/verify_and_download.py --instance-id 64376657
  python3 scripts/verify_and_download.py --wait --in-place
  python3 scripts/verify_and_download.py --skip-emu --prompt "rv64: multiply a by b" --a0 6 --a1 7
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from vast_manager import (  # noqa: E402
    LOCAL_OUT_DIR,
    REMOTE_DIR,
    ROOT,
    pull_artifacts,
    resolve_ssh_target,
    run_ssh,
)


def check_remote_state(host: str, port: int, user: str) -> Dict:
    """Query remote training process, GPU, checkpoints, and latest log status."""
    remote_py = f"""
import glob, json, os, subprocess, torch

os.chdir({REMOTE_DIR!r})
procs = [
    ln for ln in subprocess.run(["pgrep", "-af", "^python.*main\\.py train-"], capture_output=True, text=True).stdout.strip().splitlines()
    if ln.strip()
]
gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
    capture_output=True, text=True
).stdout.strip()

ckpts = {{}}
for path in sorted(glob.glob("*.pth")):
    info = {{"size_bytes": os.path.getsize(path)}}
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
        info["valid"] = isinstance(data, dict) and ("model_state" in data or "vae_state" in data)
        info["epoch"] = data.get("epoch")
        info["keys"] = sorted(data.keys())
    except Exception as exc:
        info["valid"] = False
        info["error"] = str(exc)
    ckpts[path] = info

onnx_files = {{p: os.path.getsize(p) for p in sorted(glob.glob("*.onnx"))}}
log_tail = []
if os.path.exists("logs/train.log"):
    with open("logs/train.log", "r", encoding="utf-8", errors="replace") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    log_tail = lines[-5:]

print(json.dumps({{
    "running": len(procs) > 0,
    "procs": procs,
    "gpu": gpu,
    "checkpoints": ckpts,
    "onnx": onnx_files,
    "log_tail": log_tail,
}}))
"""
    res = run_ssh(host, port, user, f"python3 -c {shlex.quote(remote_py)}", timeout=60)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or f"Remote check failed (exit {res.returncode})")
    for line in reversed(res.stdout.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"Unexpected remote output:\n{res.stdout}")


def wait_for_training(host: str, port: int, user: str, poll_s: int, max_wait_s: int) -> Dict:
    """Poll remote state until no `main.py train-` process is running or timeout."""
    deadline = time.time() + max_wait_s
    while True:
        state = check_remote_state(host, port, user)
        if not state["running"]:
            return state
        last = state["log_tail"][-1] if state["log_tail"] else "(no log)"
        print(f"[wait] Training still running ({state['gpu']}). Latest: {last}")
        if time.time() >= deadline:
            raise TimeoutError(f"Training did not finish within {max_wait_s}s")
        time.sleep(poll_s)


def run_remote_functional_checks(
    host: str, port: int, user: str, prompt: str, a0: int, a1: int
) -> Tuple[bool, str]:
    """Run riscv_emu.py test and main.py generate-riscv on Vast.ai."""
    cmd = (
        f"cd {REMOTE_DIR} && "
        f"python3 riscv_emu.py test && "
        f"python3 main.py generate-riscv --prompt {shlex.quote(prompt)} --a0 {a0} --a1 {a1}"
    )
    res = run_ssh(host, port, user, cmd, timeout=120, stream=True)
    return res.returncode == 0, (res.stderr or "").strip()


def verify_local_downloads(dest: Path) -> List[str]:
    """Validate downloaded .pth and .onnx files locally using torch."""
    import torch

    errors: List[str] = []
    pth_files = sorted(dest.glob("*.pth"))
    if not pth_files:
        errors.append(f"No .pth checkpoints found in {dest}")
    for path in pth_files:
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            epoch = ckpt.get("epoch")
            keys = sorted(ckpt.keys())
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"[local-ok] {path.name}: {size_mb:.1f} MiB, epoch={epoch}, keys={keys}")
        except Exception as exc:
            errors.append(f"Corrupted local checkpoint {path}: {exc}")

    for path in sorted(dest.glob("*.onnx")):
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb <= 0:
            errors.append(f"Empty ONNX file: {path}")
        else:
            print(f"[local-ok] {path.name}: {size_mb:.1f} MiB")

    log_path = dest / "logs" / "train.log"
    if log_path.exists():
        print(f"[local-ok] logs/train.log: {log_path.stat().st_size} bytes")
    return errors


def main() -> int:
    p = argparse.ArgumentParser(description="Verify Vast.ai training & artifacts, then download and validate locally.")
    p.add_argument("--host", help="Vast.ai SSH host (auto-detected if omitted)")
    p.add_argument("--port", type=int, help="Vast.ai SSH port (auto-detected if omitted)")
    p.add_argument("--user", default="root", help="SSH user (default: root)")
    p.add_argument("--instance-id", type=int, help="Specific Vast.ai instance ID")
    p.add_argument("--wait", action="store_true", help="Wait for active training to finish before verifying/downloading")
    p.add_argument("--poll-interval", type=int, default=15, help="Polling interval in seconds with --wait (default: 15)")
    p.add_argument("--max-wait", type=int, default=3600, help="Max wait time in seconds with --wait (default: 3600)")
    p.add_argument("--in-place", action="store_true", help="Download directly into project root instead of vast_outputs/")
    p.add_argument("--skip-emu", action="store_true", help="Skip remote riscv_emu.py / generate-riscv checks")
    p.add_argument("--prompt", default="rv64: add two integers a + b", help="Prompt for remote generate-riscv check")
    p.add_argument("--a0", type=int, default=7, help="Test register a0 (default: 7)")
    p.add_argument("--a1", type=int, default=5, help="Test register a1 (default: 5)")
    args = p.parse_args()

    host, port, user = resolve_ssh_target(args.host, args.port, args.user, args.instance_id)
    print(f"Target Vast.ai: {user}@{host}:{port}")

    state = (
        wait_for_training(host, port, user, args.poll_interval, args.max_wait)
        if args.wait
        else check_remote_state(host, port, user)
    )

    print(f"Remote GPU: {state['gpu']}")
    print(f"Training running: {state['running']}")
    if state["log_tail"]:
        print(f"Latest log line: {state['log_tail'][-1]}")

    errors: List[str] = []
    if state["running"]:
        errors.append("Training is still running (re-run with --wait to wait for completion).")

    if not state["checkpoints"]:
        errors.append("No .pth checkpoints found on Vast.ai.")
    else:
        for name, info in state["checkpoints"].items():
            if not info.get("valid"):
                errors.append(f"Remote checkpoint {name} invalid: {info.get('error', 'missing state')}")
            else:
                mb = info["size_bytes"] / (1024 * 1024)
                print(f"[remote-ok] {name}: {mb:.1f} MiB, epoch={info.get('epoch')}, keys={info.get('keys')}")

    if not args.skip_emu and not state["running"]:
        print("Running remote RISC-V emulator & generation check...")
        ok, err = run_remote_functional_checks(host, port, user, args.prompt, args.a0, args.a1)
        if not ok:
            errors.append(f"Remote RISC-V functional check failed: {err}")

    dest = ROOT if args.in_place else LOCAL_OUT_DIR
    print(f"Downloading artifacts to {dest}...")
    rc = pull_artifacts(host, port, user, dest)
    if rc != 0:
        errors.append(f"Artifact download failed (rsync exit {rc})")
    else:
        errors.extend(verify_local_downloads(dest))

    if errors:
        print("\nVERIFICATION FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\nALL CHECKS PASSED AND ARTIFACTS DOWNLOADED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
