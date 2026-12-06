#!/usr/bin/env python3
"""
vast_manager.py — Full Vast.ai lifecycle, deployment, training, and sync manager for wwebtvmedia.

Adapted from ../enhancedoptimaltransport/scripts/vast_training_manager.py with direct
`vastai` CLI integration for automatic SSH host/port discovery and instance management.

Examples:
    python3 scripts/vast_manager.py search --min-vram 12 --max-price 0.25
    python3 scripts/vast_manager.py create <OFFER_ID> --disk 30
    python3 scripts/vast_manager.py instances
    python3 scripts/vast_manager.py deploy
    python3 scripts/vast_manager.py train --mode image
    python3 scripts/vast_manager.py status
    python3 scripts/vast_manager.py pull
    python3 scripts/vast_manager.py watch --interval 300 --mode image
"""

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL_OUT_DIR = ROOT / "vast_outputs"
REMOTE_DIR = "/root/wwebtvmedia"
DEFAULT_IMAGE = "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("VastManager")


def run_local(cmd: list[str], capture: bool = True, check: bool = False) -> subprocess.CompletedProcess:
    """Run a local command and return the CompletedProcess."""
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
        check=check,
    )


def get_vast_instances() -> list[dict]:
    """Query active Vast.ai instances via `vastai show instances --raw`."""
    res = run_local(["vastai", "show", "instances", "--raw"])
    if res.returncode != 0:
        raise RuntimeError(f"vastai show instances failed: {res.stderr.strip()}")
    data = json.loads(res.stdout or "[]")
    return data if isinstance(data, list) else []


def resolve_ssh_target(
    host: Optional[str] = None,
    port: Optional[int] = None,
    user: str = "root",
    instance_id: Optional[int] = None,
) -> Tuple[str, int, str]:
    """Resolve (host, port, user) from CLI flags, env vars, or active Vast.ai instances."""
    env_host = os.environ.get("VAST_HOST")
    env_port = os.environ.get("VAST_PORT")
    host = host or env_host
    port = port or (int(env_port) if env_port else None)

    if host and port:
        return host, port, user

    instances = get_vast_instances()
    running = [inst for inst in instances if inst.get("actual_status") == "running"]
    if instance_id is not None:
        running = [inst for inst in running if inst.get("id") == instance_id]

    if not running:
        raise RuntimeError(
            "No running Vast.ai instance found. Run `vast_manager.py search` & "
            "`vast_manager.py create <OFFER_ID>`, or pass --host and --port."
        )

    inst = running[0]
    ssh_host = inst.get("ssh_host")
    ssh_port = inst.get("ssh_port")
    if not ssh_host or not ssh_port:
        raise RuntimeError(f"Instance {inst.get('id')} has no ssh_host/ssh_port yet (status={inst.get('actual_status')}).")
    return str(ssh_host), int(ssh_port), user


def ssh_base_args(host: str, port: int, batch: bool = True) -> list[str]:
    """Build common SSH options matching ../enhancedoptimaltransport."""
    args = [
        "ssh",
        "-p", str(port),
        "-o", "ConnectTimeout=10",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
    ]
    if batch:
        args.extend(["-o", "BatchMode=yes"])
    return args


def run_ssh(host: str, port: int, user: str, remote_cmd: str, timeout: int = 60, stream: bool = False) -> subprocess.CompletedProcess:
    """Execute a command on the remote Vast.ai instance over SSH."""
    cmd = ssh_base_args(host, port, batch=True) + [f"{user}@{host}", remote_cmd]
    return subprocess.run(
        cmd,
        stdout=None if stream else subprocess.PIPE,
        stderr=None if stream else subprocess.PIPE,
        text=True,
        timeout=timeout,
    )


def cmd_instances(_args: argparse.Namespace) -> int:
    instances = get_vast_instances()
    if not instances:
        print("No Vast.ai instances found.")
        return 0
    for inst in instances:
        print(
            f"ID={inst.get('id')} | status={inst.get('actual_status')} | "
            f"gpu={inst.get('num_gpus', 1)}x {inst.get('gpu_name')} | "
            f"ssh={inst.get('ssh_host')}:{inst.get('ssh_port')} | "
            f"$/hr={inst.get('dph_total', 0):.3f}"
        )
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    query = f"gpu_ram>={args.min_vram} dph<={args.max_price} reliability>=0.95 inet_down>=200 rentable=True"
    cmd = ["vastai", "search", "offers", "--order", "dph+", "--limit", str(args.limit), query]
    res = run_local(cmd, capture=False)
    return res.returncode


def cmd_create(args: argparse.Namespace) -> int:
    cmd = [
        "vastai", "create", "instance", str(args.offer_id),
        "--image", args.image,
        "--disk", str(args.disk),
        "--ssh",
        "--direct",
    ]
    logger.info("Creating Vast.ai instance from offer %s...", args.offer_id)
    res = run_local(cmd, capture=False)
    return res.returncode


def cmd_deploy(args: argparse.Namespace) -> int:
    host, port, user = resolve_ssh_target(args.host, args.port, args.user, args.instance_id)
    logger.info("Deploying %s -> %s@%s:%s:%s", ROOT, user, host, port, REMOTE_DIR)

    run_ssh(host, port, user, f"mkdir -p {shlex.quote(REMOTE_DIR)}", timeout=30)

    excludes = [
        "--exclude=.git",
        "--exclude=.venv",
        "--exclude=venv",
        "--exclude=__pycache__",
        "--exclude=*.pyc",
        "--exclude=data/cifar-10-batches-py",
        "--exclude=data/*.tar.gz",
        "--exclude=*.pth",
        "--exclude=*.onnx",
        "--exclude=*.png",
        "--exclude=vast_outputs",
        "--exclude=logs",
    ]
    if not args.include_env:
        excludes.append("--exclude=.env")

    ssh_transport = f"ssh -p {port} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
    rsync_cmd = [
        "rsync", "-avz", "--delete",
        "-e", ssh_transport,
        *excludes,
        f"{ROOT}/",
        f"{user}@{host}:{REMOTE_DIR}/",
    ]
    res = run_local(rsync_cmd, capture=False)
    if res.returncode != 0:
        logger.error("rsync failed (exit %d).", res.returncode)
        return res.returncode

    if not args.skip_setup:
        logger.info("Running remote setup (scripts/vast_setup.sh)...")
        setup_res = run_ssh(host, port, user, f"cd {REMOTE_DIR} && bash scripts/vast_setup.sh", timeout=600, stream=True)
        return setup_res.returncode

    logger.info("Deploy complete.")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    host, port, user = resolve_ssh_target(args.host, args.port, args.user, args.instance_id)
    extra = " ".join(shlex.quote(x) for x in (args.extra or []))
    remote_cmd = f"cd {REMOTE_DIR} && bash scripts/vast_start.sh {shlex.quote(args.mode)} {extra}".strip()
    logger.info("Starting remote training (%s) on %s:%s...", args.mode, host, port)
    res = run_ssh(host, port, user, remote_cmd, timeout=60, stream=True)
    return res.returncode


def fetch_status(host: str, port: int, user: str) -> str:
    remote_script = f"""
    date -u +"%Y-%m-%d %H:%M:%S UTC"
    echo "=== PROCESSES ==="
    pgrep -af "main.py train-" || echo "NONE"
    echo "=== GPU ==="
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader || echo "GPU_ERR"
    echo "=== ARTIFACTS ==="
    ls -lh {REMOTE_DIR}/*.pth {REMOTE_DIR}/*.onnx {REMOTE_DIR}/*.png 2>/dev/null || echo "NONE"
    echo "=== LOG_TAIL ==="
    tail -n 20 {REMOTE_DIR}/logs/train.log 2>/dev/null || echo "NO_LOG"
    """
    res = run_ssh(host, port, user, remote_script, timeout=30)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or f"SSH exit {res.returncode}")
    return res.stdout


def cmd_status(args: argparse.Namespace) -> int:
    host, port, user = resolve_ssh_target(args.host, args.port, args.user, args.instance_id)
    print(fetch_status(host, port, user))
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    host, port, user = resolve_ssh_target(args.host, args.port, args.user, args.instance_id)
    cmd = f"tail -n {args.lines} {'-f' if args.follow else ''} {REMOTE_DIR}/logs/train.log"
    res = run_ssh(host, port, user, cmd, timeout=None if args.follow else 30, stream=True)
    return res.returncode


def pull_artifacts(host: str, port: int, user: str, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    ssh_transport = f"ssh -p {port} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
    rsync_cmd = [
        "rsync", "-avz",
        "-e", ssh_transport,
        "--include=*.pth",
        "--include=*.onnx",
        "--include=*.png",
        "--include=logs/",
        "--include=logs/*.log",
        "--exclude=*",
        f"{user}@{host}:{REMOTE_DIR}/",
        f"{dest}/",
    ]
    res = run_local(rsync_cmd, capture=False)
    return res.returncode


def cmd_pull(args: argparse.Namespace) -> int:
    host, port, user = resolve_ssh_target(args.host, args.port, args.user, args.instance_id)
    dest = ROOT if args.in_place else LOCAL_OUT_DIR
    logger.info("Pulling artifacts from %s:%s -> %s", host, port, dest)
    return pull_artifacts(host, port, user, dest)


def cmd_watch(args: argparse.Namespace) -> int:
    host, port, user = resolve_ssh_target(args.host, args.port, args.user, args.instance_id)
    logger.info("Watching Vast.ai training on %s:%s every %ds (mode=%s)...", host, port, args.interval, args.mode)
    while True:
        try:
            out = fetch_status(host, port, user)
            print(out)
            if "=== PROCESSES ===\nNONE" in out and args.auto_restart:
                logger.warning("Training process not running; restarting mode=%s...", args.mode)
                run_ssh(host, port, user, f"cd {REMOTE_DIR} && bash scripts/vast_start.sh {shlex.quote(args.mode)}")
            pull_artifacts(host, port, user, LOCAL_OUT_DIR)
        except KeyboardInterrupt:
            logger.info("Watch stopped by user.")
            return 0
        except Exception as exc:
            logger.error("Watch cycle failed: %s", exc)
        time.sleep(args.interval)


def cmd_ssh(args: argparse.Namespace) -> int:
    host, port, user = resolve_ssh_target(args.host, args.port, args.user, args.instance_id)
    if args.cmd:
        res = run_ssh(host, port, user, args.cmd, timeout=300, stream=True)
        return res.returncode
    cmd = ssh_base_args(host, port, batch=False) + [f"{user}@{host}"]
    return subprocess.call(cmd)


def cmd_test_emu(args: argparse.Namespace) -> int:
    host, port, user = resolve_ssh_target(args.host, args.port, args.user, args.instance_id)
    remote_cmd = (
        f"cd {REMOTE_DIR} && python3 riscv_emu.py test && "
        f"python3 main.py generate-riscv --prompt {shlex.quote(args.prompt)} --a0 {args.a0} --a1 {args.a1}"
    )
    res = run_ssh(host, port, user, remote_cmd, timeout=120, stream=True)
    return res.returncode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Vast.ai connection and training manager for wwebtvmedia")
    p.add_argument("--host", help="Vast.ai SSH host (auto-detected if omitted)")
    p.add_argument("--port", type=int, help="Vast.ai SSH port (auto-detected if omitted)")
    p.add_argument("--user", default="root", help="SSH user (default: root)")
    p.add_argument("--instance-id", type=int, help="Specific Vast.ai instance ID")

    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("instances", help="List active Vast.ai instances")

    p_search = sub.add_parser("search", help="Search available Vast.ai GPU offers")
    p_search.add_argument("--min-vram", type=int, default=12, help="Minimum GPU VRAM in GB (default: 12)")
    p_search.add_argument("--max-price", type=float, default=0.30, help="Max $/hr (default: 0.30)")
    p_search.add_argument("--limit", type=int, default=15, help="Max offers to show")

    p_create = sub.add_parser("create", help="Rent a Vast.ai instance from an offer ID")
    p_create.add_argument("offer_id", type=int, help="Offer ID from `search`")
    p_create.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image (default: {DEFAULT_IMAGE})")
    p_create.add_argument("--disk", type=int, default=30, help="Disk size in GB (default: 30)")

    p_deploy = sub.add_parser("deploy", help="Sync repo to Vast.ai and run setup")
    p_deploy.add_argument("--include-env", action="store_true", help="Also copy local .env to remote")
    p_deploy.add_argument("--skip-setup", action="store_true", help="Skip running scripts/vast_setup.sh")

    p_train = sub.add_parser("train", help="Start training inside tmux on Vast.ai")
    p_train.add_argument("--mode", choices=["image", "code", "riscv", "both"], default="image")
    p_train.add_argument("extra", nargs=argparse.REMAINDER, help="Extra arguments passed to main.py")

    sub.add_parser("status", help="Check remote GPU, processes, artifacts, and log tail")

    p_logs = sub.add_parser("logs", help="View or follow remote training log")
    p_logs.add_argument("--lines", type=int, default=50)
    p_logs.add_argument("--follow", "-f", action="store_true")

    p_pull = sub.add_parser("pull", help="Download checkpoints, ONNX exports, samples, and logs")
    p_pull.add_argument("--in-place", action="store_true", help="Save directly in repo root instead of vast_outputs/")

    p_watch = sub.add_parser("watch", help="Poll remote status and pull artifacts periodically")
    p_watch.add_argument("--interval", type=int, default=300, help="Poll interval in seconds (default: 300)")
    p_watch.add_argument("--mode", choices=["image", "code", "riscv", "both"], default="image")
    p_watch.add_argument("--auto-restart", action="store_true", help="Restart training if process exited")

    p_emu = sub.add_parser("test-emu", help="Run RISC-V emulator & binary emission test on Vast.ai")
    p_emu.add_argument("--prompt", default="rv64: add two integers a + b")
    p_emu.add_argument("--a0", type=int, default=4)
    p_emu.add_argument("--a1", type=int, default=5)

    p_ssh = sub.add_parser("ssh", help="Open SSH shell or run a remote command")
    p_ssh.add_argument("--cmd", help="Command to execute remotely")

    return p


def main() -> int:
    args = build_parser().parse_args()
    handlers = {
        "instances": cmd_instances,
        "search": cmd_search,
        "create": cmd_create,
        "deploy": cmd_deploy,
        "train": cmd_train,
        "status": cmd_status,
        "logs": cmd_logs,
        "pull": cmd_pull,
        "watch": cmd_watch,
        "test-emu": cmd_test_emu,
        "ssh": cmd_ssh,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
