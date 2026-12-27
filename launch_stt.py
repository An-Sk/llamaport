"""
Standalone STT launcher (dev tool) — v0.1
=========================================

Launches the local Qwen3-ASR-0.6B speech-to-text model through llama.cpp's
``llama-server.exe`` (Vulkan / RX 580), waits until it answers ``/health``, and
prints the endpoint that ``stt-spike\\hermes_stt.py`` talks to.

This is deliberately a separate script: it does **not** touch the main Model
Manager (``main.py``) or its state file. ASR support in the manager itself is
planned for §8 Phase 1 of ``voice_recognition_research.md``.

Usage
-----
    python launch_stt.py                  # foreground, Ctrl+C stops the server
    python launch_stt.py --detach         # hidden background process, prints PID
    python launch_stt.py --cpu            # CPU-only (no Vulkan offload)
    python launch_stt.py --port 8902      # different port

If ``http://<host>:<port>/health`` already answers, the script reports the
existing instance and exits without starting a second one (so the Hermes
command provider can be invoked safely at any time).

Configuration defaults match ``stt-spike\\hermes_stt.py``:
    port 8901, api key local-stt-secret, -c 8192 -np 1 (up-to-3-minute dictation).
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
SPIKE = ROOT.parent / "stt-spike"
DEFAULT_SERVER = SPIKE / "llama-bin" / "llama-server.exe"
DEFAULT_MODEL = SPIKE / "models" / "Qwen3-ASR-0.6B-Q8_0.gguf"
DEFAULT_MMPROJ = SPIKE / "models" / "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"
DEFAULT_API_KEY = "local-stt-secret"


def health_url(host, port):
    # /health does not require the API key on b12977; use loopback for probing.
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "*") else host
    return f"http://{probe_host}:{port}/health"


def is_healthy(host, port, timeout=2):
    try:
        with urllib.request.urlopen(health_url(host, port), timeout=timeout) as resp:
            return '"status"' in resp.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError):
        return False


def build_args(a):
    args = [
        str(a.server),
        "-m", str(a.model),
        "--mmproj", str(a.mmproj),
        "-c", str(a.ctx),
        "-np", "1",
        "-t", str(a.threads),
        "--host", a.host,
        "--port", str(a.port),
        "--api-key", a.api_key,
    ]
    if a.cpu:
        args += ["-ngl", "0"]
    else:
        args += ["--device", "Vulkan0", "-ngl", "99"]
    return args


def wait_healthy(host, port, proc, timeout=300):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        if is_healthy(host, port):
            return True
        time.sleep(1)
    return False


def stop_tree(proc):
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False,
        )
    else:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    p = argparse.ArgumentParser(description="Launch local Qwen3-ASR STT server for Hermes")
    p.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--mmproj", type=Path, default=DEFAULT_MMPROJ)
    p.add_argument("--host", default="127.0.0.1", help="bind address (use 0.0.0.0 for tailnet)")
    p.add_argument("--port", type=int, default=8901)
    p.add_argument("--ctx", type=int, default=8192, help="context tokens (8192 = up to 3+ min dictation)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--api-key", default=DEFAULT_API_KEY)
    p.add_argument("--cpu", action="store_true", help="CPU-only, no Vulkan offload")
    p.add_argument("--detach", action="store_true", help="run hidden in background and print PID")
    p.add_argument("--timeout", type=int, default=300, help="seconds to wait for /health")
    a = p.parse_args()

    for label, path in (("server", a.server), ("model", a.model), ("mmproj", a.mmproj)):
        if not path.is_file():
            print(f"ERROR: {label} not found: {path}", file=sys.stderr)
            return 2

    if is_healthy(a.host, a.port):
        print(f"STT server already running at {health_url(a.host, a.port)} (port {a.port})")
        return 0

    cmd = build_args(a)
    print("Launching:", " ".join(cmd), flush=True)

    if a.detach:
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        log_path = ROOT / "logs" / "stt-server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "ab") as log:
            proc = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
        try:
            ready = wait_healthy(a.host, a.port, proc, a.timeout)
        except RuntimeError as exc:
            print(f"ERROR: {exc} — see {log_path}", file=sys.stderr)
            return 1
        if not ready:
            print(f"ERROR: server did not become healthy in {a.timeout}s — see {log_path}", file=sys.stderr)
            return 1
        print(f"STT server ready (PID {proc.pid}), log: {log_path}")
        print(f"Stop it later with: Stop-Process -Id {proc.pid} / F")
        return 0

    proc = subprocess.Popen(cmd)
    try:
        ready = wait_healthy(a.host, a.port, proc, a.timeout)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        stop_tree(proc)
        return 1
    if not ready:
        print(f"ERROR: server did not become healthy in {a.timeout}s", file=sys.stderr)
        stop_tree(proc)
        return 1

    print(json.dumps({
        "status": "ready",
        "transcriptions_url": f"http://127.0.0.1:{a.port}/v1/audio/transcriptions",
        "api_key": a.api_key,
        "model": "qwen3-asr-0.6b",
        "pid": proc.pid,
        "mode": "CPU" if a.cpu else "Vulkan0 (RX 580)",
        "ctx": a.ctx,
    }, indent=2), flush=True)
    print("Ctrl+C to stop.", flush=True)
    try:
        proc.wait()
        return proc.returncode or 0
    except KeyboardInterrupt:
        print("\nStopping STT server...", flush=True)
        stop_tree(proc)
        return 0


if __name__ == "__main__":
    sys.exit(main())
